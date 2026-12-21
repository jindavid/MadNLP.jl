#=
    GMRES refinement

KrylovIterator refines the solve of the KKT system of each instance by cycles of GMRES runs,
right-preconditioned by its factorized KKT system, with the arithmetic and the tests of
Krylov.jl's `gmres!` (Krylov 0.10: modified Gram–Schmidt without reorthogonalization, Givens
rotations, no restart within a run, `atol = 0`), or of its `fgmres!` with the option
`krylov_flexible = true`. The runs of the instances of a mask advance
together, step by step: a step is one solve with the factorized KKT systems and one product with
the KKT matrices of the instances whose run goes on. Each instance has its own Krylov basis (its
columns of `V`), its own Gram–Schmidt coefficients, residual estimate and tests; the scalars of
its run are on the host (`GmresRun`). The vector operations of an instance are those of
Krylov.jl on its columns (`_kdot`, `_knorm`, `_kaxpy!`), so that an instance of a batch takes the
operations of its single solve, and a batch of one those of a single solve.
=#

# The tolerances have the type `T` of the solver (any `Real`, e.g. a `ForwardDiff.Dual`).
@kwdef mutable struct KrylovOptions{T <: Real} <: AbstractOptions
    krylov_memory::Int = 20 # the basis vectors allocated in advance; a run allocates more if needed
    krylov_max_iter::Int = 10
    krylov_max_cycles::Int = 5
    krylov_flexible::Bool = false
    krylov_tol::T
    krylov_acceptable_tol::T
end

Base.convert(::Type{KrylovOptions{T}}, opt::KrylovOptions) where {T} = KrylovOptions{T}(
    opt.krylov_memory, opt.krylov_max_iter, opt.krylov_max_cycles, opt.krylov_flexible, opt.krylov_tol, opt.krylov_acceptable_tol,
)

# The vector operations of Krylov.jl's GMRES (krylov_utils.jl): BLAS on `Vector`s of BLAS floats,
# the generic functions otherwise.
_kdot(x::Vector{T}, y::Vector{T}) where {T <: BlasReal} = BLAS.dot(length(x), x, 1, y, 1)
_kdot(x::AbstractVector, y::AbstractVector) = dot(x, y)
_knorm(x::Vector{T}) where {T <: BlasReal} = BLAS.nrm2(length(x), x, 1)
_knorm(x::AbstractVector) = norm(x)
_kaxpy!(a, x::Vector{T}, y::Vector{T}) where {T <: BlasReal} = BLAS.axpy!(length(x), a, x, 1, y, 1)
_kaxpy!(a, x::AbstractVector, y::AbstractVector) = axpy!(a, x, y)
_kdivcopy!(y, x, s) = (y .= x ./ s; y)

# The symmetric Givens reflection of Krylov.jl (`sym_givens`): (c, s, ρ) with
# [c s; s -c] [a; b] = [ρ; 0].
function _sym_givens(a::T, b::T) where {T}
    if iszero(b)
        c = T(sign(a) + iszero(a))
        s = zero(T)
        ρ = abs(a)
    elseif iszero(a)
        c = zero(T)
        s = T(sign(b))
        ρ = abs(b)
    elseif abs(b) > abs(a)
        t = a / b
        s = T(sign(b)) / sqrt(oneunit(T) + t * t)
        c = s * t
        ρ = b / s
    else
        t = b / a
        c = T(sign(a)) / sqrt(oneunit(T) + t * t)
        s = c * t
        ρ = a / c
    end
    return (c, s, ρ)
end

# The scalars of the GMRES run of one instance, as Krylov.jl's GmresWorkspace keeps them: the
# triangular factor `R` of its Hessenberg matrix (packed by columns), the cosines `c` and sines `s`
# of its Givens reflections, the rotated right-hand side `z` (at the end of the run, the
# coefficients of its solution), the tolerance `ε` on its residual estimate and its step count.
mutable struct GmresRun{T}
    const R::Vector{T}
    const c::Vector{T}
    const s::Vector{T}
    const z::Vector{T}
    ε::T
    steps::Int
end
GmresRun{T}(m::Int) where {T} = GmresRun{T}(zeros(T, (m * (m + 1)) ÷ 2), zeros(T, m), zeros(T, m), zeros(T, m + 1), zero(T), 0)

# Room for step `k` of a run
function _reserve!(run::GmresRun, k)
    if length(run.c) < k
        resize!(run.R, (k * (k + 1)) ÷ 2)
        resize!(run.c, k)
        resize!(run.s, k)
        resize!(run.z, k + 1)
    end
    return run
end

# Step `k` of a run, whose new column of the Hessenberg matrix holds the inner products in
# `R[nr + 1:nr + k]` and `Hbis` = hₖ₊₁.ₖ: the reflections and the tests of Krylov.jl's `gmres!`.
# Returns whether the run goes on.
function _rotate!(run::GmresRun{T}, k, Hbis, itmax) where {T}
    R, c, s, z = run.R, run.c, run.s, run.z
    nr = (k * (k - 1)) ÷ 2
    for i in 1:(k - 1)
        Rtmp = c[i] * R[nr + i] + s[i] * R[nr + i + 1]
        R[nr + i + 1] = s[i] * R[nr + i] - c[i] * R[nr + i + 1]
        R[nr + i] = Rtmp
    end
    (c[k], s[k], R[nr + k]) = _sym_givens(R[nr + k], Hbis)
    ζ = s[k] * z[k]
    z[k] = c[k] * z[k]
    run.steps = k
    solved = abs(ζ) <= run.ε
    breakdown = Hbis <= eps(T)^(3 // 4)
    (solved || breakdown || k >= itmax) && return false
    z[k + 1] = ζ
    return true
end

# The coefficients y of the solution of a run, in `z[1:steps]`: Rₖ y = zₖ by back substitution
function _coefficients!(run::GmresRun{T}) where {T}
    R, y, k = run.R, run.z, run.steps
    nr = (k * (k + 1)) ÷ 2
    btol = eps(T)^(3 // 4)
    for i in k:-1:1
        pos = nr + i - k
        for j in k:-1:(i + 1)
            y[i] = y[i] - R[pos] * y[j]
            pos = pos - j + 1
        end
        y[i] = abs(R[pos]) <= btol ? zero(T) : y[i] / R[pos]
    end
    return run
end

"""
    KrylovIterator

Select GMRES iterative refinement of the KKT system, preconditioned by the factorized KKT
system, with the option `iterator = KrylovIterator`. The refinement of an instance is a
sequence of GMRES runs of at most `krylov_max_iter` steps, each from the true residual of the
solution so far, until the residual ratio falls below `krylov_tol` or after
`krylov_max_cycles` runs; the solve succeeds with a ratio below `krylov_acceptable_tol`. The
instances of a batch run their own GMRES, in lockstep.

With `krylov_flexible = true`, the runs are flexible GMRES (Krylov.jl's `fgmres!`): a run keeps
the preconditioned basis vectors and forms its solution from them, without the solve that
GMRES takes at the end of a run. With one factorization for the whole run, both forms have the
same iterates in exact arithmetic; the flexible one takes one solve less per run and keeps
twice the vectors.
"""
struct KrylovIterator{T, KKT <: AbstractKKTSystem{T}, KV <: AbstractKKTVector{T}, BM <: AbstractMatrix{T}, MK <: Mask} <: AbstractIterator{T}
    kkt::KKT
    opt::KrylovOptions{T}
    cnt::MadNLPCounters
    icnt::BatchVector{MadNLPCounters} # the counters of each instance
    logger::MadNLPLogger
    # the vectors of the runs, a column per instance: the Krylov basis `V`, the new vector `q` of
    # a step, the preconditioned vector `p` of a step (at the end of a run, its solution), and the
    # product `y` of the KKT matrix with `p`. The product multiplies the previous values of some
    # entries of `y` by `beta = 0`, which keeps a value that is not finite: `y` holds products only.
    # The flexible form keeps the preconditioned vector of step `k` in `Z[k]` instead of `p`.
    V::Vector{BM}
    Z::Vector{KV}
    q::BM
    p::KV
    y::KV
    # of each instance: its run, a coefficient of a step, the norms of the right-hand side, of the
    # residual and of the solution, the residual ratio, and whether its solve succeeded
    runs::BatchVector{GmresRun{T}}
    h::BatchVector{T}
    norm_b::BatchVector{T}
    norm_w::BatchVector{T}
    norm_x::BatchVector{T}
    residual_ratio::BatchVector{T}
    solved::BatchVector{Bool}
    refining::MK # the instances whose refinement goes on
    started::MK # the instances whose run of the cycle takes steps
    running::MK # the instances whose run goes on
    retry::MK # the instances whose solve is tried again (solve_refine_wrapper!)
end

function KrylovIterator(
        kkt::AbstractKKTSystem{T};
        opt = default_options(KrylovIterator, sqrt(eps(T))),
        logger = MadNLPLogger(),
        cnt = MadNLPCounters(),
        icnt = BatchVector([cnt]),
    ) where {T}
    B = nbatch(kkt)
    p = batch(UnreducedKKTVector(column(kkt, 1)), B)
    y = batch(UnreducedKKTVector(column(kkt, 1)), B)
    n = size(full(p), 1)
    m = clamp(opt.krylov_memory, 1, n)
    q = similar_batch(full(p), n)
    V = [similar_batch(full(p), n) for _ in 1:m]
    runs = BatchVector([GmresRun{T}(m) for _ in 1:B])
    refining, started, running, retry = Mask(B), Mask(B), Mask(B), Mask(B)
    return KrylovIterator{T, typeof(kkt), typeof(p), typeof(q), typeof(refining)}(
        kkt, convert(KrylovOptions{T}, opt), cnt, icnt, logger, V, typeof(p)[], q, p, y, runs,
        BatchVector{T}(B), BatchVector{T}(B), BatchVector{T}(B), BatchVector{T}(B), BatchVector{T}(B), BatchVector{Bool}(B),
        refining, started, running, retry,
    )
end

default_options(::Type{KrylovIterator}, tol) =
    KrylovOptions(krylov_tol = tol^(5 / 4), krylov_acceptable_tol = tol^(5 / 8))

# The refinement of each instance of the mask `M`: GMRES cycles of at most `krylov_max_iter`
# steps, each on the true residual of the solution so far. GMRES's own residual estimate can
# fall far below the true residual when the factorization is inexact (a shifted or statically
# pivoted LDLᵀ), and only a restart from the true residual corrects the solution beyond that
# point. `solved[b]` is whether the solve of instance `b` succeeded.
function solve_refine!(x::VT, it::KrylovIterator{T}, b::VT, w::VT, M; max_iter_factor::Integer = 1) where {T, VT <: AbstractKKTVector{T}}
    @debug(it.logger, "Iterative solver initiated")
    norm_b, ratio = it.norm_b, it.residual_ratio
    colmap!(norm_b, norm, M, full(b), Inf)
    foreach_column(fill!, M, full(x), zero(T))
    # a zero right-hand side has the solution zero
    refining = empty!(it.refining)
    for i in M
        ratio[i] = iszero(norm_b[i]) ? zero(T) : T(Inf)
        it.solved[i] = iszero(norm_b[i])
        iszero(norm_b[i]) && continue
        it.icnt[i].ir = 0
        push!(refining, i)
    end
    foreach_column(copyto!, refining, full(w), full(b))
    itmax = max_iter_factor * it.opt.krylov_max_iter
    itmax == 0 && (itmax = 2 * size(it.q, 1))
    for _ in 1:it.opt.krylov_max_cycles
        any(refining) || break
        _gmres_cycle!(x, it, w, refining, itmax)
        # the residual ratio of the refined solution, as in RichardsonIterator
        foreach_column(copyto!, refining, full(w), full(b))
        mul!(w, it.kkt, x, -one(T), one(T), refining)
        colmaps!(refining, (it.norm_w, norm, full(w), Inf), (it.norm_x, norm, full(x), Inf))
        for i in refining
            r = it.norm_w[i] / (min(it.norm_x[i], 1.0e6 * norm_b[i]) + norm_b[i])
            ratio[i] = r
            it.solved[i] = r < it.opt.krylov_acceptable_tol
            (r < it.opt.krylov_tol || !isfinite(r)) && drop!(refining, i)
        end
    end
    for i in M
        @debug(
            it.logger,
            @sprintf(
                "Iterative solver terminated with %4i refinement steps and residual = %6.2e",
                it.icnt[i].ir, ratio[i],
            ),
        )
    end
    return it.solved
end

# One GMRES run for each instance of `R`, from its residual in `w` and from zero (Krylov.jl's
# `gmres!`, or `fgmres!`, with the KKT matrix K as the operator and its factorization N as the
# right preconditioner), the runs in lockstep; the solution of the run added to `x`.
function _gmres_cycle!(x, it::KrylovIterator{T}, w, R, itmax) where {T}
    V, q, p, y, runs, h = it.V, it.q, it.p, it.y, it.runs, it.h
    flexible = it.opt.krylov_flexible
    # β = ‖r₀‖ and v₁ = r₀ / β, for the runs that start: not with r₀ = 0, nor with β ≤ ε
    colmap!(h, _knorm, R, full(w))
    running = empty!(it.running)
    for b in R
        run = runs[b]
        run.steps = 0
        run.ε = T(it.opt.krylov_tol) * h[b]
        run.z[1] = h[b]
        (iszero(h[b]) || h[b] <= run.ε) || push!(running, b)
    end
    foreach_column(_kdivcopy!, running, V[1], full(w), h)
    started = copy!(it.started, running)
    k = 0
    while any(running)
        k += 1
        # zₖ = N⁻¹vₖ, N the factorized KKT system, and q = Kzₖ: one solve and one product, for the
        # runs that go on. zₖ is `p`, or `Z[k]` in the flexible form.
        flexible && length(it.Z) < k && push!(it.Z, copy(p))
        z = flexible ? it.Z[k] : p
        foreach_column(copyto!, running, full(z), V[k])
        solve_kkt!(it.kkt, z, running)
        _drop_failed!(it, running, running, started, R)
        mul!(y, it.kkt, z, one(T), zero(T), running)
        foreach_column(copyto!, running, q, full(y))
        # modified Gram–Schmidt
        for b in running
            _reserve!(runs[b], k)
        end
        _orthogonalize!(h, runs, running, V, q, k)
        # the reflections and the tests of each run; vₖ₊₁ = q / hₖ₊₁.ₖ for the runs that go on
        for b in running
            _rotate!(runs[b], k, h[b], itmax) || drop!(running, b)
        end
        any(running) || break
        length(V) == k && push!(V, similar_batch(q, size(q, 1)))
        foreach_column(_kdivcopy!, running, V[k + 1], q, h)
    end
    # the solution of each run, N⁻¹(Σᵢ yᵢvᵢ), or Σᵢ yᵢzᵢ in the flexible form
    foreach_column(fill!, R, full(p), zero(T))
    for b in started
        _coefficients!(runs[b])
    end
    _add_combination!(full(p), flexible ? it.Z : V, runs, started, k, h, it.running)
    if !flexible
        solve_kkt!(it.kkt, p, started)
        _drop_failed!(it, started, R)
    end
    @masked R full(x) .+= full(p)
    for b in R
        it.icnt[b].ir += runs[b].steps
    end
    return
end

# Modified Gram–Schmidt of `q` against the basis vectors `V[1], ..., V[k]` of the runs of the mask
# `running`, at step `k`: hᵢₖ = vᵢᵀq into the triangular factor of the run, and q ← q - hᵢₖvᵢ, for
# i = 1, ..., k; then hₖ₊₁.ₖ = ‖q‖ into `h`.
function _orthogonalize!(h, runs, running, V, q, k)
    nr = (k * (k - 1)) ÷ 2
    for i in 1:k
        colmap!(h, _kdot, running, V[i], q)
        for b in running
            runs[b].R[nr + i] = h[b]
            h[b] = -h[b]
        end
        foreach_column(_kaxpy!, running, h, V[i], q)
    end
    colmap!(h, _knorm, running, q)
    return h
end

# p ← p + Σᵢ yᵢuᵢ for the runs of the mask `started`, the vectors uᵢ of `U[i]` (vectors or KKT
# vectors) and the coefficients yᵢ of a run in `z[1:steps]` (after `_coefficients!`); `terms` a
# mask for the runs of each term
function _add_combination!(p, U, runs, started, k, h, terms)
    for i in 1:k
        empty!(terms)
        for b in started
            runs[b].steps >= i || continue
            h[b] = runs[b].z[i]
            push!(terms, b)
        end
        foreach_column(_kaxpy!, terms, h, _values(U[i]), p)
    end
    return p
end
_values(u::AbstractKKTVector) = full(u)
_values(u) = u

# In a batch of several instances, an instance whose solve threw (`record_error!`) leaves the
# masks `masks` of the refinement: its solve failed.
function _drop_failed!(it::KrylovIterator, M, masks...)
    nbatch(it.q) == 1 && return
    for b in M
        member_error(it.kkt.linear_solver, b) === nothing && continue
        it.solved[b] = false
        foreach(S -> drop!(S, b), masks)
    end
    return
end
