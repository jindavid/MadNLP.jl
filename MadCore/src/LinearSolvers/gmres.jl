#=
    GMRES refinement

KrylovIterator refines the solve of the KKT system of each instance by cycles of GMRES runs,
right-preconditioned by its factorized KKT system. A run has the operations and the tests of
Krylov.jl's `gmres!` (Krylov 0.10: modified Gram–Schmidt without reorthogonalization, Givens
rotations, no restart within a run, `atol = 0`), or of its `fgmres!` (the option
`krylov_flexible`). Krylov.jl itself runs one instance, with a solve per step. Here the runs of a
batch advance together, so that a step is one solve and one product for all instances whose run
goes on. Each instance has its own Krylov basis (its columns of `V`), coefficients, residual
estimate and tests, the scalars on the host (`GmresRun`).
=#

# The tolerances have the type `T` of the solver (any `Real`, e.g. a `ForwardDiff.Dual`).
@kwdef mutable struct KrylovOptions{T <: Real} <: AbstractOptions
    krylov_memory::Int = 20
    krylov_max_iter::Int = 10
    krylov_max_cycles::Int = 5
    krylov_flexible::Union{Nothing, Bool} = nothing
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

# The symmetric reflection (c, s, r) with [c s; s -c] [a; b] = [r; 0], by the algorithm SymOrtho of S.-C.
# Choi, C. C. Paige and M. A. Saunders (MINRES-QLP, SIAM J. Sci. Comput. 33, 2011): it divides by the
# larger of |a| and |b|, so that no square overflows.
function _reflection(a::T, b::T) where {T}
    iszero(b) && return (iszero(a) ? one(T) : T(sign(a)), zero(T), abs(a))
    iszero(a) && return (zero(T), T(sign(b)), abs(b))
    swapped = abs(b) > abs(a)
    large, small = swapped ? (b, a) : (a, b)
    ratio = small / large
    u = T(sign(large)) / sqrt(one(T) + ratio * ratio)
    v = u * ratio
    return swapped ? (v, u, large / u) : (u, v, large / u)
end

# The scalars of the GMRES run of one instance: the triangular factor `R` of its Hessenberg matrix, packed
# by columns, the cosines `c` and sines `s` of the reflections, the rotated right-hand side `z` (at the
# end of the run, the coefficients of its solution), the tolerance `ε` on the estimate of the residual,
# and the number of steps.
mutable struct GmresRun{T}
    const R::Vector{T}
    const c::Vector{T}
    const s::Vector{T}
    const z::Vector{T}
    ε::T
    steps::Int
end
GmresRun{T}(m::Int) where {T} = GmresRun{T}(zeros(T, _packed(m, m)), zeros(T, m), zeros(T, m), zeros(T, m + 1), zero(T), 0)

# Room for step `k` of a run
function _reserve!(run::GmresRun, k)
    if length(run.c) < k
        resize!(run.R, _packed(k, k))
        resize!(run.c, k)
        resize!(run.s, k)
        resize!(run.z, k + 1)
    end
    return run
end

# The place of entry `(i, k)`, i ≤ k, of a triangular matrix packed by columns
_packed(i, k) = (k * (k - 1)) ÷ 2 + i

# Below this value, the entry under the diagonal of the Hessenberg matrix ends the run (the basis is
# complete), and a pivot of its triangular factor counts as zero.
_breakdown_tol(::Type{T}) where {T} = eps(T)^(3 // 4)

# Step `k` of a run. The new column of the Hessenberg matrix has its first `k` entries, the inner products
# of the Gram–Schmidt process, in column `k` of `R`, and `below` under them. The reflections make the matrix
# triangular, and the last entry of the rotated right-hand side is, up to its sign, the norm of the
# residual. Returns whether the run goes on.
function _rotate!(run::GmresRun{T}, k, below, itmax) where {T}
    R, c, s, z = run.R, run.c, run.s, run.z
    # the earlier reflections; `entry` is the one that the next reflection changes again
    entry = R[_packed(1, k)]
    for i in 1:(k - 1)
        next = R[_packed(i + 1, k)]
        R[_packed(i, k)] = c[i] * entry + s[i] * next
        entry = s[i] * entry - c[i] * next
    end
    c[k], s[k], R[_packed(k, k)] = _reflection(entry, below)
    residual = s[k] * z[k]
    z[k] = c[k] * z[k]
    run.steps = k
    (abs(residual) <= run.ε || below <= _breakdown_tol(T) || k >= itmax) && return false
    z[k + 1] = residual
    return true
end

# The coefficients `y` of the solution of a run, which replace `z[1:steps]`: R y = z by back substitution
function _coefficients!(run::GmresRun{T}) where {T}
    R, y = run.R, run.z
    for i in run.steps:-1:1
        for j in run.steps:-1:(i + 1)
            y[i] -= R[_packed(i, j)] * y[j]
        end
        pivot = R[_packed(i, i)]
        y[i] = abs(pivot) <= _breakdown_tol(T) ? zero(T) : y[i] / pivot
    end
    return run
end

"""
    KrylovIterator

Select GMRES iterative refinement of the KKT system, preconditioned by the factorized KKT
system, with the option `iterator = KrylovIterator`. The refinement of an instance is a
sequence of GMRES runs of at most `krylov_max_iter` steps, each from the true residual of the
solution so far, until the residual ratio falls below `krylov_tol` or after
`krylov_max_cycles` runs; the solve succeeds with a ratio below `krylov_acceptable_tol`.

The options of the refinement, passed to the solver, with `tol` its tolerance:

| option | default | description |
|---|---|---|
| `krylov_max_iter` | `10` | largest number of steps of a GMRES run |
| `krylov_max_cycles` | `5` | largest number of runs of a solve |
| `krylov_tol` | `tol^(5/4)` | residual ratio at which the refinement stops |
| `krylov_acceptable_tol` | `tol^(5/8)` | largest residual ratio of a solve that succeeds |
| `krylov_memory` | `20` | basis vectors allocated in advance; a run allocates more if needed |
| `krylov_flexible` | `nothing` | whether the runs are flexible GMRES; `nothing` selects it for a batch of several instances on a GPU |

A run of flexible GMRES (Krylov.jl's `fgmres!`) keeps the preconditioned basis vectors and forms
its solution from them, without the solve that GMRES takes at the end of a run. With one
factorization for the whole run, both forms have the same iterates in exact arithmetic; the
flexible one takes one solve less per run and keeps twice the vectors.
"""
struct KrylovIterator{
        T, KKT <: AbstractKKTSystem{T}, CNT <: MadNLPCounters, ICNT <: MadNLPCounters,
        KV <: AbstractKKTVector{T}, BM <: AbstractMatrix{T}, MK <: Mask,
    } <: AbstractIterator{T}
    kkt::KKT
    opt::KrylovOptions{T}
    cnt::CNT
    icnt::BatchVector{ICNT} # the counters of each instance
    logger::MadNLPLogger
    # the vectors of the runs, a column per instance: the Krylov basis `V`, the new vector `q` of
    # a step, the preconditioned vector `p` of a step (at the end of a run, its solution), and the
    # product `y` of the KKT matrix with `p`. The product multiplies the previous values of some
    # entries of `y` by `beta = 0`, which keeps a value that is not finite: `y` holds products only,
    # and zero after one that is not finite.
    # The flexible form keeps the preconditioned vector of step `k` in `Z[k]` instead of `p`.
    V::Vector{BM}
    Z::Vector{KV}
    q::BM
    p::KV
    y::KV
    # the runs, a coefficient of a step, the norms of the right-hand sides, the residuals and the
    # solutions, the residual ratios, and whether the solves succeeded
    runs::BatchVector{GmresRun{T}}
    h::BatchVector{T}
    norm_b::BatchVector{T}
    norm_w::BatchVector{T}
    norm_x::BatchVector{T}
    residual_ratio::BatchVector{T}
    solved::BatchVector{Bool}
    cycles::BatchVector{Int} # the runs so far of a refinement that goes on in the next call, otherwise zero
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
    p = UnreducedKKTVector(kkt, batch(full(UnreducedKKTVector(column(kkt, 1))), B))
    y = copy(p)
    n = size(full(p), 1)
    m = clamp(opt.krylov_memory, 1, n)
    q = similar_batch(full(p), n)
    V = [similar_batch(full(p), n) for _ in 1:m]
    runs = BatchVector([GmresRun{T}(m) for _ in 1:B])
    refining, started, running, retry = Mask(B), Mask(B), Mask(B), Mask(B)
    return KrylovIterator{T, typeof(kkt), typeof(cnt), eltype(icnt), typeof(p), typeof(q), typeof(refining)}(
        kkt, convert(KrylovOptions{T}, opt), cnt, icnt, logger, V, typeof(p)[], q, p, y, runs,
        BatchVector{T}(B), BatchVector{T}(B), BatchVector{T}(B), BatchVector{T}(B), BatchVector{T}(B), BatchVector{Bool}(B),
        BatchVector(zeros(Int, B)), refining, started, running, retry,
    )
end

default_options(::Type{KrylovIterator}, tol) =
    KrylovOptions(krylov_tol = tol^(5 / 4), krylov_acceptable_tol = tol^(5 / 8))

# Whether the runs on vectors like `q` are flexible, if `krylov_flexible` does not say it. (The GPU
# extension: for a batch of several instances, whose solves cost more than their vectors.)
_flexible_by_default(q) = false

# The refinements of the instances of the mask `M`: GMRES cycles of at most `krylov_max_iter`
# steps, each on the true residual of the solution so far. GMRES's own residual estimate can
# fall far below the true residual when the factorization is inexact (a shifted or statically
# pivoted LDLᵀ), and only a restart from the true residual corrects the solution beyond that
# point. Returns whether the solve of each instance succeeded.
# The cycles stop when at most `waiting` instances need another one. The next call for these
# instances takes up their refinements, from the solution in `x` and its residual in `w`.
function solve_refine!(x::VT, it::KrylovIterator{T}, b::VT, w::VT, M; max_iter_factor = 1, waiting = 0) where {T, VT <: AbstractKKTVector{T}}
    @debug(it.logger, "Iterative solver initiated")
    norm_b, ratio, cycles = it.norm_b, it.residual_ratio, it.cycles
    # the refinements that start
    N = mask!(i -> iszero(cycles[i]), it.started, M)
    colmap!(norm_b, norm, N, full(b), Inf)
    foreach_column(fill!, N, full(x), zero(T))
    # a zero right-hand side has the solution zero
    for i in N
        ratio[i] = iszero(norm_b[i]) ? zero(T) : T(Inf)
        it.solved[i] = iszero(norm_b[i])
        iszero(norm_b[i]) ? drop!(N, i) : (it.icnt[i].ir = 0)
    end
    foreach_column(copyto!, N, full(w), full(b))
    refining = mask!(i -> !iszero(norm_b[i]), it.refining, M)
    while any(refining)
        _gmres_cycle!(x, it, w, refining, max_iter_factor)
        # the residual ratio of the refined solution, as in RichardsonIterator
        foreach_column(copyto!, refining, full(w), full(b))
        mul!(w, it.kkt, x, -one(T), one(T), refining)
        colmap!((; it.norm_w, it.norm_x), _norms_inf, refining, full(w), full(x))
        for i in refining
            r = it.norm_w[i] / (min(it.norm_x[i], 1.0e6 * norm_b[i]) + norm_b[i])
            ratio[i] = r
            it.solved[i] = r < it.opt.krylov_acceptable_tol
            cycles[i] += 1
            (r < it.opt.krylov_tol || !isfinite(r) || cycles[i] >= it.opt.krylov_max_cycles) && drop!(refining, i)
        end
        length(refining) <= waiting && break
    end
    for i in M
        i in refining || (cycles[i] = 0)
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

is_unfinished(it::KrylovIterator, b) = !iszero(it.cycles[b])
forget_unfinished!(it::KrylovIterator) = fill!(it.cycles, 0)
function reset!(it::KrylovIterator{T}, M) where {T}
    foreach(b -> it.cycles[b] = 0, M)
    foreach_column(fill!, M, full(it.y), zero(T))
    return
end

# One GMRES run for each instance of `R`, from its residual in `w` and from zero (Krylov.jl's
# `gmres!`, or `fgmres!`, with the KKT matrix K as the operator and its factorization N as the
# right preconditioner), the runs in lockstep; the solution of the run added to `x`.
function _gmres_cycle!(x, it::KrylovIterator{T}, w, R, max_iter_factor) where {T}
    V, q, p, y, runs, h = it.V, it.q, it.p, it.y, it.runs, it.h
    flexible = something(it.opt.krylov_flexible, _flexible_by_default(q))
    itmax = it.opt.krylov_max_iter == 0 ? 2 * size(q, 1) : it.opt.krylov_max_iter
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
    @masked running V[1] .= full(w) ./ h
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
            isfinite(h[b]) || fill!(column(full(y), b), zero(T))
            _rotate!(runs[b], k, h[b], column(max_iter_factor, b) * itmax) || drop!(running, b)
        end
        any(running) || break
        length(V) == k && push!(V, similar_batch(q, size(q, 1)))
        @masked running V[k + 1] .= q ./ h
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
    for i in 1:k
        colmap!(h, _kdot, running, V[i], q)
        for b in running
            runs[b].R[_packed(i, k)] = h[b]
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

# In a batch of several instances, an instance whose solve threw (`member_error`) leaves the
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
