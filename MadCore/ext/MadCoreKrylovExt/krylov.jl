# The tolerances have the type `T` of the solver (any `Real`, e.g. a `ForwardDiff.Dual`).
@kwdef mutable struct KrylovOptions{T <: Real} <: AbstractOptions
    krylov_memory::Int = 20
    krylov_max_iter::Int = 10
    krylov_max_cycles::Int = 5
    krylov_tol::T
    krylov_acceptable_tol::T
end

Base.convert(::Type{KrylovOptions{T}}, opt::KrylovOptions) where {T} = KrylovOptions{T}(
    opt.krylov_memory, opt.krylov_max_iter, opt.krylov_max_cycles, opt.krylov_tol, opt.krylov_acceptable_tol,
)

# The KKT system acting on the full vector of an `UnreducedKKTVector`.
struct KKTOperator{T, KKT <: AbstractKKTSystem{T}, KV <: AbstractKKTVector{T}}
    kkt::KKT
    x::KV
    y::KV
end
Base.size(A::KKTOperator) = (length(full(A.x)), length(full(A.x)))
Base.size(A::KKTOperator, i::Integer) = size(A)[i]
Base.eltype(::KKTOperator{T}) where {T} = T
function mul!(y::AbstractVector, A::KKTOperator{T}, x::AbstractVector) where {T}
    copyto!(full(A.x), x)
    mul!(A.y, A.kkt, A.x, one(T), zero(T))
    copyto!(y, full(A.y))
    return y
end

# The factorized KKT system, used as a right preconditioner.
struct KKTPreconditioner{T, KKT <: AbstractKKTSystem{T}, KV <: AbstractKKTVector{T}}
    kkt::KKT
    x::KV
end
function ldiv!(y::AbstractVector, P::KKTPreconditioner, x::AbstractVector)
    copyto!(full(P.x), x)
    solve_kkt!(P.kkt, P.x)
    copyto!(y, full(P.x))
    return y
end

# The GMRES refinement of the instances of a batch: the KKT system, the operator, the
# preconditioner and the workspace of each instance (`cols`), and the counters of each instance.
struct KrylovState{T, KKT <: AbstractKKTSystem{T}, C <: NamedTuple, MK <: Mask} <: AbstractIterator{T}
    kkt::KKT
    cols::Vector{C}
    opt::KrylovOptions{T}
    cnt::MadNLPCounters
    icnt::BatchVector{MadNLPCounters}
    logger::MadNLPLogger
    solved::BatchVector{Bool}
    retry::MK
end

# The GMRES refinement of one instance, on its KKT system `kkt`
function _krylov_column(kkt::AbstractKKTSystem{T}, opt) where {T}
    op = KKTOperator(kkt, UnreducedKKTVector(kkt), UnreducedKKTVector(kkt))
    prec = KKTPreconditioner(kkt, UnreducedKKTVector(kkt))
    n = length(full(op.x))
    workspace = Krylov.GmresWorkspace(n, n, typeof(full(op.x)); memory = opt.krylov_memory)
    return (; kkt, op, prec, workspace)
end

function KrylovState(
    kkt::AbstractKKTSystem{T};
    opt = default_options(KrylovState, sqrt(eps(T))),
    logger = MadNLPLogger(),
    cnt = MadNLPCounters(),
        icnt = BatchVector([cnt]),
) where {T}
    B = nbatch(kkt)
    cols = [_krylov_column(column(kkt, b), opt) for b in 1:B]
    return KrylovState(kkt, cols, convert(KrylovOptions{T}, opt), cnt, icnt, logger, BatchVector{Bool}(B), Mask(B))
end

default_options(::Type{KrylovState}, tol) =
    KrylovOptions(krylov_tol = tol^(5 / 4), krylov_acceptable_tol = tol^(5 / 8))

# The solve of each instance of the mask `M`, by GMRES on its own vectors. In a batch of several
# instances, an exception of a solve with the linear solver of an instance ends only that
# instance (record_error!).
function solve_refine!(x::VT, it::KrylovState{T}, b::VT, w::VT, M; max_iter_factor::Integer = 1) where {T, VT <: AbstractKKTVector{T}}
    for i in M
        col = it.cols[i]
        if nbatch(x) == 1
            it.solved[i] = _solve_refine!(column(x, i), col, it, it.icnt[i], column(b, i), column(w, i); max_iter_factor)
        else
            try
                it.solved[i] = _solve_refine!(column(x, i), col, it, it.icnt[i], column(b, i), column(w, i); max_iter_factor)
            catch e
                record_error!(col.kkt.linear_solver, e)
                it.solved[i] = false
            end
        end
    end
    return it.solved
end

# GMRES cycles of at most `krylov_max_iter` steps, each on the true residual of the solution so
# far: GMRES's own residual estimate can fall far below the true residual when the
# factorization is inexact (a shifted or statically pivoted LDLᵀ), and only a restart from the
# true residual corrects the solution beyond that point.
function _solve_refine!(x::VT, col, it::KrylovState{T}, cnt, b::VT, w::VT; max_iter_factor::Integer = 1) where {T, VT <: AbstractKKTVector{T}}
    @debug(it.logger, "Iterative solver initiated")
    norm_b = norm(full(b), Inf)
    fill!(full(x), zero(T))
    norm_b == zero(T) && return true

    copyto!(full(w), full(b))
    cnt.ir = 0
    residual_ratio = T(Inf)
    for _ in 1:it.opt.krylov_max_cycles
        Krylov.gmres!(
            col.workspace, col.op, full(w);
            N = col.prec, ldiv = true,
            atol = zero(T), rtol = T(it.opt.krylov_tol),
            itmax = max_iter_factor * it.opt.krylov_max_iter,
        )
        full(x) .+= Krylov.solution(col.workspace)
        cnt.ir += Krylov.iteration_count(col.workspace)

        # Residual ratio of the refined solution, as in RichardsonIterator.
        copyto!(full(w), full(b))
        mul!(w, col.kkt, x, -one(T), one(T))
        residual_ratio = norm(full(w), Inf) / (min(norm(full(x), Inf), 1.0e6 * norm_b) + norm_b)
        (residual_ratio < it.opt.krylov_tol || !isfinite(residual_ratio)) && break
    end
    @debug(
        it.logger,
        @sprintf(
            "Iterative solver terminated with %4i refinement steps and residual = %6.2e",
            cnt.ir, residual_ratio,
        ),
    )
    return residual_ratio < it.opt.krylov_acceptable_tol
end
