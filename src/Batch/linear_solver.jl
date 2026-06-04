# CPU batched linear solver: one ordinary MadNLP linear solver per batch instance, each
# aliasing a column of the packed `(nnz_csc, batch_size)` value matrix, looped over the
# active set. This is the reference backend; the cuDSS path (GPU) replaces the loop with
# a single `ubatch` factorization/solve. Ported from MadIPM.jl
# `src/batch/madnlp/linear_solver.jl` + `src/utils.jl` (`is_factorized`).

# Did the last factorization succeed? (Used to peel failed instances off the active set.)
is_factorized(::AbstractLinearSolver) = true
is_factorized(s::LDLSolver) = LDLFactorizations.factorized(s.inner)

struct LoopedBatchLinearSolver{T, VT, LS<:AbstractLinearSolver{T}} <: AbstractLinearSolver{T}
    solvers::Vector{LS}
    batch_size::Int
end

@kwdef mutable struct LoopedBatchLinearSolverOptions <: AbstractOptions
    looped_linear_solver::Type = LDLSolver
end

default_options(::Type{LoopedBatchLinearSolver}) = LoopedBatchLinearSolverOptions()

function LoopedBatchLinearSolver(
    aug_com,
    nzvals_mat::AbstractMatrix{T},
    n::Int;
    opt::LoopedBatchLinearSolverOptions = LoopedBatchLinearSolverOptions(),
) where T
    linear_solver = opt.looped_linear_solver
    per_instance_opt = default_options(linear_solver)
    batch_size = size(nzvals_mat, 2)
    nnz_csc = size(nzvals_mat, 1)
    VT = typeof(similar(nzvals_mat, T, 0))
    individual_solvers = map(1:batch_size) do i
        nzval_i = _madnlp_unsafe_column_wrap(nzvals_mat, nnz_csc, (i - 1) * nnz_csc + 1, VT)
        csc_i = _csc_with_nzval(aug_com, nzval_i, n)
        linear_solver(csc_i; opt=per_instance_opt)
    end
    LoopedBatchLinearSolver{T, VT, eltype(individual_solvers)}(individual_solvers, batch_size)
end

function is_factorized!(
    failed_local_buffer::Vector{Int32},
    bls::LoopedBatchLinearSolver,
    factor_view::BatchView,
)
    nfailed = 0
    @inbounds for j in 1:factor_view.n
        if !is_factorized(bls.solvers[j])
            nfailed += 1
            failed_local_buffer[nfailed] = j
        end
    end
    return nfailed
end
is_factorized!(::Vector{Int32}, ::AbstractLinearSolver, ::BatchView) = 0

# Number of instances (of the first `n`) whose last factorization failed. Backends that
# always succeed (or self-handle singularity, e.g. cuDSS) report 0.
batch_num_failed(::AbstractLinearSolver, n::Int) = 0
function batch_num_failed(s::LoopedBatchLinearSolver, n::Int)
    nf = 0
    @inbounds for j in 1:n
        is_factorized(s.solvers[j]) || (nf += 1)
    end
    return nf
end

# Inertia (num_pos, num_zero, num_neg) of the `local`-th active instance's factorization,
# or `nothing` if the backend can't report per-instance inertia (then inertia correction
# is skipped and the solver relies on `is_factorized`). LDL reports inertia per instance.
batch_inertia(::AbstractLinearSolver, ::Int) = nothing
batch_inertia(s::LoopedBatchLinearSolver, local_j::Int) =
    is_factorized(s.solvers[local_j]) ? inertia(s.solvers[local_j]) : (0, 1, 0)

function factorize_active!(s::LoopedBatchLinearSolver, factor_view::BatchView)
    @inbounds for j in 1:factor_view.n
        factorize!(s.solvers[j])
    end
    return s
end

function solve_active!(s::LoopedBatchLinearSolver{T, VT}, rhs::AbstractMatrix{T}, active::BatchView) where {T, VT}
    na = local_batch_size(active)
    na == 0 && return rhs
    n = size(rhs, 1)
    @inbounds for j in 1:na
        rhs_j = _madnlp_unsafe_column_wrap(rhs, n, (j - 1) * n + 1, VT)
        solve_linear_system!(s.solvers[j], rhs_j)
    end
    return rhs
end
