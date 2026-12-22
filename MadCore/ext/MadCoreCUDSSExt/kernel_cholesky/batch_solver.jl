# The linear solver of a batch by the kernels alone (`KernelCholeskyState`): the matrices of the
# members of a `MadCore.BatchCSC` on the device, of one sparsity pattern, member `b` with the
# values of column `b`, are factorized and solved by the kernels of this directory, each member
# in thread blocks of its own group of members. The symbolic analysis is done once, on the host
# (plan.jl), when the solver is built; the kernels read the values where the batch keeps them;
# a call for some of the members works on these members only, through the list of their
# columns. Each member has the result of its own matrix: a member whose matrix is not positive
# definite (Cholesky), or has a pivot that is not finite (signed factorization), fails alone.

mutable struct KernelCholeskyState <: MadCore.AbstractLinearSolver{Float64}
    const workspace::KernelCholeskyWorkspace
    const values::CuMatrix{Float64}          # the values the kernels read, one column per member
    rhs::Union{Nothing, CuMatrix{Float64}}   # right-hand sides that are not a matrix of the device
    const factorized::Vector{Bool}           # whether the last factorization of each member succeeded
    # the members of a call that is not of all members, in the order of the call
    const call::Vector{Int}
    const columns::CuVector{Int32}
    const host_columns::Vector{Int32}
    uploaded::Int                            # the length of the list that `columns` holds
    const opt::CudssSolverOptions
    # the calls of the kernels of the factorization and of the solves
    factorization_calls::Int
    solve_calls::Int
end

# The kernels factorize positive definite matrices by Cholesky and indefinite ones by the signed
# factorization (signed.jl), in the order of the analysis.
is_signed(opt::CudssSolverOptions) = opt.cudss_algorithm == MadCore.LDL
function check_kernel_options(opt::CudssSolverOptions)
    opt.cudss_algorithm in (MadCore.CHOLESKY, MadCore.LDL) || throw(
        ArgumentError(
            "The kernel Cholesky factorizes positive definite matrices by Cholesky (cudss_algorithm = CHOLESKY, the condensed " *
                "KKT system of CondensedPreset) and indefinite ones by LDLᵀ without pivoting (cudss_algorithm = LDL, the augmented " *
                "KKT system of ShiftedPreset): its options ask for cudss_algorithm = $(opt.cudss_algorithm).",
        ),
    )
    is_signed(opt) && check_signed_options(opt)
    opt.kernel_map_limit >= 0 ||
        throw(ArgumentError("kernel_map_limit is a positive number of bytes, or 0 for an eighth of the memory of the device: got $(opt.kernel_map_limit)"))
    return
end

# The limit of the maps of the members: `kernel_map_limit`, or an eighth of the memory of the
# device where it is 0.
map_limit(opt::CudssSolverOptions) = opt.kernel_map_limit > 0 ? opt.kernel_map_limit : Int(CUDA.total_memory() ÷ 8)

# The symbolic analysis of the matrices of `A`, on the host, on their pattern; their values are
# not read. The lower triangle by columns is the upper triangle by rows, which the plan reads.
function kernel_plan(A::MadCore.BatchCSC, opt::CudssSolverOptions)
    check_kernel_options(opt)
    n, perm = size(A, 1), opt.cudss_user_perm
    return kernel_cholesky_plan(
        n, Array(A.pattern.colPtr), Array(A.pattern.rowVal);
        max_map_bytes = map_limit(opt), ordering = perm === nothing ? :cholmod : perm, signed_plan(opt, n)...,
    )
end

"""
    KernelCholeskyState(A::MadCore.BatchCSC; opt::CudssSolverOptions, plan = kernel_plan(A, opt))

The kernels for the matrices of `A`, factorized by Cholesky or, with `cudss_algorithm = LDL`, by
the signed factorization, with the symbolic analysis `plan`. A batch that the kernels cannot take
(`KernelsDoNotFit`) is refused before anything is allocated on the device.
"""
function KernelCholeskyState(
        A::MadCore.BatchCSC{Float64, <:cuSPARSE.CuSparseMatrixCSC{Float64, Cint}};
        opt::CudssSolverOptions, plan::KernelCholeskyPlan = kernel_plan(A, opt),
    )
    B = MadCore.nbatch(A)
    values = nonzeros(A)
    size(values, 1) == nnz(A) && values isa CuMatrix{Float64} ||
        throw(ArgumentError("the kernels read the values of the members in the columns of a matrix of the device with a row per nonzero"))
    # the factors and the vectors of the solves of B members, with the maps
    needed = workspace_bytes(plan, B)
    needed <= CUDA.total_memory() || throw(
        KernelsDoNotFit(
            "the kernel Cholesky of these $B matrices takes $(Base.format_bytes(needed)) on the device " *
                "(its maps $(Base.format_bytes(plan.map_bytes)), and $(plan.nnz_factor) entries of the factor of each matrix), " *
                "more than its $(Base.format_bytes(CUDA.total_memory()))",
        ),
    )
    workspace = KernelCholeskyWorkspace(plan, B; eps = signed_pivot_bound(opt))
    return KernelCholeskyState(
        workspace, values, nothing, fill(false, B), Int[], CuVector{Int32}(undef, B), zeros(Int32, B), -1, opt, 0, 0,
    )
end

MadCore.nbatch(S::KernelCholeskyState) = length(S.factorized)

# The members `idx` (a vector) as the columns of a call of the kernels: `nothing` for all members
# in order, otherwise their list on the device, uploaded if it is not the list of the last call
# (the solves of a refinement ask for the same members again and again).
function member_columns!(S::KernelCholeskyState, idx)
    n = length(idx)
    B = length(S.host_columns)
    n == B && idx == 1:B && return nothing, n
    same = S.uploaded == n
    for (i, b) in enumerate(idx)
        same = same && S.host_columns[i] == b
        S.host_columns[i] = b
    end
    same || copyto!(S.columns, 1, S.host_columns, 1, n)
    S.uploaded = n
    return S.columns, n
end

# Factorize the members of `M`, whose values are in `S.values`: one launch of the factorization,
# and one read of the result of each matrix. A member whose matrix is not positive definite
# fails alone: the others of the call are factorized.
function MadCore.factorize!(S::KernelCholeskyState, M)
    isempty(M) && return S
    w = S.workspace
    idx = append!(empty!(S.call), M)
    columns, ncolumns = member_columns!(S, idx)
    factor!(w, S.values, columns, ncolumns)
    read_results!(w)  # waits for the factorization
    S.factorization_calls += 1
    for b in idx
        S.factorized[b] = w.host_info[b] == 0
    end
    return S
end

# Solve the systems of the members of `M` in the columns of `X` (n × B), in place: one launch.
# The members whose factorization failed have no solution: their columns are left as they are.
function MadCore.solve!(S::KernelCholeskyState, X::CuMatrix{Float64}, M)
    w = S.workspace
    size(X) == (w.plan.n, MadCore.nbatch(S)) || throw(
        DimensionMismatch("the right-hand sides of a KernelCholeskyState are a matrix of size $((w.plan.n, MadCore.nbatch(S))), with one column per member: got $(size(X))"),
    )
    idx = empty!(S.call)
    for b in M
        S.factorized[b] && push!(idx, b)
    end
    isempty(idx) && return X
    columns, ncolumns = member_columns!(S, idx)
    solve!(w, X, X, columns, ncolumns)
    S.solve_calls += 1
    return X
end
# a matrix that the kernels cannot read in place
function MadCore.solve!(S::KernelCholeskyState, X::AbstractMatrix, M)
    isempty(M) && return X
    S.rhs === nothing && (S.rhs = CuMatrix{Float64}(undef, S.workspace.plan.n, MadCore.nbatch(S)))
    rhs = S.rhs::CuMatrix{Float64}
    size(X) == size(rhs) || throw(
        DimensionMismatch("the right-hand sides of a KernelCholeskyState are a matrix of size $(size(rhs)), with one column per member: got $(size(X))"),
    )
    copyto!(rhs, X)
    MadCore.solve!(S, rhs, M)
    copyto!(X, rhs)
    return X
end

MadCore.is_factorized(S::KernelCholeskyState, b) = S.factorized[b]
MadCore.improve!(::KernelCholeskyState, b) = false
MadCore.is_inertia(::KernelCholeskyState) = true
function MadCore.inertia(S::KernelCholeskyState, b)
    n = S.workspace.plan.n
    # the signs of the pivots of the signed factorization of the member
    is_signed(S.opt) && return signed_inertia(n, S.factorized[b], S.factorized[b] ? S.workspace.host_negative[b] : 0)
    # as CUDSSState: a dummy inertia if the factorization failed
    return S.factorized[b] ? (n, 0, 0) : (n - 2, 1, 1)
end
MadCore.introduce(S::KernelCholeskyState) =
    is_signed(S.opt) ? "kernel LDLᵀ (CUDA kernels, signed Cholesky), interleaved batch" : "kernel Cholesky (CUDA kernels), interleaved batch"
