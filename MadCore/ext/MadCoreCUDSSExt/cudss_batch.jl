# The batch linear solver of cuDSS (`MadCore.CUDSSBatchSolver`): the matrices of the members,
# which have one sparsity pattern, are the matrices of one uniform batch of cuDSS, with their
# values side by side in one array. A factorization or a solve of some of the members is one
# call of cuDSS, which its mask (`"ubatch_mask"`) restricts to their matrices.
#
# cuDSS 1.0 on a uniform batch, as measured with CUDSS.jl 1.0.0:
#   - the mask is set before the analysis (to all matrices), and then again before a call for
#     some of them; the factorization, the refactorization and the solve work on the masked
#     matrices only, do not read the values of the others, and leave their factors and their
#     solutions as they are;
#   - `"info"` is one number for the matrices of the last call, nonzero if one of them failed,
#     and `"inertia"` is the sum of their inertias: neither can be read for one matrix of the
#     call afterwards. The matrices of a call that did not fail are factorized.

# cuDSS on the uniform batch of the matrices of the members.
mutable struct CUDSSUniformBatch{T}
    const inner::CUDSS.CudssSolver{T, Cint}
    const values::CuMatrix{T}              # the values cuDSS reads, one column per member
    const shared::Bool                     # `values` is the memory of the matrices of the members
    const x_gpu::CUDSS.CudssMatrix{T, Cint}
    const b_gpu::CUDSS.CudssMatrix{T, Cint}
    const rhs::CuMatrix{T}                 # right-hand sides and solutions, one column per member
    buffer::Union{Nothing, CuMatrix{T}}    # the right-hand sides, for the iterative refinement of cuDSS
    const user_perm::Vector{Cint}          # read by the analysis
    const mask::Vector{Cint}               # the mask cuDSS holds
    # cuDSS works on the stream of the task that sets it up, with a handle that CUDSS.jl lends
    # to this task until it is collected: both are kept
    const task::Task
    const stream::CuStream
    analyzed::Bool
end

mutable struct CUDSSBatchState{T} <: MadCore.CUDSSBatchSolver{T}
    const scheduler::MadCore.BatchScheduler
    const matrices::Vector{cuSPARSE.CuSparseMatrixCSC{T, Cint}}  # the matrix of each member
    # the last factorization of each member: whether it succeeded, and for LDLᵀ the numbers of
    # positive and negative eigenvalues (-1 if cuDSS reported them for several members together)
    const factorized::Vector{Bool}
    const num_pos::Vector{Int}
    const num_neg::Vector{Int}
    batch_inertia::Tuple{Int, Int}
    opt::CudssSolverOptions                # the options of the members
    cudss::Union{Nothing, CUDSSUniformBatch{T}}  # set up at the first factorization
end

MadCore.CUDSSBatchSolver{T}(scheduler::MadCore.BatchScheduler) where {T} = CUDSSBatchState{T}(
    scheduler, cuSPARSE.CuSparseMatrixCSC{T, Cint}[], Bool[], Int[], Int[], (0, 0), CudssSolverOptions(), nothing,
)

function MadCore.add_member!(
        batch::CUDSSBatchState{T}, ::Type{<:Union{MadCore.CUDSSSolver, CUDSSState}}, A::cuSPARSE.CuSparseMatrixCSC{T, Cint};
        opt::CudssSolverOptions = CudssSolverOptions(), logger = MadCore.MadNLPLogger(),
    ) where {T}
    batch.cudss === nothing || throw(ArgumentError("a CUDSSBatchSolver takes no new member once it has set cuDSS up"))
    if isempty(batch.matrices)
        check_batch_options(opt)
        batch.opt = opt
    else
        member = length(batch.matrices) + 1
        same_pattern(first(batch.matrices), A) || throw(
            ArgumentError("the matrices of the members of a CUDSSBatchSolver have one sparsity pattern: the matrix of member $member differs from that of member 1"),
        )
        all(name -> getfield(opt, name) == getfield(batch.opt, name), fieldnames(CudssSolverOptions)) || throw(
            ArgumentError("the members of a CUDSSBatchSolver have the same options of cuDSS: those of member $member differ from those of member 1"),
        )
    end
    push!(batch.matrices, A)
    push!(batch.factorized, false)
    push!(batch.num_pos, -1)
    push!(batch.num_neg, -1)
    return MadCore.BatchMemberSolver(batch, length(batch.matrices))
end
MadCore.add_member!(::CUDSSBatchState{T}, linear_solver, A; kwargs...) where {T} = throw(
    ArgumentError(
        "a member of a CUDSSBatchSolver{$T} has the linear solver CUDSSSolver, its options, and a matrix " *
            "CuSparseMatrixCSC{$T, Cint}: got $linear_solver and a matrix $(typeof(A))",
    ),
)

function check_batch_options(opt::CudssSolverOptions)
    opt.cudss_algorithm in (MadCore.CHOLESKY, MadCore.LDL) ||
        throw(ArgumentError("CUDSSBatchSolver factorizes with cudss_algorithm = CHOLESKY or LDL, not $(opt.cudss_algorithm)"))
    # the analysis belongs to the batch, not to one of its matrices
    opt.cudss_analysis_each_factorization &&
        throw(ArgumentError("CUDSSBatchSolver does not support cudss_analysis_each_factorization: its members share one analysis"))
    opt.cudss_reanalyze_on_improve &&
        throw(ArgumentError("CUDSSBatchSolver does not support cudss_reanalyze_on_improve: its members share one analysis"))
    return
end

same_pattern(A, B) = size(A) == size(B) && nnz(A) == nnz(B) &&
    (A.colPtr === B.colPtr || A.colPtr == B.colPtr) && (A.rowVal === B.rowVal || A.rowVal == B.rowVal)

# The values of the matrices as one array with a column per matrix, if they lie in memory one
# after the other; `nothing` otherwise. The array does not own the memory: the matrices do.
function shared_values(matrices::Vector{<:cuSPARSE.CuSparseMatrixCSC{T}}) where {T}
    nz = Int(nnz(first(matrices)))
    nz > 0 || return nothing
    base = pointer(nonzeros(first(matrices)))
    for (b, A) in enumerate(matrices)
        UInt(pointer(nonzeros(A))) == UInt(base) + (b - 1) * nz * sizeof(T) || return nothing
    end
    return unsafe_wrap(CuArray, base, (nz, length(matrices)))
end

function CUDSSUniformBatch(matrices::Vector{cuSPARSE.CuSparseMatrixCSC{T, Cint}}, opt::CudssSolverOptions) where {T}
    isempty(matrices) && throw(ArgumentError("a CUDSSBatchSolver without members has nothing to factorize"))
    A = first(matrices)
    B, n = length(matrices), size(A, 1)
    values = shared_values(matrices)
    shared = values !== nothing
    shared || (values = CuMatrix{T}(undef, Int(nnz(A)), B))
    # as CUDSSState: the lower triangle by columns is the upper triangle by rows
    inner = CUDSS.CudssSolver(A.colPtr, A.rowVal, values, opt.cudss_algorithm == MadCore.CHOLESKY ? "SPD" : "S", 'U')
    set_cudss_options!(inner, opt)
    user_perm = set_user_perm!(inner, opt.cudss_user_perm)
    if B > 1
        CUDSS.cudss_set(inner, "ubatch_size", B)
        CUDSS.cudss_set(inner, "ubatch_mask", ones(Cint, B))
    end
    return CUDSSUniformBatch{T}(
        inner, values, shared, CUDSS.CudssMatrix(T, n; nbatch = B), CUDSS.CudssMatrix(T, n; nbatch = B),
        CuMatrix{T}(undef, n, B), nothing, user_perm, ones(Cint, B), current_task(), CUDACore.stream(), false,
    )
end

# cuDSS, set up at the first use: all members are known then.
function uniform_batch!(batch::CUDSSBatchState)
    batch.cudss === nothing && (batch.cudss = CUDSSUniformBatch(batch.matrices, batch.opt))
    return batch.cudss
end

# Once all members are added, cuDSS is set up on the task that runs the batch, before the task
# of an instance asks for the first factorization: cuDSS then works on the stream of the task
# whose batched calls (`factorize_batch!`, `solve_batch!`) follow each other, which need no
# synchronization of the device (see `cudss_phase!`). Setting cuDSS up reads the pattern of
# the matrices and where their values are, not the values: the analysis waits for the first
# factorization.
MadCore.prepare_batch!(batch::CUDSSBatchState) = (isempty(batch.matrices) || uniform_batch!(batch); nothing)

# Run a phase of cuDSS. cuDSS enqueues its work on the stream of the task that set it up. For
# this task, the work before and after the phase is on the same stream. Any other task has its
# own, as have the tasks of the members under the batch scheduler, and nothing orders the
# streams: the device is then synchronized before and after the phase.
function cudss_phase!(batch::CUDSSBatchState, cudss::CUDSSUniformBatch, phase)
    unordered = batch.scheduler.active || CUDACore.stream() != cudss.stream
    unordered && CUDACore.device_synchronize()
    CUDSS.cudss(phase, cudss.inner, cudss.x_gpu, cudss.b_gpu; asynchronous = batch.opt.cudss_asynchronous)
    unordered && CUDACore.device_synchronize()
    return
end

function set_mask!(cudss::CUDSSUniformBatch, idx)
    length(cudss.mask) == 1 && return # one matrix is no uniform batch
    mask = zeros(Cint, length(cudss.mask))
    for b in idx
        mask[b] = 1
    end
    mask == cudss.mask && return
    CUDSS.cudss_set(cudss.inner, "ubatch_mask", mask)
    copyto!(cudss.mask, mask)
    return
end

# Before the first factorization of some members: the analysis and the first factorization of
# cuDSS, which take every matrix of the batch. The members other than `idx` may not have their
# values yet: for these two phases they take the values of the first member of `idx`.
function analyze_batch!(batch::CUDSSBatchState, cudss::CUDSSUniformBatch, idx)
    cudss.analyzed && return
    values = cudss.values
    others = setdiff(axes(values, 2), idx)
    saved = isempty(others) ? nothing : copy(values)
    foreach(b -> copyto!(view(values, :, b), view(values, :, first(idx))), others)
    cudss_phase!(batch, cudss, "analysis")
    cudss_phase!(batch, cudss, "factorization")
    foreach(b -> copyto!(view(values, :, b), view(saved, :, b)), others)
    cudss.analyzed = true
    return
end

# Factorize the matrices of the members `idx` in one call of cuDSS, with their values in place.
# Return `"info"` of cuDSS for these matrices together and, for LDLᵀ factorizations that
# succeeded, the sums of their numbers of positive and of negative eigenvalues.
function factorize_masked!(batch::CUDSSBatchState, cudss::CUDSSUniformBatch, idx)
    set_mask!(cudss, idx)
    # as CUDSSState: the refactorization keeps the pivot sequence, the factorization pivots again
    CUDSS.cudss_set(cudss.inner, "info", 0)
    cudss_phase!(batch, cudss, batch.opt.cudss_refactorization ? "refactorization" : "factorization")
    info = CUDSS.cudss_get(cudss.inner, "info")
    (info == 0 && batch.opt.cudss_algorithm == MadCore.LDL) || return info, 0, 0
    num_pos, num_neg = CUDSS.cudss_get(cudss.inner, "inertia")
    return info, Int(num_pos), Int(num_neg)
end

# Factorize the members `idx` in one call of cuDSS and record its result for each of them: the
# inertia of an LDLᵀ factorization only for one member, which the call is then about.
function factorize_together!(batch::CUDSSBatchState, cudss::CUDSSUniformBatch, idx)
    info, num_pos, num_neg = factorize_masked!(batch, cudss, idx)
    for b in idx
        batch.factorized[b] = info == 0
        batch.num_pos[b], batch.num_neg[b] = length(idx) == 1 ? (num_pos, num_neg) : (-1, -1)
    end
    return info, num_pos, num_neg
end

# Factorize the members `idx` so that each has the result of its matrix alone, in as few calls
# of cuDSS as tell it. A Cholesky factorization of several members that fails is repeated on
# their halves, since one of them failed: each member keeps the factors of its last call, in
# which every member succeeded or it was alone. The sum of the inertias of several LDLᵀ
# factorizations does not tell the inertia of each, so each member has a call of its own.
function factorize_each!(batch::CUDSSBatchState, cudss::CUDSSUniformBatch, idx)
    if batch.opt.cudss_algorithm == MadCore.LDL && length(idx) > 1
        foreach(b -> factorize_together!(batch, cudss, b:b), idx)
    elseif first(factorize_together!(batch, cudss, idx)) != 0 && length(idx) > 1
        half = length(idx) ÷ 2
        factorize_each!(batch, cudss, view(idx, 1:half))
        factorize_each!(batch, cudss, view(idx, (half + 1):length(idx)))
    end
    return
end

function MadCore.factorize_members!(batch::CUDSSBatchState, members)
    idx = [member.index for member in members]
    isempty(idx) && return
    cudss = uniform_batch!(batch)
    cudss.shared || foreach(b -> copyto!(view(cudss.values, :, b), nonzeros(batch.matrices[b])), idx)
    analyze_batch!(batch, cudss, idx)
    factorize_each!(batch, cudss, idx)
    return
end

MadCore.batch_values(batch::CUDSSBatchState) = uniform_batch!(batch).values
MadCore.batch_inertia(batch::CUDSSBatchState) = batch.batch_inertia
# Cholesky factorizations that succeeded have the inertia of positive definite matrices; the
# inertias of LDLᵀ factorizations are known as their sum only.
MadCore.has_member_inertia(batch::CUDSSBatchState) = batch.opt.cudss_algorithm == MadCore.CHOLESKY

function MadCore.factorize_batch!(batch::CUDSSBatchState, active::AbstractVector{<:Integer})
    isempty(active) && return true
    cudss = uniform_batch!(batch)
    analyze_batch!(batch, cudss, active)
    info, num_pos, num_neg = factorize_together!(batch, cudss, active)
    n = size(first(batch.matrices), 1)
    batch.batch_inertia = batch.opt.cudss_algorithm == MadCore.CHOLESKY ? (n * length(active), 0) : (num_pos, num_neg)
    return info == 0
end

# Solve the systems of the members `idx` in one call of cuDSS, in the columns of `X`.
function solve_masked!(batch::CUDSSBatchState, cudss::CUDSSUniformBatch, X::CuMatrix, idx)
    size(X) == size(cudss.rhs) ||
        throw(DimensionMismatch("the right-hand sides of a CUDSSBatchSolver are a matrix of size $(size(cudss.rhs)), with one column per member: got $(size(X))"))
    set_mask!(cudss, idx)
    if batch.opt.cudss_ir > 0
        cudss.buffer === nothing && (cudss.buffer = similar(cudss.rhs))
        copyto!(cudss.buffer, X)
        CUDSS.cudss_update(cudss.b_gpu, cudss.buffer)
    else
        CUDSS.cudss_update(cudss.b_gpu, X)
    end
    CUDSS.cudss_update(cudss.x_gpu, X)
    cudss_phase!(batch, cudss, "solve")
    return X
end

function MadCore.solve_batch!(batch::CUDSSBatchState{T}, X::CuMatrix{T}, active::AbstractVector{<:Integer}) where {T}
    isempty(active) || solve_masked!(batch, uniform_batch!(batch), X, active)
    return X
end
# a matrix that cuDSS cannot read in place
function MadCore.solve_batch!(batch::CUDSSBatchState, X::AbstractMatrix, active::AbstractVector{<:Integer})
    isempty(active) && return X
    cudss = uniform_batch!(batch)
    size(X) == size(cudss.rhs) ||
        throw(DimensionMismatch("the right-hand sides of a CUDSSBatchSolver are a matrix of size $(size(cudss.rhs)), with one column per member: got $(size(X))"))
    copyto!(cudss.rhs, X)
    solve_masked!(batch, cudss, cudss.rhs, active)
    copyto!(X, cudss.rhs)
    return X
end

# Column `j` of the right-hand sides of `members` as one matrix with a column per member of the
# batch, if they are all members and these columns lie in memory one after the other, in the
# order of the members; `nothing` otherwise.
function shared_columns(members, j, n, B, ::Type{T}) where {T}
    (length(members) == B && all(member -> member.rhs isa CuArray{T}, members)) || return nothing
    address(member) = UInt(pointer(member.rhs, (j - 1) * n + 1))
    first_member = members[something(findfirst(member -> member.index == 1, members), 1)]
    all(member -> address(member) == address(first_member) + (member.index - 1) * n * sizeof(T), members) || return nothing
    return unsafe_wrap(CuArray, pointer(first_member.rhs, (j - 1) * n + 1), (n, B))
end

function MadCore.solve_members!(batch::CUDSSBatchState{T}, members) where {T}
    n = size(first(batch.matrices), 1)
    # as after a failed factorization of CUDSSState, there is no solution for a member whose
    # factorization failed: its right-hand side is left as it is
    members = filter(collect(members)) do member
        size(member.rhs, 1) == n ||
            (member.error = DimensionMismatch("the right-hand side of a member of this CUDSSBatchSolver has $n rows: got $(size(member.rhs, 1))"))
        return member.error === nothing && batch.factorized[member.index]
    end
    isempty(members) && return
    cudss = uniform_batch!(batch)
    # one call for each column of the right-hand sides
    for j in 1:maximum(member -> size(member.rhs, 2), members)
        active = filter(member -> size(member.rhs, 2) >= j, members)
        idx = [member.index for member in active]
        X = shared_columns(active, j, n, length(batch.matrices), T)
        if X === nothing
            X = cudss.rhs
            foreach(member -> copyto!(X, (member.index - 1) * n + 1, member.rhs, (j - 1) * n + 1, n), active)
            solve_masked!(batch, cudss, X, idx)
            foreach(member -> copyto!(member.rhs, (j - 1) * n + 1, X, (member.index - 1) * n + 1, n), active)
        else
            solve_masked!(batch, cudss, X, idx)
        end
    end
    return
end

MadCore.is_inertia(::CUDSSBatchState) = true
function MadCore.inertia(batch::CUDSSBatchState, member::MadCore.BatchMemberSolver)
    b, n = member.index, size(first(batch.matrices), 1)
    # as CUDSSState: a dummy inertia if the factorization failed
    if batch.opt.cudss_algorithm == MadCore.CHOLESKY
        return batch.factorized[b] ? (n, 0, 0) : (n - 2, 1, 1)
    end
    batch.factorized[b] || return (0, 1, n)
    k, l = batch.num_pos[b], batch.num_neg[b]
    k >= 0 || error("the inertia of member $b of the CUDSSBatchSolver is not known: factorize_batch! factorized it with other members, and batch_inertia gives their sum")
    @assert 0 ≤ k + l ≤ n
    return (k, n - k - l, l)
end
MadCore.is_factorized(batch::CUDSSBatchState, member::MadCore.BatchMemberSolver) = batch.factorized[member.index]
MadCore.improve!(::CUDSSBatchState, member::MadCore.BatchMemberSolver) = false
MadCore.introduce(::CUDSSBatchState) = "cuDSS v$(CUDSS.version()), uniform batch"
