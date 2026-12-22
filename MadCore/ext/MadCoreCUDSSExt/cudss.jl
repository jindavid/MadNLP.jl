MadCore.@kwdef mutable struct CudssSolverOptions <: MadCore.AbstractOptions
    # Use LDLᵀ by default in CUDSS as Cholesky can lead to undefined behavior.
    cudss_algorithm::MadCore.LinearFactorization = MadCore.LDL
    cudss_ir::Int = 0
    cudss_ir_tol::Float64 = 1.0e-8  # currently ignored by cuDSS
    cudss_pivot_threshold::Float64 = 0.0
    cudss_pivot_epsilon::Float64 = 0.0
    cudss_matching_alg::String = "default"
    cudss_reordering_alg::String = "default"
    # the pivot order, cuDSS's "user_perm" instead of the reordering of cudss_reordering_alg:
    # row and column i of the factorized matrix are row and column cudss_user_perm[i] (see
    # MadCore.set_permutation!); matching and pivoting still apply
    cudss_user_perm::Union{Nothing, Vector{Int}} = nothing
    cudss_factorization_alg::String = "default"
    cudss_solve_alg::String = "default"
    cudss_matching::Bool = false
    cudss_pivoting::Bool = true
    # pivot type, applied after cudss_pivoting: one of cuDSS's "pivot_type" values ('A'
    # automatic, 'N' none, 'C' / 'R' global column / row, 'D' diagonal, 'L' local block, 'B'
    # Bunch-Kaufman for symmetric indefinite matrices); ' ' leaves cuDSS's own choice
    cudss_pivot_type::Char = ' '
    # redo the analysis phase at every factorization, so that a value-dependent analysis
    # (matching) always sees the current values; a diagnostic baseline, since it pays the
    # reordering and the symbolic factorization at every iteration. The cheaper choices
    # below cover the practical cases: cudss_deferred_analysis for the first matrix and
    # cudss_reanalyze_on_improve for a matching that has gone stale
    cudss_analysis_each_factorization::Bool = false
    # run the analysis phase at the first factorization instead of at construction, so that a
    # value-dependent analysis (matching) sees the first KKT matrix rather than zeros; later
    # factorizations keep that analysis
    cudss_deferred_analysis::Bool = false
    # after the first factorization call the cheaper "refactorization" phase, which keeps the
    # pivot sequence of the first; false runs the numerical "factorization" phase every time,
    # so a pivoting factorization re-pivots on the current values
    cudss_refactorization::Bool = true
    # when MadCore's iterative refinement rejects a solve, redo the analysis on the current
    # values and factorize again before the retry, so a stale matching is refreshed only where
    # it has visibly failed; at most once per factorization
    cudss_reanalyze_on_improve::Bool = false
    cudss_hybrid_execute::Bool = false
    cudss_hybrid_memory::Bool = false
    cudss_hybrid_memory_limit::Int = 0
    cudss_superpanels::Bool = true
    cudss_schur::Bool = false
    cudss_deterministic::Bool = false
    cudss_device_indices::Vector{Cint} = Cint[]
    cudss_asynchronous::Bool = true
    # in a batch of several instances, factorize and solve the matrices of the instances together,
    # in the uniform batch mode of cuDSS; false gives each instance a solver of its own, as does
    # cudss_deterministic (cuDSS has no deterministic mode for uniform batches)
    cudss_uniform_batch::Bool = true
    # the sizes of the primal and dual blocks of the KKT matrix, set by the KKT system
    # (MadCore.set_block_structure!): the inertia that an LDLᵀ factorization should have
    n_primal::Int = -1
    n_dual::Int = -1
    # the kernels of kernel_cholesky/, which cuDSS ignores: the limit, in bytes, of the maps of
    # their symbolic analysis, which grow with the fill of the factor (0: an eighth of the memory
    # of the device; a pattern that needs more is refused); and for LDLᵀ, each row of the dual
    # block ordered right after a row of the primal block that it is matched with, so that its
    # pivot is not its own diagonal entry (false: the order of the pattern alone, which has less
    # fill)
    kernel_map_limit::Int = 0
    kernel_pairing::Bool = true
    # RoutedCholeskyBatchSolver (kernel_cholesky/routed.jl), which cuDSS alone ignores: a
    # factorization of at most routed_threshold members goes to cuDSS, one of more to the kernels
    # (-1: the rule of the solver, 4 for Cholesky and 2 or 4 by the size of the factor for LDLᵀ;
    # 0: every factorization to the kernels); cuDSS is set up for a member at its
    # routed_patience-th factorization in a call of few members (0: at its first), and a call
    # with a member not set up goes to the kernels
    routed_threshold::Int = -1
    routed_patience::Int = 20
end

function set_cudss_options!(solver::CUDSS.CudssSolver, opt::CudssSolverOptions)
    if opt.cudss_ir > 0
        CUDSS.cudss_set(solver, "ir_n_steps", opt.cudss_ir)
        CUDSS.cudss_set(solver, "ir_tol", opt.cudss_ir_tol)
    end
    if opt.cudss_hybrid_memory
        CUDSS.cudss_set(solver, "hybrid_memory_mode", 1)
        if opt.cudss_hybrid_memory_limit > 0
            CUDSS.cudss_set(solver, "hybrid_device_memory_limit", opt.cudss_hybrid_memory_limit)
        end
    end
    if opt.cudss_hybrid_execute
        CUDSS.cudss_set(solver, "hybrid_execute_mode", 1)
    end
    if !opt.cudss_pivoting
        CUDSS.cudss_set(solver, "pivot_type", 'N')
    end
    if opt.cudss_pivot_type != ' '
        CUDSS.cudss_set(solver, "pivot_type", opt.cudss_pivot_type)
    end
    if opt.cudss_pivot_epsilon > 0.0
        CUDSS.cudss_set(solver, "pivot_epsilon", opt.cudss_pivot_epsilon)
    end
    if opt.cudss_pivot_threshold > 0.0
        CUDSS.cudss_set(solver, "pivot_threshold", opt.cudss_pivot_threshold)
    end
    # cuDSS 1.0 enables matching ("default" = automatic) for symmetric matrices,
    # so it must be disabled explicitly with "none".
    if opt.cudss_matching
        if opt.cudss_matching_alg != "default"
            CUDSS.cudss_set(solver, "matching_alg", opt.cudss_matching_alg)
        end
    else
        CUDSS.cudss_set(solver, "matching_alg", "none")
    end
    if opt.cudss_reordering_alg != "default"
        CUDSS.cudss_set(solver, "reordering_alg", opt.cudss_reordering_alg)
    end
    if opt.cudss_factorization_alg != "default"
        CUDSS.cudss_set(solver, "factorization_alg", opt.cudss_factorization_alg)
    end
    if opt.cudss_solve_alg != "default"
        CUDSS.cudss_set(solver, "solve_alg", opt.cudss_solve_alg)
    end
    if !opt.cudss_superpanels
        CUDSS.cudss_set(solver, "use_superpanels", 0)
    end
    if opt.cudss_schur
        CUDSS.cudss_set(solver, "schur_mode", 1)
    end
    if opt.cudss_deterministic
        CUDSS.cudss_set(solver, "deterministic_mode", 1)
    end
    return if !isempty(opt.cudss_device_indices)
        cudss_device_count = length(opt.cudss_device_indices)
        CUDSS.cudss_set(solver, "device_count", cudss_device_count)
        CUDSS.cudss_set(solver, "device_indices", opt.cudss_device_indices)
    end
end

# Hand the option `cudss_user_perm` to cuDSS; return the vector cuDSS reads.
set_user_perm!(solver, ::Nothing) = Cint[]
function set_user_perm!(solver, perm::Vector{Int})
    user_perm = Cint.(perm)
    CUDSS.cudss_set(solver, "user_perm", user_perm)
    return user_perm
end

mutable struct CUDSSState{T, V} <: MadCore.AbstractLinearSolver{T}
    inner::CUDSS.CudssSolver{T}
    tril::cuSPARSE.CuSparseMatrixCSC{T, Cint}
    x_gpu::CUDSS.CudssMatrix{T}
    b_gpu::CUDSS.CudssMatrix{T}
    buffer::V
    user_perm::Vector{Cint}         # read by every analysis
    analyzed::Bool
    improved::Bool                  # improve! already ran since the last factorize!
    reanalysis_cnt::Int             # analyses redone by improve! over the solver's life

    opt::CudssSolverOptions
    logger::MadCore.MadNLPLogger
end

function CUDSSState(
        csc::cuSPARSE.CuSparseMatrixCSC{T, Cint};
        opt = CudssSolverOptions(),
        logger = MadCore.MadNLPLogger(),
    ) where {T}
    n, m = size(csc)
    @assert n == m

    view = 'U'
    structure = 'G'
    # We need view = 'F' for the sparse LU decomposition
    (opt.cudss_algorithm == MadCore.LU) && error(logger, "The sparse LU of cuDSS is not supported.")
    (opt.cudss_algorithm == MadCore.CHOLESKY) && (structure = "SPD")
    (opt.cudss_algorithm == MadCore.LDL) && (structure = "S")

    solver = CUDSS.CudssSolver(csc.colPtr, csc.rowVal, csc.nzVal, structure, view)
    set_cudss_options!(solver, opt)
    user_perm = set_user_perm!(solver, opt.cudss_user_perm)

    # Check if we want to use the batch solver for matrices with a common sparsity pattern
    nbatch = solver.matrix.nbatch
    if nbatch > 1
        CUDSS.cudss_set(solver, "ubatch_size", nbatch)
    end

    # The phase "analysis" is "reordering" combined with "symbolic_factorization"
    x_gpu = CUDSS.CudssMatrix(T, n; nbatch = nbatch)
    b_gpu = CUDSS.CudssMatrix(T, n; nbatch = nbatch)
    analyzed = !opt.cudss_deferred_analysis
    analyzed && CUDSS.cudss("analysis", solver, x_gpu, b_gpu, asynchronous = opt.cudss_asynchronous)

    # Allocate additional buffer for iterative refinement
    # Always allocate it to support dynamic updates to opt.cudss_ir
    buffer = CuVector{T}(undef, n * nbatch)

    return CUDSSState(
        solver, csc,
        x_gpu, b_gpu, buffer, user_perm, analyzed, false, 0,
        opt, logger,
    )
end

# the analysis deferred to the first factorization; not with an analysis at every
# factorization, which factorize! runs itself
function MadCore.analyze!(M::CUDSSState)
    (M.analyzed || M.opt.cudss_analysis_each_factorization) && return false
    CUDSS.cudss_update(M.inner.matrix, nonzeros(M.tril))
    CUDSS.cudss("analysis", M.inner, M.x_gpu, M.b_gpu, asynchronous = M.opt.cudss_asynchronous)
    M.analyzed = true
    return true
end

function MadCore.factorize!(M::CUDSSState)
    CUDSS.cudss_update(M.inner.matrix, nonzeros(M.tril))
    M.improved = false
    if M.opt.cudss_analysis_each_factorization || !M.analyzed
        CUDSS.cudss("analysis", M.inner, M.x_gpu, M.b_gpu, asynchronous = M.opt.cudss_asynchronous)
        M.analyzed = true
        CUDSS.cudss("factorization", M.inner, M.x_gpu, M.b_gpu, asynchronous = M.opt.cudss_asynchronous)
        return M
    end
    if M.inner.fresh_factorization || !M.opt.cudss_refactorization
        CUDSS.cudss("factorization", M.inner, M.x_gpu, M.b_gpu, asynchronous = M.opt.cudss_asynchronous)
    else
        CUDSS.cudss("refactorization", M.inner, M.x_gpu, M.b_gpu, asynchronous = M.opt.cudss_asynchronous)
    end
    return M
end

function MadCore.solve_linear_system!(M::CUDSSState{T, V}, xb::V) where {T, V}
    if M.opt.cudss_ir > 0
        copyto!(M.buffer, xb)
        CUDSS.cudss_update(M.b_gpu, M.buffer)
    else
        CUDSS.cudss_update(M.b_gpu, xb)
    end
    CUDSS.cudss_update(M.x_gpu, xb)
    CUDSS.cudss("solve", M.inner, M.x_gpu, M.b_gpu, asynchronous = M.opt.cudss_asynchronous)
    return xb
end

MadCore.input_type(::Type{CUDSSState}) = :csc
MadCore.default_options(::Type{CUDSSState}) = CudssSolverOptions()
MadCore.set_permutation!(opt::CudssSolverOptions, perm) = (opt.cudss_user_perm = perm; opt)
MadCore.is_inertia(M::CUDSSState) = (M.inner.matrix.nbatch == 1)  # Uncomment if MadCore.LU is supported -- (M.opt.cudss_algorithm ∈ (MadCore.CHOLESKY, MadCore.LDL))
function MadCore.inertia(M::CUDSSState)
    @assert M.inner.matrix.nbatch == 1
    n = size(M.tril, 1)
    info = CUDSS.cudss_get(M.inner, "info")

    # cudss_set(M.inner, "diag", buffer)  # specify the vector to update in `cudss_get`
    # cudss_get(M.inner, "diag")          # update the vector specified in `cudss_set`
    #
    # `buffer` contains the diagonal of the factorized matrix.

    return if M.opt.cudss_algorithm == MadCore.CHOLESKY
        if info == 0
            return (n, 0, 0)
        else
            return (n - 2, 1, 1) # if factorization fails, return a dummy inertia
        end
    elseif M.opt.cudss_algorithm == MadCore.LDL
        # N.B.: cuDSS does not always return the correct inertia.
        if info == 0
            (k, l) = CUDSS.cudss_get(M.inner, "inertia")
            @assert 0 ≤ k + l ≤ n
            return (k, n - k - l, l)
        else
            return (0, 1, n) # if factorization fails, return a dummy inertia
        end
    else
        error(M.logger, "Unsupported cudss_algorithm")
    end
end
function MadCore.improve!(M::CUDSSState)
    (M.opt.cudss_reanalyze_on_improve && !M.improved) || return false
    M.improved = true
    M.reanalysis_cnt += 1
    MadCore.@notice(M.logger, "cuDSS: analysis redone after a rejected solve ($(M.reanalysis_cnt) so far)")
    CUDSS.cudss("analysis", M.inner, M.x_gpu, M.b_gpu, asynchronous = M.opt.cudss_asynchronous)
    CUDSS.cudss("factorization", M.inner, M.x_gpu, M.b_gpu, asynchronous = M.opt.cudss_asynchronous)
    return true
end
MadCore.is_supported(::Type{CUDSSState}, ::Type{Float32}) = true
MadCore.is_supported(::Type{CUDSSState}, ::Type{Float64}) = true
MadCore.introduce(M::CUDSSState) = "cuDSS v$(CUDSS.version())"
MadCore.is_async(M::CUDSSState) = M.opt.cudss_asynchronous

#=
    The uniform batch of cuDSS

The matrices of the instances of a batch, of one sparsity pattern (`MadCore.BatchCSC`), are the
matrices of a uniform batch of cuDSS ("ubatch_size"). A factorization or a solve of the instances
of a mask is one call of cuDSS, which its mask ("ubatch_mask") restricts to their matrices.
cuDSS 1.0, as measured on the batch stack (CUDSS.jl 1.0.0): the calls leave the factors and the
solutions of the other matrices as they are; "info" is one number for the matrices of a call,
nonzero if one of them failed, and "inertia" the sum of their inertias; a Cholesky
factorization that fails leaves the factors of none of the matrices of its call usable. The
result of a call of several members tells that of each member if it is the expected one for each:
Cholesky factorizations that succeeded; LDLᵀ factorizations that succeeded and whose inertias
add up to `k` times the inertia (n_primal, 0, n_dual) of a KKT matrix, which no member can exceed
(a KKT matrix [W Jᵀ; J -D] with D positive semidefinite has at most n_primal positive
eigenvalues, and with n_primal of them at most n_dual negative ones). Otherwise the members are
factorized again in halves, down to single members, whose result is that of their own call or
follows from the results of the calls of their groups (see `deduced`).

Such a search takes calls of few matrices, and a call of few matrices of a uniform batch of many
costs a good part of a call of all of them (KKT matrices of n = 59332, 64 matrices, L40S: 4.6 ms
for one matrix, 37 ms for all). The members are therefore divided into chunks of consecutive
members, each a uniform batch with a handle, an analysis and a stream of its own, whose calls are
launched one after the other and then waited for, so that they run together: one call of each of
8 chunks of 8 matrices takes as long as one call of the 64 matrices, a call of one chunk 4.8 ms,
and so do their solves (7.8 ms, 7.9 ms for the 64 matrices together). A chunk costs an analysis
(0.2 s for these matrices) and is set up when a search reaches its members: in the uniform batch
of all members, a search halves the members at the boundaries of the chunks, and the members of
one chunk without the expected result are searched in their chunk. From then on the members of a
chunk set up factorize and solve there, and the others in the uniform batch of all members, all
calls of a round launched together, and the searches advance together, one call of each batch at
a time. A member factorized last in the uniform batch of all members is solved there until its
next factorization, or moves to its chunk with its factors when the chunk is set up; that batch
is let go once all chunks are set up and no member is left there.
=#
# A group of members in the search of a factorization: the result of a factorization call of its
# members ("info" and, for LDLᵀ, the sums of the numbers of positive and negative pivots), once
# known. A second half has the results of the group it halves and of its first half, which may
# tell its own result without a call.
mutable struct SearchGroup
    members::Vector{Int}
    result::Union{Nothing, NTuple{3, Int}}
    parent::Union{Nothing, NTuple{3, Int}}
    first_half::Union{Nothing, SearchGroup}
end
SearchGroup(members) = SearchGroup(members, nothing, nothing, nothing)

# A uniform batch of cuDSS of the matrices of the members `members`, columns of the values of the
# batch (not a copy), with the columns of its right-hand sides. The uniform batch of all members
# works on the stream of the caller; a chunk on a stream of its own, with the handle of cuDSS of
# the task that set it up (CUDSS.jl lends a handle to each task until it is collected): both kept.
mutable struct UniformBatch{T}
    inner::CUDSS.CudssSolver{T}
    members::UnitRange{Int}
    x_gpu::CUDSS.CudssMatrix{T}
    b_gpu::CUDSS.CudssMatrix{T}
    mask::Vector{Cint}                  # the mask cuDSS holds
    stream::Union{Nothing, CuStream}
    task::Union{Nothing, Task}
    done::CuEvent                       # recorded on `stream` after its calls
    groups::Vector{SearchGroup}         # the work list of its search
    call::Union{Nothing, SearchGroup}   # the group of its call in the current round of the searches
end

mutable struct CUDSSBatchState{T, M <: CuMatrix{T}, P} <: MadCore.AbstractLinearSolver{T}
    pattern::P                      # the sparsity pattern of the matrices
    values::M                       # the values of the matrices, a column per instance
    rhs::M                          # the right-hand sides and solutions of a solve
    whole::Union{Nothing, UniformBatch{T}}  # the uniform batch of all members, until it is let go
    chunks::Vector{Union{Nothing, UniformBatch{T}}} # each set up at the first search of its members
    searching::Vector{UniformBatch{T}}      # the batches of the searches of a factorization
    analyzed::Bool
    # the last factorization of each member: whether it succeeded, its numbers of positive and
    # negative pivots, and whether it was in its chunk
    factorized::Vector{Bool}
    num_pos::Vector{Int}
    num_neg::Vector{Int}
    in_chunk::Vector{Bool}
    ready::CuEvent                  # recorded on the stream of the caller before calls of chunks
    launched::Vector{UniformBatch{T}}
    opt::CudssSolverOptions
    logger::MadCore.MadNLPLogger
end

function MadCore.create_linear_solver(
        ::Type{MadCore.CUDSSSolver}, A::MadCore.BatchCSC{T, <:cuSPARSE.CuSparseMatrixCSC{T, Cint}};
        opt = CudssSolverOptions(), logger = MadCore.MadNLPLogger(),
    ) where {T}
    opt.cudss_algorithm in (MadCore.CHOLESKY, MadCore.LDL) ||
        error(logger, "The uniform batch of cuDSS factorizes with cudss_algorithm = CHOLESKY or LDL.")
    n, B = size(A, 1), MadCore.nbatch(A)
    values = nonzeros(A)
    rhs = similar(values, n, B)
    return CUDSSBatchState(
        A.pattern, values, rhs, uniform_batch(A.pattern, values, rhs, 1:B, opt),
        Union{Nothing, UniformBatch{T}}[nothing for _ in 1:min(B, BATCH_CHUNKS)], UniformBatch{T}[], false,
        fill(false, B), zeros(Int, B), zeros(Int, B), fill(false, B), CuEvent(CUDACore.EVENT_DISABLE_TIMING), UniformBatch{T}[],
        opt, logger,
    )
end
MadCore.factorizes_batches(::Type{MadCore.CUDSSSolver}, opt::CudssSolverOptions) =
    opt.cudss_uniform_batch && !opt.cudss_deterministic

# The uniform batch of the members `members`, on the stream of the task
function uniform_batch(pattern, values, rhs, members, opt)
    T, n, B = eltype(values), size(pattern, 1), length(members)
    values, rhs = view(values, :, members), view(rhs, :, members)
    # as CUDSSState: the lower triangle by columns is the upper triangle by rows
    inner = CUDSS.CudssSolver(pattern.colPtr, pattern.rowVal, values, opt.cudss_algorithm == MadCore.CHOLESKY ? "SPD" : "S", 'U')
    set_cudss_options!(inner, opt)
    set_batch_defaults!(inner, opt, n)
    set_user_perm!(inner, opt.cudss_user_perm)
    if B > 1
        CUDSS.cudss_set(inner, "ubatch_size", B)
        CUDSS.cudss_set(inner, "ubatch_mask", ones(Cint, B))
    end
    x_gpu, b_gpu = CUDSS.CudssMatrix(T, n; nbatch = B), CUDSS.CudssMatrix(T, n; nbatch = B)
    CUDSS.cudss_update(x_gpu, rhs)
    CUDSS.cudss_update(b_gpu, rhs)
    return UniformBatch{T}(
        inner, members, x_gpu, b_gpu, ones(Cint, B), nothing, nothing, CuEvent(CUDACore.EVENT_DISABLE_TIMING), SearchGroup[], nothing,
    )
end

# The chunk of the members `members`, set up on a task and a stream of its own
function chunk(S::CUDSSBatchState{T}, members) where {T}
    ctx = CUDACore.context()
    task = Task() do
        CUDACore.context!(ctx)
        CUDACore.stream!(CuStream())
        U = uniform_batch(S.pattern, S.values, S.rhs, members, S.opt)
        U.stream = CUDACore.stream()
        return U
    end
    schedule(task)
    U = fetch(task)::UniformBatch{T}
    U.task = task
    return U
end

# The chunks, of consecutive members, as many as in another chunk or one more: 8, or one per member
# of fewer. Measured (n = 59332, 64 matrices, L40S): 4, 8 or 16 chunks factorize all matrices as
# fast as one uniform batch of all, and a call of one chunk of 4, 8 or 16 matrices takes 2.8, 4.8
# or 9.2 ms; but each chunk has an analysis of its own, and setting up 8 chunks takes 1.7 s (8.0 s
# for n = 264541), 16 chunks twice as long.
const BATCH_CHUNKS = 8
chunk_members(B, H, h) = (div((h - 1) * B, H) + 1):div(h * B, H)
# the chunk of member `b`
chunk_of(S::CUDSSBatchState, b) = something(findfirst(h -> b in chunk_members(MadCore.nbatch(S), length(S.chunks), h), eachindex(S.chunks)))

# Where the options leave the choice to cuDSS, the configuration measured as the fastest for
# uniform batches of condensed KKT matrices of AC optimal power flow (n from 1053 to 25086, 64 to
# 1024 matrices, A100 and B200, on the batch stack): the Cholesky factorization "algo1" (1.5-2.3x
# faster than the default), and nested dissection down to leaves of about 4 rows, at most cuDSS's
# 10 levels (8 levels instead of 10 solve 1.8x and factorize 1.5x faster for n = 1053).
function set_batch_defaults!(inner::CUDSS.CudssSolver, opt::CudssSolverOptions, n::Integer)
    if opt.cudss_algorithm == MadCore.CHOLESKY && opt.cudss_factorization_alg == "default"
        CUDSS.cudss_set(inner, "factorization_alg", "algo1")
    end
    if opt.cudss_reordering_alg == "default" && opt.cudss_user_perm === nothing
        CUDSS.cudss_set(inner, "nd_nlevels", clamp(floor(Int, log2(max(n, 1) / 4)), 2, 10))
    end
    return
end

MadCore.nbatch(S::CUDSSBatchState) = length(S.factorized)

# The mask of cuDSS: the members `members` (one matrix is no uniform batch)
function set_mask!(U::UniformBatch, members)
    length(U.mask) == 1 && return
    mask = zeros(Cint, length(U.mask))
    for b in members
        mask[b - first(U.members) + 1] = Cint(1)
    end
    mask == U.mask && return
    CUDSS.cudss_set(U.inner, "ubatch_mask", mask)
    copyto!(U.mask, mask)
    return
end

# The calls of the chunks `batches` wait for the work of the stream of the caller before them,
# and the stream of the caller for their calls after them, without waiting on the host.
function before_calls!(S::CUDSSBatchState, batches)
    any(U -> U.stream !== nothing, batches) || return
    CUDACore.record(S.ready)
    foreach(U -> U.stream === nothing || CUDACore.wait(S.ready, U.stream), batches)
    return
end
function after_calls!(S::CUDSSBatchState, batches)
    for U in batches
        U.stream === nothing && continue
        CUDACore.record(U.done, U.stream)
        CUDACore.wait(U.done)
    end
    return
end

# The analysis of the uniform batches `batches`, at their first factorization, and a factorization
# of all their matrices: for it, the members other than those of `M` take the values of the first
# of `M`, as they may have none yet.
function analyze!(S::CUDSSBatchState, batches, M)
    b1 = first(M)
    others = [b for U in batches for b in U.members if !(b in M)]
    saved = similar(S.values, size(S.values, 1), length(others))
    for (i, b) in enumerate(others)
        copyto!(view(saved, :, i), view(S.values, :, b))
        copyto!(view(S.values, :, b), view(S.values, :, b1))
    end
    before_calls!(S, batches)
    for phase in ("analysis", "factorization"), U in batches
        set_mask!(U, U.members)
        CUDSS.cudss(phase, U.inner, U.x_gpu, U.b_gpu; asynchronous = S.opt.cudss_asynchronous)
    end
    after_calls!(S, batches)
    foreach(((i, b),) -> copyto!(view(S.values, :, b), view(saved, :, i)), enumerate(others))
    return
end

# The chunk `h`, set up at a search of the members `M`. Its members other than those of `M` whose
# last factorization was in the uniform batch of all members are factorized again in the chunk,
# from the same matrices, and move there if the call tells the results they had.
function setup_chunk!(S::CUDSSBatchState, h, M)
    U = chunk(S, chunk_members(MadCore.nbatch(S), length(S.chunks), h))
    S.chunks[h] = U
    analyze!(S, (U,), M)
    moved = [b for b in U.members if S.factorized[b] && !S.in_chunk[b] && !(b in M)]
    isempty(moved) && return U
    before_calls!(S, (U,))
    launch!(S, U, moved)
    info, num_pos, num_neg = call_result(S, U)
    after_calls!(S, (U,))
    if info == 0 && (S.opt.cudss_algorithm == MadCore.CHOLESKY || (num_pos, num_neg) == (sum(S.num_pos[moved]), sum(S.num_neg[moved])))
        foreach(b -> S.in_chunk[b] = true, moved)
    end
    return U
end

# Launch a factorization call of the members `g` of `U`
function launch!(S::CUDSSBatchState, U::UniformBatch, g)
    set_mask!(U, g)
    CUDSS.cudss_set(U.inner, "info", 0)
    # as CUDSSState: the refactorization keeps the pivot sequence, the factorization pivots again
    phase = U.inner.fresh_factorization || !S.opt.cudss_refactorization ? "factorization" : "refactorization"
    CUDSS.cudss(phase, U.inner, U.x_gpu, U.b_gpu; asynchronous = S.opt.cudss_asynchronous)
    return
end

# The result of the last factorization call of `U`: "info" and, for LDLᵀ, the sums of the
# numbers of positive and negative pivots
function call_result(S::CUDSSBatchState, U::UniformBatch)
    info = CUDSS.cudss_get(U.inner, "info")
    info == 0 && S.opt.cudss_algorithm == MadCore.LDL || return (Int(info), 0, 0)
    num_pos, num_neg = CUDSS.cudss_get(U.inner, "inertia")
    return (Int(info), Int(num_pos), Int(num_neg))
end

# Whether the result of a call for `k` members is the expected one for each
function expected(S::CUDSSBatchState, k, (info, num_pos, num_neg))
    info == 0 || return false
    S.opt.cudss_algorithm == MadCore.CHOLESKY && return true
    return S.opt.n_primal >= 0 && S.opt.n_dual >= 0 && num_pos == k * S.opt.n_primal && num_neg == k * S.opt.n_dual
end

function record!(S::CUDSSBatchState, U::UniformBatch, g, (info, num_pos, num_neg))
    for b in g
        S.factorized[b] = info == 0
        # one member alone has its own numbers; members of a call with the expected result, those of a KKT matrix
        S.num_pos[b], S.num_neg[b] = length(g) == 1 ? (num_pos, num_neg) : (S.opt.n_primal, S.opt.n_dual)
        S.in_chunk[b] = U !== S.whole
    end
    return
end

# The members of the mask `M`: one call of the uniform batch of all members, until a search sets
# up the chunks; from then on, one call of each chunk with some of them. Where the result of a
# call does not tell that of each of its members, a search: a group of members without the
# expected result is factorized in halves, the first half first. The result of the second half
# follows from those of the group and of the first half if they tell it (`deduced`), and takes a
# call otherwise. Each member keeps the factors of its last call, which had the expected result
# or was of that member alone, or which succeeded if its result follows from that of the call.
function MadCore.factorize!(S::CUDSSBatchState, M)
    isempty(M) && return S
    members = collect(M)
    S.analyzed || (analyze!(S, (S.whole,), members); S.analyzed = true)
    # the members of the chunks set up, in their chunks; the others in the uniform batch of all members
    batches = empty!(S.searching)
    for U in Iterators.flatten(((S.whole,), S.chunks))
        U === nothing && continue
        empty!(U.groups)
        g = U === S.whole ? filter(b -> S.chunks[chunk_of(S, b)] === nothing, members) : filter(in(U.members), members)
        isempty(g) && continue
        push!(U.groups, SearchGroup(g))
        push!(batches, U)
    end
    search!(S, batches, members)
    # the uniform batch of all members is let go once all chunks are set up and no member factorized there last
    all(!isnothing, S.chunks) && !any(b -> S.factorized[b] && !S.in_chunk[b], eachindex(S.in_chunk)) && (S.whole = nothing)
    return S
end

# The searches of the uniform batches `batches` advance together: each round launches the next
# call of each, then reads their results. A chunk set up by the search of the members `M` joins.
function search!(S::CUDSSBatchState, batches, M)
    while true
        launched = empty!(S.launched)
        for U in batches
            U.call = next_call!(S, U, batches, M)
            U.call === nothing || push!(launched, U)
        end
        isempty(launched) && return
        before_calls!(S, launched)
        foreach(U -> launch!(S, U, U.call.members), launched)
        for U in launched
            U.call.result = call_result(S, U)
            searched!(S, U, U.call, batches, M)
        end
        after_calls!(S, launched)
    end
    return
end

# The next group of the search of `U` that takes a call, or `nothing` once each of its members
# has its result
function next_call!(S::CUDSSBatchState, U::UniformBatch, batches, M)
    while !isempty(U.groups)
        g = pop!(U.groups)
        g.result === nothing && (g.result = deduced(S, g))
        g.result === nothing && return g
        searched!(S, U, g, batches, M)
    end
    return nothing
end

# The result of the group `g` is known: the result of each member, or the halves of `g`. In the
# uniform batch of all members, the halves of the members of several chunks are those of their
# chunks, and the members of one chunk are searched in their chunk, which joins the batches.
function searched!(S::CUDSSBatchState, U::UniformBatch, g::SearchGroup, batches, M)
    k = length(g.members)
    if expected(S, k, g.result) || k == 1
        record!(S, U, g.members, g.result)
        return
    end
    split = k ÷ 2
    if U === S.whole
        first_chunk, last_chunk = chunk_of(S, first(g.members)), chunk_of(S, last(g.members))
        if first_chunk == last_chunk
            V = S.chunks[first_chunk]
            V === nothing && (V = setup_chunk!(S, first_chunk, M))
            push!(V.groups, SearchGroup(g.members))
            V in batches || push!(batches, V)
            return
        end
        middle = (first_chunk + last_chunk) ÷ 2
        split = count(b -> chunk_of(S, b) <= middle, g.members)
    end
    first_half = SearchGroup(g.members[1:split])
    push!(U.groups, SearchGroup(g.members[(split + 1):end], nothing, g.result, first_half))
    push!(U.groups, first_half)
    return
end

# The result of a second half from those of the group it halves and of its first half, or
# `nothing` if they do not tell it. Cholesky: the group failed and its first half did not, so a
# member of the second half fails. LDLᵀ: the calls of the group and of its first half succeeded,
# so the sums of the second half are the differences, and its members keep the factors of the
# call of the group; unless the differences are not counts of its matrices (cuDSS reported other
# pivots for the first half than in the call of the group).
function deduced(S::CUDSSBatchState, g::SearchGroup)
    g.parent === nothing && return nothing
    (info, num_pos, num_neg), (info₁, num_pos₁, num_neg₁) = g.parent, g.first_half.result
    if S.opt.cudss_algorithm == MadCore.CHOLESKY
        return info != 0 && info₁ == 0 ? (1, 0, 0) : nothing
    end
    info == 0 && info₁ == 0 || return nothing
    p, q = num_pos - num_pos₁, num_neg - num_neg₁
    return 0 <= p && 0 <= q && p + q <= length(g.members) * size(S.rhs, 1) ? (0, p, q) : nothing
end

# The columns `b` of `X` (n × B) for `b` in `M`, of the members factorized
function MadCore.solve!(S::CUDSSBatchState{T}, X::AbstractMatrix{T}, M) where {T}
    copyto!(S.rhs, X)
    _solve_rhs!(S, M)
    MadCore.@masked M X .= S.rhs
    return X
end
# with the scaling `d` of the columns applied as they are copied to and from the right-hand sides
function MadCore.solve_scaled!(S::CUDSSBatchState{T}, X::AbstractMatrix{T}, M, d) where {T}
    MadCore.@masked M S.rhs .= X .* d
    _solve_rhs!(S, M)
    MadCore.@masked M X .= S.rhs .* d
    return X
end
# the solve of the right-hand sides `S.rhs`, in place: one call of each uniform batch where some
# members factorized last, launched together. As after a failed factorization of CUDSSState, a
# member that is not factorized keeps its right-hand side.
function _solve_rhs!(S::CUDSSBatchState, M)
    launched = empty!(S.launched)
    S.whole === nothing || solve_in!(S, S.whole, M)
    foreach(U -> U === nothing || solve_in!(S, U, M), S.chunks)
    before_calls!(S, launched)
    foreach(U -> CUDSS.cudss("solve", U.inner, U.x_gpu, U.b_gpu; asynchronous = S.opt.cudss_asynchronous), launched)
    after_calls!(S, launched)
    return
end
# the uniform batch `U` takes part in the solve if some member of `M` factorized there last
function solve_in!(S::CUDSSBatchState, U::UniformBatch, M)
    g = (b for b in M if S.factorized[b] && b in U.members && S.in_chunk[b] == (U !== S.whole))
    isempty(g) && return
    set_mask!(U, g)
    push!(S.launched, U)
    return
end

MadCore.is_factorized(S::CUDSSBatchState, b) = S.factorized[b]
MadCore.improve!(::CUDSSBatchState, b) = false
MadCore.is_inertia(::CUDSSBatchState) = true
# as CUDSSState: a dummy inertia if the factorization failed
function MadCore.inertia(S::CUDSSBatchState, b)
    n = size(S.rhs, 1)
    if S.opt.cudss_algorithm == MadCore.CHOLESKY
        return S.factorized[b] ? (n, 0, 0) : (n - 2, 1, 1)
    end
    S.factorized[b] || return (0, 1, n)
    k, l = S.num_pos[b], S.num_neg[b]
    @assert 0 ≤ k + l ≤ n
    return (k, n - k - l, l)
end
MadCore.introduce(::CUDSSBatchState) = "cuDSS v$(CUDSS.version()), uniform batch"
MadCore.is_async(S::CUDSSBatchState) = S.opt.cudss_asynchronous

# cuDSS on the condensed system, under any preset: Cholesky of the positive definite matrix, without
# pivoting or matching (a failed factorization reports a wrong inertia, on which the solver retries
# with a larger equality shift or perturbs the Hessian)
function MadCore.default_options(::MadCore.AbstractNLPModel{T, VT}, ::Type{MadCore.SparseCondensedKKTSystem}, linear_solver::Type{MadCore.CUDSSSolver}) where {T, VT <: CuVector{T}}
    opt = MadCore.default_options(linear_solver)
    opt.cudss_algorithm = MadCore.CHOLESKY
    opt.cudss_pivot_epsilon = 0.0
    opt.cudss_pivoting = false
    opt.cudss_matching = false
    opt.cudss_deferred_analysis = true
    return opt
end
