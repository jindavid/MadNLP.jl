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
    # host threads of cuDSS's multi-threaded mode (its OpenMP threading layer), used by the reordering of
    # the analysis: by default 8, or fewer where the process may use fewer CPUs; 0 or 1 keeps the
    # single-threaded host code (without the threading layer)
    cudss_host_nthreads::Int = default_cudss_host_nthreads()
    # factorize and solve the matrices of a batch together, in the uniform batch mode of cuDSS; false
    # gives each instance a solver of its own. So do the options that this mode does not have:
    # cudss_deterministic (cuDSS has no deterministic mode for uniform batches), cudss_ir > 0,
    # cudss_analysis_each_factorization and cudss_reanalyze_on_improve. A uniform batch has one
    # analysis for all instances, on the threads of cudss_host_nthreads, which always waits for the
    # first factorization, as with cudss_deferred_analysis
    cudss_uniform_batch::Bool = true
    # the sizes of the primal and dual blocks of the KKT matrix, set by the KKT system
    # (MadCore.set_block_structure!): the inertia that an LDLᵀ factorization should have
    n_primal::Int = -1
    n_dual::Int = -1
end

# 8 threads give most of the gain of the analysis (on the 78,484-bus ACOPF case, 2.7x of the 3.3x of 32)
# and fit in a GPU's share of a typical GPU node (about 16 CPUs per GPU), also with two solves per GPU;
# capped at the CPUs this process may use (its affinity mask and cgroup limits)
# (uv_available_parallelism: libuv's count, which Julia links on every platform, not a public Julia API;
# the machine's CPU count where it is missing)
function default_cudss_host_nthreads()
    available = try
        Int(ccall(:uv_available_parallelism, Cuint, ()))
    catch
        Sys.CPU_THREADS
    end
    return min(8, available)
end

# cuDSS's OpenMP threading layer, shipped beside libcudss
cudss_threading_layer() = joinpath(dirname(Base.Libc.Libdl.dlpath(CUDSS.libcudss)), "libcudss_mtlayer_gomp.so")

function set_cudss_options!(solver::CUDSS.CudssSolver, opt::CudssSolverOptions)
    # the threading layer belongs to the handle, which solvers of a task share: once a solver has set it, the
    # others run threaded too unless they set their own count, so every solver sets it, 1 for none
    opt.cudss_host_nthreads > 1 && CUDSS.cudssSetThreadingLayer(solver.data.handle, cudss_threading_layer())
    CUDSS.cudss_set(solver, "host_nthreads", max(opt.cudss_host_nthreads, 1))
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
    (opt.cudss_algorithm == MadCore.LU) && error("The sparse LU of cuDSS is not supported.")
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
# The next factorization chooses its pivots anew. A matching that has waited for the values of the first matrix
# (cudss_deferred_analysis) is computed again for the next one, with the analysis.
function MadCore.reset!(M::CUDSSState)
    M.inner.fresh_factorization = true
    M.opt.cudss_matching && M.opt.cudss_deferred_analysis && (M.analyzed = false)
    return
end
MadCore.is_supported(::Type{CUDSSState}, ::Type{Float32}) = true
MadCore.is_supported(::Type{CUDSSState}, ::Type{Float64}) = true
MadCore.introduce(M::CUDSSState) = "cuDSS v$(CUDSS.version())"
MadCore.is_async(M::CUDSSState) = M.opt.cudss_asynchronous

#=
    The uniform batch of cuDSS

The matrices of the instances (`MadCore.BatchCSC`) are the members of a uniform batch of cuDSS
("ubatch_size"). A factorization or a solve is one call of cuDSS, whose mask ("ubatch_mask")
restricts it to the members of the instances of a mask; the factors and the solutions of the
others stay as they are.

In cuDSS 1.0, "info" is one number for a call, nonzero if a member failed, and "inertia" the sum of
the inertias of the members; a Cholesky factorization that fails leaves the factors of none of the
members of its call usable. The result of a call of `k` members tells that of each member if it is
the expected one: Cholesky factorizations that succeeded; LDLᵀ factorizations that succeeded and
whose inertias add up to `k` times the inertia (n_primal, 0, n_dual) of a KKT matrix, which no
member can exceed (a KKT matrix [W Jᵀ; J -D] with D positive semidefinite has at most n_primal
positive eigenvalues, and with n_primal of them at most n_dual negative ones). Otherwise the
members are factorized again in halves, down to single members (`search!`).
=#
mutable struct CUDSSBatchState{T, M <: CuMatrix{T}} <: MadCore.AbstractLinearSolver{T}
    inner::CUDSS.CudssSolver{T}
    values::M                       # the values of the matrices, a column per instance
    x_gpu::CUDSS.CudssMatrix{T}
    b_gpu::CUDSS.CudssMatrix{T}
    rhs::M                          # the right-hand sides and solutions of a solve
    user_perm::Vector{Cint}         # read by the analysis
    mask::Vector{Cint}              # the mask cuDSS holds
    analyzed::Bool
    # the last factorization of each member: whether it succeeded, and its numbers of positive
    # and negative pivots
    factorized::Vector{Bool}
    num_pos::Vector{Int}
    num_neg::Vector{Int}
    opt::CudssSolverOptions
    logger::MadCore.MadNLPLogger
end

function MadCore.create_linear_solver(
        ::Type{MadCore.CUDSSSolver}, A::MadCore.BatchCSC{T, <:cuSPARSE.CuSparseMatrixCSC{T, Cint}};
        opt = CudssSolverOptions(), logger = MadCore.MadNLPLogger(),
    ) where {T}
    opt.cudss_algorithm in (MadCore.CHOLESKY, MadCore.LDL) ||
        error("The uniform batch of cuDSS factorizes with cudss_algorithm = CHOLESKY or LDL.")
    n, B = size(A, 1), MadCore.nbatch(A)
    pattern, values = A.pattern, nonzeros(A)
    # as CUDSSState: the lower triangle by columns is the upper triangle by rows
    inner = CUDSS.CudssSolver(pattern.colPtr, pattern.rowVal, values, opt.cudss_algorithm == MadCore.CHOLESKY ? "SPD" : "S", 'U')
    set_cudss_options!(inner, opt)
    set_batch_defaults!(inner, opt, n)
    user_perm = set_user_perm!(inner, opt.cudss_user_perm)
    CUDSS.cudss_set(inner, "ubatch_size", B)
    CUDSS.cudss_set(inner, "ubatch_mask", ones(Cint, B))
    return CUDSSBatchState(
        inner, values, CUDSS.CudssMatrix(T, n; nbatch = B), CUDSS.CudssMatrix(T, n; nbatch = B), similar(values, n, B),
        user_perm, ones(Cint, B), false, fill(false, B), zeros(Int, B), zeros(Int, B), opt, logger,
    )
end
MadCore.factorizes_batches(::Type{MadCore.CUDSSSolver}, opt::CudssSolverOptions) =
    opt.cudss_uniform_batch && !opt.cudss_deterministic && opt.cudss_ir == 0 &&
    !opt.cudss_analysis_each_factorization && !opt.cudss_reanalyze_on_improve

# Where the options leave the choice to cuDSS, uniform batches use the Cholesky factorization "algo1",
# and nested dissection down to leaves of about 4 rows, at most cuDSS's 10 levels: the fastest setting on a
# B200 for the condensed KKT matrices of four power networks (AC optimal power flow), of the problem of Luksan
# and Vlcek with 20,000 variables and of a distillation column with 6,767 variables.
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

# The mask of cuDSS: the members `members`
function set_mask!(S::CUDSSBatchState, members)
    mask = zeros(Cint, length(S.mask))
    for b in members
        mask[b] = Cint(1)
    end
    mask == S.mask && return
    CUDSS.cudss_set(S.inner, "ubatch_mask", mask)
    copyto!(S.mask, mask)
    return
end

# The analysis, at the first factorization, of the members `M`, and a factorization of all members, for
# which the others, which may have no values yet, take those of the first of `M`.
function analyze_batch!(S::CUDSSBatchState, M)
    members = 1:MadCore.nbatch(S)
    others = filter(!in(M), members)
    saved = isempty(others) ? S.values : copy(S.values)
    foreach(b -> copyto!(view(S.values, :, b), view(S.values, :, first(M))), others)
    set_mask!(S, members)
    CUDSS.cudss("analysis", S.inner, S.x_gpu, S.b_gpu; asynchronous = S.opt.cudss_asynchronous)
    CUDSS.cudss("factorization", S.inner, S.x_gpu, S.b_gpu; asynchronous = S.opt.cudss_asynchronous)
    foreach(b -> copyto!(view(S.values, :, b), view(saved, :, b)), others)
    S.analyzed = true
    return
end

# One factorization call for the members `g`: "info" and, for LDLᵀ, the sums of the numbers of
# positive and negative pivots
function factorize_call!(S::CUDSSBatchState, g)
    set_mask!(S, g)
    CUDSS.cudss_set(S.inner, "info", 0)
    # as CUDSSState: the refactorization keeps the pivot sequence, the factorization pivots again
    phase = S.inner.fresh_factorization || !S.opt.cudss_refactorization ? "factorization" : "refactorization"
    CUDSS.cudss(phase, S.inner, S.x_gpu, S.b_gpu; asynchronous = S.opt.cudss_asynchronous)
    info = CUDSS.cudss_get(S.inner, "info")
    info == 0 && S.opt.cudss_algorithm == MadCore.LDL || return (Int(info), 0, 0)
    num_pos, num_neg = CUDSS.cudss_get(S.inner, "inertia")
    return (Int(info), Int(num_pos), Int(num_neg))
end

# Whether the result of a call for `k` members is the expected one for each
function expected(S::CUDSSBatchState, k, (info, num_pos, num_neg))
    info == 0 || return false
    S.opt.cudss_algorithm == MadCore.CHOLESKY && return true
    return S.opt.n_primal >= 0 && S.opt.n_dual >= 0 && num_pos == k * S.opt.n_primal && num_neg == k * S.opt.n_dual
end

function record!(S::CUDSSBatchState, g, (info, num_pos, num_neg))
    for b in g
        S.factorized[b] = info == 0
        # one member alone has its own numbers; members of a call with the expected result, those of a KKT matrix
        S.num_pos[b], S.num_neg[b] = length(g) == 1 ? (num_pos, num_neg) : (S.opt.n_primal, S.opt.n_dual)
    end
    return
end

function MadCore.factorize!(S::CUDSSBatchState, M)
    isempty(M) && return S
    S.analyzed || analyze_batch!(S, M)
    members = collect(M)
    search!(S, members, factorize_call!(S, members))
    return S
end

# The results of the members `g` from the result of their call. If it is not the expected one,
# the members are factorized in halves; the call of the second half is left out where the results
# of `g` and of the first half tell its own. Each member keeps the factors of its last call.
function search!(S::CUDSSBatchState, g, result)
    k = length(g)
    if k == 1 || expected(S, k, result)
        record!(S, g, result)
        return
    end
    first_half, second_half = g[1:(k ÷ 2)], g[(k ÷ 2 + 1):end]
    first_result = factorize_call!(S, first_half)
    search!(S, first_half, first_result)
    second_result = deduced(S, length(second_half), result, first_result)
    search!(S, second_half, second_result === nothing ? factorize_call!(S, second_half) : second_result)
    return
end

# The result of the second half of a group, of `k` members, from those of the group and of its
# first half, or `nothing` if they do not tell it. Cholesky: the group failed and its first half
# did not, so a member of the second half fails. LDLᵀ: both calls succeeded, so the sums of the
# second half are the differences, unless these are not counts of `k` matrices (cuDSS may report
# other pivots for the first half than in the call of the group).
function deduced(S::CUDSSBatchState, k, (info, num_pos, num_neg), (info₁, num_pos₁, num_neg₁))
    if S.opt.cudss_algorithm == MadCore.CHOLESKY
        return info != 0 && info₁ == 0 ? (1, 0, 0) : nothing
    end
    info == 0 && info₁ == 0 || return nothing
    p, q = num_pos - num_pos₁, num_neg - num_neg₁
    return 0 <= p && 0 <= q && p + q <= k * size(S.rhs, 1) ? (0, p, q) : nothing
end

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
# the solve of the right-hand sides `S.rhs`, in place. As after a failed factorization of
# CUDSSState, a member that is not factorized keeps its right-hand side.
function _solve_rhs!(S::CUDSSBatchState, M)
    set_mask!(S, (b for b in M if S.factorized[b]))
    CUDSS.cudss_update(S.b_gpu, S.rhs)
    CUDSS.cudss_update(S.x_gpu, S.rhs)
    CUDSS.cudss("solve", S.inner, S.x_gpu, S.b_gpu; asynchronous = S.opt.cudss_asynchronous)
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
