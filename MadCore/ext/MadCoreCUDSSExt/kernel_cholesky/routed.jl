# The routed linear solver of a batch (`MadCore.RoutedCholeskyBatchSolver`): the kernels walk the
# levels of the factor in a call whatever its number of members, so a call of few members (the
# instances of a straggler tail, the retries of an inertia correction) takes about as long as a
# call of many; cuDSS on one matrix takes the time of its matrix. A factorization of more members
# than a threshold goes to the kernels, which have every member; one of at most that many goes
# to cuDSS, one matrix per member (a `CUDSSState` of cudss.jl on the values of the member). Its
# setup takes an analysis, worth about 20 of the calls it saves (8 to 95 on the networks of the
# thresholds below), so a member has it at its `routed_patience`-th factorization in a call of
# few members (20 by default), and a call with a member not set up goes to the kernels: the
# instances of a straggler tail move to cuDSS, those of a retry now and then stay. The factors of
# a member are those of its last factorization, and a solve takes each member to the solver that
# holds them. A batch of no more members than the threshold, or one that the kernels cannot
# take, makes every call in cuDSS.

mutable struct RoutedCholeskyState <: MadCore.AbstractLinearSolver{Float64}
    const pattern::cuSPARSE.CuSparseMatrixCSC{Float64, Cint}
    const values::CuMatrix{Float64}          # the values of the matrices, one column per member
    const rhs::CuMatrix{Float64}             # the right-hand sides and solutions of a solve
    const kernels::Union{Nothing, KernelCholeskyState}
    const threshold::Int                     # a factorization of at most this many members goes to cuDSS
    # cuDSS on the matrix of each member, and the result of its last factorization there
    const members::Vector{Union{Nothing, CUDSSState{Float64}}}
    const factorized::Vector{Bool}
    const inertias::Vector{NTuple{3, Int}}
    const in_kernels::Vector{Bool}           # the last factorization of the member was by the kernels
    const small_calls::Vector{Int}           # the factorizations of the member in calls of few members
    const call::Vector{Int}
    const opt::CudssSolverOptions
    const logger::MadCore.MadNLPLogger
    # the factorization calls of the kernels and of cuDSS
    kernel_calls::Int
    cudss_calls::Int
end

MadCore.solver_type(::Type{MadCore.RoutedCholeskyBatchSolver}) = CUDSSState
MadCore.factorizes_batches(::Type{MadCore.RoutedCholeskyBatchSolver}, opt::CudssSolverOptions) = true

function MadCore.create_linear_solver(
        ::Type{MadCore.RoutedCholeskyBatchSolver}, A::MadCore.BatchCSC{T, <:cuSPARSE.CuSparseMatrixCSC{T, Cint}};
        opt = CudssSolverOptions(), logger = MadCore.MadNLPLogger(),
    ) where {T}
    T === Float64 || throw(ArgumentError("RoutedCholeskyBatchSolver factorizes in Float64: got $T"))
    check_kernel_options(opt)
    opt.routed_threshold >= -1 ||
        throw(ArgumentError("routed_threshold is a number of members, 0 for no factorization by cuDSS, or -1 for the rule of the solver: got $(opt.routed_threshold)"))
    opt.routed_patience >= 0 || throw(ArgumentError("routed_patience is a number of calls: got $(opt.routed_patience)"))
    n, B = size(A, 1), MadCore.nbatch(A)
    kernels, threshold = routed_kernels(A, opt)
    # as CUDSSState: a dummy inertia before a factorization succeeded
    dummy = is_signed(opt) ? (0, 1, n) : (n - 2, 1, 1)
    return RoutedCholeskyState(
        A.pattern, nonzeros(A), similar(nonzeros(A), n, B), kernels, threshold,
        Union{Nothing, CUDSSState{Float64}}[nothing for _ in 1:B], fill(false, B), fill(dummy, B), fill(false, B), zeros(Int, B), Int[],
        opt, logger, 0, 0,
    )
end

# The threshold of the rule: the members of a call up to which cuDSS, one matrix after the other,
# takes less time than the kernels for one factorization and the three solves that follow it.
# Measured on an L40S with the KKT matrices of 64 instances of the AC optimal power flow (the
# kernels take a call of few members in about the time of one member): for the condensed matrices
# of case118_ieee, case1354_pegase, case2000_goc and case9241_pegase (nnz(L) from 11448 to 1.4
# million), the kernels take 1.3, 3.8, 8.1 and 22 ms for one member, cuDSS 0.43, 0.87, 1.2 and
# 3.6 ms for each member: cuDSS is faster up to 3 to 7 members.
const ROUTED_THRESHOLD = 4
# For the signed factorization, from its analysis (the rule of the batch stack, measured on a B200
# with the augmented matrices of 9241 buses: 34 ms for one member, against 7.8 ms for each member
# by cuDSS, whose LDLᵀ factorization pivots): up to 2 members below 50000 entries of the factor,
# up to 4 above. On an L40S, for the augmented matrices of the four networks above (nnz(L) from
# 19845 to 2.0 million), the kernels take 1.6, 8.1, 22 and 30 ms for one member, cuDSS 0.80, 1.8,
# 2.9 and 10 ms for each member: cuDSS is faster up to 2, 4, 7 and 3 members.
routed_signed_threshold(plan) = clamp(prevpow(2, max(plan.nnz_factor ÷ ROUTED_SIGNED_ENTRIES_PER_MEMBER, 1)), 2, 4)
const ROUTED_SIGNED_ENTRIES_PER_MEMBER = 50000
# the smallest threshold of the default rules
const ROUTED_MIN_THRESHOLD = 2

# The kernels of the batch of the matrices `A` and the threshold of the routing. A batch with no
# more members than the smallest default threshold makes only calls of few members: all go to
# cuDSS, without the analysis of the kernels, which takes longer than the solve of one instance
# of a large network. So do the calls of a batch that the kernels cannot take (the maps of its
# pattern exceed `kernel_map_limit`, or the factors of its members the memory of the device), and,
# with the default rule, of a batch of no more members than the threshold of its pattern.
function routed_kernels(A, opt)
    B = MadCore.nbatch(A)
    default = opt.routed_threshold < 0
    default && B <= ROUTED_MIN_THRESHOLD && return nothing, B
    try
        plan = kernel_plan(A, opt)
        threshold = !default ? opt.routed_threshold : plan.signed ? routed_signed_threshold(plan) : ROUTED_THRESHOLD
        default && B <= threshold && return nothing, B
        return KernelCholeskyState(A; opt, plan), threshold
    catch e
        e isa KernelsDoNotFit || rethrow()
        # (the logging macro of Base: this module has the @warn of MadCore, which takes a logger)
        Base.@warn "RoutedCholeskyBatchSolver: $(e.msg). Every call of this batch goes to cuDSS, one matrix per member." maxlog = 1
        return nothing, B
    end
end

MadCore.nbatch(S::RoutedCholeskyState) = length(S.in_kernels)

# cuDSS on the matrix of member `b`, whose values are column `b` of the values of the batch
function member!(S::RoutedCholeskyState, b)
    ls = S.members[b]
    ls === nothing || return ls
    A = cuSPARSE.CuSparseMatrixCSC{Float64, Cint}(S.pattern.colPtr, S.pattern.rowVal, view(S.values, :, b), size(S.pattern))
    ls = CUDSSState(A; opt = S.opt, logger = S.logger)
    S.members[b] = ls
    return ls
end

# The members of the mask `M`: each member in cuDSS if they are no more than the threshold and
# each has cuDSS set up or is patient no longer, otherwise one call of the kernels. Each member has
# the result of its own matrix.
function MadCore.factorize!(S::RoutedCholeskyState, M)
    isempty(M) && return S
    small = length(M) <= S.threshold
    if small
        for b in M
            S.small_calls[b] += 1
        end
    end
    if S.kernels !== nothing && (!small || any(b -> S.members[b] === nothing && S.small_calls[b] < S.opt.routed_patience, M))
        MadCore.factorize!(S.kernels, M)
        for b in M
            S.in_kernels[b] = true
        end
        S.kernel_calls += 1
        return S
    end
    for b in M
        ls = member!(S, b)
        MadCore.factorize!(ls)
        S.factorized[b] = CUDSS.cudss_get(ls.inner, "info") == 0
        S.inertias[b] = MadCore.inertia(ls)
        S.in_kernels[b] = false
    end
    S.cudss_calls += 1
    return S
end

# The columns `b` of `X` (n × B) for `b` in `M`, of the members factorized
function MadCore.solve!(S::RoutedCholeskyState, X::AbstractMatrix, M)
    copyto!(S.rhs, X)
    solve_rhs!(S, M)
    MadCore.@masked M X .= S.rhs
    return X
end
# with the scaling `d` of the columns applied as they are copied to and from the right-hand sides
function MadCore.solve_scaled!(S::RoutedCholeskyState, X::AbstractMatrix, M, d)
    MadCore.@masked M S.rhs .= X .* d
    solve_rhs!(S, M)
    MadCore.@masked M X .= S.rhs .* d
    return X
end
# the solve of the right-hand sides `S.rhs`, in place: one call of the kernels for the members
# that they factorized last, and cuDSS for each of the others. As after a failed factorization of
# CUDSSState, a member that is not factorized keeps its right-hand side.
function solve_rhs!(S::RoutedCholeskyState, M)
    idx = empty!(S.call)
    for b in M
        if S.in_kernels[b]
            push!(idx, b)
        elseif S.factorized[b]
            MadCore.solve_linear_system!(S.members[b], view(S.rhs, :, b))
        end
    end
    isempty(idx) || MadCore.solve!(S.kernels, S.rhs, idx)
    return
end

MadCore.is_factorized(S::RoutedCholeskyState, b) = S.in_kernels[b] ? MadCore.is_factorized(S.kernels, b) : S.factorized[b]
MadCore.inertia(S::RoutedCholeskyState, b) = S.in_kernels[b] ? MadCore.inertia(S.kernels, b) : S.inertias[b]
MadCore.improve!(::RoutedCholeskyState, b) = false
MadCore.is_inertia(::RoutedCholeskyState) = true
MadCore.is_async(S::RoutedCholeskyState) = S.opt.cudss_asynchronous
MadCore.introduce(S::RoutedCholeskyState) =
    S.kernels === nothing ? "cuDSS v$(CUDSS.version()), one matrix per member" :
    "$(is_signed(S.opt) ? "kernel LDLᵀ (CUDA kernels, signed Cholesky)" : "kernel Cholesky (CUDA kernels)") and cuDSS v$(CUDSS.version()), by the members of each call"
