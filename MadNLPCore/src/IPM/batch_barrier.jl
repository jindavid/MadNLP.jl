# Batched direction stage: the barrier update and the setup of the step, once for all instances.
#
# The twin of the start of `direction_stage!` (solver.jl) for the instances of the batched
# direction stage (batch_direction.jl): `_update_barrier_parameter!`, that is `update_barrier!`
# with the barrier rules of barrier.jl, then `set_aug_diagonal!`, `set_aug_rhs!` and
# `dual_inf_perturbation!`, which stay the reference. As in the other batched stages, an
# operation on a vector of every instance is one operation on a matrix, masked by the instances
# that it runs; the scalars of an instance (its barrier parameter, its barrier rule with its
# mode, its filter) stay in the instance, and those that the operations need are uploaded as
# rows; the reductions of a step are read once for all instances; and the decisions are taken
# instance by instance on the host, with the expressions of the code of one instance.
#
# The barrier update:
# - one read brings the reductions that the rules of the instances start from: the
#   complementarity at the barrier parameter of each instance, the measures of the progress
#   test of the adaptive rules, the average and the smallest complementarity;
# - the monotone rule (`MonotoneUpdate`, and an adaptive rule in its monotone mode) decreases
#   the barrier parameter of an instance while its barrier problem is solved, which takes the
#   complementarity at each new parameter: in rounds, two reductions and one read per round
#   for the instances that decrease again;
# - the quality-function rule (`QualityFunctionUpdate` in its free mode) solves two systems
#   with the last factorization of each instance, for the affine and for the centering
#   right-hand sides: one solve of the batch linear solver each for all these instances,
#   through `batched_solve_kkt!` of the inertia correction (and one factorization for those of
#   them that nothing has factorized yet). Its golden-section search runs in rounds: a round
#   evaluates the quality function of every instance that is still searching, at the point
#   that its search asks for (one broadcast, five reductions and one read), and the search of
#   each instance, with its interval and its tests, is that of `_run_golden_search!`, on the
#   host. The instances leave as their searches end: a stage costs as many rounds as the
#   longest search;
# - the LOQO rule (`LOQOUpdate` in its free mode) takes the first read only.
# An instance with another barrier rule runs `_update_barrier_parameter!` of one instance.
#
# On `Array`s the stage gives the results of the code of one instance bit for bit: the
# broadcasts are its elementwise operations, the maxima and the minima are exact, and its sums
# (norms, dot products, the barrier function, the complementarity terms of the quality function)
# are there the calls of the code of one instance on the vectors of each instance, as in
# batch_step.jl: a reduction over the rows of a matrix adds in another order. On other arrays
# each sum is one reduction for all instances.

# Rows of the scalars of the instances.
const BARRIER_MU = 1          # the barrier parameter of the complementarity and of the barrier function
const BARRIER_TAU = 2         # the fraction to the boundary of the step lengths of the quality function
const BARRIER_RHS_MU = 3      # the barrier parameter of the right-hand side
const BARRIER_CENTER = 4      # the average complementarity, in the centering right-hand side
const BARRIER_PERTURB = 5     # the shift of dual_inf_perturbation!
const BARRIER_SIGMA = 6       # the point at which the quality function is evaluated
const BARRIER_PRIMAL_REG = 7  # the diagonals of set_aug_diagonal!
const BARRIER_DUAL_REG = 8
const BARRIER_PLACE = 9       # which of its two vectors holds the scaling of the factorization
const N_BARRIER_SCALARS = 9

# Columns of the reductions. Each has its own, so that a read brings them all.
const BARRIER_NORM_ZL = 1     # the 1-norms of get_sc
const BARRIER_NORM_ZU = 2
const BARRIER_COMPL_L = 3     # get_inf_compl at the barrier parameter, before its scaling
const BARRIER_COMPL_U = 4
const BARRIER_THETA = 5       # _check_progress: the 1-norm of the constraints and the barrier terms
const BARRIER_VARPHI_L = 6
const BARRIER_VARPHI_U = 7
const BARRIER_DOT_XL = 8      # the dot products of get_average_complementarity
const BARRIER_DOT_LL = 9
const BARRIER_DOT_XU = 10
const BARRIER_DOT_UU = 11
const BARRIER_MIN_L = 12      # get_min_complementarity
const BARRIER_MIN_U = 13
const BARRIER_RES_PRIMAL = 14 # the squared norms of the affine right-hand side
const BARRIER_RES_DUAL = 15
const BARRIER_ALPHA_PR = 16   # the quality function: the step lengths,
const BARRIER_ALPHA_ZL = 17
const BARRIER_ALPHA_ZU = 18
const BARRIER_QUALITY_L = 19  # and the complementarity terms
const BARRIER_QUALITY_U = 20
const N_BARRIER_REDUCTIONS = 20

"""
    QualitySearch

The search of one instance for the minimizer of its quality function in the batched barrier
update: the local variables of `get_adaptive_mu` and of `_run_golden_search!`, kept between
the rounds, each of which evaluates the quality function at `sigma`.
"""
mutable struct QualitySearch{T}
    mu::T           # the average complementarity
    res_primal::T   # the norms of the affine right-hand side (on `Array`s)
    res_dual::T
    phi1::T         # the quality function at sigma = 1
    sigma_1::T      # the interval of the golden-section search and its interior points,
    sigma_2::T
    sigma_mid1::T
    sigma_mid2::T
    phi_1::T        # the quality function there,
    phi_2::T
    phi_mid1::T
    phi_mid2::T
    sigma_1_in::T   # and the ends of the first interval
    sigma_2_in::T
    phi_1_in::T
    phi_2_in::T
    sigma::T        # the point of the next evaluation; in the end, the minimizer
    step::Int       # the evaluation that the search waits for
    iter::Int       # the iteration of the golden-section search
    upper::Bool     # that iteration evaluates the upper interior point
end
QualitySearch{T}() where {T} = QualitySearch{T}(ntuple(_ -> zero(T), 17)..., 1, 0, false)

"""
    BarrierCalls

The batched operations of the barrier updates and of the step setups of the direction stages
of a batch so far: the stage calls that ran them (`updates`), the `uploads` of the scalars of
the instances to the device, the `reads` of reductions from the device, the rounds of the
monotone rule (`monotone_rounds`, the first one shares the read of the stage), and for the
quality-function rule the calls of `batched_factorize!` for instances that nothing had
factorized (`factorizations`), the batched `solves`, the rounds of evaluations of the quality
function (`evaluations`: each is one read where the arrays are not `Array`s) and the solves
whose instances kept the scalings of their factorizations in different vectors
(`mixed_scalings`). None grows with the number of instances.
"""
mutable struct BarrierCalls
    updates::Int
    uploads::Int
    reads::Int
    monotone_rounds::Int
    factorizations::Int
    solves::Int
    evaluations::Int
    mixed_scalings::Int
end
BarrierCalls() = BarrierCalls(0, 0, 0, 0, 0, 0, 0, 0)

"""
    BarrierWork

The workspace of the batched barrier update and step setup of a `MadNLPBatchSolver`
(`stage_work!(…, stages, :barrier)`): the parts of the right-hand side and of the primal
diagonal that only these operations work on, buffers for the scalars of the instances and
for the reductions, and the state of the barrier update of each instance. `path[b]` is what
the barrier update of instance `b` did in the last call of the stage: `:idle` (the stage did
not run it), `:monotone` (the monotone rule: `MonotoneUpdate`, or an adaptive rule in its
monotone mode), `:fixed` (an adaptive rule that leaves its free mode), `:quality` and `:loqo`
(the adaptive rules in their free mode), or `:fallback` (`_update_barrier_parameter!` of one
instance, for another rule); `evaluations[b]` is the number of evaluations of its quality
function.
"""
struct BarrierWork{T, MT <: AbstractMatrix{T}, MR <: AbstractMatrix{T}, A <: NamedTuple, SC}
    arrays::A                   # the matrices of the vectors of the instances
    scalars_host::Matrix{T}     # the scalars of the instances that the operations need, one column per instance
    scalars::MT                 # the same on the device
    reductions::MR              # the reductions over the rows of the matrices, one row per instance
    reductions_host::Matrix{T}  # the same on the host
    scaling::SC                 # the scalings of the factorizations of a solve, gathered from their two vectors (or nothing)
    searches::Vector{QualitySearch{T}}
    sc::Vector{T}               # the scaling of the complementarity (get_sc)
    mu_prev::Vector{T}          # the barrier parameters at the start of the stage
    phi::Vector{T}              # the quality functions of a round
    path::Vector{Symbol}
    evaluations::Vector{Int}
    updating::Vector{Int}       # the instances whose barrier update runs batched,
    monotone::Vector{Int}       # those of the monotone rule, of the quality-function rule,
    free::Vector{Int}
    searching::Vector{Int}      # and those whose golden-section search goes on
    calls::BarrierCalls
end

function BarrierWork(
        batch, stages::BatchStages{T}, dwork::DirectionWork{T};
        reductions = fill!(similar(batch.storage.like, batch.storage.nbatch, N_BARRIER_REDUCTIONS), zero(T)),
    ) where {T}
    storage = batch.storage
    instance = first(batch.instances)
    kkt = get_kkt(instance)
    nbatch = storage.nbatch
    matrix(n, k = nbatch) = fill!(similar(storage.like, n, k), zero(T))
    P = batch_array(storage, full(get_p(instance)))
    pr_diag = dwork.arrays.pr_diag
    arrays = (;
        # the parts of the right-hand side, with the entries of dual_inf_perturbation!
        p = kkt_vector_parts(P, kkt, kkt.ind_ineq .+ length(kkt.pr_diag)),
        p_llb = MadCore.batch_rows(P, get_ind_llb(instance)), p_uub = MadCore.batch_rows(P, get_ind_uub(instance)),
        # the entries of the bounded variables in the primal diagonal
        pr_lb = MadCore.batch_rows(pr_diag, kkt.ind_lb), pr_ub = MadCore.batch_rows(pr_diag, kkt.ind_ub),
    )
    return BarrierWork(
        arrays, zeros(T, N_BARRIER_SCALARS, nbatch), matrix(N_BARRIER_SCALARS),
        reductions, zeros(T, nbatch, N_BARRIER_REDUCTIONS),
        dwork.scaling === nothing ? nothing : matrix(size(dwork.rhs, 1)),
        [QualitySearch{T}() for _ in 1:nbatch], ones(T, nbatch), zeros(T, nbatch), zeros(T, nbatch),
        fill(:idle, nbatch), zeros(Int, nbatch), Int[], Int[], Int[], Int[], BarrierCalls(),
    )
end

# The workspace of the batched barrier update and step setup of `batch`, built at its first
# direction stage; `nothing` if these loop over the instances.
barrier_work!(batch, stages::BatchStages, dwork::DirectionWork) =
    stage_work!(() -> BarrierWork(batch, stages, dwork), stages, :barrier)

scalar_row(work::BarrierWork, i::Int) = view(work.scalars, i:i, :)
# Column `k` of the reductions on the device, as a matrix with one row: the reduction of each
# instance, for an operation on its column.
reduction_row(R::AbstractMatrix, k::Int) = reshape(view(R, :, k), 1, size(R, 1))

function upload_scalars!(work::BarrierWork)
    copyto!(work.scalars, work.scalars_host)
    work.calls.uploads += 1
    return
end
function read_reductions!(work::BarrierWork)
    copyto!(work.reductions_host, work.reductions)
    work.calls.reads += 1
    return
end

# The entries of the operations of one instance ------------------------------------

# set_aug_diagonal!
@inline diagonal_shift(m::Bool, a, lower, diag) = m ? a - lower / diag : a
# set_aug_rhs!
@inline rhs_primal(m::Bool, f, zl, zu, jacl, old) = m ? -f + zl - zu - jacl : old
@inline rhs_lower(m::Bool, xl, x, z, mu, old) = m ? (xl - x) * z + mu : old
@inline rhs_upper(m::Bool, xu, x, z, mu, old) = m ? (xu - x) * z - mu : old
# get_min_complementarity
@inline complementarity_product(x1, x2, z) = (x1 - x2) * z
# _evaluate_quality_function: the step Δ(σ) = Δ_aff + σ Δ_cen, and the complementarity after
# the steps to the boundary, of which the dual one is the smaller of those of the two bounds
@inline quality_step(m::Bool, aff, sigma, cen, old) = m ? aff + sigma * cen : old
@inline quality_lower(x, xl, dx, z, dz, alpha_pr, alpha_zl, alpha_zu) =
    ((x + alpha_pr * dx - xl) * (z + min(alpha_zl, alpha_zu) * dz))^2
@inline quality_upper(x, xu, dx, z, dz, alpha_pr, alpha_zl, alpha_zu) =
    ((xu - x - alpha_pr * dx) * (z + min(alpha_zl, alpha_zu) * dz))^2
# the scaling of a factorization, from the vector that holds it
@inline selected_scaling(m::Bool, place, d1, d2, old) = m ? (place == 1 ? d1 : d2) : old

# The stage ---------------------------------------------------------------------

# The twin of the start of `direction_stage!` for the instances `dwork.entered`: the barrier
# parameters, then the diagonals and the right-hand sides of the KKT systems. The instances
# that an exception stops leave `dwork.entered`.
function batched_direction_setup!(batch, stages::BatchStages, dwork::DirectionWork)
    work = barrier_work!(batch, stages, dwork)
    work === nothing ? loop_direction_setup!(batch, dwork) : batched_direction_setup!(batch, stages, dwork, work)
    return
end
function batched_direction_setup!(batch, stages::BatchStages, dwork::DirectionWork, work::BarrierWork)
    if isempty(dwork.entered)
        # no instance is in the stage
        fill!(work.path, :idle)
        fill!(work.evaluations, 0)
        return
    end
    @phase_region dwork.cnt :barrier_time batched_update_barrier!(batch, stages, dwork, work)
    keep_alive!(dwork.entered, dwork)
    isempty(dwork.entered) || @phase_region dwork.cnt :step_setup_time batched_step_setup!(batch, stages, dwork, work)
    return
end

# Instance by instance, with the functions of one instance: for a batch without the workspace
# of the batched twins. The quality-function rule then solves with the last factorization of
# the instance through its member of the batch linear solver.
function loop_direction_setup!(batch, dwork::DirectionWork{T}) where {T}
    instances, entered = batch.instances, dwork.entered
    dwork.calls.barrier_fallbacks += length(entered)
    dwork.calls.setup_fallbacks += length(entered)
    for b in entered
        guard!(dwork, instances, b) do instance
            cnt = get_cnt(instance)
            sc = get_sc(get_zl_r(instance), get_zu_r(instance), T(get_opt(instance).s_max))
            @phase_region cnt :barrier_time _update_barrier_parameter!(instance, sc)
            @trace(get_logger(instance), "Computing the Newton step.")
            @phase_region cnt :step_setup_time begin
                set_aug_diagonal!(get_kkt(instance), instance)
                set_aug_rhs!(instance, get_kkt(instance), get_c(instance), get_mu(instance))
                dual_inf_perturbation!(
                    primal(get_p(instance)), get_ind_llb(instance), get_ind_uub(instance), get_mu(instance), get_opt(instance).kappa_d,
                )
            end
        end
    end
    keep_alive!(entered, dwork)
    return
end

# The barrier update ----------------------------------------------------------------

# The twin of `_update_barrier_parameter!` for the instances `dwork.entered`.
function batched_update_barrier!(batch, stages::BatchStages, dwork::DirectionWork{T}, work::BarrierWork{T}) where {T}
    instances, sa = batch.instances, stages.arrays
    S, R = work.scalars_host, work.reductions
    updating = work.updating
    fill!(work.path, :idle)
    fill!(work.evaluations, 0)
    empty!(updating)
    # what the rules of the instances reduce
    monotone, adaptive, progress, loqo = false, false, false, false
    for b in dwork.entered
        instance = instances[b]
        rule = get_opt(instance).barrier
        if !(rule isa Union{MonotoneUpdate, QualityFunctionUpdate, LOQOUpdate})
            # another barrier rule: the function of one instance
            work.path[b] = :fallback
            dwork.calls.barrier_fallbacks += 1
            guard!(dwork, instances, b) do instance
                sc = get_sc(get_zl_r(instance), get_zu_r(instance), T(get_opt(instance).s_max))
                _update_barrier_parameter!(instance, sc)
            end
            continue
        end
        @trace(get_logger(instance), "Updating the barrier parameter.")
        push!(updating, b)
        opt = get_opt(instance)
        work.mu_prev[b] = get_mu(instance)
        S[BARRIER_MU, b] = get_mu(instance)
        S[BARRIER_TAU, b] = get_tau(instance)
        S[BARRIER_RHS_MU, b] = zero(T)  # of the affine right-hand side
        S[BARRIER_PRIMAL_REG, b] = opt.default_primal_regularization
        S[BARRIER_DUAL_REG, b] = -opt.default_dual_regularization
        if rule isa AbstractAdaptiveUpdate
            adaptive = true
            progress |= rule.globalization
            monotone |= !rule.free_mode
            loqo |= rule isa LOQOUpdate
        else
            monotone = true
        end
    end
    isempty(updating) && return
    work.calls.updates += 1
    upload_scalars!(work)
    mu = scalar_row(work, BARRIER_MU)
    if monotone
        reduce_multiplier_norms!(R, stages)
        reduce_complementarity!(R, stages, mu)
    end
    adaptive && reduce_adaptive_sums!(R, stages, mu, progress)
    if loqo
        reduce_columns!(R, BARRIER_MIN_L, min, T(Inf), complementarity_product, sa.x_lr, sa.xl_r, sa.zl_r)
        reduce_columns!(R, BARRIER_MIN_U, min, T(Inf), complementarity_product, sa.xu_r, sa.x_ur, sa.zu_r)
    end
    read_reductions!(work)
    # the progress tests and the modes of the rules, as update_barrier!
    empty!(work.monotone)
    empty!(work.free)
    for b in updating
        start_update!(get_opt(instances[b]).barrier, instances[b], work, b)
    end
    isempty(work.monotone) || batched_update_monotone!(batch, stages, work)
    isempty(work.free) || batched_adaptive_mu!(batch, stages, dwork, work)
    for b in updating
        dwork.state.alive[b] || continue
        instance = instances[b]
        finish_update!(get_opt(instance).barrier, instance, work.mu_prev[b])
        # The end of _update_barrier_parameter!: the tiny-step flag is about the last step only,
        # and a change of the barrier parameter keeps a watchdog going.
        get_cnt(instance).tiny_step = false
        if watchdog_active(instance) && get_mu(instance) != work.mu_prev[b]
            update_watchdog_reference!(watchdog_state(instance), get_mu(instance))
        end
    end
    return
end

# get_inf_compl of every instance at the barrier parameters `mu`, before its scaling
function reduce_complementarity!(R::AbstractMatrix{T}, stages::BatchStages, mu) where {T}
    a = stages.arrays
    reduce_columns!(R, BARRIER_COMPL_L, max, zero(T), lower_complementarity, a.x_lr, a.xl_r, a.zl_r, mu)
    reduce_columns!(R, BARRIER_COMPL_U, max, zero(T), upper_complementarity, a.xu_r, a.x_ur, a.zu_r, mu)
    return
end

# The sums of the barrier update at the iterates, one reduction each for all instances: the
# 1-norms of the bound multipliers (get_sc); for the adaptive rules, the 1-norm of the
# constraints and the barrier terms of the lower and of the upper bounds (_check_progress,
# where a rule asks for the test) and the dot products of get_average_complementarity. On
# `Array`s, these sums are those of the code of one instance (`complementarity_scaling`,
# `check_progress`, `average_complementarity`).
function reduce_multiplier_norms!(R::AbstractMatrix{T}, stages::BatchStages) where {T}
    a = stages.arrays
    reduce_columns!(R, BARRIER_NORM_ZL, +, zero(T), abs, a.zl_r)
    reduce_columns!(R, BARRIER_NORM_ZU, +, zero(T), abs, a.zu_r)
    return
end
reduce_multiplier_norms!(R::Matrix, stages::BatchStages) = nothing
function reduce_adaptive_sums!(R::AbstractMatrix{T}, stages::BatchStages, mu, progress::Bool) where {T}
    a = stages.arrays
    if progress
        reduce_columns!(R, BARRIER_THETA, +, zero(T), abs, a.c)
        reduce_columns!(R, BARRIER_VARPHI_L, +, zero(T), _get_varphi, a.x_lr, a.xl_r, mu)
        reduce_columns!(R, BARRIER_VARPHI_U, +, zero(T), _get_varphi, a.xu_r, a.x_ur, mu)
    end
    reduce_columns!(R, BARRIER_DOT_XL, +, zero(T), *, a.x_lr, a.zl_r)
    reduce_columns!(R, BARRIER_DOT_LL, +, zero(T), *, a.xl_r, a.zl_r)
    reduce_columns!(R, BARRIER_DOT_XU, +, zero(T), *, a.xu_r, a.zu_r)
    reduce_columns!(R, BARRIER_DOT_UU, +, zero(T), *, a.x_ur, a.zu_r)
    return
end
reduce_adaptive_sums!(R::Matrix, stages::BatchStages, mu, progress::Bool) = nothing

# get_sc of instance `b`
function complementarity_scaling(R::AbstractMatrix, RH::Matrix{T}, b::Int, solver::AbstractMadNLPSolver{T}) where {T}
    s_max = T(get_opt(solver).s_max)
    n = length(get_zl_r(solver)) + length(get_zu_r(solver))
    return max(s_max, (RH[b, BARRIER_NORM_ZL] + RH[b, BARRIER_NORM_ZU]) / max(1, n)) / s_max
end
complementarity_scaling(R::Matrix, RH::Matrix{T}, b::Int, solver::AbstractMadNLPSolver{T}) where {T} =
    get_sc(get_zl_r(solver), get_zu_r(solver), T(get_opt(solver).s_max))

# _check_progress of instance `b`
function check_progress(
        R::AbstractMatrix, RH::Matrix{T}, b::Int, rule::AbstractAdaptiveUpdate{T}, solver::AbstractMadNLPSolver{T},
    ) where {T}
    rule.globalization || return true
    kappa_1 = T(1.0e-5) # filter margin width
    kappa_2 = T(1.0)  # filter margin maximum width
    theta = RH[b, BARRIER_THETA]
    varphi = get_obj_val(solver) + RH[b, BARRIER_VARPHI_L] + RH[b, BARRIER_VARPHI_U]
    kkt_error = max(get_inf_pr(solver), get_inf_du(solver), get_inf_compl(solver))
    delta = kappa_1 * min(kappa_2, kkt_error)
    return is_filter_acceptable(get_filter(solver), theta + delta, varphi + delta)
end
check_progress(
    R::Matrix, RH::Matrix{T}, b::Int, rule::AbstractAdaptiveUpdate{T}, solver::AbstractMadNLPSolver{T},
) where {T} = _check_progress(rule, solver)

# get_average_complementarity of instance `b`
function average_complementarity(R::AbstractMatrix, RH::Matrix{T}, b::Int, solver::AbstractMadNLPSolver{T}) where {T}
    n_lb, n_ub = get_nlb(solver), get_nub(solver)
    n_lb + n_ub == 0 && return zero(T)
    cc_lb = RH[b, BARRIER_DOT_XL] - RH[b, BARRIER_DOT_LL]
    cc_ub = RH[b, BARRIER_DOT_XU] - RH[b, BARRIER_DOT_UU]
    return (cc_lb + cc_ub) / (n_lb + n_ub)
end
average_complementarity(R::Matrix, RH::Matrix{T}, b::Int, solver::AbstractMadNLPSolver{T}) where {T} =
    get_average_complementarity(solver)

# The start of `update_barrier!` of instance `b`, once the reductions of the stage are read:
# the progress test and the mode of an adaptive rule. An instance of the monotone rule joins
# `work.monotone`, one of the quality-function rule in its free mode `work.free`; the barrier
# parameter of the others is set.
function start_update!(::MonotoneUpdate, solver::AbstractMadNLPSolver, work::BarrierWork, b::Int)
    work.path[b] = :monotone
    push!(work.monotone, b)
    return
end
function start_update!(rule::AbstractAdaptiveUpdate{T}, solver::AbstractMadNLPSolver{T}, work::BarrierWork{T}, b::Int) where {T}
    R, RH = work.reductions, work.reductions_host
    progress = check_progress(R, RH, b, rule, solver)
    if !rule.free_mode
        if progress
            @trace(get_logger(solver), "Moving adaptive barrier back to free mode.")
            rule.free_mode = true
        else
            work.path[b] = :monotone
            push!(work.monotone, b)
        end
    elseif !progress
        @trace(get_logger(solver), "Moving adaptive barrier to monotone mode.")
        rule.free_mode = false
        # get_fixed_mu: from the current average complementarity
        mu = T(0.8) * average_complementarity(R, RH, b, solver)
        set_mu!(solver, clamp(mu, rule.mu_min, rule.mu_max))
        work.path[b] = :fixed
    else
        @trace(get_logger(solver), "Keeping adaptive barrier in free mode.")
    end
    rule.free_mode && free_mode_update!(rule, solver, work, b)
    return
end

# get_adaptive_mu of the LOQO rule, from the reductions of the stage
function free_mode_update!(rule::LOQOUpdate{T}, solver::AbstractMadNLPSolver{T}, work::BarrierWork{T}, b::Int) where {T}
    RH = work.reductions_host
    work.path[b] = :loqo
    # No inequality constraint: the barrier update is useless
    if get_nlb(solver) + get_nub(solver) == 0
        set_mu!(solver, rule.mu_min)
        return
    end
    mu = average_complementarity(work.reductions, RH, b, solver)
    min_cc = min(RH[b, BARRIER_MIN_L], RH[b, BARRIER_MIN_U])
    xi = min_cc / mu
    sigma = rule.gamma * min((1 - rule.r) * ((1 - xi) / xi), 2)^3
    set_mu!(solver, clamp(sigma * mu, rule.mu_min, rule.mu_max))
    return
end
# get_adaptive_mu of the quality-function rule: its early return, or the batched search
function free_mode_update!(rule::QualityFunctionUpdate{T}, solver::AbstractMadNLPSolver{T}, work::BarrierWork{T}, b::Int) where {T}
    work.path[b] = :quality
    if get_nlb(solver) + get_nub(solver) == 0
        set_mu!(solver, rule.mu_min)
    else
        push!(work.free, b)
    end
    return
end

# The end of `update_barrier!` of one instance: an adaptive rule updates tau and resets the
# filter if the barrier parameter changed (the monotone rule did so as it decreased it).
finish_update!(::MonotoneUpdate, solver::AbstractMadNLPSolver, mu_prev) = nothing
function finish_update!(::AbstractAdaptiveUpdate, solver::AbstractMadNLPSolver, mu_prev)
    if get_mu(solver) != mu_prev
        set_tau!(solver, get_tau(get_mu(solver), get_opt(solver).tau_min))
        empty!(get_filter(solver))
        push!(get_filter(solver), (get_theta_max(solver), -Inf))
    end
    return
end

# The monotone rule ------------------------------------------------------------------

# The twin of `_update_monotone!` for the instances `work.monotone`, in rounds. The first round
# takes the complementarity of the read of the stage; an instance that decreases its barrier
# parameter waits for the complementarity at the new one, which the next round reduces and
# reads for all the instances that wait.
function batched_update_monotone!(batch, stages::BatchStages, work::BarrierWork{T}) where {T}
    instances, list = batch.instances, work.monotone
    S, R, RH = work.scalars_host, work.reductions, work.reductions_host
    first_round = true
    while !isempty(list)
        work.calls.monotone_rounds += 1
        if !first_round
            for b in list
                S[BARRIER_MU, b] = get_mu(instances[b])
            end
            upload_scalars!(work)
            reduce_complementarity!(R, stages, scalar_row(work, BARRIER_MU))
            read_reductions!(work)
        end
        waiting = 0
        for b in list
            instance = instances[b]
            first_round && (work.sc[b] = complementarity_scaling(R, RH, b, instance))
            set_inf_compl_mu!(instance, max(RH[b, BARRIER_COMPL_L], RH[b, BARRIER_COMPL_U]) / work.sc[b])
            tiny = false
            if first_round
                # After a tiny step, μ decreases once even if the barrier sub-problem is not solved.
                tiny = get_cnt(instance).tiny_step
                get_cnt(instance).tiny_step = false
            else
                # the barrier parameter has decreased
                empty!(get_filter(instance))
                push!(get_filter(instance), (get_theta_max(instance), -Inf))
            end
            if monotone_decrease!(get_opt(instance).barrier, instance, tiny)
                list[waiting += 1] = b
            end
        end
        resize!(list, waiting)
        first_round = false
    end
    return
end

# The test of the loop of `_update_monotone!` and the decrease of the barrier parameter of one
# instance. Returns whether it decreased: the loop then goes on with the complementarity at the
# new barrier parameter.
function monotone_decrease!(rule::AbstractBarrierUpdate{T}, solver::AbstractMadNLPSolver{T}, tiny::Bool) where {T}
    opt = get_opt(solver)
    mu_min = rule.mu_min::T
    solved = tiny || get_inf_barrier(solver) <= opt.barrier_tol_factor * get_mu(solver)
    (get_mu(solver) > max(mu_min, opt.tol / 10) && solved) || return false
    mu_new = get_mu(
        get_mu(solver), mu_min, (rule.mu_linear_decrease_factor::T), (rule.mu_superlinear_decrease_power::T),
        opt.tol, opt.barrier_tol_factor,
    )
    # At the floor, μ cannot decrease further
    mu_new == get_mu(solver) && return false
    set_mu!(solver, mu_new)
    set_tau!(solver, get_tau(mu_new, opt.tau_min))
    return true
end

# The quality-function rule -----------------------------------------------------------

# The twin of `get_adaptive_mu(solver, ::QualityFunctionUpdate)` for the instances `work.free`:
# sets their barrier parameters.
function batched_adaptive_mu!(batch, stages::BatchStages, dwork::DirectionWork{T}, work::BarrierWork{T}) where {T}
    instances, st, free, searching = batch.instances, dwork.state, work.free, work.searching
    kkt = get_kkt(first(instances))
    S, R, RH = work.scalars_host, work.reductions, work.reductions_host
    a, mask = dwork.arrays, stages.mask
    # The solves below use the last factorization of the KKT system of each instance. Those
    # that nothing has factorized yet (the duals start at zero) factorize the current system.
    round = dwork.round
    empty!(round)
    for b in free
        get_cnt(instances[b]).factorization_cnt == 0 || continue
        st.regularize[b] = false
        push!(round, b)
    end
    if !isempty(round)
        activate!(stages, round)
        batched_set_aug_diagonal!(stages, dwork, work)
        work.calls.factorizations += 1
        batched_factorize!(batch, stages, dwork)
        keep_alive!(free, dwork) && isempty(free) && return
    end
    activate!(stages, free)
    # the scaling of the last factorization of each instance
    scaling = solve_scaling!(stages, dwork, work)
    # Affine step: the right-hand side without the barrier term, whose norms are the primal
    # and the dual infeasibility; an approximate solution, without iterative refinement
    batched_set_aug_rhs!(stages, work)
    reduce_residual_norms!(R, batch, stages, work)
    a.w3 .= masked.(mask, a.p, a.w3)
    batched_adaptive_solve!(kkt, batch, stages, dwork, work, dwork.w3, scaling) || return
    # Centering step, with the average complementarity of each instance
    for b in free
        instance, search = instances[b], work.searches[b]
        search.mu = average_complementarity(R, RH, b, instance)
        S[BARRIER_CENTER, b] = search.mu
        S[BARRIER_PERTURB, b] = search.mu * get_opt(instance).kappa_d
    end
    upload_scalars!(work)
    batched_set_centering_aug_rhs!(stages, work)
    batched_dual_inf_perturbation!(stages, work)
    a.w .= masked.(mask, a.p, a.w)
    batched_adaptive_solve!(kkt, batch, stages, dwork, work, dwork.w, scaling) || return
    # The quality function at sigma = 1 and next to it, then the golden-section search, in
    # rounds over the instances that are still searching
    copyto!(resize!(searching, length(free)), free)
    for b in free
        search = work.searches[b]
        search.step = 1
        search.sigma = one(T)
    end
    while !isempty(searching)
        activate!(stages, searching)
        work.calls.evaluations += 1
        evaluate_quality!(R, batch, stages, dwork, work)
        filter!(searching) do b
            instance = instances[b]
            work.evaluations[b] += 1
            return next_evaluation!(work.searches[b], get_opt(instance).barrier, instance, work.phi[b])
        end
    end
    for b in free
        rule, search = get_opt(instances[b]).barrier, work.searches[b]
        # Increment counter
        rule.n_update += 1
        set_mu!(instances[b], clamp(search.sigma * search.mu, rule.mu_min, rule.mu_max))
    end
    return
end

# solve_kkt! for the instances `work.free`, as get_adaptive_mu times it. Returns whether some
# of them go on: an exception of the linear solver stops its instance.
function batched_adaptive_solve!(kkt, batch, stages::BatchStages, dwork::DirectionWork, work::BarrierWork, v, scaling)
    work.calls.solves += 1
    @timed_region dwork.cnt :linear_solver_time @timed_region dwork.cnt :solve_time begin
        batched_solve_kkt!(kkt, batch, stages, dwork, v, scaling)
    end
    if keep_alive!(work.free, dwork)
        isempty(work.free) && return false
        activate!(stages, work.free)
    end
    return true
end

# The scaling of the scaled factorization of the instances of the operation, for a solve with
# the last factorization of each: `nothing` without a scaled factorization. The scaling of an
# instance is in one of its two vectors, the same for the instances that were last factorized
# together; where the instances of the operation differ, their scalings are gathered.
function solve_scaling!(stages::BatchStages, dwork::DirectionWork, work::BarrierWork)
    sc = dwork.scaling
    sc === nothing && return nothing
    active = stages.active
    place(b) = sc.solvers[b].d === first(sc.vectors[b]) ? 1 : 2
    k = place(first(active))
    all(b -> place(b) == k, active) && return sc.arrays.d[k]
    for b in active
        work.scalars_host[BARRIER_PLACE, b] = place(b)
    end
    upload_scalars!(work)
    work.calls.mixed_scalings += 1
    work.scaling .= selected_scaling.(stages.mask, scalar_row(work, BARRIER_PLACE), sc.arrays.d[1], sc.arrays.d[2], work.scaling)
    return work.scaling
end

# The norms of the dual and of the primal part of the right-hand sides of the instances of the
# operation: their squares, reduced for all instances and read with the first quality functions.
function reduce_residual_norms!(R::AbstractMatrix{T}, batch, stages::BatchStages, work::BarrierWork) where {T}
    p = work.arrays.p
    reduce_columns!(R, BARRIER_RES_PRIMAL, +, zero(T), abs2, p.dual)
    reduce_columns!(R, BARRIER_RES_DUAL, +, zero(T), abs2, p.primal)
    return
end
# On `Array`s: the calls of get_adaptive_mu on the vectors of each instance.
function reduce_residual_norms!(R::Matrix, batch, stages::BatchStages, work::BarrierWork)
    for b in stages.active
        solver, search = batch.instances[b], work.searches[b]
        search.res_primal = norm(dual(get_p(solver)))
        search.res_dual = norm(primal(get_p(solver)))
    end
    return
end

"""
    evaluate_quality!(R, batch, stages::BatchStages, dwork::DirectionWork, work::BarrierWork)

The quality functions of the instances of the operation, each at the point `sigma` of its
search, in `work.phi`: `_evaluate_quality_function` for one instance. One broadcast for the
steps, three reductions for the steps to the boundary, which stay on the device, two for the
complementarity terms after these steps, and one read; except on `Array`s, where each instance
takes the sums of its own evaluation, on its columns.
"""
function evaluate_quality!(R::AbstractMatrix{T}, batch, stages::BatchStages, dwork::DirectionWork, work::BarrierWork) where {T}
    instances, sa, a, d, mask = batch.instances, stages.arrays, dwork.arrays, dwork.d, stages.mask
    for b in stages.active
        work.scalars_host[BARRIER_SIGMA, b] = work.searches[b].sigma
    end
    upload_scalars!(work)
    tau = scalar_row(work, BARRIER_TAU)
    # Δ(σ) = Δ_aff + σ Δ_cen
    a.d .= quality_step.(mask, a.w3, scalar_row(work, BARRIER_SIGMA), a.w, a.d)
    # get_alpha_max and get_alpha_z
    reduce_columns!(R, BARRIER_ALPHA_PR, min, one(T), primal_bound_step, sa.x, sa.xl, sa.xu, d.primal, tau)
    reduce_columns!(R, BARRIER_ALPHA_ZL, min, one(T), dual_bound_step, sa.zl_r, d.zl, tau)
    reduce_columns!(R, BARRIER_ALPHA_ZU, min, one(T), dual_bound_step, sa.zu_r, d.zu, tau)
    alpha_pr, alpha_zl, alpha_zu = reduction_row(R, BARRIER_ALPHA_PR), reduction_row(R, BARRIER_ALPHA_ZL), reduction_row(R, BARRIER_ALPHA_ZU)
    # ||(X + αp ΔX - Xl) (Zl + αd ΔZl)||^2 and ||(Xu - X - αp ΔX) (Zu + αd ΔZu)||^2
    reduce_columns!(R, BARRIER_QUALITY_L, +, zero(T), quality_lower, sa.x_lr, sa.xl_r, d.lr, sa.zl_r, d.zl, alpha_pr, alpha_zl, alpha_zu)
    reduce_columns!(R, BARRIER_QUALITY_U, +, zero(T), quality_upper, sa.x_ur, sa.xu_r, d.ur, sa.zu_r, d.zu, alpha_pr, alpha_zl, alpha_zu)
    read_reductions!(work)
    for b in stages.active
        work.phi[b] = quality_function(instances[b], work.searches[b].sigma, view(work.reductions_host, b, :))
    end
    return
end
function evaluate_quality!(R::Matrix, batch, stages::BatchStages, dwork::DirectionWork, work::BarrierWork)
    for b in stages.active
        solver, search = batch.instances[b], work.searches[b]
        work.phi[b] = _evaluate_quality_function(
            solver, search.sigma, get__w3(solver), get__w4(solver), search.res_primal, search.res_dual,
        )
    end
    return
end

# The part of `_evaluate_quality_function` of one instance that follows the reductions `r` over
# its vectors: the linear quality function of [Nocedal2009, Eq. (4.2)].
function quality_function(solver::AbstractMadNLPSolver{T}, sigma, r::AbstractVector{T}) where {T}
    n, m = get_n(solver), get_m(solver)
    nlb, nub = get_nlb(solver), get_nub(solver)
    alpha_pr, alpha_du = r[BARRIER_ALPHA_PR], min(r[BARRIER_ALPHA_ZL], r[BARRIER_ALPHA_ZU])
    res_primal, res_dual = sqrt(r[BARRIER_RES_PRIMAL]), sqrt(r[BARRIER_RES_DUAL])
    # Primal infeasibility
    inf_pr = (m > 0) ? (one(T) - alpha_pr)^2 * res_primal^2 / m : zero(T)
    # Dual infeasibility
    inf_du = (one(T) - alpha_du)^2 * res_dual^2 / n
    # Complementarity infeasibility
    inf_compl = (r[BARRIER_QUALITY_L] + r[BARRIER_QUALITY_U]) / (nlb + nub)
    @debug(
        get_logger(solver),
        @sprintf("sigma=%4.1e inf_pr=%4.2e inf_du=%4.2e inf_cc=%4.2e a_pr=%4.2e a_du=%4.2e", sigma, inf_pr, inf_du, inf_compl, alpha_pr, alpha_du)
    )
    return inf_du + inf_pr + inf_compl
end

# The step of the search of one instance that follows the evaluation of its quality function,
# `phi` at `search.sigma`: the refinement of the search interval of `get_adaptive_mu`, then
# `_run_golden_search!`, with their tests. Returns whether the search goes on, with the next
# evaluation at `search.sigma`; otherwise `search.sigma` is the minimizer.
function next_evaluation!(
        search::QualitySearch{T}, rule::QualityFunctionUpdate{T}, solver::AbstractMadNLPSolver{T}, phi::T,
    ) where {T}
    gfac = (3 - sqrt(T(5))) / 2
    step = search.step
    search.step += 1
    if step == 1
        # First, check if sigma is greater than 1.
        search.phi1 = phi
        search.sigma = one(T) - T(1.0e-4)
    elseif step == 2
        mu, sigma_1m, phi1m = search.mu, search.sigma, phi
        # Restrict search interval
        if phi1m > search.phi1
            sigma_min = one(T)
            sigma_max = min(rule.sigma_max, rule.mu_max / mu)
        else
            # μ_new = σ μ_avg ≥ μ / mu_decrease_max, μ the current barrier parameter
            sigma_min = max(rule.sigma_min, rule.mu_min / mu, get_mu(solver) / (rule.mu_decrease_max * mu))
            sigma_max = min(max(sigma_min, sigma_1m), rule.mu_max / mu)
        end
        # Initiate Golden search
        search.sigma_1, search.sigma_2 = sigma_min, sigma_max
        search.sigma = search.sigma_1
    elseif step == 3
        search.phi_1 = phi
        search.sigma = search.sigma_2
    elseif step == 4
        search.phi_2 = phi
        sigma_lb, sigma_ub = search.sigma_1, search.sigma_2
        search.sigma_1_in, search.sigma_2_in, search.phi_1_in, search.phi_2_in = sigma_lb, sigma_ub, search.phi_1, search.phi_2
        search.sigma_mid1 = sigma_lb + gfac * (sigma_ub - sigma_lb)
        search.sigma_mid2 = sigma_lb + (one(T) - gfac) * (sigma_ub - sigma_lb)
        search.sigma = search.sigma_mid1
    elseif step == 5
        search.phi_mid1 = phi
        search.sigma = search.sigma_mid2
    else
        # Run Golden search
        if step == 6
            search.phi_mid2 = phi
            search.iter = 0
        else
            search.upper ? (search.phi_mid2 = phi) : (search.phi_mid1 = phi)
            (search.sigma_2 - search.sigma_1 < rule.sigma_tol * search.sigma_2) && return search_minimizer!(search)
        end
        search.iter += 1
        search.iter > rule.max_gs_iter && return search_minimizer!(search)
        if search.phi_mid1 > search.phi_mid2
            search.sigma_1 = search.sigma_mid1
            search.phi_1 = search.phi_mid1
            search.sigma_mid1 = search.sigma_mid2
            search.sigma_mid2 = search.sigma_1 + (one(T) - gfac) * (search.sigma_2 - search.sigma_1)
            search.phi_mid1 = search.phi_mid2
            search.upper = true
            search.sigma = search.sigma_mid2
        else
            search.sigma_2 = search.sigma_mid2
            search.phi_2 = search.phi_mid2
            search.sigma_mid2 = search.sigma_mid1
            search.sigma_mid1 = search.sigma_1 + gfac * (search.sigma_2 - search.sigma_1)
            search.phi_mid2 = search.phi_mid1
            search.upper = false
            search.sigma = search.sigma_mid1
        end
    end
    return true
end

# The end of `_run_golden_search!`: the minimizer in `search.sigma`. Returns `false`: the search
# is over.
function search_minimizer!(search::QualitySearch)
    # Compute final sigma
    sigma, phi = search.phi_mid1 < search.phi_mid2 ? (search.sigma_mid1, search.phi_mid1) : (search.sigma_mid2, search.phi_mid2)
    # Take into account that most the time the algorithm hasn't converged.
    if search.sigma_2 == search.sigma_2_in && search.phi_2_in < phi
        sigma = search.sigma_2_in
    elseif search.sigma_1 == search.sigma_1_in && search.phi_1_in < phi
        sigma = search.sigma_1_in
    end
    search.sigma = sigma
    return false
end

# The step setup ---------------------------------------------------------------------

# The twin of the setup of the step of `direction_stage!` for the instances `dwork.entered`:
# the diagonals of their KKT systems, and their right-hand sides at their barrier parameters.
function batched_step_setup!(batch, stages::BatchStages, dwork::DirectionWork, work::BarrierWork)
    instances, entered, S = batch.instances, dwork.entered, work.scalars_host
    for b in entered
        instance = instances[b]
        opt, mu = get_opt(instance), get_mu(instance)
        @trace(get_logger(instance), "Computing the Newton step.")
        S[BARRIER_RHS_MU, b] = mu
        S[BARRIER_PERTURB, b] = mu * opt.kappa_d
        S[BARRIER_PRIMAL_REG, b] = opt.default_primal_regularization
        S[BARRIER_DUAL_REG, b] = -opt.default_dual_regularization
    end
    upload_scalars!(work)
    activate!(stages, entered)
    batched_set_aug_diagonal!(stages, dwork, work)
    batched_set_aug_rhs!(stages, work)
    batched_dual_inf_perturbation!(stages, work)
    return
end

# set_aug_diagonal! of the KKT systems of the instances of the operation, from their iterates
# and their regularization options
function batched_set_aug_diagonal!(stages::BatchStages, dwork::DirectionWork, work::BarrierWork)
    sa, a, wa, mask = stages.arrays, dwork.arrays, work.arrays, stages.mask
    a.reg .= masked.(mask, scalar_row(work, BARRIER_PRIMAL_REG), a.reg)
    isempty(a.du_diag) || (a.du_diag .= masked.(mask, scalar_row(work, BARRIER_DUAL_REG), a.du_diag))
    if !isempty(a.l_diag)
        a.l_diag .= masked_difference.(mask, sa.xl_r, sa.x_lr, a.l_diag)   # (Xˡ - X)
        a.l_lower .= masked.(mask, sa.zl_r, a.l_lower)
    end
    if !isempty(a.u_diag)
        a.u_diag .= masked_difference.(mask, sa.x_ur, sa.xu_r, a.u_diag)   # (X - Xᵘ)
        a.u_lower .= masked.(mask, sa.zu_r, a.u_lower)
    end
    a.pr_diag .= masked.(mask, a.reg, a.pr_diag)
    isempty(a.l_diag) || (wa.pr_lb .= diagonal_shift.(mask, wa.pr_lb, a.l_lower, a.l_diag))
    isempty(a.u_diag) || (wa.pr_ub .= diagonal_shift.(mask, wa.pr_ub, a.u_lower, a.u_diag))
    return
end

# set_aug_rhs!, with the barrier parameters in the row BARRIER_RHS_MU of the scalars
function batched_set_aug_rhs!(stages::BatchStages, work::BarrierWork)
    sa, p, mask = stages.arrays, work.arrays.p, stages.mask
    mu = scalar_row(work, BARRIER_RHS_MU)
    p.primal .= rhs_primal.(mask, sa.f, sa.zl, sa.zu, sa.jacl, p.primal)
    isempty(p.dual) || (p.dual .= masked_negation.(mask, sa.c, p.dual))
    isempty(p.zl) || (p.zl .= rhs_lower.(mask, sa.xl_r, sa.x_lr, sa.zl_r, mu, p.zl))
    isempty(p.zu) || (p.zu .= rhs_upper.(mask, sa.xu_r, sa.x_ur, sa.zu_r, mu, p.zu))
    return
end

# set_centering_aug_rhs!, with the average complementarities in the row BARRIER_CENTER
function batched_set_centering_aug_rhs!(stages::BatchStages{T}, work::BarrierWork) where {T}
    p, mask = work.arrays.p, stages.mask
    mu = scalar_row(work, BARRIER_CENTER)
    p.primal .= masked.(mask, zero(T), p.primal)
    isempty(p.dual) || (p.dual .= masked.(mask, zero(T), p.dual))
    isempty(p.zl) || (p.zl .= masked.(mask, mu, p.zl))
    isempty(p.zu) || (p.zu .= masked_negation.(mask, mu, p.zu))
    return
end

# dual_inf_perturbation!, with mu * kappa_d in the row BARRIER_PERTURB
function batched_dual_inf_perturbation!(stages::BatchStages, work::BarrierWork)
    wa, mask = work.arrays, stages.mask
    shift = scalar_row(work, BARRIER_PERTURB)
    isempty(wa.p_llb) || (wa.p_llb .= masked_difference.(mask, wa.p_llb, shift))
    isempty(wa.p_uub) || (wa.p_uub .= masked_sum.(mask, wa.p_uub, shift))
    return
end
