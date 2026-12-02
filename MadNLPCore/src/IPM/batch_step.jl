# Batched stages: the step stage, the line search of all instances of a batch.
#
# The twin of `step_stage!` (solver.jl), that is of `_line_search_step!` and of
# `filter_line_search!` (line_search.jl), which stay the reference. The line searches of the
# instances run together: the steps to the boundary and the measures of the iterates once, then
# the backtracking loop in rounds over the instances that are still searching. A round sets the
# trial points of these instances, evaluates the objectives and the constraints of the batch
# model there, reduces the measures of the trial points and reads them once; the acceptance
# tests of each instance are then those of `filter_line_search!`, on the host. A round costs
# the same number of operations whatever the number of instances, and a stage as many rounds as
# the instance that backtracks the most.
#
# Only the ordinary path of the line search runs batched: trial points until one is accepted.
# An instance whose line search leaves that path runs the whole step stage of one instance
# instead, on its columns: an instance in the watchdog or that starts it, a tiny step, a second
# order correction, a trial point that is not finite, a line search that fails (restoration,
# a search direction that becomes too small), and an evaluation of the batch model that throws.
# Until its step is accepted, the batched line search keeps the scalars of an instance (step
# lengths, counters, filter) in its workspace and writes only vectors that the line search of
# one instance sets before it reads them (the trial point, its constraints, the point at which
# the callback evaluates the model), so that an instance that leaves the batched path starts
# the stage of one instance from the state that this stage would have found, and counts the
# evaluations of that stage alone.
#
# On `Array`s the batched line search gives the results of the line search of each instance bit
# for bit. Its sums (the 1-norm of the constraints, the barrier terms, the directional
# derivative, the norm of the direction) and the trial point (an `axpy!` of BLAS) are, on
# `Array`s, the calls of the line search of one instance on the vectors of each instance, as for
# `step_constraint_multipliers!`: a reduction over the rows of a matrix adds in another order.
# On other arrays each is one reduction or one broadcast for all instances.

"""
    LineSearchState

The line search of one instance in the batched step stage: the scalars that
`filter_line_search!` keeps in the solver and in local variables, kept here until the step of
the instance is accepted.
"""
mutable struct LineSearchState{T}
    theta::T
    varphi::T
    varphi_d::T
    alpha::T
    alpha_z::T
    alpha_min::T
    d_norm::T           # the norm of the primal direction, where the arrays are not `Array`s
    switching::Bool
    armijo::Bool
    l::Int
    ftype::String
    obj_trial::T
    theta_trial::T
    varphi_trial::T
end
LineSearchState{T}() where {T} =
    LineSearchState{T}(zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), false, false, 0, " ", zero(T), zero(T), zero(T))

"""
    StepStageCounts

The instances of the batched step stage by the path that their line search took: `batched`,
the steps accepted by the batched line search, and the instances that ran the step stage of
one instance instead, by reason (`watchdog`: in the watchdog or starting it; `tiny_step`;
`second_order`: a second order correction; `non_finite`: a trial point that is not finite;
`restoration`: a step shorter than the smallest one; `small_direction`: a search direction
that becomes too small; `evaluation`: an evaluation of the batch model that throws, or the
first one of an instance). `rounds` is the number of rounds of the batched backtracking
loop, each of which evaluates the objectives and the constraints of the batch model once.
"""
mutable struct StepStageCounts
    batched::Int
    watchdog::Int
    tiny_step::Int
    second_order::Int
    non_finite::Int
    restoration::Int
    small_direction::Int
    evaluation::Int
    rounds::Int
end
StepStageCounts() = StepStageCounts(0, 0, 0, 0, 0, 0, 0, 0, 0)
const STEP_FALLBACKS = (:watchdog, :tiny_step, :second_order, :non_finite, :restoration, :small_direction, :evaluation)
step_fallbacks(counts::StepStageCounts) = sum(getfield(counts, reason)::Int for reason in STEP_FALLBACKS)
function reset_counts!(counts::StepStageCounts)
    for field in fieldnames(StepStageCounts)
        setfield!(counts, field, 0)
    end
    return counts
end

"""
    BatchStepWork

The workspace of the batched step stage of a `MadNLPBatchSolver` (`stage_work!(…, stages,
:step)`): the matrices of the vectors of the instances that only this stage works on, the
results of the batch model at the trial points, the reductions of the line search, the line
search of each instance ([`LineSearchState`](@ref)), and the paths that the instances took.
`path[b]` is the path of instance `b` in the last call of the stage: `:idle` (the stage did
not run it), `:batched`, or the reason for which it ran the step stage of one instance
([`StepStageCounts`](@ref)); `counts` counts these paths for the last call, `totals` for all
calls.
"""
struct BatchStepWork{T, VT <: AbstractVector{T}, MT <: AbstractMatrix{T}, A <: NamedTuple}
    arrays::A                      # the matrices of the vectors of the instances
    obj::VT                        # the objectives of the batch model at the trial points
    cons::MT                       # and its constraints
    reductions::MT                 # the reductions over the rows of the matrices, one row per instance
    reductions_host::Matrix{T}     # the same on the host
    searches::Vector{LineSearchState{T}}
    entered::Vector{Int}           # the instances whose line search started batched
    searching::Vector{Int}         # those that are still searching
    accepted::Vector{Int}          # those whose step is accepted
    path::Vector{Symbol}
    counts::StepStageCounts
    totals::StepStageCounts
end

# Columns of `reductions`: at the iterates, then (in the first columns) at the trial points and
# for the slack reset.
const N_STEP_REDUCTIONS = 9

function BatchStepWork(batch, stages::BatchStages{T}) where {T}
    storage, meta = batch.storage, batch.model.meta
    nbatch = storage.nbatch
    return BatchStepWork(
        step_arrays(first(batch.instances), storage, stages.arrays),
        fill!(similar(storage.like, nbatch), zero(T)), fill!(similar(storage.like, meta.ncon, nbatch), zero(T)),
        fill!(similar(storage.like, nbatch, N_STEP_REDUCTIONS), zero(T)), zeros(T, nbatch, N_STEP_REDUCTIONS),
        [LineSearchState{T}() for _ in 1:nbatch], Int[], Int[], Int[], fill(:idle, nbatch),
        StepStageCounts(), StepStageCounts(),
    )
end

# The matrices of the vectors of the instances that the step stage works on besides those of
# `stage_arrays` (`a`), found in the same way from the vectors of the first instance `s`.
function step_arrays(s::AbstractMadNLPSolver, storage::BatchStorage, a)
    A(v) = batch_array(storage, v)
    ind_ineq = get_ind_ineq(s)
    w1 = A(dual(get__w1(s)))
    return (;
        # direction, trial point
        d_primal = A(primal(get_d(s))),
        x_trial_variable = A(variable(get_x_trial(s))), x_trial_slack = A(slack(get_x_trial(s))),
        x_trial_lr = A(get_x_trial_lr(s)), x_trial_ur = A(get_x_trial_ur(s)),
        c_trial_ineq = MadCore.batch_rows(a.c_trial, ind_ineq), rhs = A(get_rhs(s)),
        # scratch of reset_slacks!
        w1, w1_ineq = MadCore.batch_rows(w1, ind_ineq),
    )
end

# Make `set` the instances that the next operations run, as `activate!` does from the statuses
# of the instances.
function activate_set!(stages::BatchStages, set::Vector{Int})
    copyto!(resize!(stages.active, length(set)), set)
    isempty(set) && return 0
    mask = stages.mask_host
    current = count(mask) == length(set) && all(b -> mask[b], set)
    if !current
        fill!(mask, false)
        mask[set] .= true
        copyto!(stages.mask, mask)
    end
    return length(set)
end

# The entries of the operations of the line search of one instance ---------------------

# get_alpha_max and get_alpha_z: the step to the bounds of one entry
@inline primal_bound_step(x::T, xl, xu, dx, tau) where {T} =
    min(dx < 0 ? (-x + xl) * tau / dx : T(Inf), dx > 0 ? (-x + xu) * tau / dx : T(Inf))
@inline dual_bound_step(z::T, dz, tau) where {T} = dz < 0 ? (-z) * tau / dz : T(Inf)
# get_rel_search_norm
@inline relative_step(x::T, dx) where {T} = abs(dx) / (one(T) + abs(x))
# get_varphi_d
@inline barrier_slope(f, x, xl, xu, dx, mu) = (f - mu / (x - xl) + mu / (xu - x)) * dx
# the trial point, x + alpha d
@inline trial_entry(m::Bool, x, alpha, d, old) = m ? muladd(alpha, d, x) : old
# eval_cons_wrapper!: the slacks and the right-hand side
@inline masked_difference(m::Bool, a, b, old) = m ? a - b : old
# reset_slacks!: the violation of the bounds of the slacks by g(x) = c + s, then, for the
# instances that reset their slacks (`level` 2), the shift of the slacks, in the scratch vector
# (`level` 1: those whose constraints do not hold to the tolerance); the slacks and the
# residuals after the shift.
@inline slack_violation(c, s, sl, su) = abs(bound_violation(c + s, sl, su))
@inline function reset_scratch(m::Bool, level, c::T, s, sl, su, old) where {T}
    (m && level > 0) || return old
    level == 1 && return bound_violation(c + s, sl, su)
    return ifelse(((c > 0) & isinf(su)) | ((c < 0) & isinf(sl)), c, zero(T))
end
@inline reset_slack(m::Bool, level, s, w) = (m && level == 2) ? s + w : s
@inline reset_residual(m::Bool, level, c, w) = (m && level == 2) ? c - w : c

# The step stage ---------------------------------------------------------------------

# The twin of `step_stage!`: the line searches of the instances, batched for those on the
# ordinary path, then the step stage of one instance for each of the others.
function batched_step_stage!(batch, stages::BatchStages)
    work = stage_work!(() -> BatchStepWork(batch, stages), stages, :step)::BatchStepWork
    return batched_step_stage!(batch, stages, work)
end
function batched_step_stage!(batch, stages::BatchStages, work::BatchStepWork)
    instances = batch.instances
    reset_counts!(work.counts)
    fill!(work.path, :idle)
    empty!(work.entered)
    activate!(Returns(true), stages, instances) > 0 || return
    for b in stages.active
        reason = line_search_obstacle!(instances[b])
        reason === nothing ? push!(work.entered, b) : leave_batch!(work, b, reason)
    end
    if !isempty(work.entered)
        @phase_region stages.cnt :line_search_time batched_line_search!(batch, stages, work)
        share_times!(stages, instances, work.entered)
    end
    step_fallbacks(work.counts) > 0 &&
        run_step_stage!(batch, [b for b in eachindex(instances) if work.path[b] != :idle && work.path[b] != :batched])
    return
end

# Why the line search of `solver` cannot start batched, or `nothing` if it can. As
# `_line_search_step!`, create the state of the watchdog of an instance that has none yet.
function line_search_obstacle!(solver::AbstractMadNLPSolver)
    opt, cnt = get_opt(solver), get_cnt(solver)
    if opt.watchdog && hasfield(typeof(solver), :watchdog)
        wd = get_watchdog(solver)
        # in the watchdog, or starting it: after `watchdog_shortened_iter_trigger` shortened steps
        if wd === nothing
            opt.watchdog_shortened_iter_trigger <= 0 && return :watchdog
            set_watchdog!(solver, WatchdogState(solver))
        elseif wd.in_watchdog || wd.shortened_iter >= opt.watchdog_shortened_iter_trigger
            return :watchdog
        end
    end
    # the first evaluations of the objective and of the constraints of an instance are checked
    (cnt.obj_cnt == 0 || cnt.con_cnt == 0) && return :evaluation
    return nothing
end

# Instance `b` leaves the batched line search: it runs the step stage of one instance.
function leave_batch!(work::BatchStepWork, b::Int, reason::Symbol)
    work.path[b] = reason
    for counts in (work.counts, work.totals)
        setfield!(counts, reason, getfield(counts, reason)::Int + 1)
    end
    return
end

# The step stage of one instance for each of the instances `indices`, as the loop over the
# instances runs it: an exception stops the instance that raises it only, and the linear solves
# of the instances of a batch linear solver run together.
function run_step_stage!(batch, indices::Vector{Int})
    isempty(indices) && return
    stage!(instance) = guarded!(instance) do instance
        status = step_stage!(instance)
        status === nothing || leave_regular!(instance, status)
    end
    members = batch.instances[indices]
    batch.linear_solver === nothing ? foreach(stage!, members) : run_tasks!(stage!, batch.scheduler, members)
    return
end

# The twin of `_line_search_step!` on the ordinary path of the line search, for the instances
# `work.entered`.
function batched_line_search!(batch, stages::BatchStages{T}, work::BatchStepWork) where {T}
    instances = batch.instances
    a, wa, R, RH, S = stages.arrays, work.arrays, work.reductions, work.reductions_host, stages.scalars_host
    searching, accepted = work.searching, work.accepted
    empty!(accepted)
    # the scalars of the instances that the operations need
    for b in work.entered
        S[2, b] = get_tau(instances[b])
        S[3, b] = get_mu(instances[b])
    end
    activate_set!(stages, work.entered)
    copyto!(stages.scalars, S)
    tau = scalar_row(stages, 2)
    # get_alpha_max, get_alpha_z and get_rel_search_norm, then the sums at the iterates
    reduce_columns!(R, 1, min, one(T), primal_bound_step, a.x, a.xl, a.xu, wa.d_primal, tau)
    reduce_columns!(R, 2, min, one(T), dual_bound_step, a.zl_r, a.d_dual_lb, tau)
    reduce_columns!(R, 3, min, one(T), dual_bound_step, a.zu_r, a.d_dual_ub, tau)
    reduce_columns!(R, 4, max, zero(T), relative_step, a.x, wa.d_primal)
    reduce_iterate_sums!(R, stages, work)
    copyto!(RH, R)
    # the start of the line search of each instance, as filter_line_search!
    empty!(searching)
    for b in work.entered
        solver, search = instances[b], work.searches[b]
        if RH[b, 4] < 10 * eps(T)
            leave_batch!(work, b, :tiny_step)
            continue
        end
        opt = get_opt(solver)
        theta, varphi, varphi_d, d_norm = iterate_measures(R, RH, b, solver)
        alpha_max = RH[b, 1]
        search.theta, search.varphi, search.varphi_d, search.d_norm = theta, varphi, varphi_d, d_norm
        search.alpha_z = min(RH[b, 2], RH[b, 3])
        search.alpha_min = get_alpha_min(
            theta, varphi_d, get_theta_min(solver), opt.gamma_theta, opt.gamma_phi,
            opt.alpha_min_frac, opt.delta, opt.s_theta, opt.s_phi,
        )
        search.l = 1
        search.alpha = alpha_max
        search.switching = is_switching(varphi_d, alpha_max, opt.s_phi, opt.delta, theta, opt.s_theta)
        search.armijo = false
        push!(searching, b)
    end
    # the backtracking loop, in rounds over the instances that are still searching
    while !isempty(searching)
        activate_set!(stages, searching)
        for b in searching
            S[1, b] = work.searches[b].alpha
        end
        copyto!(stages.scalars, S)
        trial_points!(a.x_trial, batch, stages, work)
        if !evaluate_trial_points!(batch, stages, work)
            # the model failed at the trial point of some instance: each instance evaluates
            # its own (an interruption has stopped them all)
            foreach(b -> leave_batch!(work, b, :evaluation), stages.active)
            empty!(searching)
            break
        end
        work.counts.rounds += 1
        work.totals.rounds += 1
        trial_measures!(R, batch, stages, work)
        empty!(searching)
        for b in stages.active
            outcome = trial_decision!(R, work.searches[b], instances[b])
            if outcome === :searching
                push!(searching, b)
            elseif outcome === :accepted
                push!(accepted, b)
            else
                leave_batch!(work, b, outcome)
            end
        end
    end
    for b in accepted
        accept_step!(work.searches[b], instances[b])
        work.path[b] = :batched
    end
    work.counts.batched += length(accepted)
    work.totals.batched += length(accepted)
    # reset_slacks!, for the instances whose options ask for it
    for b in accepted
        get_opt(instances[b]).slack_reset && push!(searching, b)
    end
    isempty(searching) || batched_reset_slacks!(batch, stages, work, searching)
    return
end

# The sums of the line search at the iterates, in columns 5 to 9 of `R`: the 1-norm of the
# constraints (get_theta), the barrier terms of the lower and of the upper bounds (get_varphi),
# the directional derivative of the barrier function (get_varphi_d) and the squared norm of the
# primal direction; one reduction each for all instances. The barrier parameters are row 3 of
# the scalars of the instances.
function reduce_iterate_sums!(R::AbstractMatrix{T}, stages::BatchStages, work::BatchStepWork) where {T}
    a, mu = stages.arrays, scalar_row(stages, 3)
    reduce_columns!(R, 5, +, zero(T), abs, a.c)
    reduce_columns!(R, 6, +, zero(T), _get_varphi, a.x_lr, a.xl_r, mu)
    reduce_columns!(R, 7, +, zero(T), _get_varphi, a.xu_r, a.x_ur, mu)
    reduce_columns!(R, 8, +, zero(T), barrier_slope, a.f, a.x, a.xl, a.xu, work.arrays.d_primal, mu)
    reduce_columns!(R, 9, +, zero(T), abs2, work.arrays.d_primal)
    return
end
# On `Array`s, these sums are those of the line search of one instance (`iterate_measures`).
reduce_iterate_sums!(R::Matrix, stages::BatchStages, work::BatchStepWork) = nothing

# theta, varphi, varphi_d and the norm of the primal direction of instance `b`, from the
# reductions `RH` at the iterates.
function iterate_measures(R::AbstractMatrix, RH::Matrix, b::Int, solver::AbstractMadNLPSolver)
    return RH[b, 5], get_obj_val(solver) + RH[b, 6] + RH[b, 7], RH[b, 8], sqrt(RH[b, 9])
end
# On `Array`s: the calls of filter_line_search! on the vectors of the instance. The norm of the
# direction is taken when the line search needs it (`direction_norm`).
function iterate_measures(R::Matrix, RH::Matrix{T}, b::Int, solver::AbstractMadNLPSolver{T}) where {T}
    theta = get_theta(get_c(solver))
    varphi = get_varphi(get_obj_val(solver), get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), get_mu(solver))
    varphi_d = get_varphi_d(
        primal(get_f(solver)), primal(get_x(solver)), primal(get_xl(solver)), primal(get_xu(solver)),
        primal(get_d(solver)), get_mu(solver),
    )
    return theta, varphi, varphi_d, zero(T)
end
direction_norm(R::AbstractMatrix, search::LineSearchState, solver::AbstractMadNLPSolver) = search.d_norm
direction_norm(R::Matrix, search::LineSearchState, solver::AbstractMadNLPSolver) = norm(primal(get_d(solver)))

"""
    trial_points!(x_trial, batch, stages::BatchStages, work::BatchStepWork)

The trial points of the instances of the operation, x + alpha d with the step lengths in row 1
of the scalars of the instances: a copy and an `axpy!` for one instance. One masked broadcast,
except on `Array`s, where each instance takes the `axpy!` of its own line search on its columns
(see `step_constraint_multipliers!`).
"""
function trial_points!(x_trial::AbstractMatrix, batch, stages::BatchStages, work::BatchStepWork)
    x_trial .= trial_entry.(stages.mask, stages.arrays.x, scalar_row(stages, 1), work.arrays.d_primal, x_trial)
    return
end
function trial_points!(x_trial::Matrix, batch, stages::BatchStages, work::BatchStepWork)
    for b in stages.active
        solver = batch.instances[b]
        copyto!(full(get_x_trial(solver)), full(get_x(solver)))
        axpy!(stages.scalars_host[1, b], primal(get_d(solver)), primal(get_x_trial(solver)))
    end
    return
end

# Set the points at which the batch model is evaluated to the trial points of the instances of
# the operation, as `evaluation_point!` sets them to the iterates.
function trial_evaluation_point!(::AbstractFixedVariableTreatment, batch, stages::BatchStages, work::BatchStepWork)
    stages.x .= masked.(stages.mask, work.arrays.x_trial_variable, stages.arrays.x0)
    fill!(stages.at_iterate, false)
    return
end
function trial_evaluation_point!(::MakeParameter, batch, stages::BatchStages, work::BatchStepWork)
    a = stages.arrays
    a.x_full_free .= masked.(stages.mask, work.arrays.x_trial_variable, a.x_full_free)
    stages.x .= masked.(stages.mask, a.x_full, a.x0)
    for b in stages.active
        get_cb(batch.instances[b]).fixed_handler.hash_x[] = NaN
    end
    fill!(stages.at_iterate, false)
    return
end

# The twin of `eval_f_wrapper` and of `eval_cons_wrapper!` at the trial points: the objectives
# of the batch model in `work.obj`, and the residuals of the constraints of the instances of the
# operation in `c_trial`, with the scaling of the callback, the slacks and the right-hand side.
# The evaluations are counted when the step of an instance is accepted. Returns whether the
# model was evaluated.
function evaluate_trial_points!(batch, stages::BatchStages, work::BatchStepWork)
    cb = get_cb(first(batch.instances))
    a, wa, mask = stages.arrays, work.arrays, stages.mask
    evaluated = @timed_region stages.cnt :eval_function_time @timed_region stages.cnt :eval_obj_time begin
        trial_evaluation_point!(cb.fixed_handler, batch, stages, work)
        model_evaluated(batch, stages) do
            Base.invokelatest(NLPModels.obj!, batch.model, stages.x, work.obj)
        end
    end
    evaluated || return false
    evaluated = @timed_region stages.cnt :eval_function_time @timed_region stages.cnt :eval_cons_time begin
        done = model_evaluated(batch, stages) do
            Base.invokelatest(NLPModels.cons!, batch.model, stages.x, work.cons)
        end
        done && (a.c_trial .= masked_product.(mask, work.cons, a.con_scale, a.c_trial))
        done
    end
    evaluated || return false
    isempty(wa.c_trial_ineq) || (wa.c_trial_ineq .= masked_difference.(mask, wa.c_trial_ineq, wa.x_trial_slack, wa.c_trial_ineq))
    a.c_trial .= masked_difference.(mask, a.c_trial, wa.rhs, a.c_trial)
    return true
end

# The objective of `eval_f_wrapper` from the objective `f` of the model: the scaling of the
# callback, then the sense of the objective.
function callback_objective(solver::AbstractMadNLPSolver{T}, f) where {T}
    sense = NLPModels.get_minimize(get_nlp(solver)) ? one(T) : -one(T)
    return sense * (f * get_cb(solver).obj_scale[])
end

# The measures of the trial points of the instances of the operation, in their line searches:
# the objective, theta and varphi. The objectives of the model (column 1 of `R`), the 1-norms of
# the constraints and the barrier terms of the lower and of the upper bounds are reduced for
# all instances and read once.
function trial_measures!(R::AbstractMatrix{T}, batch, stages::BatchStages, work::BatchStepWork) where {T}
    a, wa, RH, mu = stages.arrays, work.arrays, work.reductions_host, scalar_row(stages, 3)
    nbatch = size(R, 1)
    copyto!(R, 1, work.obj, 1, nbatch)
    reduce_columns!(R, 2, +, zero(T), abs, a.c_trial)
    reduce_columns!(R, 3, +, zero(T), _get_varphi, wa.x_trial_lr, a.xl_r, mu)
    reduce_columns!(R, 4, +, zero(T), _get_varphi, a.xu_r, wa.x_trial_ur, mu)
    copyto!(RH, 1, R, 1, 4 * nbatch)
    for b in stages.active
        search = work.searches[b]
        search.obj_trial = callback_objective(batch.instances[b], RH[b, 1])
        search.theta_trial = RH[b, 2]
        search.varphi_trial = search.obj_trial + RH[b, 3] + RH[b, 4]
    end
    return
end
# On `Array`s: the calls of filter_line_search! on the vectors of each instance.
function trial_measures!(R::Matrix, batch, stages::BatchStages, work::BatchStepWork)
    for b in stages.active
        solver, search = batch.instances[b], work.searches[b]
        search.obj_trial = callback_objective(solver, work.obj[b])
        search.theta_trial = get_theta(get_c_trial(solver))
        search.varphi_trial = get_varphi(
            search.obj_trial, get_x_trial_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_trial_ur(solver), get_mu(solver),
        )
    end
    return
end

# The part of an iteration of the loop of `filter_line_search!` that follows the measures of
# the trial point, for one instance: `:accepted`, `:searching` (the next trial step is set), or
# the reason for which the instance leaves the batched line search, where the line search of one
# instance takes a branch that is not batched.
function trial_decision!(R::AbstractMatrix, search::LineSearchState{T}, solver::AbstractMadNLPSolver{T}) where {T}
    opt = get_opt(solver)
    theta, theta_trial, varphi, varphi_trial = search.theta, search.theta_trial, search.varphi, search.varphi_trial
    search.armijo = is_armijo(varphi_trial, varphi, opt.eta_phi, search.alpha, search.varphi_d)
    (isfinite(theta_trial) && isfinite(varphi_trial)) || return :non_finite
    search.ftype = get_ftype(
        get_filter(solver), theta, theta_trial, varphi, varphi_trial, search.switching, search.armijo,
        get_theta_min(solver), opt.obj_max_inc, opt.gamma_theta, opt.gamma_phi, has_constraints(solver),
    )
    search.ftype in ("f", "h") && return :accepted
    search.l == 1 && theta_trial >= theta && return :second_order
    search.alpha = search.alpha / 2
    search.l += 1
    search.alpha < search.alpha_min && return :restoration
    search.alpha * direction_norm(R, search, solver) < eps(T) * 10 && return :small_direction
    return :searching
end

# The end of `filter_line_search!` for an instance whose trial point is accepted: the scalars
# of the line search in the solver, its evaluations counted, the heuristics of the filter and
# its augmentation.
function accept_step!(search::LineSearchState, solver::AbstractMadNLPSolver)
    opt, cnt = get_opt(solver), get_cnt(solver)
    theta_trial, varphi_trial = search.theta_trial, search.varphi_trial
    set_alpha_z!(solver, search.alpha_z)
    cnt.l = search.l
    set_alpha!(solver, search.alpha)
    set_obj_val_trial!(solver, search.obj_trial)
    set_ftype!(solver, search.ftype)
    cnt.obj_cnt += search.l
    cnt.con_cnt += search.l
    # this implements the heuristics in Section 3.2 of Ipopt paper.
    # Case I is only implemented
    if search.l > 1
        if (cnt.unsuccessful_iterate += 1) >= 4
            if get_theta_max(solver) / 10 > theta_trial
                set_theta_max!(solver, get_theta_max(solver) / 10)
                empty!(get_filter(solver))
                push!(get_filter(solver), (get_theta_max(solver), -Inf))
            end
            cnt.unsuccessful_iterate = 0
        end
    else
        cnt.unsuccessful_iterate = 0
    end
    if !search.switching || !search.armijo
        augment_filter!(get_filter(solver), theta_trial, varphi_trial, opt.gamma_theta, opt.gamma_phi)
    end
    return
end

# The twin of `reset_slacks!` for the instances `resetting`, whose step is accepted: the largest
# violations of the equality rows and of the bounds of the slacks, read once, then the shift of
# the slacks of the instances whose constraints hold to the tolerance.
function batched_reset_slacks!(batch, stages::BatchStages{T}, work::BatchStepWork, resetting::Vector{Int}) where {T}
    instances = batch.instances
    activate_set!(stages, resetting)
    a, wa, mask, R, RH, S = stages.arrays, work.arrays, stages.mask, work.reductions, work.reductions_host, stages.scalars_host
    wa.w1 .= masked.(mask, a.c_trial, wa.w1)
    isempty(wa.w1_ineq) || (wa.w1_ineq .= masked.(mask, zero(T), wa.w1_ineq))
    reduce_columns!(R, 1, max, zero(T), abs, wa.w1)
    reduce_columns!(R, 2, max, zero(T), slack_violation, wa.c_trial_ineq, wa.x_trial_slack, a.xl_slack, a.xu_slack)
    copyto!(RH, 1, R, 1, 2 * size(R, 1))
    isempty(wa.w1_ineq) && return
    # how far each instance goes: 0, the equality rows do not hold; 1, the inequality rows do
    # not; 2, the slacks are reset
    proceeds = false
    for b in resetting
        tol = get_opt(instances[b]).slack_reset_tol
        level = RH[b, 1] > tol ? 0 : RH[b, 2] > tol ? 1 : 2
        S[4, b] = level
        proceeds |= level > 0
    end
    proceeds || return
    copyto!(stages.scalars, S)
    level = scalar_row(stages, 4)
    wa.w1_ineq .= reset_scratch.(mask, level, wa.c_trial_ineq, wa.x_trial_slack, a.xl_slack, a.xu_slack, wa.w1_ineq)
    wa.x_trial_slack .= reset_slack.(mask, level, wa.x_trial_slack, wa.w1_ineq)
    wa.c_trial_ineq .= reset_residual.(mask, level, wa.c_trial_ineq, wa.w1_ineq)
    return
end
