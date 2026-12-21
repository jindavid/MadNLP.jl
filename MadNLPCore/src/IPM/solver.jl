"""
    madnlp(model::AbstractNLPModel; options...)

Build a [`MadNLPSolver`](@ref) and solve it using
the interior-point method. Return the solution
as a [`MadNLPExecutionStats`](@ref).

The model is wrapped in a `MadNLP.ModelBarrier`, so the solver code compiled for one
model is reused for any other model with the same element and vector types. Pass
`specialize_model = true` to compile the solver for the concrete model type instead
(needed for `juliac --trim`, which requires static dispatch).

"""
function madnlp(@nospecialize(model::AbstractNLPModel); specialize_model::Bool = false, kwargs...)
    # By default the model is wrapped in a ModelBarrier, so the solver's type does not
    # depend on the model type and its compiled code is shared across models. The
    # specialized path goes through invokelatest so that the default path never compiles
    # a solver for the concrete model type.
    specialize_model && return Base.invokelatest(_madnlp, model; kwargs...)
    # The barrier's element and vector types are not known here, so call through
    # invokelatest: this method then has no backedges to invalidate, and the call runs
    # the `_madnlp` compiled for the concrete barrier type.
    return Base.invokelatest(_madnlp, ModelBarrier(model); kwargs...)
end

"""
    madnlp(models::AbstractVector{<:AbstractNLPModel}; options...)

Solve the models `models` as one batch, a [`MadNLPSolver`](@ref) of the instances `models`,
with the options `options` for all of them. Return a vector of
[`MadNLPExecutionStats`](@ref), the result of each model. On the CPU the iterations and the
result of each model are those of `madnlp(models[b]; options...)`; the counters of a result
count the evaluations, factorizations and backsolves of its instance, but keep no times.

The models must have one structure: the same numbers of variables and constraints, the same
sparsity patterns of the Jacobian and of the Hessian, the same sense of optimization, and bounds
of the same classes (the same variables and constraints have finite lower and upper bounds, and
the same ones are fixed or equalities). Their data (starting points, bounds, the values of their
functions) may differ. As with one model, each model is wrapped in a `MadNLP.ModelBarrier`,
unless `specialize_model = true`.
"""
function madnlp(@nospecialize(models::AbstractVector{<:AbstractNLPModel}); specialize_model::Bool = false, kwargs...)
    batch = BatchedModels(specialize_model ? models : map(ModelBarrier, models))
    return Base.invokelatest(_madnlp, batch; kwargs...)
end

"""
    madnlp(nlp::NLPModels.AbstractBatchNLPModel; options...)

Solve the instances of the batch model `nlp` (the batch API of NLPModels) as one batch, as
`madnlp(models)` does: each evaluation evaluates all instances in one call of the batch API.
Return a vector of [`MadNLPExecutionStats`](@ref), the result of each instance. As with one
model, the model is wrapped in a `MadNLP.BatchModelBarrier`, unless `specialize_model = true`.
"""
function madnlp(@nospecialize(nlp::NLPModels.AbstractBatchNLPModel); specialize_model::Bool = false, kwargs...)
    return Base.invokelatest(_madnlp, specialize_model ? nlp : BatchModelBarrier(nlp); kwargs...)
end

function _madnlp(nlp::Union{AbstractNLPModel, NLPModels.AbstractBatchNLPModel}; kwargs...)
    solver = MadNLPSolver(nlp; kwargs...)
    # The solver type depends on runtime options, so it is not inferred here. A direct
    # call would make inference compile solve! for the abstract MadNLPSolver type, and
    # loading any package that adds methods reached from it would invalidate madnlp.
    # invokelatest is opaque to inference; solve! is compiled for the concrete type.
    return Base.invokelatest(solve!, solver)
end

function initialize!(solver::AbstractMadNLPSolver{T}) where T

    nlp = get_nlp(solver)
    opt = get_opt(solver)
    # an instance whose first evaluation fails leaves the mask (fail!)
    M = copy!(solver._masks.init, allcolumns(solver))

    # Initializing variables
    @trace(get_logger(solver),"Initializing variables.")
    initialize!(
        get_cb(solver),
        get_x(solver),
        get_xl(solver),
        get_xu(solver),
        get_y(solver),
        get_rhs(solver),
        get_ind_ineq(solver),
        M;
        tol = opt.bound_relax_factor,
        bound_push = opt.bound_push,
        bound_fac = opt.bound_fac,
    )
    foreach_column(fill!, M, get_jacl(solver), zero(T))
    foreach_column(fill!, M, get_zl_r(solver), T(opt.bound_mult_init_val))
    foreach_column(fill!, M, get_zu_r(solver), T(opt.bound_mult_init_val))

    # Initializing scaling factors
    if opt.nlp_scaling
        set_scaling!(
            get_cb(solver),
            get_x(solver),
            get_xl(solver),
            get_xu(solver),
            get_y(solver),
            get_rhs(solver),
            get_ind_ineq(solver),
            opt.nlp_scaling_max_gradient,
            M,
        )
    end

    # Initializing KKT system
    foreach_column(initialize!, M, get_kkt(solver))

    # Initializing jacobian and gradient
    eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver), M)
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver), M)


    @trace(get_logger(solver),"Initializing constraint duals.")
    if !get_opt(solver).dual_initialized
        initialize_dual(solver, opt.dual_initialization_method, M)
    end

    # Initializing
    eval_f_wrapper!(solver, solver.obj_val, get_x(solver), M)
    eval_cons_wrapper!(solver, get_c(solver), get_x(solver), M)
    eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver), M)

    theta = colmap!(solver._work.theta, get_theta, M, get_c(solver))
    for b in M
        solver.theta_max[b] = T(1.0e4) * max(one(T), theta[b])
        solver.theta_min[b] = T(1.0e-4) * max(one(T), theta[b])
        solver.mu[b] = get_opt(solver).barrier.mu_init
        solver.tau[b] = max(get_opt(solver).tau_min, one(T) - get_opt(solver).barrier.mu_init)
        push!(solver.filter[b], (solver.theta_max[b], -T(Inf)))
        solver.status[b] = REGULAR
    end
    return
end

abstract type DualInitializeOptions end
struct DualInitializeSetZero <: DualInitializeOptions end
struct DualInitializeLeastSquares <: DualInitializeOptions end

function initialize_dual(solver::AbstractMadNLPSolver{T}, ::Type{DualInitializeSetZero}, M) where {T}
    return foreach_column(fill!, M, get_y(solver), zero(T))
end
function initialize_dual(solver::AbstractMadNLPSolver{T}, ::Type{DualInitializeLeastSquares}, M) where {T}
    set_initial_rhs!(solver, get_kkt(solver), M)
    factorize_wrapper!(solver, M)
    is_solved = solve_refine_wrapper!(
        get_d(solver), solver, get_p(solver), get__w4(solver), M
    )
    return set_multipliers!(solver, is_solved, M)
end

# The multipliers of the equality constraints from the least-squares estimate in `d`, or zero
# where the estimate is not finite, is too large, or its solve failed (`is_solved`).
function set_multipliers!(solver::AbstractMadNLPSolver{T}, is_solved, M) where {T}
    ny = colmap!(solver._work.norm, norm, M, dual(get_d(solver)), T(Inf))
    zero_y = solver._work.flag
    for b in M
        zero_y[b] = !is_solved[b] || !isfinite(ny[b]) || ny[b] > get_opt(solver).constr_mult_init_max
    end
    foreach_column(fill!, mask!(b -> zero_y[b], solver._masks.sub, M), get_y(solver), zero(T))
    foreach_column(copyto!, mask!(b -> !zero_y[b], solver._masks.sub, M), get_y(solver), dual(get_d(solver)))
    return
end

function reinitialize!(solver::AbstractMadNLPSolver{T}) where T
    M = copy!(solver._masks.init, allcolumns(solver))
    foreach_column(M, variable(get_x(solver)), get_cb(solver)) do x, cb
        x .= get_x0(cb.nlp)
    end

    eval_f_wrapper!(solver, solver.obj_val, get_x(solver), M)
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver), M)
    eval_cons_wrapper!(solver, get_c(solver), get_x(solver), M)
    eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver), M)
    eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver), M)

    theta = colmap!(solver._work.theta, get_theta, M, get_c(solver))
    RR = get_RR(solver)
    for b in M
        solver.theta_max[b] = T(1.0e4) * max(one(T), theta[b])
        solver.theta_min[b] = T(1.0e-4) * max(one(T), theta[b])
        solver.mu[b] = get_opt(solver).barrier.mu_init
        solver.tau[b] = max(get_opt(solver).tau_min, one(T) - get_opt(solver).barrier.mu_init)
        empty!(solver.filter[b])
        RR.n_feasible_returns[b] = 0
        RR.n_rescues[b] = 0
        RR.infeasible_seen[b] = false
        solver.icnt[b].tiny_step = false
        # an earlier solve may have stopped inside a restoration phase
        solver.resto_phase[b] = REGULAR
        push!(solver.filter[b], (solver.theta_max[b], -T(Inf)))
    end

    return
end

# major loops ---------------------------------------------------------
"""
    solve!(
        solver::AbstractMadNLPSolver,
        stats::MadNLPExecutionStats;
        kwargs...
    )

Solve the problem formulated inside `solver`. Return the solution
in `stats` by modifying inplace the values. The options are specified in `kwargs`.

The solver of a batch of models (`MadNLPSolver(models)`) returns, and takes as `stats`, a
vector of `MadNLPExecutionStats`, the result of each instance.
"""
solve!(solver::AbstractMadNLPSolver; kwargs...) = solve!(solver, execution_stats(solver, get_nlp(solver)); kwargs...)
function solve!(solver::AbstractMadNLPSolver, stats::Union{MadNLPExecutionStats, AbstractVector{<:MadNLPExecutionStats}}; kwargs...)
    if !isempty(kwargs)
        @warn(get_logger(solver),"The options set during resolve may not have an effect")
        set_options!(get_opt(solver), kwargs)
    end

    # If the problem has no free variable, do nothing
    if get_n(solver) == 0
        update_stats!(stats, solver)
        return stats
    end

    _reset_regions!(get_cnt(solver))
    sweeps = 0
    try
        if all(==(INITIAL), solver.status)
            @notice(get_logger(solver),"This is $(introduce()), running with $(introduce(get_kkt(solver).linear_solver))\n")
            nbatch(solver) > 1 && @notice(get_logger(solver), @sprintf("Number of instances in the batch.....................: %8i", nbatch(solver)))
            print_init(instance(solver))
            @phase_region get_cnt(solver) :initialize_time initialize!(solver)
        else # resolving the problem
            fill!(solver.status, REGULAR)
            reinitialize!(solver)
        end

        while any(>=(REGULAR), solver.status)
            print_sweep(solver, sweeps; header = true)
            sweep!(solver)
            print_sweep(solver, sweeps)
            sweeps += 1
        end
    catch e
        # An exception out of the iteration ends every instance still running. (In a batch of
        # several instances, an exception of the model or of the linear solver of an instance
        # ends only that instance: fail!.)
        status = exception_status(e)
        for b in allcolumns(solver)
            (solver.status[b] >= REGULAR || solver.status[b] == INITIAL) && (solver.status[b] = status)
        end
        get_opt(solver).rethrow_error && !(e isa InvalidNumberException || e isa NotEnoughDegreesOfFreedomException) && rethrow(e)
    finally
        timer_flush!(get_cnt(solver).timer, get_cnt(solver))
        get_cnt(solver).total_time = _now() - get_cnt(solver).start_time
        if nbatch(solver) == 1
            s = instance(solver)
            if !(get_status(s) < SOLVE_SUCCEEDED)
                print_summary(s)
            end
            @notice(get_logger(solver), "$(Base.text_colors[color_status(get_status(s))])EXIT: $(get_status_output(get_status(s), get_opt(solver)))$(Base.text_colors[:normal])")
        else
            print_batch_summary(solver, sweeps)
        end
        get_opt(solver).disable_garbage_collector &&
            (GC.enable(true); @warn(get_logger(solver),"Julia garbage collector is turned back on"))
        finalize(get_logger(solver))

        update_stats!(stats, solver)
    end


    return stats
end

# The statistics of a solve: of the solver of one model, those of its instance; of the solver of
# a batch of models, those of each instance.
execution_stats(solver, nlp) = MadNLPExecutionStats(instance(solver))
execution_stats(solver, nlp::NLPModels.AbstractBatchNLPModel) = [MadNLPExecutionStats(instance(solver, b)) for b in allcolumns(solver)]
update_stats!(stats::MadNLPExecutionStats, solver) = update!(stats, instance(solver))
function update_stats!(stats::AbstractVector{<:MadNLPExecutionStats}, solver)
    together = MadCore.updates_z_together(get_cb(solver))
    for b in allcolumns(solver)
        update!(stats[b], instance(solver, b); fixed_multipliers = !together)
    end
    together && MadCore.update_z_together!(get_cb(solver), stats)
    return stats
end

# The status of an instance whose solve ends with the exception `e`
function exception_status(e)
    if e isa InvalidNumberException
        return e.callback == :obj ? INVALID_NUMBER_OBJECTIVE :
            e.callback == :grad ? INVALID_NUMBER_GRADIENT :
            e.callback == :cons ? INVALID_NUMBER_CONSTRAINTS :
            e.callback == :jac ? INVALID_NUMBER_JACOBIAN :
            e.callback == :hess ? INVALID_NUMBER_HESSIAN_LAGRANGIAN : INVALID_NUMBER_DETECTED
    elseif e isa NotEnoughDegreesOfFreedomException
        return NOT_ENOUGH_DEGREES_OF_FREEDOM
    elseif e isa LinearSolverException
        return ERROR_IN_STEP_COMPUTATION
    elseif e isa InterruptException
        return USER_REQUESTED_STOP
    end
    return INTERNAL_ERROR
end

# Instance `b` fails with the exception `e` (an invalid number at its first point; in a batch of
# several instances, an exception of its model or of its linear solver): its status is that of
# the exception, and it leaves the sweep. Its iterate and values stay as the failure left them.
function fail!(solver::MadNLPSolver, b, e::Exception)
    solver.status[b] = exception_status(e)
    solver.rescue[b] = false
    leave!(solver, b)
    e isa InvalidNumberException ||
        @warn(get_logger(solver), "Instance $b of the batch ends with an exception: $(sprint(showerror, e))")
    return
end
fail!(v::InstanceView, b, e::Exception) = fail!(getfield(v, :solver), getfield(v, :b), e)

# Instance `b` leaves the iteration of the sweep: the masks of the later steps drop it.
function leave!(solver::AbstractMadNLPSolver, b)
    solver.ended[b] = true
    masks = values(solver._masks)
    ntuple(i -> drop!(masks[i], b), Val(length(masks)))
    return
end

color_status(status::Status) =
    status <= SOLVE_SUCCEEDED ? :green :
    status <= SOLVED_TO_ACCEPTABLE_LEVEL ? :blue : :red


# One sweep of the solve loop: an iteration of the regular phase, in four stages, or an
# iteration of the soft or of the robust restoration phase, then the feasibility rescue of a
# regular or a robust phase that failed in this sweep. A stage that returns a status, and an
# iteration of a restoration phase, end the iteration of the sweep (`ended`): the later steps skip
# it, so that a phase entered in a sweep starts in the next one.
function sweep!(solver::AbstractMadNLPSolver)
    fill!(solver.ended, false)
    regular_stage!(evaluate_stage!, solver)
    regular_stage!(direction_stage!, solver)
    regular_stage!(step_stage!, solver)
    regular_stage!(update_stage!, solver)
    restore_step!(solver)
    robust_step!(solver)
    rescue_step!(solver)
    return
end

# Run the stage `stage!` of an iteration of the regular phase on the instances whose iteration
# goes on (the mask R). The stage ends the iteration of an instance with a status
# (`end_regular!`), which leaves the regular phase unless it is REGULAR (the second chance of the
# line search, which starts a new iteration).
function regular_stage!(stage!::F, solver::AbstractMadNLPSolver) where {F}
    R = empty!(solver._masks.regular)
    for b in allcolumns(solver)
        solver.status[b] == REGULAR && !solver.ended[b] && push!(R, b)
    end
    any(R) && stage!(solver, R)
    return
end

# Instance `b` ends its iteration of the regular phase with `status`. A failed regular phase gets
# the rescue from where it stopped.
function end_regular!(solver::AbstractMadNLPSolver, b, status::Status)
    leave!(solver, b)
    solver.status[b] = status
    if status in (SEARCH_DIRECTION_BECOMES_TOO_SMALL, DIVERGING_ITERATES) && get_opt(solver).feasibility_fallback
        solver.rescue[b] = true
        solver._work.rescue_entry[b] = false
        solver._work.rescue_status[b] = status
    end
    return
end

# The feasibility rescues of the regular and the robust phases that failed in this sweep, together;
# then the verdict on a failed robust phase.
function rescue_step!(solver::AbstractMadNLPSolver)
    F = empty!(solver._masks.rescue)
    entry = solver._work.rescue_entry
    for b in allcolumns(solver)
        if solver.rescue[b]
            solver.rescue[b] = false
            entry[b] || (solver.icnt[b].restoration_cnt += 1)
            push!(F, b)
        else
            entry[b] = false
        end
    end
    any(F) || return
    @phase_region get_cnt(solver) :restoration_time feasibility_rescue!(solver, F)
    RR = get_RR(solver)
    for b in allcolumns(solver)
        entry[b] || continue
        entry[b] = false
        solver.status[b] = restoration_verdict(RR, b, solver.status[b])
    end
    return
end

# An iteration of the soft restoration phase, after the start of the phase in its first one.
function restore_step!(solver::AbstractMadNLPSolver)
    S = empty!(solver._masks.restore)
    for b in allcolumns(solver)
        solver.status[b] == RESTORE && !solver.ended[b] && push!(S, b)
    end
    any(S) || return
    @phase_region get_cnt(solver) :restoration_time begin
        start = empty!(solver._masks.start)
        for b in S
            solver.ended[b] = true
            if solver.resto_phase[b] != RESTORE
                solver.icnt[b].restoration_cnt += 1
                push!(start, b)
            end
        end
        start_restore!(solver, start)
        for b in start
            solver.resto_phase[b] = RESTORE
        end
        restore_iteration!(solver, S)
    end
    return
end

# Instance `b` ends its restoration phase with `status`.
function end_phase!(solver::AbstractMadNLPSolver, b, status::Status)
    leave!(solver, b)
    solver.resto_phase[b] = REGULAR
    solver.status[b] = status
    return
end

# An iteration of the robust restoration phase, after the start of the phase in its first one,
# and with the end of the phase in its last one.
function robust_step!(solver::AbstractMadNLPSolver)
    U = empty!(solver._masks.robust)
    for b in allcolumns(solver)
        solver.status[b] == ROBUST && !solver.ended[b] && push!(U, b)
    end
    any(U) || return
    @phase_region get_cnt(solver) :restoration_time begin
        start = empty!(solver._masks.start)
        for b in U
            solver.ended[b] = true
            if solver.resto_phase[b] != ROBUST
                solver.icnt[b].restoration_cnt += 1
                push!(start, b)
            end
        end
        start_robust!(solver, start)
        for b in start
            solver.resto_phase[b] = ROBUST
        end
        robust_iteration!(solver, U)
    end
    return
end

# The stages of an iteration of the regular phase, on the instances of the mask `R`. A stage ends
# the iteration of an instance with the status that ends it (`end_regular!`).

# The derivatives at the iterate and the termination tests.
function evaluate_stage!(solver::AbstractMadNLPSolver, R)
    sub = solver._masks.sub
    if !get_opt(solver).jacobian_constant
        eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver), mask!(b -> solver.icnt[b].k != 0, sub, R))
    end

    @phase_region get_cnt(solver) :convergence_time _check_convergence!(solver, R)

    # evaluate Hessian
    if !get_opt(solver).hessian_constant
        eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver), mask!(b -> solver.icnt[b].k != 0, sub, R))
    end
    return
end

# The barrier parameter and the Newton direction: the KKT system factorized with the inertia
# correction, and solved.
function direction_stage!(solver::AbstractMadNLPSolver{T}, R) where {T}
    cnt = get_cnt(solver)
    # the scaling of the termination tests, from the multipliers that evaluate_stage! used
    sc = colmap!(solver._work.sc, get_sc, R, get_zl_r(solver), get_zu_r(solver), T(get_opt(solver).s_max))
    @phase_region cnt :barrier_time _update_barrier_parameter!(solver, sc, R)

    # factorize the KKT system and solve Newton step
    @trace(get_logger(solver), "Computing the Newton step.")
    @phase_region cnt :step_setup_time begin
        set_aug_diagonal!(get_kkt(solver), solver, R)
        set_aug_rhs!(solver, get_kkt(solver), get_c(solver), solver.mu, R)
        foreach_column(dual_inf_perturbation!, R, primal(get_p(solver)), get_ind_llb(solver), get_ind_uub(solver), solver.mu, get_opt(solver).kappa_d)
    end
    corrected = @phase_region cnt :inertia_time inertia_correction!(get_inertia_corrector(solver), solver, R)
    for b in R
        corrected[b] || end_regular!(solver, b, ROBUST)
    end
    return
end

# The line search along the direction.
function step_stage!(solver::AbstractMadNLPSolver, R)
    @phase_region get_cnt(solver) :line_search_time _line_search_step!(solver, R)
    status = solver._work.status
    for b in R
        status[b] == LINESEARCH_SUCCEEDED || end_regular!(solver, b, status[b])
    end
    return
end

# The accepted step: the next iterate.
function update_stage!(solver::AbstractMadNLPSolver, R)
    @phase_region get_cnt(solver) :update_time _update_iterate!(solver, R)

    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver), R)

    wd = watchdog_state(solver)
    for b in R
        cnt = solver.icnt[b]
        # count consecutive shortened steps outside a watchdog
        if get_opt(solver).watchdog && wd !== nothing && !wd.in_watchdog[b]
            wd.shortened_iter[b] = cnt.l == 1 ? 0 : wd.shortened_iter[b] + 1
        end
        cnt.k += 1
    end
    @trace(get_logger(solver), "Proceeding to the next interior point iteration.")
    return
end

# The parts of the stages, each timed in its own field of the counters.

# residuals, printing and termination tests; a status to stop with, or nothing
function _check_convergence!(solver::AbstractMadNLPSolver{T}, R) where {T}
    w = solver._work
    opt = get_opt(solver)
    jtprod!(get_jacl(solver), get_kkt(solver), get_y(solver), R)
    inf_pr_orig_entries!(solver, R)
    colmaps!(
        R,
        (w.sd, get_sd, get_y(solver), get_zl_r(solver), get_zu_r(solver), T(opt.s_max)),
        (w.sc, get_sc, get_zl_r(solver), get_zu_r(solver), T(opt.s_max)),
        (solver.inf_pr, get_inf_pr, get_c(solver)),
        (solver.inf_du, get_inf_du, full(get_f(solver)), full(get_zl(solver)), full(get_zu(solver)), get_jacl(solver), w.sd),
        (solver.inf_compl, get_inf_compl, get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_xu_r(solver), get_x_ur(solver), get_zu_r(solver), zero(T), w.sc),
        # the measure of the convergence test, and the norm of the divergence test
        (w.inf_pr_orig, norm, _inf_pr_orig_buffer(solver), Inf),
        (w.norm, norm, variable(get_x(solver)), Inf),
    )

    print_iter(solver, R)

    # evaluate termination criteria
    @trace(get_logger(solver), "Evaluating termination criteria.")
    for b in R
        !(get_intermediate_callback(solver)(instance(solver, b), UserCallbackRegular())::Bool) && end_regular!(solver, b, USER_REQUESTED_STOP)
    end
    # The convergence test uses the measure inf_pr_orig in place of the slack residual; the filter
    # and the barrier sub-problem keep the slack residual.
    for b in R
        cnt = solver.icnt[b]
        inf_total = max(w.inf_pr_orig[b], solver.inf_du[b], solver.inf_compl[b])
        if inf_total <= opt.tol
            end_regular!(solver, b, SOLVE_SUCCEEDED)
        elseif inf_total <= opt.acceptable_tol
            cnt.acceptable_cnt < opt.acceptable_iter ?
                cnt.acceptable_cnt += 1 : end_regular!(solver, b, SOLVED_TO_ACCEPTABLE_LEVEL)
        else
            cnt.acceptable_cnt = 0
        end
    end
    # As in Ipopt, the iterates diverge when the primal variables grow past the tolerance.
    # A watchdog trial step may blow up the iterate before the rollback, so the test waits
    # until the watchdog ends.
    for b in R
        !watchdog_active(solver, b) && w.norm[b] > opt.diverging_iterates_tol && end_regular!(solver, b, DIVERGING_ITERATES)
    end
    for b in R
        if solver.icnt[b].k >= opt.max_iter
            end_regular!(solver, b, MAXIMUM_ITERATIONS_EXCEEDED)
        elseif _now() - get_cnt(solver).start_time >= opt.max_wall_time
            end_regular!(solver, b, MAXIMUM_WALLTIME_EXCEEDED)
        end
    end
    return
end

function _update_barrier_parameter!(solver::AbstractMadNLPSolver{T}, sc, R) where {T}
    @trace(get_logger(solver), "Updating the barrier parameter.")
    mu_prev = solver._work.mu_prev
    for b in R
        mu_prev[b] = solver.mu[b]
    end
    update_barrier!(get_opt(solver).barrier, solver, sc, R)
    for b in R
        # The tiny-step flag is about the last step only: clear it whichever barrier rule ran.
        solver.icnt[b].tiny_step = false
        # A change of the barrier parameter keeps a watchdog going, with the reference values
        # re-evaluated at the new μ: the barrier objective and its directional derivative are
        # affine in μ. This deviates from Ipopt, which resets the watchdog here. A later rollback
        # restores the direction computed for the old μ, which need not be a descent direction
        # for the new barrier objective; the filter and θ tests still guard acceptance.
        if watchdog_active(solver, b) && solver.mu[b] != mu_prev[b]
            update_watchdog_reference!(watchdog_state(solver), b, solver.mu[b])
        end
    end
    return
end

# the watchdog, the filter line search and the slack reset; the line search status
function _line_search_step!(solver::AbstractMadNLPSolver{T}, R) where {T}
    opt = get_opt(solver)
    status = solver._work.status
    # After watchdog_shortened_iter_trigger consecutive shortened steps, the watchdog saves the
    # iterate and takes up to watchdog_trial_iter_max full steps, as in Ipopt.
    if opt.watchdog && hasfield(typeof(solver), :watchdog)
        wd = get_watchdog(solver)
        isempty(wd.d_ref) && size_watchdog!(wd, solver)
        W = mask!(solver._masks.watchdog, R) do b
            !wd.in_watchdog[b] && wd.shortened_iter[b] >= opt.watchdog_shortened_iter_trigger
        end
        save_watchdog_iterate!(solver, wd, W)
        for b in W
            wd.in_watchdog[b] = true
            wd.trial_iter[b] = 0
            wd.shortened_iter[b] = 0
        end
    end

    @trace(get_logger(solver), "Backtracking line search initiated.")
    filter_line_search!(solver, copy!(solver._masks.line_search, R))
    # the instances that roll back to the watchdog's reference and take the usual line search there
    W = empty!(solver._masks.watchdog)
    for b in R
        watchdog_active(solver, b) || continue
        state = watchdog_state(solver)
        if status[b] == LINESEARCH_SUCCEEDED && solver.ftype[b] != "w"
            # a step accepted relative to the reference ends the watchdog
            state.in_watchdog[b] = false
        elseif status[b] == LINESEARCH_SUCCEEDED
            # a tentative full step, not acceptable relative to the reference
            state.trial_iter[b] += 1
            # no progress: roll back. A second-order correction there solves with the KKT system
            # factorized at the tentative point; the filter still vets any step it produces.
            state.trial_iter[b] > opt.watchdog_trial_iter_max && push!(W, b)
        else
            # the watchdog failed: roll back
            push!(W, b)
        end
    end
    if any(W)
        state = watchdog_state(solver)
        restore_watchdog_iterate!(solver, state, W)
        for b in W
            state.in_watchdog[b] = false
        end
        filter_line_search!(solver, copy!(solver._masks.line_search, W))
    end
    # After the line search: the filter holds the trial point before the reset, which only
    # makes it more permissive.
    opt.slack_reset && reset_slacks!(solver, mask!(b -> status[b] == LINESEARCH_SUCCEEDED, solver._masks.sub, R))
    return
end

function _update_iterate!(solver::AbstractMadNLPSolver{T}, M) where {T}
    @trace(get_logger(solver), "Updating primal-dual variables.")
    foreach_column(copyto!, M, full(get_x(solver)), full(get_x_trial(solver)))
    foreach_column(copyto!, M, get_c(solver), get_c_trial(solver))
    for b in M
        solver.obj_val[b] = solver.obj_val_trial[b]
    end
    foreach_column(adjust_boundary!, M, get_x_lr(solver), get_xl_r(solver), get_x_ur(solver), get_xu_r(solver), solver.mu)

    foreach_column(axpy!, M, solver.alpha, dual(get_d(solver)), get_y(solver))

    foreach_column(_add_scaled!, M, get_zl_r(solver), solver.alpha_z, dual_lb(get_d(solver)))
    foreach_column(_add_scaled!, M, get_zu_r(solver), solver.alpha_z, dual_ub(get_d(solver)))
    foreach_column(
        reset_bound_dual!,
        M,
        primal(get_zl(solver)),
        primal(get_x(solver)),
        primal(get_xl(solver)),
        solver.mu, get_opt(solver).kappa_sigma,
    )
    foreach_column(
        reset_bound_dual!,
        M,
        primal(get_zu(solver)),
        primal(get_xu(solver)),
        primal(get_x(solver)),
        solver.mu, get_opt(solver).kappa_sigma,
    )
    return
end

# The soft restoration phase of a solver of one instance: its start, then its iterations until
# one ends it. Returns the status that ends the phase: REGULAR, ROBUST (the robust phase
# follows), or a limit or a stop.
function restore!(solver::AbstractMadNLPSolver)
    S = copy!(solver._masks.restore, allcolumns(solver))
    start_restore!(solver, S)
    while any(S)
        restore_iteration!(solver, S)
    end
    return get_status(solver)
end

# The start of the soft restoration phase: the backup of the iterate, and the error there.
function start_restore!(solver::AbstractMadNLPSolver{T}, M) where {T}
    # Backup the previous primal iterate
    foreach_column(copyto!, M, primal(get__w1(solver)), full(get_x(solver)))
    foreach_column(copyto!, M, dual(get__w1(solver)), get_y(solver))
    foreach_column(copyto!, M, dual(get__w2(solver)), get_c(solver))

    colmap!(
        solver.resto_error,
        get_F,
        M,
        get_c(solver),
        primal(get_f(solver)),
        primal(get_zl(solver)),
        primal(get_zu(solver)),
        get_jacl(solver),
        get_x_lr(solver),
        get_xl_r(solver),
        get_zl_r(solver),
        get_xu_r(solver),
        get_x_ur(solver),
        get_zu_r(solver),
        solver.mu,
    )
    for b in M
        solver.del_w[b] = zero(T)
        solver.alpha_z[b] = zero(T)
        solver.ftype[b] = "R"
    end
    return
end

# One iteration of the soft restoration phase of the instances of the mask `S`: the step along
# the last direction, the tests at the new iterate, and the next direction. An instance whose
# phase ends leaves it with its status (`end_phase!`); the error of the phase at the iterate of
# an instance is kept in `resto_error`.
function restore_iteration!(solver::AbstractMadNLPSolver{T}, S) where {T}
    w = solver._work
    opt = get_opt(solver)
    alpha_max, alpha_du = w.alpha_max, w.alpha_du
    colmaps!(
        S,
        (alpha_max, get_alpha_max, primal(get_x(solver)), primal(get_xl(solver)), primal(get_xu(solver)), primal(get_d(solver)), solver.tau),
        (alpha_du, get_alpha_z, get_zl_r(solver), get_zu_r(solver), dual_lb(get_d(solver)), dual_ub(get_d(solver)), solver.tau),
    )
    for b in S
        solver.alpha[b] = min(alpha_max[b], alpha_du[b])
    end

    foreach_column(axpy!, S, solver.alpha, primal(get_d(solver)), full(get_x(solver)))
    foreach_column(axpy!, S, solver.alpha, dual(get_d(solver)), get_y(solver))
    foreach_column(_add_scaled!, S, get_zl_r(solver), solver.alpha, dual_lb(get_d(solver)))
    foreach_column(_add_scaled!, S, get_zu_r(solver), solver.alpha, dual_ub(get_d(solver)))

    eval_cons_wrapper!(solver, get_c(solver), get_x(solver), S)
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver), S)
    eval_f_wrapper!(solver, solver.obj_val, get_x(solver), S)

    !opt.jacobian_constant && eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver), S)
    jtprod!(get_jacl(solver), get_kkt(solver), get_y(solver), S)

    F_trial = colmap!(
        w.resto_error_trial,
        get_F,
        S,
        get_c(solver),
        primal(get_f(solver)),
        primal(get_zl(solver)),
        primal(get_zu(solver)),
        get_jacl(solver),
        get_x_lr(solver),
        get_xl_r(solver),
        get_zl_r(solver),
        get_xu_r(solver),
        get_x_ur(solver),
        get_zu_r(solver),
        solver.mu,
    )
    # a trial point whose error is not finite (an evaluation at it failed) falls back too
    for b in S
        if !(F_trial[b] <= opt.soft_resto_pderror_reduction_factor * solver.resto_error[b])
            copyto!(column(primal(get_x(solver)), b), column(primal(get__w1(solver)), b))
            copyto!(column(get_y(solver), b), column(dual(get__w1(solver)), b))
            copyto!(column(get_c(solver), b), column(dual(get__w2(solver)), b)) # restore the previous primal iterate
            end_phase!(solver, b, ROBUST)
        end
    end

    foreach_column(adjust_boundary!, S, get_x_lr(solver), get_xl_r(solver), get_x_ur(solver), get_xu_r(solver), solver.mu)

    for b in S
        solver.resto_error[b] = F_trial[b]
    end

    theta, varphi = w.theta, w.varphi
    colmaps!(
        S,
        (theta, get_theta, get_c(solver)),
        (varphi, get_varphi, solver.obj_val, get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), solver.mu),
    )

    for b in S
        cnt = solver.icnt[b]
        cnt.k += 1
        if !(get_intermediate_callback(solver)(instance(solver, b), UserCallbackRestore())::Bool)
            end_phase!(solver, b, USER_REQUESTED_STOP)
        elseif is_filter_acceptable(solver.filter[b], theta[b], varphi[b])
            end_phase!(solver, b, REGULAR)
        else
            cnt.t += 1
            if cnt.k >= opt.max_iter
                end_phase!(solver, b, MAXIMUM_ITERATIONS_EXCEEDED)
            elseif _now() - get_cnt(solver).start_time >= opt.max_wall_time
                end_phase!(solver, b, MAXIMUM_WALLTIME_EXCEEDED)
            end
        end
    end


    compl_args = (get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_xu_r(solver), get_x_ur(solver), get_zu_r(solver))
    colmaps!(
        S,
        (w.sd, get_sd, get_y(solver), get_zl_r(solver), get_zu_r(solver), opt.s_max),
        (w.sc, get_sc, get_zl_r(solver), get_zu_r(solver), opt.s_max),
        (solver.inf_pr, get_inf_pr, get_c(solver)),
        (solver.inf_du, get_inf_du, primal(get_f(solver)), primal(get_zl(solver)), primal(get_zu(solver)), get_jacl(solver), w.sd),
        (solver.inf_compl, get_inf_compl, compl_args..., zero(T), w.sc),
        (solver.inf_compl_mu, get_inf_compl, compl_args..., solver.mu, w.sc),
    )
    print_iter(solver, S)

    !opt.hessian_constant && eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver), S)
    set_aug_diagonal!(get_kkt(solver), solver, S)
    set_aug_rhs!(solver, get_kkt(solver), get_c(solver), solver.mu, S)

    foreach_column(dual_inf_perturbation!, S, primal(get_p(solver)), get_ind_llb(solver), get_ind_uub(solver), solver.mu, opt.kappa_d)
    factorize_wrapper!(solver, S)
    # a failed refinement or a non-finite step (a failed Cholesky factorization of a nonconvex
    # problem) goes to the robust restoration phase
    solved = solve_refine_wrapper!(
        get_d(solver), solver, get_p(solver), get__w4(solver), S
    )
    finite = colmap!(w.flag, Base.Fix1(all, isfinite), mask!(b -> solved[b], solver._masks.sub, S), full(get_d(solver)))
    for b in S
        if solved[b] && finite[b]
            solver.ftype[b] = "f"
        else
            end_phase!(solver, b, ROBUST)
        end
    end
    return
end

# Largest number of times one solve returns from a restoration phase that converged at a
# feasible point; after that, such a phase ends the solve as infeasible.
const MAX_FEASIBLE_RETURNS = 5

function return_to_regular!(solver::AbstractMadNLPSolver{T}, M = allcolumns(solver)) where {T}
    @trace(get_logger(solver), "Going back to the regular phase.")
    set_initial_rhs!(solver, get_kkt(solver), M)
    foreach_column(initialize!, M, get_kkt(solver))

    factorize_wrapper!(solver, M)
    is_solved = solve_refine_wrapper!(
        get_d(solver), solver, get_p(solver), get__w4(solver), M
    )
    set_multipliers!(solver, is_solved, M)

    for b in M
        solver.icnt[b].k += 1
        solver.icnt[b].t += 1
    end
    return
end

# The robust restoration phase of a solver of one instance: its start, then its iterations
# until one ends it, then its end (`finish_robust!`). Returns the status with which the solver
# goes on.
function robust!(solver::AbstractMadNLPSolver)
    U = copy!(solver._masks.robust, allcolumns(solver))
    start_robust!(solver, U)
    while any(U)
        robust_iteration!(solver, U)
    end
    rescue_step!(solver)
    return get_status(solver)
end

# The start of the robust restoration phase.
function start_robust!(solver::AbstractMadNLPSolver, M)
    # The watchdog belongs to the regular phase. Restoration entered from a tentative point
    # starts from the reference instead.
    if (wd = watchdog_state(solver)) !== nothing
        restore_watchdog_iterate!(solver, wd, mask!(b -> wd.in_watchdog[b], solver._masks.watchdog, M))
        for b in M
            wd.in_watchdog[b] = false
            wd.shortened_iter[b] = 0
            wd.trial_iter[b] = 0
        end
    end
    initialize_robust_restorer!(solver, M)
    return
end

# The end of the robust restoration phase of instance `b` with `status`: after a failure, the
# feasibility rescue from the point where the phase started, at the end of the sweep
# (`rescue_step!`), and then the verdict on the phase (`restoration_verdict`). Returns whether the
# rescue follows.
function finish_robust!(solver::AbstractMadNLPSolver, b, status::Status)
    get_opt(solver).feasibility_fallback || return false
    status in (RESTORATION_FAILED, SEARCH_DIRECTION_BECOMES_TOO_SMALL, INFEASIBLE_PROBLEM_DETECTED) || return false
    RR::RobustRestorer = get_RR(solver)
    status == INFEASIBLE_PROBLEM_DETECTED && (RR.infeasible_seen[b] = true)
    solver.rescue[b] = true
    solver._work.rescue_entry[b] = true
    solver._work.rescue_status[b] = status
    return true
end

# Instance `b` ends its robust restoration phase with `status`, after its end (`finish_robust!`):
# until its rescue, it keeps the status ROBUST. (Called in many places of an iteration, and run
# once per phase: not inlined.)
@noinline end_robust!(solver::AbstractMadNLPSolver, b, status::Status) =
    end_phase!(solver, b, finish_robust!(solver, b, status) ? ROBUST : status)

# One iteration of the robust restoration phase of the instances of the mask `U`. An instance
# whose phase ends leaves it with its status (`end_robust!`).
function robust_iteration!(solver::AbstractMadNLPSolver{T}, U) where {T}
    RR = get_RR(solver)
    w = solver._work
    opt = get_opt(solver)
    if !opt.jacobian_constant
        eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver), U)
    end
    jtprod!(get_jacl(solver), get_kkt(solver), get_y(solver), U)

    # evaluate termination criteria
    @trace(get_logger(solver), "Evaluating restoration phase termination criteria.")
    compl_args = (get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_xu_r(solver), get_x_ur(solver), get_zu_r(solver))
    colmaps!(
        U,
        (w.sd, get_sd, get_y(solver), get_zl_r(solver), get_zu_r(solver), opt.s_max),
        (w.sc, get_sc, get_zl_r(solver), get_zu_r(solver), opt.s_max),
        (solver.inf_pr, get_inf_pr, get_c(solver)),
        (solver.inf_du, get_inf_du, primal(get_f(solver)), primal(get_zl(solver)), primal(get_zu(solver)), get_jacl(solver), w.sd),
        (solver.inf_compl, get_inf_compl, compl_args..., zero(T), w.sc),
        # Robust restoration phase error
        (RR.inf_pr_R, get_inf_pr_R, get_c(solver), RR.pp, RR.nn),
        (RR.inf_du_R, get_inf_du_R, RR.f_R, get_y(solver), primal(get_zl(solver)), primal(get_zu(solver)), get_jacl(solver), RR.zp, RR.zn, opt.rho, w.sd),
        (RR.inf_compl_R, get_inf_compl_R, compl_args..., RR.pp, RR.zp, RR.nn, RR.zn, zero(T), w.sc),
    )

    print_iter(solver, U; is_resto = true)
    for b in U
        !(get_intermediate_callback(solver)(instance(solver, b), UserCallbackRobust())::Bool) && end_robust!(solver, b, USER_REQUESTED_STOP)
    end

    # the instances that go back to the regular phase
    back = empty!(solver._masks.back)
    for b in U
        if max(RR.inf_pr_R[b], RR.inf_du_R[b], RR.inf_compl_R[b]) <= opt.tol
            # A feasible point is not evidence of infeasibility: the regular phase takes over,
            # with a filter that no longer blocks the point.
            if solver.inf_pr[b] <= opt.tol && RR.n_feasible_returns[b] < MAX_FEASIBLE_RETURNS
                RR.n_feasible_returns[b] += 1
                empty!(solver.filter[b])
                push!(solver.filter[b], (solver.theta_max[b], -T(Inf)))
                push!(back, b)
            else
                end_robust!(solver, b, INFEASIBLE_PROBLEM_DETECTED)
            end
        end
    end
    eval_f_wrapper!(solver, solver.obj_val, get_x(solver), back)
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver), back)
    _return_to_regular!(solver, back)

    for b in U
        cnt = solver.icnt[b]
        if cnt.k >= opt.max_iter
            end_robust!(solver, b, MAXIMUM_ITERATIONS_EXCEEDED)
        elseif _now() - get_cnt(solver).start_time >= opt.max_wall_time
            end_robust!(solver, b, MAXIMUM_WALLTIME_EXCEEDED)
        end
    end

    # update the barrier parameter
    @trace(get_logger(solver), "Updating restoration phase barrier parameter.")
    _update_monotone_RR!(opt.barrier, solver, w.sc, U)

    # compute the Newton step
    if !opt.hessian_constant
        eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver), U; is_resto = true)
    end

    # solve the restoration phase primal-dual system with inertia correction
    @trace(get_logger(solver), "Solving restoration phase primal-dual system.")
    set_aug_RR!(get_kkt(solver), solver, RR, U)
    set_aug_rhs_RR!(solver, get_kkt(solver), RR, opt.rho, U)
    corrected = inertia_correction!(get_inertia_corrector(solver), solver, U)
    for b in U
        corrected[b] || end_robust!(solver, b, RESTORATION_FAILED)
    end
    foreach_column(
        finish_aug_solve_RR!, U,
        RR.dpp, RR.dnn, RR.dzp, RR.dzn, get_y(solver), dual(get_d(solver)),
        RR.pp, RR.nn, RR.zp, RR.zn, RR.mu_R, opt.rho
    )

    # filter start
    @trace(get_logger(solver), "Backtracking line search initiated.")
    filter_line_search_RR!(solver, copy!(solver._masks.line_search, U))
    status = w.status
    for b in U
        status[b] == LINESEARCH_SUCCEEDED || end_robust!(solver, b, status[b])
    end

    @trace(get_logger(solver), "Updating primal-dual variables.")
    foreach_column(copyto!, U, full(get_x(solver)), full(get_x_trial(solver)))
    foreach_column(copyto!, U, get_c(solver), get_c_trial(solver))
    foreach_column(copyto!, U, RR.pp, RR.pp_trial)
    foreach_column(copyto!, U, RR.nn, RR.nn_trial)

    for b in U
        RR.obj_val_R[b] = RR.obj_val_R_trial[b]
    end
    set_f_RR!(solver, RR, U)

    foreach_column(axpy!, U, solver.alpha, dual(get_d(solver)), get_y(solver))
    foreach_column(axpy!, U, solver.alpha_z, RR.dzp, RR.zp)
    foreach_column(axpy!, U, solver.alpha_z, RR.dzn, RR.zn)

    foreach_column(_add_scaled!, U, get_zl_r(solver), solver.alpha_z, dual_lb(get_d(solver)))
    foreach_column(_add_scaled!, U, get_zu_r(solver), solver.alpha_z, dual_ub(get_d(solver)))

    foreach_column(
        reset_bound_dual!,
        U,
        primal(get_zl(solver)),
        primal(get_x(solver)),
        primal(get_xl(solver)),
        RR.mu_R, opt.kappa_sigma,
    )
    foreach_column(
        reset_bound_dual!,
        U,
        primal(get_zu(solver)),
        primal(get_xu(solver)),
        primal(get_x(solver)),
        RR.mu_R, opt.kappa_sigma,
    )
    foreach_column(reset_bound_dual!, U, RR.zp, RR.pp, RR.mu_R, opt.kappa_sigma)
    foreach_column(reset_bound_dual!, U, RR.zn, RR.nn, RR.mu_R, opt.kappa_sigma)

    foreach_column(adjust_boundary!, U, get_x_lr(solver), get_xl_r(solver), get_x_ur(solver), get_xu_r(solver), solver.mu)

    # check if going back to regular phase
    @trace(get_logger(solver), "Checking if going back to regular phase.")
    eval_f_wrapper!(solver, solver.obj_val, get_x(solver), U)
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver), U)
    theta, varphi = w.theta, w.varphi
    colmaps!(
        U,
        (theta, get_theta, get_c(solver)),
        (varphi, get_varphi, solver.obj_val, get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), solver.mu),
    )

    back = mask!(solver._masks.back, U) do b
        is_filter_acceptable(solver.filter[b], theta[b], varphi[b]) &&
            theta[b] <= opt.required_infeasibility_reduction * RR.theta_ref[b]
    end
    _return_to_regular!(solver, back)

    for b in U
        cnt = solver.icnt[b]
        if cnt.k >= opt.max_iter
            end_robust!(solver, b, MAXIMUM_ITERATIONS_EXCEEDED)
        elseif _now() - get_cnt(solver).start_time >= opt.max_wall_time
            end_robust!(solver, b, MAXIMUM_WALLTIME_EXCEEDED)
        else
            @trace(get_logger(solver), "Proceeding to the next restoration phase iteration.")
            cnt.k += 1
            cnt.t += 1
        end
    end
    return
end

# The instances of the mask `back` go back to the regular phase: they end the robust phase.
function _return_to_regular!(solver::AbstractMadNLPSolver, back)
    any(back) || return
    return_to_regular!(solver, back)
    for b in back
        end_robust!(solver, b, REGULAR)
    end
    return
end

# The second-order correction of the instances of the mask `S`, whose full step the line search
# rejected; `soc_accepted[b]` is whether the correction of instance `b` gives its step.
# alpha_max, theta, varphi, theta_trial, varphi_d and switching_condition: the values of the
# line search, per instance
function second_order_correction(
        solver::AbstractMadNLPSolver{T}, S, alpha_max, theta, varphi, theta_trial, varphi_d, switching_condition,
    ) where {T}
    @trace(get_logger(solver),"Second-order correction started.")
    w = solver._work
    opt = get_opt(solver)
    accepted = w.soc_accepted
    # the instances whose correction goes on
    P = copy!(solver._masks.soc_round, S)

    # The correction step is solved into _w1; c_soc lives in _w2, which the solve does not overwrite.
    wx = primal(get__w1(solver))
    c_soc = dual(get__w2(solver))
    foreach_column(copyto!, P, c_soc, get_c_trial(solver))
    foreach_column(axpy!, P, alpha_max, get_c(solver), c_soc)

    for b in P
        accepted[b] = false
        w.theta_soc_old[b] = theta_trial[b]
    end
    for p in 1:opt.max_soc
        any(P) || break
        # compute second order correction
        set_aug_rhs!(solver, get_kkt(solver), c_soc, solver.mu, P)
        foreach_column(
            dual_inf_perturbation!, P,
            primal(get_p(solver)),
            get_ind_llb(solver), get_ind_uub(solver), solver.mu, opt.kappa_d,
        )
        solve_refine_wrapper!(
            get__w1(solver), solver, get_p(solver), get__w4(solver), P
        )
        alpha_soc = colmap!(
            w.alpha_soc,
            get_alpha_max,
            P,
            primal(get_x(solver)),
            primal(get_xl(solver)),
            primal(get_xu(solver)),
            wx, solver.tau
        )

        foreach_column(copyto!, P, primal(get_x_trial(solver)), primal(get_x(solver)))
        foreach_column(axpy!, P, alpha_soc, wx, primal(get_x_trial(solver)))
        eval_cons_wrapper!(solver, get_c_trial(solver), get_x_trial(solver), P)
        eval_f_wrapper!(solver, solver.obj_val_trial, get_x_trial(solver), P)

        theta_soc, varphi_soc = w.theta_soc, w.varphi_soc
        colmaps!(
            P,
            (theta_soc, get_theta, get_c_trial(solver)),
            (varphi_soc, get_varphi, solver.obj_val_trial, get_x_trial_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_trial_ur(solver), solver.mu),
        )

        for b in P
            if !is_filter_acceptable(solver.filter[b], theta_soc[b], varphi_soc[b])
                drop!(P, b)
            elseif theta[b] <= solver.theta_min[b] && switching_condition[b]
                # Case I
                if is_armijo(varphi_soc[b], varphi[b], opt.eta_phi, solver.alpha[b], varphi_d[b])
                    @trace(get_logger(solver), "Step in second order correction accepted by armijo condition.")
                    solver.ftype[b] = "F"
                    solver.alpha[b] = alpha_soc[b]
                    accepted[b] = true
                    drop!(P, b)
                end
            else
                # Case II
                if is_sufficient_progress(theta_soc[b], theta[b], opt.gamma_theta, varphi_soc[b], varphi[b], opt.gamma_phi, has_constraints(solver))
                    @trace(get_logger(solver), "Step in second order correction accepted by sufficient progress.")
                    solver.ftype[b] = "H"
                    solver.alpha[b] = alpha_soc[b]
                    accepted[b] = true
                    drop!(P, b)
                end
            end
            b in P || continue
            if theta_soc[b] > opt.kappa_soc * w.theta_soc_old[b]
                drop!(P, b)
            else
                w.theta_soc_old[b] = theta_soc[b]
            end
        end
        # c_soc <- alpha_soc * c_soc + c(x_soc), as in Ipopt
        foreach_column(_update_c_soc!, P, c_soc, alpha_soc, get_c_trial(solver))
    end
    @trace(get_logger(solver),"Second-order correction terminated.")

    return accepted
end


# Consecutive iterations that need δ_c before the Jacobian is taken as degenerate (Ipopt's
# degen_iters_max). The determination then holds for the rest of the solver's life, as in Ipopt
# within one solve.
const DEGEN_ITERS_MAX = 3

# A solve with δ_c alone is kept only if iterative refinement reached its target accuracy
# (richardson_tol). The weaker acceptable level is left to the joint δ_w + δ_c schedule. For the
# instances of the mask `A`, whose solve succeeded: `solved[b]` is whether it is accurate.
function accurate_solve!(solver::AbstractMadNLPSolver{T}, A) where {T}
    any(A) || return
    iterator = get_iterator(solver)
    iterator isa RichardsonIterator || return
    w = solver._work
    d, p, w3 = get_d(solver), get_p(solver), get__w3(solver)
    foreach_column(copyto!, A, full(w3), full(p))
    mul!(w3, get_kkt(solver), d, -one(T), one(T), A)
    norm_p, norm_w, norm_d = w.norm_p, w.norm_w, w.norm_d
    colmaps!(A, (norm_p, norm, full(p), Inf), (norm_w, norm, full(w3), Inf), (norm_d, norm, full(d), Inf))
    for b in A
        norm_p[b] == zero(T) && continue
        ratio = norm_w[b] / (min(norm_d[b], T(1.0e6) * norm_p[b]) + norm_p[b])
        w.solved[b] = ratio < iterator.opt.richardson_tol
    end
    return
end

# The inertia `(num_pos, num_zero, num_neg)` of a factorization, as integers. (A function barrier:
# the linear solver, behind its barrier, is not inferred. Only the inertia passes through the
# dynamic call, not the work arrays of the solver, which it would copy to the heap.)
_inertia_ints((num_pos, num_zero, num_neg)) = (Int(num_pos), Int(num_zero), Int(num_neg))

# The inertia of the factorization of each instance of the mask `N` (`num_pos`, `num_zero`,
# `num_neg`, `inertia_ok`), and where it is correct, the solve of the Newton step (`solved`).
function _inertia_solve!(solver::AbstractMadNLPSolver, N; max_iter_factor::Integer = 1)
    ls = get_kkt(solver).linear_solver
    w = solver._work
    S = empty!(solver._masks.ic_solve)
    for b in N
        w.num_pos[b], w.num_zero[b], w.num_neg[b] = _inertia_ints(inertia(ls, b))::NTuple{3, Int}
        w.inertia_ok[b] = is_inertia_correct(column(get_kkt(solver), b), w.num_pos[b], w.num_zero[b], w.num_neg[b])
        w.solved[b] = false
        # Try a backsolve. If the factorization has failed, solve_refine_wrapper returns false.
        w.inertia_ok[b] && push!(S, b)
    end
    solved = solve_refine_wrapper!(get_d(solver), solver, get_p(solver), get__w4(solver), S; max_iter_factor)
    for b in S
        w.solved[b] = solved[b]
    end
    return
end

function inertia_correction!(
    inertia_corrector::InertiaBased,
        solver::AbstractMadNLPSolver{T},
        M,
) where {T}

    opt = get_opt(solver)
    w = solver._work
    del_w, del_c, del_w_last = solver.del_w, solver.del_c, solver.del_w_last
    del_w_prev, del_c_prev, dc = w.del_w_prev, w.del_c_prev, w.dc
    started_dw, solved, corrected = w.started_dw, w.solved, w.corrected
    # the instances whose correction goes on
    IC = copy!(solver._masks.ic, M)
    for b in IC
        del_w_prev[b] = zero(T)
        del_c_prev[b] = zero(T)
        del_w[b] = zero(T)
        del_c[b] = zero(T)
        dc[b] = opt.jacobian_regularization_value * solver.mu[b]^(opt.jacobian_regularization_exponent)
        started_dw[b] = false
        corrected[b] = false
    end

    @trace(get_logger(solver),"Inertia-based regularization started.")

    # Proactive dual regularization once the Jacobian is determined degenerate: apply delta_c from
    # the first factorization WITHOUT perturbing the Hessian (Ipopt IpPDPerturbationHandler).
    D = mask!(b -> inertia_corrector.jac_degenerate[b], solver._masks.ic_round, IC)
    for b in D
        del_c[b] = dc[b]
        w.reg_primal[b], w.reg_dual[b] = zero(T), del_c[b] - del_c_prev[b]
        del_c_prev[b] = del_c[b]
    end
    foreach_column(regularize_diagonal!, D, get_kkt(solver), w.reg_primal, w.reg_dual)

    factorize_wrapper!(solver, IC)
    _inertia_solve!(solver, IC)
    # Before the Hessian is perturbed, the KKT system may refactorize its matrix with a larger shift
    # (SparseCondensedKKTSystem: a larger equality shift), which makes the condensed matrix better
    # conditioned. This follows a factorization of the wrong inertia, and with
    # equality_shift_retry_on_refinement also one of the right inertia on which the refinement failed.
    # The retried factorization is further from the unshifted system the refinement targets, so the
    # refinement contracts more slowly and gets equality_shift_retry_refinement times the steps.
    retries(b) = !solved[b] && (!w.inertia_ok[b] || opt.equality_shift_retry_on_refinement) &&
        inertia_retry!(column(get_kkt(solver), b), solver.icnt[b].k, solver.inf_pr[b], opt.tol)
    R = mask!(retries, solver._masks.ic_round, IC)
    while any(R)
        factorize_wrapper!(solver, R)
        _inertia_solve!(solver, R; max_iter_factor = opt.equality_shift_retry_refinement)
        filter!(retries, R)
    end
    # δ_c alone must give an accurate solve; otherwise the joint schedule takes over
    accurate_solve!(solver, mask!(b -> solved[b] && del_c[b] != zero(T) && !started_dw[b], solver._masks.ic_accurate, IC))

    P = mask!(b -> !solved[b], solver._masks.ic_round, IC)
    while any(P)
        @debug(get_logger(solver),"Primal-dual perturbed.")

        for b in P
            kkt = column(get_kkt(solver), b)
            num_pos, num_zero, num_neg = w.num_pos[b], w.num_zero[b], w.num_neg[b]
            regularize_dual = should_regularize_dual(kkt, num_pos, num_zero, num_neg)
            # The dual block alone is singular when the primal block has its full positive inertia
            # and zero eigenvalues remain. A failed Cholesky-type factorization also reports zero
            # eigenvalues, but not with the primal inertia intact, so it takes the joint schedule.
            n_primal, n_dual = block_structure(kkt)
            dual_singular = num_zero != 0 && n_dual > 0 && num_pos == n_primal
            if dual_singular && regularize_dual && del_c[b] == zero(T)
                # Singular system (rank-deficient Jacobian): regularize the dual block only; do NOT
                # perturb the Hessian (matches Ipopt's separate delta_c path).
                del_c[b] = dc[b]
            else
                # KKT systems that always want δ_c with a perturbation (condensed, Schur) keep it.
                regularize_dual && (del_c[b] = dc[b])
                # Wrong inertia (Hessian), or delta_c alone was insufficient: advance the delta_w schedule.
                if !started_dw[b]
                    del_w[b] = del_w_last[b] == zero(T) ? opt.first_hessian_perturbation :
                        max(opt.min_hessian_perturbation, opt.perturb_dec_fact * del_w_last[b])
                    started_dw[b] = true
                else
                    del_w[b] = del_w[b] * (del_w_last[b] == zero(T) ? opt.perturb_inc_fact_first : opt.perturb_inc_fact)
                    if del_w[b] > opt.max_hessian_perturbation
                        solver.icnt[b].k += 1
                        @debug(get_logger(solver), "Primal regularization is too big. Switching to restoration phase.")
                        drop!(P, b)
                        drop!(IC, b)
                        continue
                    end
                end
            end
            w.reg_primal[b], w.reg_dual[b] = del_w[b] - del_w_prev[b], del_c[b] - del_c_prev[b]
            del_w_prev[b] = del_w[b]
            del_c_prev[b] = del_c[b]
        end
        foreach_column(regularize_diagonal!, P, get_kkt(solver), w.reg_primal, w.reg_dual)

        factorize_wrapper!(solver, P)
        _inertia_solve!(solver, P)
        accurate_solve!(solver, mask!(b -> solved[b] && del_c[b] != zero(T) && !started_dw[b], solver._masks.ic_accurate, P))
        filter!(b -> !solved[b], P)
    end
    for b in IC
        # The Jacobian counts as degenerate in this iteration when δ_c alone was enough.
        needed_dc = del_c[b] != zero(T) && !started_dw[b]

        # Update the Jacobian-degeneracy determination (Ipopt degen_iters_max = 3).
        if needed_dc
            inertia_corrector.degen_iters[b] += 1
            inertia_corrector.degen_iters[b] >= DEGEN_ITERS_MAX && (inertia_corrector.jac_degenerate[b] = true)
        else
            inertia_corrector.degen_iters[b] = 0
        end

        del_w[b] != 0 && (del_w_last[b] = del_w[b])
        corrected[b] = true
    end
    return corrected
end

function inertia_correction!(
    inertia_corrector::InertiaFree,
        solver::AbstractMadNLPSolver{T},
        M,
    ) where T
    opt = get_opt(solver)
    w = solver._work
    del_w, del_c, del_w_last = solver.del_w, solver.del_c, solver.del_w_last
    del_w_prev, del_c_prev, n_trial = w.del_w_prev, w.del_c_prev, w.n_trial
    solved, curved, corrected = w.solved, w.flag, w.corrected
    IC = copy!(solver._masks.ic, M)
    for b in IC
        n_trial[b] = 0
        del_w_prev[b] = zero(T)
        del_c_prev[b] = zero(T)
        del_w[b] = zero(T)
        del_c[b] = zero(T)
        corrected[b] = false
    end

    @trace(get_logger(solver),"Inertia-free regularization started.")
    dx = primal(get_d(solver))
    p0 = inertia_corrector.p0
    d0 = inertia_corrector.d0
    t = inertia_corrector.t
    n = primal(d0)
    wx= inertia_corrector.wx
    g = inertia_corrector.g

    set_g_ifr!(solver, g, IC)
    set_aug_rhs_ifr!(solver, get_kkt(solver), p0, IC)

    factorize_wrapper!(solver, IC)
    _inertia_free_solve!(solver, IC)

    curv_test!(curved, w, IC, t, n, g, get_kkt(solver), wx, opt.inertia_free_tol)
    P = mask!(b -> !curved[b] || !solved[b], solver._masks.ic_round, IC)
    while any(P)
        @debug(get_logger(solver),"Primal-dual perturbed.")
        for b in P
            if n_trial[b] == 0
                del_w[b] = del_w_last[b] == 0.0 ? opt.first_hessian_perturbation :
                    max(opt.min_hessian_perturbation, opt.perturb_dec_fact * del_w_last[b])
            else
                del_w[b] = del_w[b] * (del_w_last[b] == 0.0 ? opt.perturb_inc_fact_first : opt.perturb_inc_fact)
                if del_w[b] > opt.max_hessian_perturbation
                    solver.icnt[b].k += 1
                    @debug(get_logger(solver), "Primal regularization is too big. Switching to restoration phase.")
                    drop!(P, b)
                    drop!(IC, b)
                    continue
                end
            end
            del_c[b] = opt.jacobian_regularization_value * solver.mu[b]^(opt.jacobian_regularization_exponent)
            w.reg_primal[b], w.reg_dual[b] = del_w[b] - del_w_prev[b], del_c[b] - del_c_prev[b]
            del_w_prev[b] = del_w[b]
            del_c_prev[b] = del_c[b]
        end
        foreach_column(regularize_diagonal!, P, get_kkt(solver), w.reg_primal, w.reg_dual)

        factorize_wrapper!(solver, P)
        _inertia_free_solve!(solver, P)

        for b in P
            n_trial[b] += 1
        end
        curv_test!(curved, w, P, t, n, g, get_kkt(solver), wx, opt.inertia_free_tol)
        filter!(b -> !curved[b] || !solved[b], P)
    end

    for b in IC
        del_w[b] != 0 && (del_w_last[b] = del_w[b])
        corrected[b] = true
    end
    return corrected
end

# The solves of the inertia-free correction for the instances of the mask `N`: the direction
# `d0` of the constraints, then, where it succeeded, the Newton step (`solved`); and
# `t = dx - n` with `n` the primal part of `d0`.
function _inertia_free_solve!(solver::AbstractMadNLPSolver{T}, N) where {T}
    inertia_corrector = get_inertia_corrector(solver)
    w = solver._work
    d0, p0, t = inertia_corrector.d0, inertia_corrector.p0, inertia_corrector.t
    solved0 = solve_refine_wrapper!(d0, solver, p0, get__w3(solver), N)
    for b in N
        w.solved[b] = solved0[b]
    end
    S = mask!(b -> w.solved[b], solver._masks.ic_solve, N)
    solved = solve_refine_wrapper!(get_d(solver), solver, get_p(solver), get__w4(solver), S)
    for b in S
        w.solved[b] = solved[b]
    end
    foreach_column(copyto!, N, t, primal(get_d(solver)))
    foreach_column(axpy!, N, -one(T), primal(d0), t)
    return
end

function inertia_correction!(
    inertia_corrector::InertiaIgnore,
        solver::AbstractMadNLPSolver{T},
        M,
    ) where T

    opt = get_opt(solver)
    w = solver._work
    del_w, del_c, del_w_last = solver.del_w, solver.del_c, solver.del_w_last
    del_w_prev, del_c_prev, n_trial = w.del_w_prev, w.del_c_prev, w.n_trial
    solved, corrected = w.solved, w.corrected
    IC = copy!(solver._masks.ic, M)
    for b in IC
        n_trial[b] = 0
        del_w_prev[b] = zero(T)
        del_c_prev[b] = zero(T)
        del_w[b] = zero(T)
        del_c[b] = zero(T)
        corrected[b] = false
    end

    @trace(get_logger(solver),"Inertia-based regularization started.")

    factorize_wrapper!(solver, IC)

    _solve_step!(solver, IC)
    P = mask!(b -> !solved[b], solver._masks.ic_round, IC)
    while any(P)
        @debug(get_logger(solver),"Primal-dual perturbed.")
        for b in P
            if n_trial[b] == 0
                del_w[b] = del_w_last[b] == zero(T) ? opt.first_hessian_perturbation :
                    max(opt.min_hessian_perturbation, opt.perturb_dec_fact * del_w_last[b])
            else
                del_w[b] = del_w[b] * (del_w_last[b] == zero(T) ? opt.perturb_inc_fact_first : opt.perturb_inc_fact)
                if del_w[b] > opt.max_hessian_perturbation
                    solver.icnt[b].k += 1
                    @debug(get_logger(solver), "Primal regularization is too big. Switching to restoration phase.")
                    drop!(P, b)
                    drop!(IC, b)
                    continue
                end
            end
            del_c[b] = opt.jacobian_regularization_value * solver.mu[b]^(opt.jacobian_regularization_exponent)
            w.reg_primal[b], w.reg_dual[b] = del_w[b] - del_w_prev[b], del_c[b] - del_c_prev[b]
            del_w_prev[b] = del_w[b]
            del_c_prev[b] = del_c[b]
        end
        foreach_column(regularize_diagonal!, P, get_kkt(solver), w.reg_primal, w.reg_dual)

        factorize_wrapper!(solver, P)
        _solve_step!(solver, P)
        for b in P
            n_trial[b] += 1
        end
        filter!(b -> !solved[b], P)
    end
    for b in IC
        del_w[b] != 0 && (del_w_last[b] = del_w[b])
        corrected[b] = true
    end
    return corrected
end

# The Newton step of the instances of the mask `N` (`solved`)
function _solve_step!(solver::AbstractMadNLPSolver, N)
    solved = solve_refine_wrapper!(get_d(solver), solver, get_p(solver), get__w4(solver), N)
    for b in N
        solver._work.solved[b] = solved[b]
    end
    return
end

function curv_test(t,n,g,kkt,wx,inertia_free_tol)
    mul_hess_blk!(wx, kkt, t)
    dot(wx,t) + max(dot(wx,n)-dot(g,n),0) - inertia_free_tol*dot(t,t) >=0
end
# curv_test of each instance of the mask `M`, into `curved`: the products, then the inner
# products of all instances together (in the scratch values `w` of the solver)
function curv_test!(curved, w, M, t, n, g, kkt, wx, inertia_free_tol)
    foreach_column(mul_hess_blk!, M, wx, kkt, t)
    colmaps!(M, (w.norm, dot, wx, t), (w.norm_p, dot, wx, n), (w.norm_w, dot, g, n), (w.norm_d, dot, t, t))
    for b in M
        curved[b] = w.norm[b] + max(w.norm_p[b] - w.norm_w[b], 0) - inertia_free_tol * w.norm_d[b] >= 0
    end
    return curved
end
