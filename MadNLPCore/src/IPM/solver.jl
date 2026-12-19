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

function _madnlp(nlp::AbstractNLPModel; kwargs...)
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
    M = allcolumns(solver)

    # Initializing variables
    @trace(get_logger(solver),"Initializing variables.")
    foreach_column(M, get_x(solver), get_xl(solver), get_xu(solver), get_y(solver), get_rhs(solver)) do x, xl, xu, y, rhs
        initialize!(
            get_cb(solver),
            x,
            xl,
            xu,
            y,
            rhs,
            get_ind_ineq(solver);
            tol = opt.bound_relax_factor,
            bound_push = opt.bound_push,
            bound_fac = opt.bound_fac,
        )
    end
    fill!(get_jacl(solver), zero(T))
    fill!(get_zl_r(solver), T(opt.bound_mult_init_val))
    fill!(get_zu_r(solver), T(opt.bound_mult_init_val))

    # Initializing scaling factors
    if opt.nlp_scaling
        foreach_column(
            set_scaling!,
            M,
            get_cb(solver),
            get_x(solver),
            get_xl(solver),
            get_xu(solver),
            get_y(solver),
            get_rhs(solver),
            get_ind_ineq(solver),
            opt.nlp_scaling_max_gradient
        )
    end

    # Initializing KKT system
    initialize!(get_kkt(solver))

    # Initializing jacobian and gradient
    eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver))
    eval_grad_f_wrapper!(solver, get_f(solver),get_x(solver))


    @trace(get_logger(solver),"Initializing constraint duals.")
    if !get_opt(solver).dual_initialized
        initialize_dual(solver, opt.dual_initialization_method)
    end

    # Initializing
    eval_f_wrapper!(solver, solver.obj_val, get_x(solver))
    eval_cons_wrapper!(solver, get_c(solver), get_x(solver))
    eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver))

    theta = colmap!(solver._work.theta, get_theta, M, get_c(solver))
    for b in M
        solver.theta_max[b] = T(1.0e4) * max(one(T), theta[b])
        solver.theta_min[b] = T(1.0e-4) * max(one(T), theta[b])
        solver.mu[b] = get_opt(solver).barrier.mu_init
        solver.tau[b] = max(get_opt(solver).tau_min, one(T) - get_opt(solver).barrier.mu_init)
        push!(solver.filter[b], (solver.theta_max[b], -T(Inf)))
    end

    return REGULAR
end

abstract type DualInitializeOptions end
struct DualInitializeSetZero <: DualInitializeOptions end
struct DualInitializeLeastSquares <: DualInitializeOptions end

function initialize_dual(solver::AbstractMadNLPSolver{T}, ::Type{DualInitializeSetZero}) where T
    fill!(get_y(solver), zero(T))
end
function initialize_dual(solver::AbstractMadNLPSolver{T}, ::Type{DualInitializeLeastSquares}) where T
    set_initial_rhs!(solver, get_kkt(solver))
    factorize_wrapper!(solver)
    is_solved = solve_refine_wrapper!(
        get_d(solver), solver, get_p(solver), get__w4(solver)
    )
    return set_multipliers!(solver, is_solved)
end

# The multipliers of the equality constraints from the least-squares estimate in `d`, or zero
# where the estimate is not finite, is too large, or its solve failed (`is_solved`).
function set_multipliers!(solver::AbstractMadNLPSolver{T}, is_solved) where {T}
    M = allcolumns(solver)
    ny = colmap!(solver._work.norm, norm, M, dual(get_d(solver)), T(Inf))
    for b in M
        if !is_solved || !isfinite(ny[b]) || ny[b] > get_opt(solver).constr_mult_init_max
            fill!(column(get_y(solver), b), zero(T))
        else
            copyto!(column(get_y(solver), b), column(dual(get_d(solver)), b))
        end
    end
    return
end

function reinitialize!(solver::AbstractMadNLPSolver{T}) where T
    M = allcolumns(solver)
    variable(get_x(solver)) .= get_x0(get_nlp(solver))

    eval_f_wrapper!(solver, solver.obj_val, get_x(solver))
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver))
    eval_cons_wrapper!(solver, get_c(solver), get_x(solver))
    eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver))
    eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver))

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

    return REGULAR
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

"""
solve!(solver::AbstractMadNLPSolver; kwargs...) = solve!(solver, MadNLPExecutionStats(instance(solver)); kwargs...)
function solve!(
    solver::AbstractMadNLPSolver,
    stats::MadNLPExecutionStats;
    kwargs...
)
    if !isempty(kwargs)
        @warn(get_logger(solver),"The options set during resolve may not have an effect")
        set_options!(get_opt(solver), kwargs)
    end

    # If the problem has no free variable, do nothing
    if get_n(solver) == 0
        update!(stats, instance(solver))
        return stats
    end

    _reset_regions!(get_cnt(solver))
    try
        if all(==(INITIAL), solver.status)
            @notice(get_logger(solver),"This is $(introduce()), running with $(introduce(get_kkt(solver).linear_solver))\n")
            print_init(solver)
            fill!(solver.status, @phase_region get_cnt(solver) :initialize_time initialize!(solver))
        else # resolving the problem
            fill!(solver.status, reinitialize!(solver))
        end

        while any(>=(REGULAR), solver.status)
            sweep!(solver)
        end
    catch e
        if e isa InvalidNumberException
            if e.callback == :obj
                set_status!(solver, INVALID_NUMBER_OBJECTIVE)
            elseif e.callback == :grad
                set_status!(solver, INVALID_NUMBER_GRADIENT)
            elseif e.callback == :cons
                set_status!(solver, INVALID_NUMBER_CONSTRAINTS)
            elseif e.callback == :jac
                set_status!(solver, INVALID_NUMBER_JACOBIAN)
            elseif e.callback == :hess
                set_status!(solver, INVALID_NUMBER_HESSIAN_LAGRANGIAN)
            else
                set_status!(solver, INVALID_NUMBER_DETECTED)
            end
        elseif e isa NotEnoughDegreesOfFreedomException
            set_status!(solver, NOT_ENOUGH_DEGREES_OF_FREEDOM)
        elseif e isa LinearSolverException
            set_status!(solver, ERROR_IN_STEP_COMPUTATION)
            get_opt(solver).rethrow_error && rethrow(e)
        elseif e isa InterruptException
            set_status!(solver, USER_REQUESTED_STOP)
            get_opt(solver).rethrow_error && rethrow(e)
        else
            set_status!(solver, INTERNAL_ERROR)
            get_opt(solver).rethrow_error && rethrow(e)
        end
    finally
        timer_flush!(get_cnt(solver).timer, get_cnt(solver))
        get_cnt(solver).total_time = _now() - get_cnt(solver).start_time
        s = instance(solver)
        if !(get_status(s) < SOLVE_SUCCEEDED)
            print_summary(s)
        end
        @notice(get_logger(solver), "$(Base.text_colors[color_status(get_status(s))])EXIT: $(get_status_output(get_status(s), get_opt(solver)))$(Base.text_colors[:normal])")
        get_opt(solver).disable_garbage_collector &&
            (GC.enable(true); @warn(get_logger(solver),"Julia garbage collector is turned back on"))
        finalize(get_logger(solver))

        update!(stats, s)
    end


    return stats
end

color_status(status::Status) =
    status <= SOLVE_SUCCEEDED ? :green :
    status <= SOLVED_TO_ACCEPTABLE_LEVEL ? :blue : :red


# One sweep of the solve loop: an iteration of the regular phase, in four stages, then the
# feasibility rescue of a regular phase that failed in this sweep, or an iteration of the soft or
# of the robust restoration phase. A stage that returns a status, and an iteration of a
# restoration phase, end the iteration of the sweep (`ended`): the later steps skip it, so that a
# phase entered in a sweep starts in the next one.
function sweep!(solver::AbstractMadNLPSolver)
    fill!(solver.ended, false)
    regular_stage!(evaluate_stage!, solver)
    regular_stage!(direction_stage!, solver)
    regular_stage!(step_stage!, solver)
    regular_stage!(update_stage!, solver)
    rescue_step!(solver)
    restore_step!(solver)
    robust_step!(solver)
    return
end

# Run the stage `stage!` of an iteration of the regular phase, if the iteration goes on. A status
# returned by the stage leaves the regular phase, unless it is REGULAR (the second chance of the
# line search, which starts a new iteration).
function regular_stage!(stage!::F, solver::AbstractMadNLPSolver) where {F}
    b = only(allcolumns(solver))
    (solver.status[b] == REGULAR && !solver.ended[b]) || return
    status = stage!(solver)
    status === nothing && return
    solver.ended[b] = true
    solver.status[b] = status
    # A failed regular phase gets the rescue from where it stopped.
    if status in (SEARCH_DIRECTION_BECOMES_TOO_SMALL, DIVERGING_ITERATES) && get_opt(solver).feasibility_fallback
        solver.rescue[b] = true
    end
    return
end

# The feasibility rescue of a regular phase that failed in this sweep.
function rescue_step!(solver::AbstractMadNLPSolver)
    b = only(allcolumns(solver))
    solver.rescue[b] || return
    solver.rescue[b] = false
    solver.icnt[b].restoration_cnt += 1
    solver.status[b] = @phase_region get_cnt(solver) :restoration_time feasibility_rescue!(solver, solver.status[b]; from_entry = false)
    return
end

# An iteration of the soft restoration phase, after the start of the phase in its first one.
function restore_step!(solver::AbstractMadNLPSolver)
    b = only(allcolumns(solver))
    (solver.status[b] == RESTORE && !solver.ended[b]) || return
    solver.ended[b] = true
    status = @phase_region get_cnt(solver) :restoration_time begin
        if solver.resto_phase[b] != RESTORE
            solver.icnt[b].restoration_cnt += 1
            start_restore!(solver)
            solver.resto_phase[b] = RESTORE
        end
        restore_iteration!(solver)
    end
    if status !== nothing
        solver.resto_phase[b] = REGULAR
        solver.status[b] = status
    end
    return
end

# An iteration of the robust restoration phase, after the start of the phase in its first one,
# and with the end of the phase in its last one.
function robust_step!(solver::AbstractMadNLPSolver)
    b = only(allcolumns(solver))
    (solver.status[b] == ROBUST && !solver.ended[b]) || return
    solver.ended[b] = true
    status = @phase_region get_cnt(solver) :restoration_time begin
        if solver.resto_phase[b] != ROBUST
            solver.icnt[b].restoration_cnt += 1
            start_robust!(solver)
            solver.resto_phase[b] = ROBUST
        end
        status = robust_iteration!(solver)
        status === nothing ? nothing : finish_robust!(solver, status)
    end
    if status !== nothing
        solver.resto_phase[b] = REGULAR
        solver.status[b] = status
    end
    return
end

# The stages of an iteration of the regular phase. Each returns `nothing` when the iteration goes
# on, and otherwise the status that ends it.

# The derivatives at the iterate and the termination tests.
function evaluate_stage!(solver::AbstractMadNLPSolver)
    cnt = solver.icnt[only(allcolumns(solver))]
    if (cnt.k != 0 && !get_opt(solver).jacobian_constant)
        eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver))
    end

    status = @phase_region get_cnt(solver) :convergence_time _check_convergence!(solver)
    status === nothing || return status

    # evaluate Hessian
    if (cnt.k != 0 && !get_opt(solver).hessian_constant)
        eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver))
    end
    return nothing
end

# The barrier parameter and the Newton direction: the KKT system factorized with the inertia
# correction, and solved.
function direction_stage!(solver::AbstractMadNLPSolver{T}) where {T}
    cnt = get_cnt(solver)
    M = allcolumns(solver)
    # the scaling of the termination tests, from the multipliers that evaluate_stage! used
    sc = colmap!(solver._work.sc, get_sc, M, get_zl_r(solver), get_zu_r(solver), T(get_opt(solver).s_max))
    @phase_region cnt :barrier_time _update_barrier_parameter!(solver, sc)

    # factorize the KKT system and solve Newton step
    @trace(get_logger(solver), "Computing the Newton step.")
    @phase_region cnt :step_setup_time begin
        set_aug_diagonal!(get_kkt(solver), solver)
        set_aug_rhs!(solver, get_kkt(solver), get_c(solver), solver.mu)
        foreach_column(dual_inf_perturbation!, M, primal(get_p(solver)), get_ind_llb(solver), get_ind_uub(solver), solver.mu, get_opt(solver).kappa_d)
    end
    (@phase_region cnt :inertia_time inertia_correction!(get_inertia_corrector(solver), solver)) || return ROBUST
    return nothing
end

# The line search along the direction.
function step_stage!(solver::AbstractMadNLPSolver)
    status = @phase_region get_cnt(solver) :line_search_time _line_search_step!(solver)
    return status == LINESEARCH_SUCCEEDED ? nothing : status
end

# The accepted step: the next iterate.
function update_stage!(solver::AbstractMadNLPSolver)
    @phase_region get_cnt(solver) :update_time _update_iterate!(solver)

    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver))

    wd = watchdog_state(solver)
    for b in allcolumns(solver)
        cnt = solver.icnt[b]
        # count consecutive shortened steps outside a watchdog
        if get_opt(solver).watchdog && wd !== nothing && !wd.in_watchdog[b]
            wd.shortened_iter[b] = cnt.l == 1 ? 0 : wd.shortened_iter[b] + 1
        end
        cnt.k += 1
    end
    @trace(get_logger(solver), "Proceeding to the next interior point iteration.")
    return nothing
end

# The parts of the stages, each timed in its own field of the counters.

# residuals, printing and termination tests; a status to stop with, or nothing
function _check_convergence!(solver::AbstractMadNLPSolver{T}) where {T}
    M = allcolumns(solver)
    w = solver._work
    jtprod!(get_jacl(solver), get_kkt(solver), get_y(solver), M)
    colmap!(w.sd, get_sd, M, get_y(solver), get_zl_r(solver), get_zu_r(solver), T(get_opt(solver).s_max))
    colmap!(w.sc, get_sc, M, get_zl_r(solver), get_zu_r(solver), T(get_opt(solver).s_max))
    colmap!(solver.inf_pr, get_inf_pr, M, get_c(solver))
    colmap!(
        solver.inf_du,
        get_inf_du,
        M,
        full(get_f(solver)),
        full(get_zl(solver)),
        full(get_zu(solver)),
        get_jacl(solver),
        w.sd,
    )
    colmap!(solver.inf_compl, get_inf_compl, M, get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_xu_r(solver), get_x_ur(solver), get_zu_r(solver), zero(T), w.sc)

    print_iter(solver)

    # evaluate termination criteria
    @trace(get_logger(solver), "Evaluating termination criteria.")
    b = only(M)
    cnt = solver.icnt[b]
    !(get_intermediate_callback(solver)(instance(solver, b), UserCallbackRegular())::Bool) && return USER_REQUESTED_STOP
    # The convergence test uses this measure in place of the slack residual; the filter and the
    # barrier sub-problem keep the slack residual.
    get_inf_pr_orig!(w.inf_pr_orig, solver, M)
    inf_total = max(w.inf_pr_orig[b], solver.inf_du[b], solver.inf_compl[b])
    inf_total <= get_opt(solver).tol && return SOLVE_SUCCEEDED
    inf_total <= get_opt(solver).acceptable_tol ?
        (
            cnt.acceptable_cnt < get_opt(solver).acceptable_iter ?
            cnt.acceptable_cnt += 1 : return SOLVED_TO_ACCEPTABLE_LEVEL
        ) : (cnt.acceptable_cnt = 0)
    # As in Ipopt, the iterates diverge when the primal variables grow past the tolerance.
    # A watchdog trial step may blow up the iterate before the rollback, so the test waits
    # until the watchdog ends.
    if !watchdog_active(solver, b)
        colmap!(w.norm, norm, M, variable(get_x(solver)), Inf)
        w.norm[b] > get_opt(solver).diverging_iterates_tol && return DIVERGING_ITERATES
    end
    cnt.k >= get_opt(solver).max_iter && return MAXIMUM_ITERATIONS_EXCEEDED
    _now() - get_cnt(solver).start_time >= get_opt(solver).max_wall_time && return MAXIMUM_WALLTIME_EXCEEDED
    return nothing
end

function _update_barrier_parameter!(solver::AbstractMadNLPSolver{T}, sc) where {T}
    @trace(get_logger(solver), "Updating the barrier parameter.")
    mu_prev = copyto!(solver._work.mu_prev, solver.mu)
    update_barrier!(get_opt(solver).barrier, solver, sc)
    for b in allcolumns(solver)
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
function _line_search_step!(solver::AbstractMadNLPSolver{T}) where {T}
    b = only(allcolumns(solver))
    # After watchdog_shortened_iter_trigger consecutive shortened steps, the watchdog saves the
    # iterate and takes up to watchdog_trial_iter_max full steps, as in Ipopt.
    if get_opt(solver).watchdog && hasfield(typeof(solver), :watchdog)
        wd = get_watchdog(solver)
        isempty(wd.d_ref) && size_watchdog!(wd, solver)
        if !wd.in_watchdog[b] && wd.shortened_iter[b] >= get_opt(solver).watchdog_shortened_iter_trigger
            save_watchdog_iterate!(solver, wd)
            wd.in_watchdog[b] = true
            wd.trial_iter[b] = 0
            wd.shortened_iter[b] = 0
        end
    end

    @trace(get_logger(solver), "Backtracking line search initiated.")
    status = filter_line_search!(solver)
    if watchdog_active(solver, b)
        wd = watchdog_state(solver)
        if status == LINESEARCH_SUCCEEDED && solver.ftype[b] != "w"
            # a step accepted relative to the reference ends the watchdog
            wd.in_watchdog[b] = false
        elseif status == LINESEARCH_SUCCEEDED
            # a tentative full step, not acceptable relative to the reference
            wd.trial_iter[b] += 1
            if wd.trial_iter[b] > get_opt(solver).watchdog_trial_iter_max
                # no progress: roll back and take the usual line search from the reference.
                # A second-order correction there solves with the KKT system factorized at
                # the tentative point; the filter still vets any step it produces.
                restore_watchdog_iterate!(solver, wd)
                wd.in_watchdog[b] = false
                status = filter_line_search!(solver)
            end
        else
            # the watchdog failed: roll back and take the usual line search from the reference
            restore_watchdog_iterate!(solver, wd)
            wd.in_watchdog[b] = false
            status = filter_line_search!(solver)
        end
    end
    if status != LINESEARCH_SUCCEEDED
        return status
    end
    # After the line search: the filter holds the trial point before the reset, which only
    # makes it more permissive.
    get_opt(solver).slack_reset && reset_slacks!(solver)
    return LINESEARCH_SUCCEEDED
end

function _update_iterate!(solver::AbstractMadNLPSolver{T}) where {T}
    @trace(get_logger(solver), "Updating primal-dual variables.")
    M = allcolumns(solver)
    copyto!(full(get_x(solver)), full(get_x_trial(solver)))
    copyto!(get_c(solver), get_c_trial(solver))
    copyto!(solver.obj_val, solver.obj_val_trial)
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

# The soft restoration phase: its start, then its iterations until one ends it. Returns the
# status that ends the phase: REGULAR, ROBUST (the robust phase follows), or a limit or a stop.
function restore!(solver::AbstractMadNLPSolver)
    start_restore!(solver)
    while true
        status = restore_iteration!(solver)
        status === nothing || return status
    end
    return
end

# The start of the soft restoration phase: the backup of the iterate, and the error there.
function start_restore!(solver::AbstractMadNLPSolver{T}) where {T}
    M = allcolumns(solver)
    # Backup the previous primal iterate
    copyto!(primal(get__w1(solver)), full(get_x(solver)))
    copyto!(dual(get__w1(solver)), get_y(solver))
    copyto!(dual(get__w2(solver)), get_c(solver))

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

# One iteration of the soft restoration phase: the step along the last direction, the tests at
# the new iterate, and the next direction. Returns the status that ends the phase, or `nothing`;
# the error of the phase at its iterate is kept in `resto_error`.
function restore_iteration!(solver::AbstractMadNLPSolver{T}) where {T}
    M = allcolumns(solver)
    b = only(M)
    w = solver._work
    alpha_max = colmap!(
        w.alpha_max,
        get_alpha_max,
        M,
        primal(get_x(solver)),
        primal(get_xl(solver)),
        primal(get_xu(solver)),
        primal(get_d(solver)),
        solver.tau,
    )
    alpha_du = colmap!(w.alpha_du, get_alpha_z, M, get_zl_r(solver), get_zu_r(solver), dual_lb(get_d(solver)), dual_ub(get_d(solver)), solver.tau)
    solver.alpha[b] = min(alpha_max[b], alpha_du[b])

    foreach_column(axpy!, M, solver.alpha, primal(get_d(solver)), full(get_x(solver)))
    foreach_column(axpy!, M, solver.alpha, dual(get_d(solver)), get_y(solver))
    foreach_column(_add_scaled!, M, get_zl_r(solver), solver.alpha, dual_lb(get_d(solver)))
    foreach_column(_add_scaled!, M, get_zu_r(solver), solver.alpha, dual_ub(get_d(solver)))

    eval_cons_wrapper!(solver, get_c(solver), get_x(solver))
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver))
    eval_f_wrapper!(solver, solver.obj_val, get_x(solver))

    !get_opt(solver).jacobian_constant && eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver))
    jtprod!(get_jacl(solver), get_kkt(solver), get_y(solver), M)

    F_trial = colmap!(
        w.resto_error_trial,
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
    # a trial point whose error is not finite (an evaluation at it failed) falls back too
    if !(F_trial[b] <= get_opt(solver).soft_resto_pderror_reduction_factor * solver.resto_error[b])
        copyto!(primal(get_x(solver)), primal(get__w1(solver)))
        copyto!(get_y(solver), dual(get__w1(solver)))
        copyto!(get_c(solver), dual(get__w2(solver))) # restore the previous primal iterate
        return ROBUST
    end

    foreach_column(adjust_boundary!, M, get_x_lr(solver), get_xl_r(solver), get_x_ur(solver), get_xu_r(solver), solver.mu)

    solver.resto_error[b] = F_trial[b]

    theta = colmap!(w.theta, get_theta, M, get_c(solver))
    varphi = colmap!(w.varphi, get_varphi, M, solver.obj_val, get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), solver.mu)

    cnt = solver.icnt[b]
    cnt.k += 1
    !(get_intermediate_callback(solver)(instance(solver, b), UserCallbackRestore())::Bool) && return USER_REQUESTED_STOP

    is_filter_acceptable(solver.filter[b], theta[b], varphi[b]) ? (return REGULAR) : (cnt.t += 1)
    cnt.k >= get_opt(solver).max_iter && return MAXIMUM_ITERATIONS_EXCEEDED
    _now() - get_cnt(solver).start_time >= get_opt(solver).max_wall_time && return MAXIMUM_WALLTIME_EXCEEDED


    colmap!(w.sd, get_sd, M, get_y(solver), get_zl_r(solver), get_zu_r(solver), get_opt(solver).s_max)
    colmap!(w.sc, get_sc, M, get_zl_r(solver), get_zu_r(solver), get_opt(solver).s_max)
    colmap!(solver.inf_pr, get_inf_pr, M, get_c(solver))
    colmap!(
        solver.inf_du,
        get_inf_du,
        M,
        primal(get_f(solver)),
        primal(get_zl(solver)),
        primal(get_zu(solver)),
        get_jacl(solver),
        w.sd,
    )

    colmap!(solver.inf_compl, get_inf_compl, M, get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_xu_r(solver), get_x_ur(solver), get_zu_r(solver), zero(T), w.sc)
    colmap!(solver.inf_compl_mu, get_inf_compl, M, get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_xu_r(solver), get_x_ur(solver), get_zu_r(solver), solver.mu, w.sc)
    print_iter(solver)

    !get_opt(solver).hessian_constant && eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver))
    set_aug_diagonal!(get_kkt(solver), solver)
    set_aug_rhs!(solver, get_kkt(solver), get_c(solver), solver.mu)

    foreach_column(dual_inf_perturbation!, M, primal(get_p(solver)), get_ind_llb(solver), get_ind_uub(solver), solver.mu, get_opt(solver).kappa_d)
    factorize_wrapper!(solver)
    # a failed refinement or a non-finite step (a failed Cholesky factorization of a nonconvex
    # problem) goes to the robust restoration phase
    solve_refine_wrapper!(
        get_d(solver), solver, get_p(solver), get__w4(solver)
    ) && colmap!(w.flag, Base.Fix1(all, isfinite), M, full(get_d(solver)))[b] || return ROBUST

    solver.ftype[b] = "f"
    return nothing
end

# Largest number of times one solve returns from a restoration phase that converged at a
# feasible point; after that, such a phase ends the solve as infeasible.
const MAX_FEASIBLE_RETURNS = 5

function return_to_regular!(solver::AbstractMadNLPSolver{T}) where {T}
    @trace(get_logger(solver), "Going back to the regular phase.")
    set_initial_rhs!(solver, get_kkt(solver))
    initialize!(get_kkt(solver))

    factorize_wrapper!(solver)
    is_solved = solve_refine_wrapper!(
        get_d(solver), solver, get_p(solver), get__w4(solver)
    )
    set_multipliers!(solver, is_solved)

    for b in allcolumns(solver)
        solver.icnt[b].k += 1
        solver.icnt[b].t += 1
    end
    return
end

# The robust restoration phase: its start, then its iterations until one ends it, then its end
# (`finish_robust!`). Returns the status with which the solver goes on.
function robust!(solver::AbstractMadNLPSolver)
    start_robust!(solver)
    while true
        status = robust_iteration!(solver)
        status === nothing || return finish_robust!(solver, status)
    end
    return
end

# The start of the robust restoration phase.
function start_robust!(solver::AbstractMadNLPSolver)
    b = only(allcolumns(solver))
    # The watchdog belongs to the regular phase. Restoration entered from a tentative point
    # starts from the reference instead.
    if (wd = watchdog_state(solver)) !== nothing
        wd.in_watchdog[b] && restore_watchdog_iterate!(solver, wd)
        wd.in_watchdog[b] = false
        wd.shortened_iter[b] = 0
        wd.trial_iter[b] = 0
    end
    initialize_robust_restorer!(solver)
    return
end

# The end of the robust restoration phase with `status`: after a failure, the feasibility rescue
# from the point where the phase started. Returns the status with which the solver goes on.
function finish_robust!(solver::AbstractMadNLPSolver, status::Status)
    get_opt(solver).feasibility_fallback || return status
    status in (RESTORATION_FAILED, SEARCH_DIRECTION_BECOMES_TOO_SMALL, INFEASIBLE_PROBLEM_DETECTED) || return status
    RR::RobustRestorer = get_RR(solver)
    b = only(allcolumns(solver))
    status == INFEASIBLE_PROBLEM_DETECTED && (RR.infeasible_seen[b] = true)
    return restoration_verdict(RR, b, feasibility_rescue!(solver, status; from_entry = true))
end

# One iteration of the robust restoration phase. Returns the status that ends the phase, or
# `nothing`.
function robust_iteration!(solver::AbstractMadNLPSolver{T}) where {T}
    RR = get_RR(solver)
    M = allcolumns(solver)
    b = only(M)
    w = solver._work
    if !get_opt(solver).jacobian_constant
        eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver))
    end
    jtprod!(get_jacl(solver), get_kkt(solver), get_y(solver), M)

    # evaluate termination criteria
    @trace(get_logger(solver), "Evaluating restoration phase termination criteria.")
    colmap!(w.sd, get_sd, M, get_y(solver), get_zl_r(solver), get_zu_r(solver), get_opt(solver).s_max)
    colmap!(w.sc, get_sc, M, get_zl_r(solver), get_zu_r(solver), get_opt(solver).s_max)
    colmap!(solver.inf_pr, get_inf_pr, M, get_c(solver))
    colmap!(
        solver.inf_du,
        get_inf_du,
        M,
        primal(get_f(solver)),
        primal(get_zl(solver)),
        primal(get_zu(solver)),
        get_jacl(solver),
        w.sd,
    )
    colmap!(solver.inf_compl, get_inf_compl, M, get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_xu_r(solver), get_x_ur(solver), get_zu_r(solver), zero(T), w.sc)

    # Robust restoration phase error
    colmap!(RR.inf_pr_R, get_inf_pr_R, M, get_c(solver), RR.pp, RR.nn)
    colmap!(RR.inf_du_R, get_inf_du_R, M, RR.f_R, get_y(solver), primal(get_zl(solver)), primal(get_zu(solver)), get_jacl(solver), RR.zp, RR.zn, get_opt(solver).rho, w.sd)
    colmap!(
        RR.inf_compl_R,
        get_inf_compl_R,
        M,
        get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_xu_r(solver), get_x_ur(solver), get_zu_r(solver), RR.pp, RR.zp, RR.nn, RR.zn, zero(T), w.sc
    )

    print_iter(solver; is_resto = true)
    !(get_intermediate_callback(solver)(instance(solver, b), UserCallbackRobust())::Bool) && return USER_REQUESTED_STOP

    if max(RR.inf_pr_R[b], RR.inf_du_R[b], RR.inf_compl_R[b]) <= get_opt(solver).tol
        # A feasible point is not evidence of infeasibility: the regular phase takes over,
        # with a filter that no longer blocks the point.
        if solver.inf_pr[b] <= get_opt(solver).tol && RR.n_feasible_returns[b] < MAX_FEASIBLE_RETURNS
            RR.n_feasible_returns[b] += 1
            empty!(solver.filter[b])
            push!(solver.filter[b], (solver.theta_max[b], -T(Inf)))
            eval_f_wrapper!(solver, solver.obj_val, get_x(solver))
            eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver))
            return_to_regular!(solver)
            return REGULAR
        end
        return INFEASIBLE_PROBLEM_DETECTED
    end
    cnt = solver.icnt[b]
    cnt.k >= get_opt(solver).max_iter && return MAXIMUM_ITERATIONS_EXCEEDED
    _now() - get_cnt(solver).start_time >= get_opt(solver).max_wall_time && return MAXIMUM_WALLTIME_EXCEEDED

    # update the barrier parameter
    @trace(get_logger(solver), "Updating restoration phase barrier parameter.")
    _update_monotone_RR!(get_opt(solver).barrier, solver, w.sc)

    # compute the Newton step
    if !get_opt(solver).hessian_constant
        eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver); is_resto = true)
    end

    # solve the restoration phase primal-dual system with inertia correction
    @trace(get_logger(solver), "Solving restoration phase primal-dual system.")
    set_aug_RR!(get_kkt(solver), solver, RR)
    set_aug_rhs_RR!(solver, get_kkt(solver), RR, get_opt(solver).rho)
    inertia_correction!(get_inertia_corrector(solver), solver) || return RESTORATION_FAILED
    foreach_column(
        finish_aug_solve_RR!, M,
        RR.dpp, RR.dnn, RR.dzp, RR.dzn, get_y(solver), dual(get_d(solver)),
        RR.pp, RR.nn, RR.zp, RR.zn, RR.mu_R, get_opt(solver).rho
    )

    # filter start
    @trace(get_logger(solver), "Backtracking line search initiated.")
    status = filter_line_search_RR!(solver)
    if status != LINESEARCH_SUCCEEDED
        return status
    end

    @trace(get_logger(solver), "Updating primal-dual variables.")
    copyto!(full(get_x(solver)), full(get_x_trial(solver)))
    copyto!(get_c(solver), get_c_trial(solver))
    copyto!(RR.pp, RR.pp_trial)
    copyto!(RR.nn, RR.nn_trial)

    copyto!(RR.obj_val_R, RR.obj_val_R_trial)
    set_f_RR!(solver, RR)

    foreach_column(axpy!, M, solver.alpha, dual(get_d(solver)), get_y(solver))
    foreach_column(axpy!, M, solver.alpha_z, RR.dzp, RR.zp)
    foreach_column(axpy!, M, solver.alpha_z, RR.dzn, RR.zn)

    foreach_column(_add_scaled!, M, get_zl_r(solver), solver.alpha_z, dual_lb(get_d(solver)))
    foreach_column(_add_scaled!, M, get_zu_r(solver), solver.alpha_z, dual_ub(get_d(solver)))

    foreach_column(
        reset_bound_dual!,
        M,
        primal(get_zl(solver)),
        primal(get_x(solver)),
        primal(get_xl(solver)),
        RR.mu_R, get_opt(solver).kappa_sigma,
    )
    foreach_column(
        reset_bound_dual!,
        M,
        primal(get_zu(solver)),
        primal(get_xu(solver)),
        primal(get_x(solver)),
        RR.mu_R, get_opt(solver).kappa_sigma,
    )
    foreach_column(reset_bound_dual!, M, RR.zp, RR.pp, RR.mu_R, get_opt(solver).kappa_sigma)
    foreach_column(reset_bound_dual!, M, RR.zn, RR.nn, RR.mu_R, get_opt(solver).kappa_sigma)

    foreach_column(adjust_boundary!, M, get_x_lr(solver), get_xl_r(solver), get_x_ur(solver), get_xu_r(solver), solver.mu)

    # check if going back to regular phase
    @trace(get_logger(solver), "Checking if going back to regular phase.")
    eval_f_wrapper!(solver, solver.obj_val, get_x(solver))
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver))
    theta = colmap!(w.theta, get_theta, M, get_c(solver))
    varphi = colmap!(w.varphi, get_varphi, M, solver.obj_val, get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), solver.mu)

    if is_filter_acceptable(solver.filter[b], theta[b], varphi[b]) &&
            theta[b] <= get_opt(solver).required_infeasibility_reduction * RR.theta_ref[b]

        return_to_regular!(solver)
        return REGULAR
    end

    cnt.k >= get_opt(solver).max_iter && return MAXIMUM_ITERATIONS_EXCEEDED
    _now() - get_cnt(solver).start_time >= get_opt(solver).max_wall_time && return MAXIMUM_WALLTIME_EXCEEDED

    @trace(get_logger(solver), "Proceeding to the next restoration phase iteration.")
    cnt.k += 1
    cnt.t += 1
    return nothing
end

# alpha_max, theta, varphi, theta_trial and varphi_d: the values of the line search, per instance
function second_order_correction(solver::AbstractMadNLPSolver,alpha_max,theta,varphi,
                                 theta_trial,varphi_d,switching_condition::Bool)
    @trace(get_logger(solver),"Second-order correction started.")
    M = allcolumns(solver)
    b = only(M)
    w = solver._work

    # The correction step is solved into _w1; c_soc lives in _w2, which the solve does not overwrite.
    wx = primal(get__w1(solver))
    c_soc = dual(get__w2(solver))
    copyto!(c_soc, get_c_trial(solver))
    foreach_column(axpy!, M, alpha_max, get_c(solver), c_soc)

    theta_soc_old = theta_trial[b]
    for p=1:get_opt(solver).max_soc
        # compute second order correction
        set_aug_rhs!(solver, get_kkt(solver), c_soc, solver.mu)
        foreach_column(
            dual_inf_perturbation!, M,
            primal(get_p(solver)),
            get_ind_llb(solver), get_ind_uub(solver), solver.mu, get_opt(solver).kappa_d,
        )
        solve_refine_wrapper!(
            get__w1(solver), solver, get_p(solver), get__w4(solver)
        )
        alpha_soc = colmap!(
            w.alpha_soc,
            get_alpha_max,
            M,
            primal(get_x(solver)),
            primal(get_xl(solver)),
            primal(get_xu(solver)),
            wx, solver.tau
        )

        copyto!(primal(get_x_trial(solver)), primal(get_x(solver)))
        foreach_column(axpy!, M, alpha_soc, wx, primal(get_x_trial(solver)))
        eval_cons_wrapper!(solver, get_c_trial(solver), get_x_trial(solver))
        eval_f_wrapper!(solver, solver.obj_val_trial, get_x_trial(solver))

        theta_soc = colmap!(w.theta_soc, get_theta, M, get_c_trial(solver))
        varphi_soc = colmap!(w.varphi_soc, get_varphi, M, solver.obj_val_trial, get_x_trial_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_trial_ur(solver), solver.mu)

        !is_filter_acceptable(solver.filter[b], theta_soc[b], varphi_soc[b]) && break

        if theta[b] <= solver.theta_min[b] && switching_condition
            # Case I
            if is_armijo(varphi_soc[b], varphi[b], get_opt(solver).eta_phi, solver.alpha[b], varphi_d[b])
                @trace(get_logger(solver),"Step in second order correction accepted by armijo condition.")
                solver.ftype[b] = "F"
                solver.alpha[b] = alpha_soc[b]
                return true
            end
        else
            # Case II
            if is_sufficient_progress(theta_soc[b], theta[b], get_opt(solver).gamma_theta, varphi_soc[b], varphi[b], get_opt(solver).gamma_phi, has_constraints(solver))
                @trace(get_logger(solver),"Step in second order correction accepted by sufficient progress.")
                solver.ftype[b] = "H"
                solver.alpha[b] = alpha_soc[b]
                return true
            end
        end

        theta_soc[b] > get_opt(solver).kappa_soc * theta_soc_old && break
        theta_soc_old = theta_soc[b]
        # c_soc <- alpha_soc * c_soc + c(x_soc), as in Ipopt
        foreach_column(M, c_soc, alpha_soc, get_c_trial(solver)) do c_soc, alpha_soc, c_trial
            c_soc .= alpha_soc .* c_soc .+ c_trial
        end
    end
    @trace(get_logger(solver),"Second-order correction terminated.")

    return false
end


# Consecutive iterations that need δ_c before the Jacobian is taken as degenerate (Ipopt's
# degen_iters_max). The determination then holds for the rest of the solver's life, as in Ipopt
# within one solve.
const DEGEN_ITERS_MAX = 3

# A solve with δ_c alone is kept only if iterative refinement reached its target accuracy
# (richardson_tol). The weaker acceptable level is left to the joint δ_w + δ_c schedule.
function accurate_solve(solver::AbstractMadNLPSolver{T}) where {T}
    iterator = get_iterator(solver)
    iterator isa RichardsonIterator || return true
    M = allcolumns(solver)
    b = only(M)
    d, p, w = get_d(solver), get_p(solver), get__w3(solver)
    copyto!(full(w), full(p))
    mul!(w, get_kkt(solver), d, -one(T), one(T), M)
    norm_p = colmap!(solver._work.norm_p, norm, M, full(p), Inf)[b]
    norm_p == zero(T) && return true
    norm_w = colmap!(solver._work.norm_w, norm, M, full(w), Inf)[b]
    norm_d = colmap!(solver._work.norm_d, norm, M, full(d), Inf)[b]
    ratio = norm_w / (min(norm_d, T(1.0e6) * norm_p) + norm_p)
    return ratio < iterator.opt.richardson_tol
end

function inertia_correction!(
    inertia_corrector::InertiaBased,
    solver::AbstractMadNLPSolver{T}
) where {T}

    b = only(allcolumns(solver))
    kkt = column(get_kkt(solver), b)
    ls = get_kkt(solver).linear_solver
    opt = get_opt(solver)
    del_w, del_c, del_w_last = solver.del_w, solver.del_c, solver.del_w_last
    del_w_prev = zero(T)
    del_c_prev = zero(T)
    del_w[b] = zero(T)
    del_c[b] = zero(T)
    dc = opt.jacobian_regularization_value * solver.mu[b]^(opt.jacobian_regularization_exponent)
    started_dw = false

    @trace(get_logger(solver),"Inertia-based regularization started.")

    # Proactive dual regularization once the Jacobian is determined degenerate: apply delta_c from
    # the first factorization WITHOUT perturbing the Hessian (Ipopt IpPDPerturbationHandler).
    if inertia_corrector.jac_degenerate[b]
        del_c[b] = dc
        regularize_diagonal!(kkt, zero(T), del_c[b] - del_c_prev)
        del_c_prev = del_c[b]
    end

    factorize_wrapper!(solver)
    num_pos, num_zero, num_neg = inertia(ls, b)

    inertia_ok = is_inertia_correct(kkt, num_pos, num_zero, num_neg)
    solve_status = if inertia_ok
        # Try a backsolve. If the factorization has failed, solve_refine_wrapper returns false.
        solve_refine_wrapper!(get_d(solver), solver, get_p(solver), get__w4(solver))
    else
        false
    end
    # Before the Hessian is perturbed, the KKT system may refactorize its matrix with a larger shift
    # (SparseCondensedKKTSystem: a larger equality shift), which makes the condensed matrix better
    # conditioned. This follows a factorization of the wrong inertia, and with
    # equality_shift_retry_on_refinement also one of the right inertia on which the refinement failed.
    # The retried factorization is further from the unshifted system the refinement targets, so the
    # refinement contracts more slowly and gets equality_shift_retry_refinement times the steps.
    while !solve_status && (!inertia_ok || opt.equality_shift_retry_on_refinement) &&
            inertia_retry!(kkt, solver.icnt[b].k, solver.inf_pr[b], opt.tol)
        factorize_wrapper!(solver)
        num_pos, num_zero, num_neg = inertia(ls, b)
        inertia_ok = is_inertia_correct(kkt, num_pos, num_zero, num_neg)
        solve_status = if inertia_ok
            solve_refine_wrapper!(get_d(solver), solver, get_p(solver), get__w4(solver); max_iter_factor = opt.equality_shift_retry_refinement)
        else
            false
        end
    end
    # δ_c alone must give an accurate solve; otherwise the joint schedule takes over
    if solve_status && del_c[b] != zero(T) && !started_dw
        solve_status = accurate_solve(solver)
    end

    while !solve_status
        @debug(get_logger(solver),"Primal-dual perturbed.")

        regularize_dual = should_regularize_dual(kkt, num_pos, num_zero, num_neg)
        # The dual block alone is singular when the primal block has its full positive inertia
        # and zero eigenvalues remain. A failed Cholesky-type factorization also reports zero
        # eigenvalues, but not with the primal inertia intact, so it takes the joint schedule.
        n_primal, n_dual = block_structure(kkt)
        dual_singular = num_zero != 0 && n_dual > 0 && num_pos == n_primal
        if dual_singular && regularize_dual && del_c[b] == zero(T)
            # Singular system (rank-deficient Jacobian): regularize the dual block only; do NOT
            # perturb the Hessian (matches Ipopt's separate delta_c path).
            del_c[b] = dc
        else
            # KKT systems that always want δ_c with a perturbation (condensed, Schur) keep it.
            regularize_dual && (del_c[b] = dc)
            # Wrong inertia (Hessian), or delta_c alone was insufficient: advance the delta_w schedule.
            if !started_dw
                del_w[b] = del_w_last[b] == zero(T) ? opt.first_hessian_perturbation :
                    max(opt.min_hessian_perturbation, opt.perturb_dec_fact * del_w_last[b])
                started_dw = true
            else
                del_w[b] = del_w[b] * (del_w_last[b] == zero(T) ? opt.perturb_inc_fact_first : opt.perturb_inc_fact)
                if del_w[b] > opt.max_hessian_perturbation
                    solver.icnt[b].k += 1
                    @debug(get_logger(solver), "Primal regularization is too big. Switching to restoration phase.")
                    return false
                end
            end
        end
        regularize_diagonal!(kkt, del_w[b] - del_w_prev, del_c[b] - del_c_prev)
        del_w_prev = del_w[b]
        del_c_prev = del_c[b]

        factorize_wrapper!(solver)
        num_pos, num_zero, num_neg = inertia(ls, b)

        solve_status = if is_inertia_correct(kkt, num_pos, num_zero, num_neg)
            solve_refine_wrapper!(get_d(solver), solver, get_p(solver), get__w4(solver))
        else
            false
        end
        if solve_status && del_c[b] != zero(T) && !started_dw
            solve_status = accurate_solve(solver)
        end
    end
    # The Jacobian counts as degenerate in this iteration when δ_c alone was enough.
    needed_dc = del_c[b] != zero(T) && !started_dw

    # Update the Jacobian-degeneracy determination (Ipopt degen_iters_max = 3).
    if needed_dc
        inertia_corrector.degen_iters[b] += 1
        inertia_corrector.degen_iters[b] >= DEGEN_ITERS_MAX && (inertia_corrector.jac_degenerate[b] = true)
    else
        inertia_corrector.degen_iters[b] = 0
    end

    del_w[b] != 0 && (del_w_last[b] = del_w[b])
    return true
end

function inertia_correction!(
    inertia_corrector::InertiaFree,
    solver::AbstractMadNLPSolver{T}
    ) where T
    M = allcolumns(solver)
    b = only(M)
    kkt = column(get_kkt(solver), b)
    opt = get_opt(solver)
    del_w, del_c, del_w_last = solver.del_w, solver.del_c, solver.del_w_last
    n_trial = 0
    del_w_prev = zero(T)
    del_c_prev = zero(T)
    del_w[b] = zero(T)
    del_c[b] = zero(T)

    @trace(get_logger(solver),"Inertia-free regularization started.")
    dx = primal(get_d(solver))
    p0 = inertia_corrector.p0
    d0 = inertia_corrector.d0
    t = inertia_corrector.t
    n = primal(d0)
    wx= inertia_corrector.wx
    g = inertia_corrector.g

    set_g_ifr!(solver,g)
    set_aug_rhs_ifr!(solver, get_kkt(solver), p0)

    factorize_wrapper!(solver)

    solve_status = solve_refine_wrapper!(
        d0, solver, p0, get__w3(solver),
    ) && solve_refine_wrapper!(
        get_d(solver), solver, get_p(solver), get__w4(solver),
    )
    copyto!(t,dx)
    foreach_column(axpy!, M, -one(eltype(t)), n, t)

    while !colmap!(solver._work.flag, curv_test, M, t, n, g, get_kkt(solver), wx, opt.inertia_free_tol)[b] || !solve_status
        @debug(get_logger(solver),"Primal-dual perturbed.")
        if n_trial == 0
            del_w[b] = del_w_last[b] == 0.0 ? opt.first_hessian_perturbation :
                max(opt.min_hessian_perturbation, opt.perturb_dec_fact * del_w_last[b])
        else
            del_w[b] = del_w[b] * (del_w_last[b] == 0.0 ? opt.perturb_inc_fact_first : opt.perturb_inc_fact)
            if del_w[b] > opt.max_hessian_perturbation
                solver.icnt[b].k += 1
                @debug(get_logger(solver),"Primal regularization is too big. Switching to restoration phase.")
                return false
            end
        end
        del_c[b] = opt.jacobian_regularization_value * solver.mu[b]^(opt.jacobian_regularization_exponent)
        regularize_diagonal!(kkt, del_w[b] - del_w_prev, del_c[b] - del_c_prev)
        del_w_prev = del_w[b]
        del_c_prev = del_c[b]

        factorize_wrapper!(solver)
        solve_status = solve_refine_wrapper!(
            d0, solver, p0, get__w3(solver)
        ) && solve_refine_wrapper!(
            get_d(solver), solver, get_p(solver), get__w4(solver)
        )
        copyto!(t,dx)
        foreach_column(axpy!, M, -one(eltype(t)), n, t)

        n_trial += 1
    end

    del_w[b] != 0 && (del_w_last[b] = del_w[b])
    return true
end

function inertia_correction!(
    inertia_corrector::InertiaIgnore,
    solver::AbstractMadNLPSolver{T}
    ) where T

    b = only(allcolumns(solver))
    kkt = column(get_kkt(solver), b)
    opt = get_opt(solver)
    del_w, del_c, del_w_last = solver.del_w, solver.del_c, solver.del_w_last
    n_trial = 0
    del_w_prev = zero(T)
    del_c_prev = zero(T)
    del_w[b] = zero(T)
    del_c[b] = zero(T)

    @trace(get_logger(solver),"Inertia-based regularization started.")

    factorize_wrapper!(solver)

    solve_status = solve_refine_wrapper!(
        get_d(solver), solver, get_p(solver), get__w4(solver),
    )
    while !solve_status
        @debug(get_logger(solver),"Primal-dual perturbed.")
        if n_trial == 0
            del_w[b] = del_w_last[b] == zero(T) ? opt.first_hessian_perturbation :
                max(opt.min_hessian_perturbation, opt.perturb_dec_fact * del_w_last[b])
        else
            del_w[b] = del_w[b] * (del_w_last[b] == zero(T) ? opt.perturb_inc_fact_first : opt.perturb_inc_fact)
            if del_w[b] > opt.max_hessian_perturbation
                solver.icnt[b].k += 1
                @debug(get_logger(solver),"Primal regularization is too big. Switching to restoration phase.")
                return false
            end
        end
        del_c[b] = opt.jacobian_regularization_value * solver.mu[b]^(opt.jacobian_regularization_exponent)
        regularize_diagonal!(kkt, del_w[b] - del_w_prev, del_c[b] - del_c_prev)
        del_w_prev = del_w[b]
        del_c_prev = del_c[b]

        factorize_wrapper!(solver)
        solve_status = solve_refine_wrapper!(
            get_d(solver), solver, get_p(solver), get__w4(solver)
        )
        n_trial += 1
    end
    del_w[b] != 0 && (del_w_last[b] = del_w[b])
    return true
end

function curv_test(t,n,g,kkt,wx,inertia_free_tol)
    mul_hess_blk!(wx, kkt, t)
    dot(wx,t) + max(dot(wx,n)-dot(g,n),0) - inertia_free_tol*dot(t,t) >=0
end
