
#=
    Regular filter line-search algorithm.
=#

# Moves the slacks of the trial point of each instance of the mask `M` onto the constraints, if
# every original row already holds to `slack_reset_tol`. A one-sided row whose g(x) lies inside its bound then has no slack
# residual, so that θ measures infeasibility and not how far the slack lags g(x).
function reset_slacks!(solver::AbstractMadNLPSolver{T}, M = copy!(solver._masks.sub, allcolumns(solver))) where {T}
    tol = get_opt(solver).slack_reset_tol
    xs = slack(get_x_trial(solver))
    xl = slack(get_xl(solver))
    xu = slack(get_xu(solver))
    c = get_c_trial(solver)
    cs = view(c, get_ind_ineq(solver), :)
    w = dual(get__w1(solver))
    ws = view(w, get_ind_ineq(solver), :)
    nrm = solver._work.norm

    # equality rows
    @masked M begin
        w .= c
        ws .= zero(T)
    end
    colmap!(nrm, norm, M, w, Inf)
    filter!(b -> nrm[b] <= tol, M)

    # inequality rows, at g(x) = c + s
    @masked M ws .= bound_violation.(cs .+ xs, xl, xu)
    colmap!(nrm, norm, M, ws, Inf)
    filter!(b -> nrm[b] <= tol, M)

    @masked M begin
        ws .= ifelse.(((cs .> 0) .& isinf.(xu)) .| ((cs .< 0) .& isinf.(xl)), cs, zero(T))
        xs .+= ws
        cs .-= ws
    end
    return
end

function filter_line_search!(solver::AbstractMadNLPSolver{T}, L) where {T}
    w = solver._work
    opt = get_opt(solver)
    theta = colmap!(w.theta, get_theta, L, get_c(solver))
    varphi = colmap!(w.varphi, get_varphi, L, solver.obj_val, get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), solver.mu)
    varphi_d = colmap!(
        w.varphi_d,
        get_varphi_d,
        L,
        primal(get_f(solver)),
        primal(get_x(solver)),
        primal(get_xl(solver)),
        primal(get_xu(solver)),
        primal(get_d(solver)),
        solver.mu,
    )
    alpha_max = colmap!(
        w.alpha_max,
        get_alpha_max,
        L,
        primal(get_x(solver)),
        primal(get_xl(solver)),
        primal(get_xu(solver)),
        primal(get_d(solver)),
        solver.tau,
    )
    colmap!(solver.alpha_z, get_alpha_z, L, get_zl_r(solver), get_zu_r(solver), dual_lb(get_d(solver)), dual_ub(get_d(solver)), solver.tau)
    colmap!(w.norm, get_rel_search_norm, L, primal(get_x(solver)), primal(get_d(solver)))
    theta_trial, varphi_trial = w.theta_trial, w.varphi_trial
    for b in L
        # During a watchdog, steps are accepted relative to the saved reference, as in Ipopt.
        if watchdog_active(solver, b)
            wd = watchdog_state(solver)
            theta[b], varphi[b], varphi_d[b] = wd.theta_ref[b], wd.varphi_ref[b], wd.varphi_d_ref[b]
        end
        w.alpha_min[b] = get_alpha_min(
            theta[b], varphi_d[b], solver.theta_min[b], opt.gamma_theta, opt.gamma_phi,
            opt.alpha_min_frac, opt.delta, opt.s_theta, opt.s_phi,
        )
        solver.icnt[b].l = 1
        solver.alpha[b] = alpha_max[b]
        theta_trial[b] = varphi_trial[b] = zero(T)
        w.small_search_norm[b] = w.norm[b] < 10 * eps(T)
        w.switching[b] = is_switching(varphi_d[b], solver.alpha[b], opt.s_phi, opt.delta, theta[b], opt.s_theta)
        w.armijo[b] = false
        w.unsuccessful[b] = false
    end

    # rounds of trial steps over the instances whose line search goes on
    soc = solver._masks.soc
    while any(L)

        foreach_column(copyto!, L, full(get_x_trial(solver)), full(get_x(solver)))
        foreach_column(axpy!, L, solver.alpha, primal(get_d(solver)), primal(get_x_trial(solver)))
        eval_f_wrapper!(solver, solver.obj_val_trial, get_x_trial(solver), L)
        eval_cons_wrapper!(solver, get_c_trial(solver), get_x_trial(solver), L)

        colmap!(theta_trial, get_theta, L, get_c_trial(solver))
        colmap!(varphi_trial, get_varphi, L, solver.obj_val_trial, get_x_trial_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_trial_ur(solver), solver.mu)

        empty!(soc)
        for b in L
            cnt = solver.icnt[b]
            w.armijo[b] = is_armijo(varphi_trial[b], varphi[b], opt.eta_phi, solver.alpha[b], varphi_d[b])

            # A tiny step is accepted and flagged; the barrier update then decreases μ once. During a
            # watchdog it is not an acceptance relative to the reference.
            if w.small_search_norm[b]
                cnt.tiny_step = true
                watchdog_active(solver, b) && (solver.ftype[b] = "w")
                _accept_step!(solver, L, b)
                continue
            end

            solver.ftype[b] = get_ftype(
                solver.filter[b], theta[b], theta_trial[b], varphi[b], varphi_trial[b], w.switching[b], w.armijo[b],
                solver.theta_min[b], opt.obj_max_inc, opt.gamma_theta, opt.gamma_phi,
                has_constraints(solver)
            )

            if solver.ftype[b] in ("f", "h")
                @trace(get_logger(solver), "Step accepted with type $(solver.ftype[b])")
                _accept_step!(solver, L, b)
                continue
            end

            # During a watchdog, the full step is taken tentatively (type "w") when it is not accepted.
            # A full step that cannot be evaluated ends the watchdog: backtracking against the
            # reference from a tentative point cannot succeed, so regular! rolls back instead.
            if watchdog_active(solver, b) && cnt.l == 1
                if is_valid(column(get_c_trial(solver), b)) && isfinite(varphi_trial[b]) && isfinite(theta_trial[b])
                    solver.ftype[b] = "w"
                    _accept_step!(solver, L, b)
                else
                    _end_line_search!(solver, L, b, RESTORE)
                end
                continue
            end

            if cnt.l == 1 && theta_trial[b] >= theta[b]
                push!(soc, b)
                continue
            end
            _backtrack!(solver, L, b)
        end

        # the second-order correction of the instances whose full step is rejected
        if any(soc)
            accepted = second_order_correction(solver, soc, alpha_max, theta, varphi, theta_trial, varphi_d, w.switching)
            for b in soc
                accepted[b] ? _accept_step!(solver, L, b) : _backtrack!(solver, L, b)
            end
        end
    end
    return
end

# The line search of instance `b` ends with `status`.
function _end_line_search!(solver::AbstractMadNLPSolver, L, b, status::Status)
    solver._work.status[b] = status
    drop!(L, b)
    return
end

# The step of instance `b` is accepted: the end of its line search.
function _accept_step!(solver::AbstractMadNLPSolver{T}, L, b) where {T}
    w = solver._work
    opt = get_opt(solver)
    cnt = solver.icnt[b]
    # this implements the heuristics in Section 3.2 of Ipopt paper.
    # Case I is only implemented
    if w.unsuccessful[b]
        if (cnt.unsuccessful_iterate += 1) >= 4
            if solver.theta_max[b] / 10 > w.theta_trial[b]
                @debug(get_logger(solver), "restarting filter")
                solver.theta_max[b] = solver.theta_max[b] / 10
                empty!(solver.filter[b])
                push!(solver.filter[b], (solver.theta_max[b], -Inf))
            end
            cnt.unsuccessful_iterate = 0
        end
    else
        cnt.unsuccessful_iterate = 0
    end

    # The filter is not augmented by a tentative watchdog step. A step that ends a watchdog
    # augments it as usual, with the switching and Armijo tests taken relative to the reference.
    # (Ipopt's reference-relative Armijo test uses the step length of the first watchdog step;
    # here it uses the current step length.)
    if (!w.switching[b] || !w.armijo[b]) && solver.ftype[b] != "w"
        @trace(get_logger(solver),"Augmenting filter.")
        augment_filter!(solver.filter[b], w.theta_trial[b], w.varphi_trial[b], opt.gamma_theta, opt.gamma_phi)
    end
    _end_line_search!(solver, L, b, LINESEARCH_SUCCEEDED)
    return
end

# The trial step of instance `b` is rejected: half the step, or the end of its line search.
function _backtrack!(solver::AbstractMadNLPSolver{T}, L, b) where {T}
    w = solver._work
    cnt = solver.icnt[b]
    w.unsuccessful[b] = true
    solver.alpha[b] /= 2
    cnt.l += 1
    if solver.alpha[b] < w.alpha_min[b]
        @debug(
            get_logger(solver),
            "Cannot find an acceptable step at iteration $(cnt.k). Switching to restoration phase.",
        )
        cnt.k += 1
        _end_line_search!(solver, L, b, RESTORE)
    else
        @trace(get_logger(solver), "Step rejected; proceed with the next trial step.")
        if solver.alpha[b] * norm(column(primal(get_d(solver)), b)) < eps(T) * 10
            if (cnt.restoration_fail_count += 1) >= 4
                _end_line_search!(
                    solver, L, b, cnt.acceptable_cnt > 0 ? SOLVED_TO_ACCEPTABLE_LEVEL : SEARCH_DIRECTION_BECOMES_TOO_SMALL,
                )
            else
                # (experimental) while giving up directly
                # we give MadNLP.jl second chance to explore
                # some possibility at the current iterate

                fill!(column(get_y(solver), b), zero(T))
                fill!(column(get_zl_r(solver), b), one(T))
                fill!(column(get_zu_r(solver), b), one(T))
                empty!(solver.filter[b])
                push!(solver.filter[b], (solver.theta_max[b], -Inf))
                cnt.k += 1

                _end_line_search!(solver, L, b, REGULAR)
            end
        end
    end
    return
end

#=
    Variant of filter line-search for feasibility restoration phase.
=#

function filter_line_search_RR!(solver::AbstractMadNLPSolver{T}, L) where {T}
    RR = get_RR(solver)
    w = solver._work
    opt = get_opt(solver)
    theta_R = colmap!(w.theta, get_theta_R, L, get_c(solver), RR.pp, RR.nn)
    varphi_R = colmap!(w.varphi, get_varphi_R, L, RR.obj_val_R, get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), RR.pp, RR.nn, RR.mu_R)
    varphi_d_R = colmap!(
        w.varphi_d,
        get_varphi_d_R,
        L,
        RR.f_R,
        primal(get_x(solver)),
        primal(get_xl(solver)),
        primal(get_xu(solver)),
        primal(get_d(solver)),
        RR.pp, RR.nn, RR.dpp, RR.dnn, RR.mu_R, opt.rho,
    )

    # set alpha_min
    alpha_max = colmap!(
        w.alpha_max,
        get_alpha_max_R,
        L,
        primal(get_x(solver)),
        primal(get_xl(solver)),
        primal(get_xu(solver)),
        primal(get_d(solver)),
        RR.pp,RR.dpp,RR.nn,RR.dnn,RR.tau_R,
    )
    colmap!(solver.alpha_z, get_alpha_z_R, L, get_zl_r(solver), get_zu_r(solver), dual_lb(get_d(solver)), dual_ub(get_d(solver)), RR.zp, RR.dzp, RR.zn, RR.dzn, RR.tau_R)
    colmap!(w.norm, get_rel_search_norm, L, primal(get_x(solver)), primal(get_d(solver)))
    theta_R_trial, varphi_R_trial = w.theta_trial, w.varphi_trial
    for b in L
        w.alpha_min[b] = get_alpha_min(
            theta_R[b], varphi_d_R[b], solver.theta_min[b], opt.gamma_theta, opt.gamma_phi,
            opt.alpha_min_frac, opt.delta, opt.s_theta, opt.s_phi,
        )
        solver.alpha[b] = alpha_max[b]
        solver.icnt[b].l = 1
        theta_R_trial[b] = varphi_R_trial[b] = zero(T)
        w.small_search_norm[b] = w.norm[b] < 10 * eps(T)
        w.switching[b] = is_switching(varphi_d_R[b], solver.alpha[b], opt.s_phi, opt.delta, theta_R[b], opt.s_theta)
        w.armijo[b] = false
    end

    while any(L)
        foreach_column(copyto!, L, full(get_x_trial(solver)), full(get_x(solver)))
        foreach_column(copyto!, L, RR.pp_trial, RR.pp)
        foreach_column(copyto!, L, RR.nn_trial, RR.nn)
        foreach_column(axpy!, L, solver.alpha, primal(get_d(solver)), primal(get_x_trial(solver)))
        foreach_column(axpy!, L, solver.alpha, RR.dpp, RR.pp_trial)
        foreach_column(axpy!, L, solver.alpha, RR.dnn, RR.nn_trial)

        colmap!(
            RR.obj_val_R_trial,
            get_obj_val_R,
            L,
            RR.pp_trial, RR.nn_trial, RR.D_R, primal(get_x_trial(solver)), RR.x_ref, opt.rho, RR.zeta
        )
        eval_cons_wrapper!(solver, get_c_trial(solver), get_x_trial(solver), L)
        colmap!(theta_R_trial, get_theta_R, L, get_c_trial(solver), RR.pp_trial, RR.nn_trial)
        colmap!(
            varphi_R_trial,
            get_varphi_R,
            L,
            RR.obj_val_R_trial,get_x_trial_lr(solver),get_xl_r(solver),get_xu_r(solver),get_x_trial_ur(solver),RR.pp_trial,RR.nn_trial,RR.mu_R)

        for b in L
            cnt = solver.icnt[b]
            w.armijo[b] = is_armijo(varphi_R_trial[b], varphi_R[b], opt.eta_phi, solver.alpha[b], varphi_d_R[b])

            if !w.small_search_norm[b]
                solver.ftype[b] = get_ftype(
                    RR.filter[b], theta_R[b], theta_R_trial[b], varphi_R[b], varphi_R_trial[b],
                    w.switching[b], w.armijo[b],
                    solver.theta_min[b], opt.obj_max_inc, opt.gamma_theta, opt.gamma_phi,
                    has_constraints(solver),
                )
            end
            if w.small_search_norm[b] || solver.ftype[b] in ["f", "h"]
                w.small_search_norm[b] || @trace(get_logger(solver), "Step accepted with type $(solver.ftype[b])")
                if !w.switching[b] || !w.armijo[b]
                    @trace(get_logger(solver), "Augmenting restoration phase filter.")
                    augment_filter!(RR.filter[b], theta_R_trial[b], varphi_R_trial[b], opt.gamma_theta, opt.gamma_phi)
                end
                _end_line_search!(solver, L, b, LINESEARCH_SUCCEEDED)
                continue
            end

            solver.alpha[b] /= 2
            cnt.l += 1
            if solver.alpha[b] < w.alpha_min[b]
                @debug(get_logger(solver), "Restoration phase cannot find an acceptable step at iteration $(cnt.k).")
                if (cnt.restoration_fail_count += 1) >= 4
                    _end_line_search!(solver, L, b, RESTORATION_FAILED)
                else
                    # (experimental) while giving up directly
                    # we give MadNLP.jl second chance to explore
                    # some possibility at the current iterate

                    fill!(column(get_y(solver), b), zero(T))
                    fill!(column(get_zl_r(solver), b), one(T))
                    fill!(column(get_zu_r(solver), b), one(T))
                    empty!(solver.filter[b])
                    push!(solver.filter[b], (solver.theta_max[b], -Inf))

                    cnt.k += 1
                    cnt.t += 1
                    _end_line_search!(solver, L, b, REGULAR)
                end
            else
                @trace(get_logger(solver), "Step rejected; proceed with the next trial step.")
                solver.alpha[b] < eps(T) * 10 && _end_line_search!(
                    solver, L, b, cnt.acceptable_cnt > 0 ? SOLVED_TO_ACCEPTABLE_LEVEL : SEARCH_DIRECTION_BECOMES_TOO_SMALL,
                )
            end
        end
    end

    return
end
