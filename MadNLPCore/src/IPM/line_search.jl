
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
    theta, varphi, varphi_d, alpha_max = w.theta, w.varphi, w.varphi_d, w.alpha_max
    colmaps!(
        L,
        (theta, get_theta, get_c(solver)),
        (varphi, get_varphi, solver.obj_val, get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), solver.mu),
        (varphi_d, get_varphi_d, primal(get_f(solver)), primal(get_x(solver)), primal(get_xl(solver)), primal(get_xu(solver)), primal(get_d(solver)), solver.mu),
        (alpha_max, get_alpha_max, primal(get_x(solver)), primal(get_xl(solver)), primal(get_xu(solver)), primal(get_d(solver)), solver.tau),
        (solver.alpha_z, get_alpha_z, get_zl_r(solver), get_zu_r(solver), dual_lb(get_d(solver)), dual_ub(get_d(solver)), solver.tau),
        (w.norm, get_rel_search_norm, primal(get_x(solver)), primal(get_d(solver))),
    )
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

        foreach_column(_trial_point!, L, get_x_trial(solver), get_x(solver), solver.alpha, get_d(solver))
        eval_f_wrapper!(solver, solver.obj_val_trial, get_x_trial(solver), L)
        eval_cons_wrapper!(solver, get_c_trial(solver), get_x_trial(solver), L)

        colmaps!(
            L,
            (theta_trial, get_theta, get_c_trial(solver)),
            (varphi_trial, get_varphi, solver.obj_val_trial, get_x_trial_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_trial_ur(solver), solver.mu),
        )

        empty!(soc)
        for b in L
            w.backtrack[b] = false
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
            w.backtrack[b] = true
        end

        # the second-order correction of the instances whose full step is rejected
        if any(soc)
            accepted = second_order_correction(solver, soc, alpha_max, theta, varphi, theta_trial, varphi_d, w.switching)
            for b in soc
                accepted[b] ? _accept_step!(solver, L, b) : (w.backtrack[b] = true)
            end
        end
        _backtrack!(solver, L, mask!(b -> w.backtrack[b], solver._masks.backtrack, L))
    end
    return
end

# the trial point of one instance at the step length `alpha` along the direction `d`
function _trial_point!(x_trial, x, alpha, d)
    copyto!(full(x_trial), full(x))
    axpy!(alpha, primal(d), primal(x_trial))
    return x_trial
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

# The trial steps of the instances of the mask `K` are rejected: half the step, or the end of the
# line search of an instance.
function _backtrack!(solver::AbstractMadNLPSolver{T}, L, K) where {T}
    w = solver._work
    for b in K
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
            drop!(K, b)
        end
    end
    norm_d = colmap!(w.norm_d, norm, K, primal(get_d(solver)))
    for b in K
        cnt = solver.icnt[b]
        @trace(get_logger(solver), "Step rejected; proceed with the next trial step.")
        if solver.alpha[b] * norm_d[b] < eps(T) * 10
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
    theta_R, varphi_R, varphi_d_R, alpha_max = w.theta, w.varphi, w.varphi_d, w.alpha_max
    x, xl, xu, dx = primal(get_x(solver)), primal(get_xl(solver)), primal(get_xu(solver)), primal(get_d(solver))
    colmaps!(
        L,
        (theta_R, get_theta_R, get_c(solver), RR.pp, RR.nn),
        (varphi_R, get_varphi_R, RR.obj_val_R, get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), RR.pp, RR.nn, RR.mu_R),
        (varphi_d_R, get_varphi_d_R, RR.f_R, x, xl, xu, dx, RR.pp, RR.nn, RR.dpp, RR.dnn, RR.mu_R, opt.rho),
        # set alpha_min
        (alpha_max, get_alpha_max_R, x, xl, xu, dx, RR.pp, RR.dpp, RR.nn, RR.dnn, RR.tau_R),
        (solver.alpha_z, get_alpha_z_R, get_zl_r(solver), get_zu_r(solver), dual_lb(get_d(solver)), dual_ub(get_d(solver)), RR.zp, RR.dzp, RR.zn, RR.dzn, RR.tau_R),
        (w.norm, get_rel_search_norm, x, dx),
    )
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

        eval_cons_wrapper!(solver, get_c_trial(solver), get_x_trial(solver), L)
        colmaps!(
            L,
            (RR.obj_val_R_trial, get_obj_val_R, RR.pp_trial, RR.nn_trial, RR.D_R, primal(get_x_trial(solver)), RR.x_ref, opt.rho, RR.zeta),
            (theta_R_trial, get_theta_R, get_c_trial(solver), RR.pp_trial, RR.nn_trial),
            (
                varphi_R_trial, get_varphi_R, RR.obj_val_R_trial, get_x_trial_lr(solver), get_xl_r(solver), get_xu_r(solver),
                get_x_trial_ur(solver), RR.pp_trial, RR.nn_trial, RR.mu_R,
            ),
        )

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
