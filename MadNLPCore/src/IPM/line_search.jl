
#=
    Regular filter line-search algorithm.
=#

# Moves the slacks of the trial point onto the constraints, if every original row already holds
# to `slack_reset_tol`. A one-sided row whose g(x) lies inside its bound then has no slack
# residual, so that θ measures infeasibility and not how far the slack lags g(x).
function reset_slacks!(solver::AbstractMadNLPSolver{T}) where {T}
    M = allcolumns(solver)
    b = only(M)
    tol = get_opt(solver).slack_reset_tol
    xs = slack(get_x_trial(solver))
    xl = slack(get_xl(solver))
    xu = slack(get_xu(solver))
    c = get_c_trial(solver)
    cs = view(c, get_ind_ineq(solver), :)
    w = dual(get__w1(solver))
    ws = view(w, get_ind_ineq(solver), :)

    # equality rows
    w .= c
    ws .= zero(T)
    colmap!(solver._work.norm, norm, M, w, Inf)[b] > tol && return

    # inequality rows, at g(x) = c + s
    ws .= bound_violation.(cs .+ xs, xl, xu)
    colmap!(solver._work.norm, norm, M, ws, Inf)[b] > tol && return

    ws .= ifelse.(((cs .> 0) .& isinf.(xu)) .| ((cs .< 0) .& isinf.(xl)), cs, zero(T))
    xs .+= ws
    cs .-= ws
    return
end

function filter_line_search!(solver::AbstractMadNLPSolver{T}) where T
    M = allcolumns(solver)
    b = only(M)
    w = solver._work
    cnt = solver.icnt[b]
    theta = colmap!(w.theta, get_theta, M, get_c(solver))
    varphi = colmap!(w.varphi, get_varphi, M, solver.obj_val, get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), solver.mu)
    varphi_d = colmap!(
        w.varphi_d,
        get_varphi_d,
        M,
        primal(get_f(solver)),
        primal(get_x(solver)),
        primal(get_xl(solver)),
        primal(get_xu(solver)),
        primal(get_d(solver)),
        solver.mu,
    )
    # During a watchdog, steps are accepted relative to the saved reference, as in Ipopt.
    if watchdog_active(solver, b)
        wd = watchdog_state(solver)
        theta[b], varphi[b], varphi_d[b] = wd.theta_ref[b], wd.varphi_ref[b], wd.varphi_d_ref[b]
    end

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
    colmap!(solver.alpha_z, get_alpha_z, M, get_zl_r(solver), get_zu_r(solver), dual_lb(get_d(solver)), dual_ub(get_d(solver)), solver.tau)
    alpha_min = get_alpha_min(
        theta[b], varphi_d[b], solver.theta_min[b], get_opt(solver).gamma_theta, get_opt(solver).gamma_phi,
        get_opt(solver).alpha_min_frac, get_opt(solver).delta, get_opt(solver).s_theta, get_opt(solver).s_phi,
    )
    cnt.l = 1
    solver.alpha[b] = alpha_max[b]
    theta_trial, varphi_trial = w.theta_trial, w.varphi_trial
    theta_trial[b] = varphi_trial[b] = zero(T)
    small_search_norm = colmap!(w.norm, get_rel_search_norm, M, primal(get_x(solver)), primal(get_d(solver)))[b] < 10 * eps(T)
    switching_condition = is_switching(varphi_d[b], solver.alpha[b], get_opt(solver).s_phi, get_opt(solver).delta, theta[b], get_opt(solver).s_theta)
    armijo_condition = false
    unsuccessful_iterate = false

    while true

        copyto!(full(get_x_trial(solver)), full(get_x(solver)))
        foreach_column(axpy!, M, solver.alpha, primal(get_d(solver)), primal(get_x_trial(solver)))
        eval_f_wrapper!(solver, solver.obj_val_trial, get_x_trial(solver))
        eval_cons_wrapper!(solver, get_c_trial(solver), get_x_trial(solver))

        colmap!(theta_trial, get_theta, M, get_c_trial(solver))
        colmap!(varphi_trial, get_varphi, M, solver.obj_val_trial, get_x_trial_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_trial_ur(solver), solver.mu)
        armijo_condition = is_armijo(varphi_trial[b], varphi[b], get_opt(solver).eta_phi, solver.alpha[b], varphi_d[b])

        # A tiny step is accepted and flagged; the barrier update then decreases μ once. During a
        # watchdog it is not an acceptance relative to the reference.
        if small_search_norm
            cnt.tiny_step = true
            watchdog_active(solver, b) && (solver.ftype[b] = "w")
            break
        end

        solver.ftype[b] = get_ftype(
            solver.filter[b], theta[b], theta_trial[b], varphi[b], varphi_trial[b], switching_condition, armijo_condition,
            solver.theta_min[b], get_opt(solver).obj_max_inc, get_opt(solver).gamma_theta, get_opt(solver).gamma_phi,
            has_constraints(solver)
        )

        if solver.ftype[b] in ("f", "h")
            @trace(get_logger(solver), "Step accepted with type $(solver.ftype[b])")
            break
        end

        # During a watchdog, the full step is taken tentatively (type "w") when it is not accepted.
        # A full step that cannot be evaluated ends the watchdog: backtracking against the
        # reference from a tentative point cannot succeed, so regular! rolls back instead.
        if watchdog_active(solver, b) && cnt.l == 1
            if is_valid(column(get_c_trial(solver), b)) && isfinite(varphi_trial[b]) && isfinite(theta_trial[b])
                solver.ftype[b] = "w"
                break
            else
                return RESTORE
            end
        end

        if cnt.l == 1 && theta_trial[b] >= theta[b]
            if second_order_correction(
                solver,alpha_max,theta,varphi,theta_trial,varphi_d,switching_condition
            )
                break
            end
        end

        unsuccessful_iterate = true
        solver.alpha[b] /= 2
        cnt.l += 1
        if solver.alpha[b] < alpha_min
            @debug(
                get_logger(solver),
                "Cannot find an acceptable step at iteration $(cnt.k). Switching to restoration phase.",
            )
            cnt.k += 1
            return RESTORE
        else
            @trace(get_logger(solver),"Step rejected; proceed with the next trial step.")
            if solver.alpha[b] * colmap!(w.norm, norm, M, primal(get_d(solver)))[b] < eps(T) * 10
                if (cnt.restoration_fail_count += 1) >= 4
                    return cnt.acceptable_cnt > 0 ?
                        SOLVED_TO_ACCEPTABLE_LEVEL : SEARCH_DIRECTION_BECOMES_TOO_SMALL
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

                    return REGULAR
                end
            end
        end
    end

    # this implements the heuristics in Section 3.2 of Ipopt paper.
    # Case I is only implemented
    if unsuccessful_iterate
        if (cnt.unsuccessful_iterate += 1) >= 4
            if solver.theta_max[b] / 10 > theta_trial[b]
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
    if (!switching_condition || !armijo_condition) && solver.ftype[b] != "w"
        @trace(get_logger(solver),"Augmenting filter.")
        augment_filter!(solver.filter[b], theta_trial[b], varphi_trial[b], get_opt(solver).gamma_theta, get_opt(solver).gamma_phi)
    end

    return LINESEARCH_SUCCEEDED
end

#=
    Variant of filter line-search for feasibility restoration phase.
=#

function filter_line_search_RR!(solver::AbstractMadNLPSolver{T}) where T
    RR = get_RR(solver)
    M = allcolumns(solver)
    b = only(M)
    w = solver._work
    cnt = solver.icnt[b]
    theta_R = colmap!(w.theta, get_theta_R, M, get_c(solver), RR.pp, RR.nn)
    varphi_R = colmap!(w.varphi, get_varphi_R, M, RR.obj_val_R, get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), RR.pp, RR.nn, RR.mu_R)
    varphi_d_R = colmap!(
        w.varphi_d,
        get_varphi_d_R,
        M,
        RR.f_R,
        primal(get_x(solver)),
        primal(get_xl(solver)),
        primal(get_xu(solver)),
        primal(get_d(solver)),
        RR.pp,RR.nn,RR.dpp,RR.dnn,RR.mu_R,get_opt(solver).rho,
    )

    # set alpha_min
    alpha_max = colmap!(
        w.alpha_max,
        get_alpha_max_R,
        M,
        primal(get_x(solver)),
        primal(get_xl(solver)),
        primal(get_xu(solver)),
        primal(get_d(solver)),
        RR.pp,RR.dpp,RR.nn,RR.dnn,RR.tau_R,
    )
    colmap!(solver.alpha_z, get_alpha_z_R, M, get_zl_r(solver), get_zu_r(solver), dual_lb(get_d(solver)), dual_ub(get_d(solver)), RR.zp, RR.dzp, RR.zn, RR.dzn, RR.tau_R)
    alpha_min = get_alpha_min(
        theta_R[b], varphi_d_R[b], solver.theta_min[b], get_opt(solver).gamma_theta, get_opt(solver).gamma_phi,
        get_opt(solver).alpha_min_frac, get_opt(solver).delta, get_opt(solver).s_theta, get_opt(solver).s_phi,
    )

    solver.alpha[b] = alpha_max[b]
    cnt.l = 1
    theta_R_trial, varphi_R_trial = w.theta_trial, w.varphi_trial
    theta_R_trial[b] = varphi_R_trial[b] = zero(T)
    small_search_norm = colmap!(w.norm, get_rel_search_norm, M, primal(get_x(solver)), primal(get_d(solver)))[b] < 10 * eps(T)
    switching_condition = is_switching(varphi_d_R[b], solver.alpha[b], get_opt(solver).s_phi, get_opt(solver).delta, theta_R[b], get_opt(solver).s_theta)
    armijo_condition = false

    while true
        copyto!(full(get_x_trial(solver)), full(get_x(solver)))
        copyto!(RR.pp_trial,RR.pp)
        copyto!(RR.nn_trial,RR.nn)
        foreach_column(axpy!, M, solver.alpha, primal(get_d(solver)), primal(get_x_trial(solver)))
        foreach_column(axpy!, M, solver.alpha, RR.dpp, RR.pp_trial)
        foreach_column(axpy!, M, solver.alpha, RR.dnn, RR.nn_trial)

        colmap!(
            RR.obj_val_R_trial,
            get_obj_val_R,
            M,
            RR.pp_trial,RR.nn_trial,RR.D_R,primal(get_x_trial(solver)),RR.x_ref,get_opt(solver).rho,RR.zeta)
        eval_cons_wrapper!(solver, get_c_trial(solver), get_x_trial(solver))
        colmap!(theta_R_trial, get_theta_R, M, get_c_trial(solver), RR.pp_trial, RR.nn_trial)
        colmap!(
            varphi_R_trial,
            get_varphi_R,
            M,
            RR.obj_val_R_trial,get_x_trial_lr(solver),get_xl_r(solver),get_xu_r(solver),get_x_trial_ur(solver),RR.pp_trial,RR.nn_trial,RR.mu_R)

        armijo_condition = is_armijo(varphi_R_trial[b], varphi_R[b], get_opt(solver).eta_phi, solver.alpha[b], varphi_d_R[b])

        small_search_norm && break
        solver.ftype[b] = get_ftype(
            RR.filter[b], theta_R[b], theta_R_trial[b], varphi_R[b], varphi_R_trial[b],
            switching_condition, armijo_condition,
            solver.theta_min[b], get_opt(solver).obj_max_inc, get_opt(solver).gamma_theta, get_opt(solver).gamma_phi,
            has_constraints(solver),
        )
        solver.ftype[b] in ["f", "h"] && (@trace(get_logger(solver), "Step accepted with type $(solver.ftype[b])"); break)

        solver.alpha[b] /= 2
        cnt.l += 1
        if solver.alpha[b] < alpha_min
            @debug(get_logger(solver), "Restoration phase cannot find an acceptable step at iteration $(cnt.k).")
            if (cnt.restoration_fail_count += 1) >= 4
                return RESTORATION_FAILED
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
                return REGULAR
            end
        else
            @trace(get_logger(solver),"Step rejected; proceed with the next trial step.")
            solver.alpha[b] < eps(T) * 10 && return cnt.acceptable_cnt > 0 ?
                SOLVED_TO_ACCEPTABLE_LEVEL : SEARCH_DIRECTION_BECOMES_TOO_SMALL
        end
    end

    if !switching_condition || !armijo_condition
        @trace(get_logger(solver),"Augmenting restoration phase filter.")
        augment_filter!(RR.filter[b], theta_R_trial[b], varphi_R_trial[b], get_opt(solver).gamma_theta, get_opt(solver).gamma_phi)
    end

    return LINESEARCH_SUCCEEDED
end
