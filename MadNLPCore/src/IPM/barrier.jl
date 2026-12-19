
"""
    update_barrier!(barrier::AbstractBarrierUpdate{T}, solver::AbstractMadNLPSolver{T}, sc) where T

Update barrier using the rule in `barrier`, with the scaling `sc[b]` of the complementarity of
each instance `b`. Store the results in `solver.mu`.

"""
function update_barrier! end

# Implement monotone update in a dedicated function as this code is reused
# throughout all the barrier updates.
function _update_monotone!(barrier::AbstractBarrierUpdate{T}, solver::AbstractMadNLPSolver{T}, sc) where {T}
    M = allcolumns(solver)
    mu = solver.mu
    compl_args = (get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_xu_r(solver), get_x_ur(solver), get_zu_r(solver))
    colmap!(solver.inf_compl_mu, get_inf_compl, M, compl_args..., mu, sc)
    for b in M
        # After a tiny step, μ decreases once even if the barrier sub-problem is not solved. This is
        # a simplified form of Ipopt's tiny_step_flag, which waits for a second consecutive tiny step.
        tiny = solver.icnt[b].tiny_step
        solver.icnt[b].tiny_step = false
        while (mu[b] > max((barrier.mu_min::T), get_opt(solver).tol / 10)) &&
                (tiny || get_inf_barrier(instance(solver, b)) <= get_opt(solver).barrier_tol_factor * mu[b])
            tiny = false
            mu_new = get_mu(
                mu[b],
                (barrier.mu_min::T),
                (barrier.mu_linear_decrease_factor::T),
                (barrier.mu_superlinear_decrease_power::T),
                get_opt(solver).tol,
                get_opt(solver).barrier_tol_factor,
            )
            # At the floor, μ cannot decrease further
            mu_new == mu[b] && break
            mu[b] = mu_new
            solver.tau[b] = get_tau(mu_new, get_opt(solver).tau_min)
            # Re-evaluate the barrier error with the new barrier parameter
            colmap!(solver.inf_compl_mu, get_inf_compl, b:b, compl_args..., mu, sc)
            empty!(solver.filter[b])
            push!(solver.filter[b], (solver.theta_max[b], -Inf))
        end
    end
    return
end

# Implement monotone update for feasibility restoration.
# N.B: we always fall back to monotone update for restoration, no matter
# the barrier update being used in the regular phase.
function _update_monotone_RR!(barrier::AbstractBarrierUpdate{T}, solver::AbstractMadNLPSolver{T}, sc) where {T}
    RR = get_RR(solver)
    M = allcolumns(solver)
    compl_R_args = (
        get_x_lr(solver),
        get_xl_r(solver),
        get_zl_r(solver),
        get_xu_r(solver),
        get_x_ur(solver),
        get_zu_r(solver),
        RR.pp,
        RR.zp,
        RR.nn,
        RR.zn,
    )
    inf_compl_mu_R = colmap!(solver._work.inf_compl_mu_R, get_inf_compl_R, M, compl_R_args..., RR.mu_R, sc)
    for b in M
        while RR.mu_R[b] >= (barrier.mu_min::T) &&
                max(RR.inf_pr_R[b], RR.inf_du_R[b], inf_compl_mu_R[b]) <= get_opt(solver).barrier_tol_factor * RR.mu_R[b]
            mu_R = get_mu(
                RR.mu_R[b],
                (barrier.mu_min::T),
                (barrier.mu_linear_decrease_factor::T),
                (barrier.mu_superlinear_decrease_power::T),
                get_opt(solver).tol,
                get_opt(solver).barrier_tol_factor,
            )
            # At the floor, μ cannot decrease further
            mu_R == RR.mu_R[b] && break
            RR.mu_R[b] = mu_R
            colmap!(inf_compl_mu_R, get_inf_compl_R, b:b, compl_R_args..., RR.mu_R, sc)
            RR.tau_R[b] = max(get_opt(solver).tau_min, 1 - RR.mu_R[b])
            RR.zeta[b] = sqrt(RR.mu_R[b])
            empty!(RR.filter[b])
            push!(RR.filter[b], (solver.theta_max[b], -Inf))
        end
    end
    return
end

function update_barrier!(barrier::MonotoneUpdate{T}, solver::AbstractMadNLPSolver{T}, sc) where {T}
    _update_monotone!(barrier, solver, sc)
end

#=
    Adaptive updates
=#

# The average complementarity of each instance of the mask `M`
average_complementarity!(solver::AbstractMadNLPSolver, M) = colmap!(
    solver._work.mu_avg, get_average_complementarity, M,
    get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_x_ur(solver), get_xu_r(solver), get_zu_r(solver),
)

# Initial barrier parameter used when we fallback to the monotone barrier update.
function get_fixed_mu(solver::AbstractMadNLPSolver{T}, barrier::AbstractAdaptiveUpdate{T}) where T
    M = allcolumns(solver)
    mu = T(0.8) * average_complementarity!(solver, M)[only(M)]
    return clamp(mu, (barrier.mu_min::T), (barrier.mu_max::T))
end

_monotone_mu_decrease_max(barrier::AbstractAdaptiveUpdate{T}) where {T} =
    hasproperty(barrier, :monotone_mu_decrease_max) ? T(barrier.monotone_mu_decrease_max) : T(Inf)
_kkt_error(solver) = max(get_inf_pr(solver), get_inf_du(solver), get_inf_compl(solver))

function _check_progress(barrier::AbstractAdaptiveUpdate{T}, solver::AbstractMadNLPSolver{T}) where T
    if !barrier.globalization
        return true
    end
    kappa_1 = T(1e-5) # filter margin width
    kappa_2 = T(1.0)  # filter margin maximum width
    M = allcolumns(solver)
    b = only(M)
    # Check current progress using filter line search
    theta = colmap!(solver._work.theta, get_theta, M, get_c(solver))[b]
    varphi = colmap!(solver._work.varphi, get_varphi, M, solver.obj_val, get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), solver.mu)[b]
    kkt_error = _kkt_error(instance(solver, b))
    delta = kappa_1 * min(kappa_2, kkt_error)
    return is_filter_acceptable(solver.filter[b], theta + delta, varphi + delta)
end

function update_barrier!(barrier::AbstractAdaptiveUpdate{T}, solver::AbstractMadNLPSolver{T}, sc) where {T}
    M = allcolumns(solver)
    b = only(M)
    mu = solver.mu
    compl_args = (get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_xu_r(solver), get_x_ur(solver), get_zu_r(solver))
    old_mu = mu[b]
    state = solver.barrier_state[b]
    progress = _check_progress(barrier, solver)
    # Update state of barrier algorithm
    if !state.free_mode
        # The filter is reset whenever mu changes, so the progress test alone passes right after
        # a monotone decrease. Leave only after a filter entry and a decrease of the KKT error, or,
        # when the steps are f-type (theta <= theta_min), once the barrier subproblem is solved.
        colmap!(solver.inf_compl_mu, get_inf_compl, M, compl_args..., mu, sc)
        entry = length(solver.filter[b]) > 1 && _kkt_error(instance(solver, b)) <= barrier.kkt_reduction * state.kkt_ref
        subproblem_solved = colmap!(solver._work.theta, get_theta, M, get_c(solver))[b] <= solver.theta_min[b] &&
            get_inf_barrier(instance(solver, b)) <= get_opt(solver).barrier_tol_factor * mu[b]
        if progress && (!barrier.globalization || entry || subproblem_solved)
            @trace(get_logger(solver), "Moving adaptive barrier back to free mode.")
            state.free_mode = true
        else
            _update_monotone!(barrier, solver, sc)
            # at most monotone_mu_decrease_max per iteration
            mu_floor = old_mu / _monotone_mu_decrease_max(barrier)
            if mu[b] < mu_floor
                mu[b] = mu_floor
                colmap!(solver.inf_compl_mu, get_inf_compl, M, compl_args..., mu, sc)
            end
        end
    else
        if !progress
            @trace(get_logger(solver), "Moving adaptive barrier to monotone mode.")
            state.free_mode = false
            state.kkt_ref = _kkt_error(instance(solver, b))
            # Reset barrier parameter using current average complementarity
            mu[b] = get_fixed_mu(solver, barrier)
        else
            @trace(get_logger(solver), "Keeping adaptive barrier in free mode.")
        end
    end
    if state.free_mode
        mu[b] = get_adaptive_mu(solver, barrier)
    end
    # Update tau and reset filter if barrier has been updated
    if mu[b] != old_mu
        solver.tau[b] = get_tau(mu[b], get_opt(solver).tau_min)
        empty!(solver.filter[b])
        push!(solver.filter[b], (solver.theta_max[b], -Inf))
    end
    return
end

# Evaluate the linear quality function described in [Nocedal2009, Eq. (4.2)]
function _evaluate_quality_function(solver::AbstractMadNLPSolver{T}, sigma, step_aff, step_cen, res_primal, res_dual) where T
    n, m = get_n(solver), get_m(solver)
    nlb, nub = get_nlb(solver), get_nub(solver)
    tau = get_tau(solver)
    d = get_d(solver) # Load buffer
    # Δ(σ) = Δ_aff + σ Δ_cen
    full(d) .= full(step_aff) .+ sigma .* full(step_cen)
    # Primal step
    alpha_pr = get_alpha_max(
        primal(get_x(solver)),
        primal(get_xl(solver)),
        primal(get_xu(solver)),
        primal(d),
        tau,
    )
    # Dual step
    alpha_du = get_alpha_z(
        get_zl_r(solver),
        get_zu_r(solver),
        dual_lb(d),
        dual_ub(d),
        tau,
    )
    # ||(X + αp ΔX - Xl) (Zl + αd ΔZl)||^2
    inf_compl_lb = mapreduce(
        (x, xl, dx, z, dz) -> ((x + alpha_pr * dx - xl) * (z + alpha_du * dz))^2,
        +,
        get_x_lr(solver), get_xl_r(solver), get_dx_lr(solver), get_zl_r(solver), dual_lb(d);
        init=zero(T),
    )

    # ||(Xu - X - αp ΔX) (Zu + αd ΔZu)||^2
    inf_compl_ub = mapreduce(
        (x, xu, dx, z, dz) -> ((xu - x - alpha_pr * dx) * (z + alpha_du * dz))^2,
        +,
        get_x_ur(solver), get_xu_r(solver), get_dx_ur(solver), get_zu_r(solver), dual_ub(d);
        init=zero(T),
    )
    # Primal infeasibility
    inf_pr = (m > 0) ? (one(T) - alpha_pr)^2 * res_primal^2 / m : zero(T)
    # Dual infeasibility
    inf_du = (one(T) - alpha_du)^2 * res_dual^2 / n
    # Complementarity infeasibility
    inf_compl = (inf_compl_lb + inf_compl_ub ) / (nlb + nub)

    @debug(get_logger(solver), @sprintf("sigma=%4.1e inf_pr=%4.2e inf_du=%4.2e inf_cc=%4.2e a_pr=%4.2e a_du=%4.2e", sigma, inf_pr, inf_du, inf_compl, alpha_pr, alpha_du))

    # Return quality function qL defined in Eq. (4.2)
    return inf_du + inf_pr + inf_compl
end

# Golden-section search algorithm to find a minimum of the linear quality function.
# The algorithm assumes the quality function is unimodal.
function _run_golden_search!(solver::AbstractMadNLPSolver{T}, barrier, sigma_lb, sigma_ub, step_aff, step_cen, res_primal, res_dual) where T
    gfac = (3 - sqrt(T(5))) / 2
    sigma_1, sigma_2 = sigma_lb, sigma_ub
    # Initiate Golden search
    phi_1 = _evaluate_quality_function(solver, sigma_1, step_aff, step_cen, res_primal, res_dual)
    phi_2 = _evaluate_quality_function(solver, sigma_2, step_aff, step_cen, res_primal, res_dual)
    sigma_1_in, sigma_2_in, phi_1_in, phi_2_in = sigma_1, sigma_2, phi_1, phi_2
    sigma_mid1 = sigma_lb + gfac * (sigma_ub - sigma_lb)
    sigma_mid2 = sigma_lb + (one(T) - gfac) * (sigma_ub - sigma_lb)
    phi_mid1 = _evaluate_quality_function(solver, sigma_mid1, step_aff, step_cen, res_primal, res_dual)
    phi_mid2 = _evaluate_quality_function(solver, sigma_mid2, step_aff, step_cen, res_primal, res_dual)
    # Run Golden search
    for i in 1:barrier.max_gs_iter
        if phi_mid1 > phi_mid2
            sigma_1 = sigma_mid1
            phi_1 = phi_mid1
            sigma_mid1 = sigma_mid2
            sigma_mid2 = sigma_1 + (one(T) - gfac) * (sigma_2 - sigma_1)
            phi_mid1 = phi_mid2
            phi_mid2 = _evaluate_quality_function(solver, sigma_mid2, step_aff, step_cen, res_primal, res_dual)
        else
            sigma_2 = sigma_mid2
            phi_2 = phi_mid2
            sigma_mid2 = sigma_mid1
            sigma_mid1 = sigma_1 + gfac * (sigma_2 - sigma_1)
            phi_mid2 = phi_mid1
            phi_mid1 = _evaluate_quality_function(solver, sigma_mid1, step_aff, step_cen, res_primal, res_dual)
        end
        if (sigma_2 - sigma_1 < barrier.sigma_tol * sigma_2)
            break
        end
    end
    # Compute final sigma
    sigma, phi = phi_mid1 < phi_mid2 ? (sigma_mid1, phi_mid1) : (sigma_mid2, phi_mid2)
    # Take into account that most the time the algorithm hasn't converged.
    if sigma_2 == sigma_2_in && phi_2_in < phi
        sigma = sigma_2_in
    elseif sigma_1 == sigma_1_in && phi_1_in < phi
        sigma = sigma_1_in
    end
    return sigma
end

# mu: one number, or a number per instance
function set_centering_aug_rhs!(solver::AbstractMadNLPSolver, kkt::AbstractKKTSystem, mu)
    px = primal(get_p(solver))
    py = dual(get_p(solver))
    pzl = dual_lb(get_p(solver))
    pzu = dual_ub(get_p(solver))
    px .= 0
    py .= 0
    foreach_column(allcolumns(solver), pzl, pzu, mu) do pzl, pzu, mu
        pzl .= mu
        pzu .= -mu
    end
    return
end

function get_adaptive_mu(solver::AbstractMadNLPSolver{T}, barrier::QualityFunctionUpdate{T}) where T
    # No inequality constraint: early return as barrier update is useless
    if get_nlb(solver) + get_nub(solver) == 0
        return barrier.mu_min
    end
    M = allcolumns(solver)
    b = only(M)
    step_aff = get__w3(solver) # buffer 1
    step_cen = get__w4(solver) # buffer 2
    # The solves below use the last factorization of the KKT system. When the duals start at zero,
    # nothing has factorized it yet (the least-squares dual initialization would have): factorize
    # the current system first.
    if solver.icnt[b].factorization_cnt == 0
        set_aug_diagonal!(get_kkt(solver), solver)
        factorize_wrapper!(solver)
    end
    # Affine step
    set_aug_rhs!(solver, get_kkt(solver), get_c(solver), zero(T))
    # Get primal and dual infeasibility directly from the values in RHS p
    res_primal = colmap!(solver._work.res_primal, norm, M, dual(get_p(solver)))
    res_dual = colmap!(solver._work.res_dual, norm, M, primal(get_p(solver)))
    # Get approximate solution without iterative refinement
    copyto!(full(step_aff), full(get_p(solver)))
    @timed_region get_cnt(solver) :linear_solver_time @timed_region get_cnt(solver) :solve_time solve_kkt!(get_kkt(solver), step_aff, M)
    # Get average complementarity
    mu = average_complementarity!(solver, M)
    # Centering step
    set_centering_aug_rhs!(solver, get_kkt(solver), mu)
    # NOTE(@anton) Ipopt also applies the dual infeasibility perturbation for some reason???
    foreach_column(dual_inf_perturbation!, M, primal(get_p(solver)), get_ind_llb(solver), get_ind_uub(solver), mu, get_opt(solver).kappa_d)
    # Get (again) approximate solution without iterative refinement
    copyto!(full(step_cen), full(get_p(solver)))
    @timed_region get_cnt(solver) :linear_solver_time @timed_region get_cnt(solver) :solve_time solve_kkt!(get_kkt(solver), step_cen, M)
    # The search of instance b, on its vectors
    s, step_aff, step_cen, res_primal, res_dual, mu = instance(solver, b), column(step_aff, b), column(step_cen, b), res_primal[b], res_dual[b], mu[b]
    # Refine the search interval using Ipopt's heuristics
    # First, check if sigma is greater than 1.
    phi1 = _evaluate_quality_function(s, one(T), step_aff, step_cen, res_primal, res_dual)
    sigma_1m = one(T) - T(1e-4)
    phi1m = _evaluate_quality_function(s, sigma_1m, step_aff, step_cen, res_primal, res_dual)
    # Restrict search interval
    if phi1m > phi1
        sigma_min = one(T)
        sigma_max = min(barrier.sigma_max, barrier.mu_max / mu)
    else
        # μ_new = σ μ_avg ≥ μ / mu_decrease_max, μ the current barrier parameter
        sigma_min = max(barrier.sigma_min, barrier.mu_min / mu, get_mu(s) / (barrier.mu_decrease_max * mu))
        sigma_max = min(max(sigma_min, sigma_1m), barrier.mu_max / mu)
    end
    # Run Golden-section search (assume the quality function is unimodal)
    sigma_opt = _run_golden_search!(s, barrier, sigma_min, sigma_max, step_aff, step_cen, res_primal, res_dual)
    # Increment counter
    get_barrier_state(s).n_update += 1
    return clamp(sigma_opt * mu, barrier.mu_min, barrier.mu_max)
end

function get_adaptive_mu(solver::AbstractMadNLPSolver{T}, barrier::LOQOUpdate{T}) where T
    # No inequality constraint: early return as barrier update is useless
    if get_nlb(solver) + get_nub(solver) == 0
        return barrier.mu_min
    end
    M = allcolumns(solver)
    b = only(M)
    mu = average_complementarity!(solver, M)[b] # get average complementarity.
    ncc = get_nlb(solver) + get_nub(solver)
    min_cc = colmap!(
        solver._work.min_compl, get_min_complementarity, M,
        get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_x_ur(solver), get_xu_r(solver), get_zu_r(solver),
    )[b]
    xi = min_cc/mu
    sigma = barrier.gamma*min((1-barrier.r)*((1-xi)/xi),2)^3
    mu = clamp(sigma * mu, barrier.mu_min, barrier.mu_max)
    return mu
end
