
"""
    update_barrier!(barrier::AbstractBarrierUpdate{T}, solver::AbstractMadNLPSolver{T}, sc, M) where T

Update barrier using the rule in `barrier` for each instance `b` of the mask `M`, with the
scaling `sc[b]` of its complementarity. Store the results in `solver.mu`.

"""
function update_barrier! end

# Implement monotone update in a dedicated function as this code is reused
# throughout all the barrier updates.
function _update_monotone!(barrier::AbstractBarrierUpdate{T}, solver::AbstractMadNLPSolver{T}, sc, M = allcolumns(solver)) where {T}
    mu = solver.mu
    tiny = solver._work.tiny
    compl_args = (get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_xu_r(solver), get_x_ur(solver), get_zu_r(solver))
    colmap!(solver.inf_compl_mu, get_inf_compl, M, compl_args..., mu, sc)
    for b in M
        # After a tiny step, μ decreases once even if the barrier sub-problem is not solved. This is
        # a simplified form of Ipopt's tiny_step_flag, which waits for a second consecutive tiny step.
        tiny[b] = solver.icnt[b].tiny_step
        solver.icnt[b].tiny_step = false
    end
    # rounds of decreases over the instances whose barrier sub-problem is solved
    D = copy!(solver._masks.monotone, M)
    while any(D)
        for b in D
            if !(
                    (mu[b] > max((barrier.mu_min::T), get_opt(solver).tol / 10)) &&
                        (tiny[b] || get_inf_barrier(instance(solver, b)) <= get_opt(solver).barrier_tol_factor * mu[b])
                )
                drop!(D, b)
                continue
            end
            tiny[b] = false
            mu_new = get_mu(
                mu[b],
                (barrier.mu_min::T),
                (barrier.mu_linear_decrease_factor::T),
                (barrier.mu_superlinear_decrease_power::T),
                get_opt(solver).tol,
                get_opt(solver).barrier_tol_factor,
            )
            # At the floor, μ cannot decrease further
            if mu_new == mu[b]
                drop!(D, b)
                continue
            end
            mu[b] = mu_new
            solver.tau[b] = get_tau(mu_new, get_opt(solver).tau_min)
        end
        # Re-evaluate the barrier error with the new barrier parameter
        colmap!(solver.inf_compl_mu, get_inf_compl, D, compl_args..., mu, sc)
        for b in D
            empty!(solver.filter[b])
            push!(solver.filter[b], (solver.theta_max[b], -Inf))
        end
    end
    return
end

# Implement monotone update for feasibility restoration.
# N.B: we always fall back to monotone update for restoration, no matter
# the barrier update being used in the regular phase.
function _update_monotone_RR!(barrier::AbstractBarrierUpdate{T}, solver::AbstractMadNLPSolver{T}, sc, M) where {T}
    RR = get_RR(solver)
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
    # rounds of decreases over the instances whose barrier sub-problem is solved
    D = copy!(solver._masks.monotone, M)
    while any(D)
        for b in D
            if !(
                    RR.mu_R[b] >= (barrier.mu_min::T) &&
                        max(RR.inf_pr_R[b], RR.inf_du_R[b], inf_compl_mu_R[b]) <= get_opt(solver).barrier_tol_factor * RR.mu_R[b]
                )
                drop!(D, b)
                continue
            end
            mu_R = get_mu(
                RR.mu_R[b],
                (barrier.mu_min::T),
                (barrier.mu_linear_decrease_factor::T),
                (barrier.mu_superlinear_decrease_power::T),
                get_opt(solver).tol,
                get_opt(solver).barrier_tol_factor,
            )
            # At the floor, μ cannot decrease further
            if mu_R == RR.mu_R[b]
                drop!(D, b)
                continue
            end
            RR.mu_R[b] = mu_R
        end
        colmap!(inf_compl_mu_R, get_inf_compl_R, D, compl_R_args..., RR.mu_R, sc)
        for b in D
            RR.tau_R[b] = max(get_opt(solver).tau_min, 1 - RR.mu_R[b])
            RR.zeta[b] = sqrt(RR.mu_R[b])
            empty!(RR.filter[b])
            push!(RR.filter[b], (solver.theta_max[b], -Inf))
        end
    end
    return
end

function update_barrier!(barrier::MonotoneUpdate{T}, solver::AbstractMadNLPSolver{T}, sc, M = allcolumns(solver)) where {T}
    return _update_monotone!(barrier, solver, sc, M)
end

#=
    Adaptive updates
=#

# The average complementarity of each instance of the mask `M`, in `solver._work.mu_avg`
average_complementarity!(solver::AbstractMadNLPSolver, M) = colmap!(_average_complementarity(solver)..., M, _average_complementarity_args(solver)...)
_average_complementarity(solver) = (solver._work.mu_avg, get_average_complementarity)
_average_complementarity_args(solver) = (get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_x_ur(solver), get_xu_r(solver), get_zu_r(solver))

# Initial barrier parameter used when we fallback to the monotone barrier update.
function set_fixed_mu!(solver::AbstractMadNLPSolver{T}, barrier::AbstractAdaptiveUpdate{T}, M) where {T}
    mu_avg = average_complementarity!(solver, M)
    for b in M
        solver.mu[b] = clamp(T(0.8) * mu_avg[b], (barrier.mu_min::T), (barrier.mu_max::T))
    end
    return
end

_monotone_mu_decrease_max(barrier::AbstractAdaptiveUpdate{T}) where {T} =
    hasproperty(barrier, :monotone_mu_decrease_max) ? T(barrier.monotone_mu_decrease_max) : T(Inf)
_kkt_error(solver) = max(get_inf_pr(solver), get_inf_du(solver), get_inf_compl(solver))

function _check_progress(barrier::AbstractAdaptiveUpdate{T}, solver::AbstractMadNLPSolver{T}, M = allcolumns(solver)) where {T}
    progress = solver._work.progress
    if !barrier.globalization
        for b in M
            progress[b] = true
        end
        return progress
    end
    kappa_1 = T(1e-5) # filter margin width
    kappa_2 = T(1.0)  # filter margin maximum width
    # Check current progress using filter line search
    theta, varphi = solver._work.theta, solver._work.varphi
    colmaps!(
        M,
        (theta, get_theta, get_c(solver)),
        (varphi, get_varphi, solver.obj_val, get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), solver.mu),
    )
    for b in M
        kkt_error = _kkt_error(instance(solver, b))
        delta = kappa_1 * min(kappa_2, kkt_error)
        progress[b] = is_filter_acceptable(solver.filter[b], theta[b] + delta, varphi[b] + delta)
    end
    return progress
end

function update_barrier!(barrier::AbstractAdaptiveUpdate{T}, solver::AbstractMadNLPSolver{T}, sc, M = allcolumns(solver)) where {T}
    mu = solver.mu
    old_mu = solver._work.old_mu
    for b in M
        old_mu[b] = mu[b]
    end
    compl_args = (get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_xu_r(solver), get_x_ur(solver), get_zu_r(solver))
    progress = _check_progress(barrier, solver, M)
    S = solver._masks.barrier
    # Update state of barrier algorithm. In monotone mode: the filter is reset whenever mu changes,
    # so the progress test alone passes right after a monotone decrease. Leave only after a filter
    # entry and a decrease of the KKT error, or, when the steps are f-type (theta <= theta_min), once
    # the barrier subproblem is solved.
    mask!(b -> !solver.barrier_state[b].free_mode, S, M)
    theta = solver._work.theta
    colmaps!(S, (solver.inf_compl_mu, get_inf_compl, compl_args..., mu, sc), (theta, get_theta, get_c(solver)))
    for b in S
        state = solver.barrier_state[b]
        entry = length(solver.filter[b]) > 1 && _kkt_error(instance(solver, b)) <= barrier.kkt_reduction * state.kkt_ref
        subproblem_solved = theta[b] <= solver.theta_min[b] &&
            get_inf_barrier(instance(solver, b)) <= get_opt(solver).barrier_tol_factor * mu[b]
        if progress[b] && (!barrier.globalization || entry || subproblem_solved)
            @trace(get_logger(solver), "Moving adaptive barrier back to free mode.")
            state.free_mode = true
            drop!(S, b)
        end
    end
    # the instances that stay in monotone mode
    _update_monotone!(barrier, solver, sc, S)
    # at most monotone_mu_decrease_max per iteration
    filter!(S) do b
        mu_floor = old_mu[b] / _monotone_mu_decrease_max(barrier)
        mu[b] < mu_floor || return false
        mu[b] = mu_floor
        return true
    end
    colmap!(solver.inf_compl_mu, get_inf_compl, S, compl_args..., mu, sc)
    # In free mode, without progress: to monotone mode, with the barrier parameter from the
    # average complementarity
    mask!(b -> solver.barrier_state[b].free_mode && !progress[b], S, M)
    for b in S
        @trace(get_logger(solver), "Moving adaptive barrier to monotone mode.")
        state = solver.barrier_state[b]
        state.free_mode = false
        state.kkt_ref = _kkt_error(instance(solver, b))
    end
    # Reset barrier parameter using current average complementarity
    set_fixed_mu!(solver, barrier, S)
    get_adaptive_mu!(solver, barrier, mask!(b -> solver.barrier_state[b].free_mode, S, M))
    for b in M
        # Update tau and reset filter if barrier has been updated
        if mu[b] != old_mu[b]
            solver.tau[b] = get_tau(mu[b], get_opt(solver).tau_min)
            empty!(solver.filter[b])
            push!(solver.filter[b], (solver.theta_max[b], -Inf))
        end
    end
    return
end

# Evaluate the linear quality function described in [Nocedal2009, Eq. (4.2)]: for each instance
# `b` of the mask `M`, `phi[b]` at the step `step_aff + sigma[b] step_cen`
function _evaluate_quality_function!(solver::AbstractMadNLPSolver{T}, phi, sigma, step_aff, step_cen, res_primal, res_dual, M) where {T}
    n, m = get_n(solver), get_m(solver)
    nlb, nub = get_nlb(solver), get_nub(solver)
    tau = solver.tau
    w = solver._work
    d = get_d(solver) # Load buffer
    # Δ(σ) = Δ_aff + σ Δ_cen
    foreach_column(_combine_steps!, M, full(d), full(step_aff), sigma, full(step_cen))
    # the primal and the dual step, then ||(X + αp ΔX - Xl) (Zl + αd ΔZl)||^2 and
    # ||(Xu - X - αp ΔX) (Zu + αd ΔZu)||^2
    alpha_pr, alpha_du = w.qf_alpha_pr, w.qf_alpha_du
    inf_compl_lb, inf_compl_ub = w.qf_compl_lb, w.qf_compl_ub
    colmaps_chain!(
        M,
        (
            (alpha_pr, get_alpha_max, primal(get_x(solver)), primal(get_xl(solver)), primal(get_xu(solver)), primal(d), tau),
            (alpha_du, get_alpha_z, get_zl_r(solver), get_zu_r(solver), dual_lb(d), dual_ub(d), tau),
        ),
        (
            (inf_compl_lb, _quality_compl_lb, get_x_lr(solver), get_xl_r(solver), get_dx_lr(solver), get_zl_r(solver), dual_lb(d), alpha_pr, alpha_du),
            (inf_compl_ub, _quality_compl_ub, get_x_ur(solver), get_xu_r(solver), get_dx_ur(solver), get_zu_r(solver), dual_ub(d), alpha_pr, alpha_du),
        ),
    )
    for b in M
        # Primal infeasibility
        inf_pr = (m > 0) ? (one(T) - alpha_pr[b])^2 * res_primal[b]^2 / m : zero(T)
        # Dual infeasibility
        inf_du = (one(T) - alpha_du[b])^2 * res_dual[b]^2 / n
        # Complementarity infeasibility
        inf_compl = (inf_compl_lb[b] + inf_compl_ub[b]) / (nlb + nub)

        @debug(get_logger(solver), @sprintf("sigma=%4.1e inf_pr=%4.2e inf_du=%4.2e inf_cc=%4.2e a_pr=%4.2e a_du=%4.2e", sigma[b], inf_pr, inf_du, inf_compl, alpha_pr[b], alpha_du[b]))

        # Return quality function qL defined in Eq. (4.2)
        phi[b] = inf_du + inf_pr + inf_compl
    end
    return phi
end
_combine_steps!(d, step_aff, sigma, step_cen) = (d .= step_aff .+ sigma .* step_cen; d)
_quality_compl_lb(x_lr, xl_r, dx_lr, zl_r, dzl, alpha_pr, alpha_du) = mapreduce(
    (x, xl, dx, z, dz) -> ((x + alpha_pr * dx - xl) * (z + alpha_du * dz))^2,
    +,
    x_lr, xl_r, dx_lr, zl_r, dzl;
    init = zero(eltype(x_lr)),
)
_quality_compl_ub(x_ur, xu_r, dx_ur, zu_r, dzu, alpha_pr, alpha_du) = mapreduce(
    (x, xu, dx, z, dz) -> ((xu - x - alpha_pr * dx) * (z + alpha_du * dz))^2,
    +,
    x_ur, xu_r, dx_ur, zu_r, dzu;
    init = zero(eltype(x_ur)),
)

# The state of the golden-section search of an instance
mutable struct GoldenSearch{T}
    sigma_1::T
    sigma_2::T
    sigma_mid1::T
    sigma_mid2::T
    phi_1::T
    phi_2::T
    phi_mid1::T
    phi_mid2::T
    sigma_1_in::T
    sigma_2_in::T
    phi_1_in::T
    phi_2_in::T
    left::Bool # the point of the last evaluation is sigma_mid1, otherwise sigma_mid2
end
GoldenSearch{T}() where {T} = GoldenSearch{T}(ntuple(_ -> zero(T), 12)..., false)

# Golden-section search algorithm to find a minimum of the linear quality function, from the
# interval `[gs.sigma_1, gs.sigma_2]` of each instance of the mask `M` (`gs = solver._work.golden[b]`),
# into `sigma[b]`. The algorithm assumes the quality function is unimodal. The searches of the
# instances run in rounds: one evaluation of the quality function of each instance whose search
# goes on.
function _run_golden_search!(solver::AbstractMadNLPSolver{T}, barrier, step_aff, step_cen, res_primal, res_dual, M) where {T}
    w = solver._work
    sigma, phi, golden = w.qf_sigma, w.qf_phi, w.golden
    q!(N) = _evaluate_quality_function!(solver, phi, sigma, step_aff, step_cen, res_primal, res_dual, N)
    gfac = (3 - sqrt(T(5))) / 2
    # Initiate Golden search
    foreach(b -> sigma[b] = golden[b].sigma_1, M)
    q!(M)
    for b in M
        golden[b].phi_1 = phi[b]
        sigma[b] = golden[b].sigma_2
    end
    q!(M)
    for b in M
        gs = golden[b]
        gs.phi_2 = phi[b]
        sigma_lb, sigma_ub = gs.sigma_1, gs.sigma_2
        gs.sigma_1_in, gs.sigma_2_in, gs.phi_1_in, gs.phi_2_in = gs.sigma_1, gs.sigma_2, gs.phi_1, gs.phi_2
        gs.sigma_mid1 = sigma_lb + gfac * (sigma_ub - sigma_lb)
        gs.sigma_mid2 = sigma_lb + (one(T) - gfac) * (sigma_ub - sigma_lb)
        sigma[b] = gs.sigma_mid1
    end
    q!(M)
    for b in M
        golden[b].phi_mid1 = phi[b]
        sigma[b] = golden[b].sigma_mid2
    end
    q!(M)
    foreach(b -> golden[b].phi_mid2 = phi[b], M)
    # Run Golden search
    G = copy!(solver._masks.golden, M)
    for i in 1:barrier.max_gs_iter
        any(G) || break
        for b in G
            gs = golden[b]
            gs.left = !(gs.phi_mid1 > gs.phi_mid2)
            if !gs.left
                gs.sigma_1 = gs.sigma_mid1
                gs.phi_1 = gs.phi_mid1
                gs.sigma_mid1 = gs.sigma_mid2
                gs.sigma_mid2 = gs.sigma_1 + (one(T) - gfac) * (gs.sigma_2 - gs.sigma_1)
                gs.phi_mid1 = gs.phi_mid2
                sigma[b] = gs.sigma_mid2
            else
                gs.sigma_2 = gs.sigma_mid2
                gs.phi_2 = gs.phi_mid2
                gs.sigma_mid2 = gs.sigma_mid1
                gs.sigma_mid1 = gs.sigma_1 + gfac * (gs.sigma_2 - gs.sigma_1)
                gs.phi_mid2 = gs.phi_mid1
                sigma[b] = gs.sigma_mid1
            end
        end
        q!(G)
        for b in G
            gs = golden[b]
            gs.left ? (gs.phi_mid1 = phi[b]) : (gs.phi_mid2 = phi[b])
            if (gs.sigma_2 - gs.sigma_1 < barrier.sigma_tol * gs.sigma_2)
                drop!(G, b)
            end
        end
    end
    for b in M
        gs = golden[b]
        # Compute final sigma
        sigma_b, phi_b = gs.phi_mid1 < gs.phi_mid2 ? (gs.sigma_mid1, gs.phi_mid1) : (gs.sigma_mid2, gs.phi_mid2)
        # Take into account that most the time the algorithm hasn't converged.
        if gs.sigma_2 == gs.sigma_2_in && gs.phi_2_in < phi_b
            sigma_b = gs.sigma_2_in
        elseif gs.sigma_1 == gs.sigma_1_in && gs.phi_1_in < phi_b
            sigma_b = gs.sigma_1_in
        end
        sigma[b] = sigma_b
    end
    return sigma
end

# mu: one number, or a number per instance
function set_centering_aug_rhs!(solver::AbstractMadNLPSolver, kkt::AbstractKKTSystem, mu, M = allcolumns(solver))
    px = primal(get_p(solver))
    py = dual(get_p(solver))
    pzl = dual_lb(get_p(solver))
    pzu = dual_ub(get_p(solver))
    @masked M begin
        px .= 0
        py .= 0
    end
    foreach_column(_set_centering_rhs!, M, pzl, pzu, mu)
    return
end
function _set_centering_rhs!(pzl, pzu, mu)
    pzl .= mu
    pzu .= -mu
    return
end

function get_adaptive_mu!(solver::AbstractMadNLPSolver{T}, barrier::QualityFunctionUpdate{T}, M) where {T}
    isempty(M) && return
    # No inequality constraint: early return as barrier update is useless
    if get_nlb(solver) + get_nub(solver) == 0
        for b in M
            solver.mu[b] = barrier.mu_min
        end
        return
    end
    step_aff = get__w3(solver) # buffer 1
    step_cen = get__w4(solver) # buffer 2
    # The solves below use the last factorization of the KKT system. When the duals start at zero,
    # nothing has factorized it yet (the least-squares dual initialization would have): factorize
    # the current system first.
    F = mask!(b -> solver.icnt[b].factorization_cnt == 0, solver._masks.quality, M)
    set_aug_diagonal!(get_kkt(solver), solver, F)
    factorize_wrapper!(solver, F)
    # Affine step
    set_aug_rhs!(solver, get_kkt(solver), get_c(solver), zero(T), M)
    # Get primal and dual infeasibility directly from the values in RHS p, and the average
    # complementarity
    res_primal, res_dual, mu = solver._work.res_primal, solver._work.res_dual, solver._work.mu_avg
    colmaps!(
        M,
        (res_primal, norm, dual(get_p(solver))),
        (res_dual, norm, primal(get_p(solver))),
        (_average_complementarity(solver)..., _average_complementarity_args(solver)...),
    )
    # Get approximate solution without iterative refinement
    foreach_column(copyto!, M, full(step_aff), full(get_p(solver)))
    @timed_region get_cnt(solver) :linear_solver_time @timed_region get_cnt(solver) :solve_time solve_kkt!(get_kkt(solver), step_aff, M)
    # Centering step
    set_centering_aug_rhs!(solver, get_kkt(solver), mu, M)
    # NOTE(@anton) Ipopt also applies the dual infeasibility perturbation for some reason???
    foreach_column(dual_inf_perturbation!, M, primal(get_p(solver)), get_ind_llb(solver), get_ind_uub(solver), mu, get_opt(solver).kappa_d)
    # Get (again) approximate solution without iterative refinement
    foreach_column(copyto!, M, full(step_cen), full(get_p(solver)))
    @timed_region get_cnt(solver) :linear_solver_time @timed_region get_cnt(solver) :solve_time solve_kkt!(get_kkt(solver), step_cen, M)
    _check_linear_solver!(solver, M)
    _quality_function_mu!(solver, barrier, step_aff, step_cen, res_primal, res_dual, mu, M)
    return
end

# The barrier parameter of the quality function of each instance of the mask `M`, from its affine
# and centering steps and the average complementarity `mu[b]`
function _quality_function_mu!(solver::AbstractMadNLPSolver{T}, barrier::QualityFunctionUpdate{T}, step_aff, step_cen, res_primal, res_dual, mu, M) where {T}
    w = solver._work
    sigma, phi, golden = w.qf_sigma, w.qf_phi, w.golden
    # Refine the search interval using Ipopt's heuristics
    # First, check if sigma is greater than 1.
    foreach(b -> sigma[b] = one(T), M)
    _evaluate_quality_function!(solver, phi, sigma, step_aff, step_cen, res_primal, res_dual, M)
    sigma_1m = one(T) - T(1e-4)
    for b in M
        w.qf_phi1[b] = phi[b]
        sigma[b] = sigma_1m
    end
    _evaluate_quality_function!(solver, phi, sigma, step_aff, step_cen, res_primal, res_dual, M)
    for b in M
        # Restrict search interval
        if phi[b] > w.qf_phi1[b]
            sigma_min = one(T)
            sigma_max = min(barrier.sigma_max, barrier.mu_max / mu[b])
        else
            # μ_new = σ μ_avg ≥ μ / mu_decrease_max, μ the current barrier parameter
            sigma_min = max(barrier.sigma_min, barrier.mu_min / mu[b], solver.mu[b] / (barrier.mu_decrease_max * mu[b]))
            sigma_max = min(max(sigma_min, sigma_1m), barrier.mu_max / mu[b])
        end
        golden[b].sigma_1, golden[b].sigma_2 = sigma_min, sigma_max
    end
    # Run Golden-section search (assume the quality function is unimodal)
    _run_golden_search!(solver, barrier, step_aff, step_cen, res_primal, res_dual, M)
    for b in M
        # Increment counter
        solver.barrier_state[b].n_update += 1
        solver.mu[b] = clamp(sigma[b] * mu[b], barrier.mu_min, barrier.mu_max)
    end
    return
end

function get_adaptive_mu!(solver::AbstractMadNLPSolver{T}, barrier::LOQOUpdate{T}, M) where {T}
    # No inequality constraint: early return as barrier update is useless
    if get_nlb(solver) + get_nub(solver) == 0
        for b in M
            solver.mu[b] = barrier.mu_min
        end
        return
    end
    # the average and the smallest complementarity
    mu, min_cc = solver._work.mu_avg, solver._work.min_compl
    colmaps!(
        M,
        (_average_complementarity(solver)..., _average_complementarity_args(solver)...),
        (min_cc, get_min_complementarity, _average_complementarity_args(solver)...),
    )
    for b in M
        xi = min_cc[b] / mu[b]
        sigma = barrier.gamma * min((1 - barrier.r) * ((1 - xi) / xi), 2)^3
        solver.mu[b] = clamp(sigma * mu[b], barrier.mu_min, barrier.mu_max)
    end
    return
end
