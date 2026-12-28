# Feasibility fallback: a descent on the constraint violation, run after a failure exit of the
# restoration or the regular phase. It needs constraints and the transposed Jacobian product only.

# Distance kept from a finite bound, so that the barrier stays defined at the result.
function _fallback_margin(l::T, u::T) where {T}
    l == u && return zero(T)
    isfinite(l) || isfinite(u) || return zero(T)
    a = isfinite(l) ? (isfinite(u) ? min(abs(l), abs(u)) : abs(l)) : abs(u)
    return min(T(1.0e-8) * max(one(T), a), (u - l) / 4)
end
_fallback_lo(l, u) = l == u ? l : l + _fallback_margin(l, u)
_fallback_hi(l, u) = l == u ? u : u - _fallback_margin(l, u)

# A restoration phase of instance `b` that fails after one has detected a local infeasibility in
# the same solve keeps that diagnosis.
restoration_verdict(RR, b, status) =
    status in (RESTORATION_FAILED, SEARCH_DIRECTION_BECOMES_TOO_SMALL) && RR.infeasible_seen[b] ?
    INFEASIBLE_PROBLEM_DETECTED : status

# Largest number of rescues in one solve.
const MAX_RESCUES = 3

#=
    The feasibility rescue

After a failure of the regular or of the robust phase, whose status is then `solver.rescue[b]`, the
rescue minimizes `½‖c(x)‖²` over the bounds, from the current point or from the point where the robust
phase started. The descent stops once `‖c‖∞` falls by the factor
`feasibility_fallback_reduction`, at a stationary point, or after `feasibility_fallback_max_iter`
iterations. If the filter accepts its point and the violation is below
`required_infeasibility_reduction * theta_ref`, the regular phase resumes from there. Otherwise the
instance goes back to the point of the failure, where its gradient, multipliers and error
measures still are, and ends with the status of the failure. The wall time limit and the
intermediate callback are checked at every iteration, and end the rescue with their status.
=#

# A rescue can take thousands of iterations, so it advances beside the other instances: by a round per
# sweep, or a few if the instances in a rescue outnumber the others, and until one of them resumes
# if there are no others. (The instance that takes a free column counts as another one.) A round is one
# trial of the line search of a descent, or one CGLS step of its direction. An iteration runs to its
# end: with the Gauss-Newton method, whose directions take up to 500 steps, the others wait for it.
const RESCUE_SHARE, MAX_RESCUE_ROUNDS = 4, 8
function rescue_step!(solver::AbstractMadNLPSolver)
    F = mask!(b -> solver.rescue[b] != REGULAR, solver._masks.rescue, allcolumns(solver))
    any(F) || return
    waiting = n_waiting(solver) > 0
    others() = count(b -> waiting || is_running(solver, b), allcolumns(solver)) - length(F)
    rounds = clamp(RESCUE_SHARE * length(F) ÷ max(1, others()), 1, MAX_RESCUE_ROUNDS)
    @phase_region get_cnt(solver) :restoration_time begin
        # the instances whose phase failed in this sweep
        start_rescue!(solver, mask!(b -> solver.ended[b], solver._masks.start, F))
        while any(F) && (rounds > 0 || others() == 0)
            rounds -= rescue_iteration!(solver, F)
        end
    end
    return
end

function start_rescue!(solver::AbstractMadNLPSolver{T}, S) where {T}
    any(S) || return
    get_RR(solver) === nothing && set_RR!(solver, RobustRestorer(solver))
    RR::RobustRestorer = get_RR(solver)
    w = solver._work
    x, c = full(get_x(solver)), get_c(solver)
    if get_opt(solver).feasibility_fallback_method === :gauss_newton && size(RR.d_fb, 1) != size(RR.g_fb, 1)
        # the method was chosen after the workspaces were sized
        RR.d_fb, RR.s_fb, RR.p_fb, RR.w_fb = ntuple(_ -> similar_batch(RR.g_fb, size(RR.g_fb, 1)), 4)
        RR.q_fb, RR.r_fb = ntuple(_ -> similar_batch(RR.c_last, size(RR.c_last, 1)), 2)
    end
    for b in S
        solver.status[b] == ROBUST || (solver.icnt[b].restoration_cnt += 1)
        RR.n_rescues[b] == MAX_RESCUES && (end_rescue!(solver, b, solver.rescue[b]); continue)
        RR.n_rescues[b] += 1
    end
    foreach_column(copyto!, S, RR.x_last, x)
    foreach_column(copyto!, S, RR.c_last, c)
    entry = mask!(b -> solver.status[b] == ROBUST, solver._masks.descent_round, S)
    foreach_column(copyto!, entry, x, RR.x_ref)
    eval_cons_wrapper!(solver, c, get_x(solver), entry)
    theta, norm_c, cc = w.v1, w.v2, w.v3
    colmaps!(S, (theta, get_theta, c), (norm_c, norm, c, Inf), (cc, dot, c, c))
    for b in S
        from_entry = solver.status[b] == ROBUST
        phi = cc[b] / 2
        RR.fallback[b] = FallbackState{T}(;
            tol = max(T(get_opt(solver).tol), get_opt(solver).feasibility_fallback_reduction * norm_c[b]),
            phi, hist = fill(phi, 10), theta_ref = from_entry ? RR.theta_ref[b] : theta[b], obj_last = solver.obj_val[b],
        )
        @debug(get_logger(solver), "Feasibility rescue $(RR.n_rescues[b]) after $(solver.rescue[b]), from the $(from_entry ? "restoration entry" : "current") point.")
    end
    return
end

# An iteration of the rescues of the instances of `F`: of their descents, or the end of the rescue.
# Returns its rounds.
function rescue_iteration!(solver::AbstractMadNLPSolver, F)
    opt = get_opt(solver)
    RR::RobustRestorer = get_RR(solver)
    status = solver._work.status # that with which a rescue ends, unless its point is accepted
    max_iter = opt.feasibility_fallback_max_iter
    opt.feasibility_fallback_method === :gauss_newton && (max_iter = min(max_iter, 500))
    norm_c = colmap!(solver._work.norm_c, norm, F, get_c(solver), Inf)
    # the instances whose descent goes on
    D = copy!(solver._masks.descent, F)
    for b in D
        s = RR.fallback[b]
        status[b] = solver.rescue[b]
        if !(s.iter < max_iter && norm_c[b] > s.tol)
            drop!(D, b)
        elseif _now() - solver.icnt[b].start_time >= opt.max_wall_time
            status[b] = MAXIMUM_WALLTIME_EXCEEDED
            drop!(D, b)
        elseif !(get_intermediate_callback(solver)(instance(solver, b), UserCallbackRobust())::Bool)
            status[b] = USER_REQUESTED_STOP
            drop!(D, b)
        else
            s.iter += 1
        end
    end
    rounds = descent_step!(solver, D, norm_c)
    finish_rescues!(solver, mask!(b -> !(b in D), solver._masks.descent_sub, F), status)
    return rounds
end

# The rescues of the instances of `E` end with `status`. Where this is the status of the failure, the
# regular phase resumes from the point of the descent if the tests accept it.
function finish_rescues!(solver::AbstractMadNLPSolver, E, status)
    any(E) || return
    opt = get_opt(solver)
    RR::RobustRestorer = get_RR(solver)
    G = mask!(b -> status[b] == solver.rescue[b], solver._masks.descent_round, E)
    theta = colmap!(solver._work.v1, get_theta, G, get_c(solver))
    eval_f_wrapper!(solver, solver.obj_val, get_x(solver), G)
    varphi = colmap!(
        solver._work.v2, get_varphi, G,
        solver.obj_val, get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), solver.mu,
    )
    filter!(G) do b
        ok = is_filter_acceptable(solver.filter[b], theta[b], varphi[b]) &&
            theta[b] <= opt.required_infeasibility_reduction * RR.fallback[b].theta_ref
        @debug(get_logger(solver), "Feasibility fallback: $(RR.fallback[b].iter) iterations, theta $(theta[b]), accepted $ok.")
        return ok
    end
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver), G)
    opt.jacobian_constant || eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver), G)
    @masked G begin
        get_zl_r(solver) .= solver.mu ./ (get_x_lr(solver) .- get_xl_r(solver))
        get_zu_r(solver) .= solver.mu ./ (get_xu_r(solver) .- get_x_ur(solver))
    end
    return_to_regular!(solver, G)
    for b in G
        status[b] = REGULAR
    end

    # the others go back to the point of the failure
    R = mask!(b -> status[b] != REGULAR, solver._masks.descent_round, E)
    foreach_column(copyto!, R, full(get_x(solver)), RR.x_last)
    foreach_column(copyto!, R, get_c(solver), RR.c_last)
    for b in R
        solver.obj_val[b] = RR.fallback[b].obj_last
    end
    # the Jacobian was last evaluated at a point of the descent
    opt.jacobian_constant || eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver), R)
    for b in E
        end_rescue!(solver, b, status[b])
    end
    return
end

function end_rescue!(solver::AbstractMadNLPSolver, b, status::Status)
    solver.status[b] = solver.status[b] == ROBUST ? restoration_verdict(get_RR(solver), b, status) : status
    solver.rescue[b] = REGULAR
    leave!(solver, b)
    return
end

# An iteration of the descents of the instances of `D`: a projected gradient step or a Gauss-Newton
# step. An instance at a stationary point, or without an acceptable step, leaves `D`. Returns the
# rounds of the iteration.
function descent_step!(solver::AbstractMadNLPSolver{T}, D, norm_c) where {T}
    any(D) || return 0
    opt = get_opt(solver)
    RR::RobustRestorer = get_RR(solver)
    x, xt, g = full(get_x(solver)), full(get_x_trial(solver)), RR.g_fb
    l, u = full(get_xl(solver)), full(get_xu(solver))
    opt.jacobian_constant || eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver), D)
    jtprod!(g, get_kkt(solver), get_c(solver), D)
    # projected gradient, for a stationarity test
    @masked D xt .= x .- clamp.(x .- g, _fallback_lo.(l, u), _fallback_hi.(l, u))
    norm_pg = colmap!(solver._work.v2, norm, D, xt, Inf)
    filter!(b -> !(norm_pg[b] <= 1.0e-12 * max(one(T), norm_c[b])), D)

    rounds, L = opt.feasibility_fallback_method === :gauss_newton ? gauss_newton_step!(solver, D) : gradient_step!(solver, D)

    A = mask!(b -> !(b in L), solver._masks.descent_sub, D)
    foreach_column(copyto!, A, x, xt)
    foreach_column(copyto!, A, get_c(solver), get_c_trial(solver))
    for b in A
        s = RR.fallback[b]
        s.hist[mod1(s.iter, 10)] = s.phi
    end
    return rounds
end

# A projected gradient step, with a Barzilai-Borwein step length and a nonmonotone Armijo test over
# the last 10 values. An instance without an acceptable step leaves `D`.
function gradient_step!(solver::AbstractMadNLPSolver{T}, D) where {T}
    RR::RobustRestorer = get_RR(solver)
    w, states = solver._work, RR.fallback
    x, g, gp, xp = full(get_x(solver)), RR.g_fb, RR.g_prev_fb, RR.x_prev_fb
    P = mask!(b -> states[b].iter > 1, solver._masks.descent_round, D)
    @masked P begin
        xp .= x .- xp
        gp .= g .- gp
    end
    sy, ss = w.v1, w.v2
    colmaps!(P, (sy, dot, xp, gp), (ss, dot, xp, xp))
    for b in P
        s = states[b]
        s.tau = sy[b] > 0 ? clamp(ss[b] / sy[b], T(1.0e-10), T(1.0e10)) : 2 * s.tau
    end
    N = mask!(b -> states[b].iter == 1, solver._masks.descent_round, D)
    norm_g = colmap!(w.v1, norm, N, g, Inf)
    for b in N
        states[b].tau = one(T) / max(norm_g[b], one(T))
    end
    foreach_column(copyto!, D, xp, x)
    foreach_column(copyto!, D, gp, g)
    gx = colmap!(w.v1, dot, D, g, xp)
    for b in D
        states[b].slope = gx[b]
        w.step[b] = -states[b].tau
    end
    rounds, L = backtrack!(solver, D, g) do b, phi_t, gxt
        phi_t <= maximum(states[b].hist) - T(1.0e-4) * (states[b].slope - gxt)
    end
    for b in L
        drop!(D, b)
    end
    return rounds, L
end

# A Gauss-Newton step over the variables not held at a bound by the gradient. An instance without an
# acceptable step takes the next iteration with a larger damping, up to a limit.
function gauss_newton_step!(solver::AbstractMadNLPSolver{T}, D) where {T}
    RR::RobustRestorer = get_RR(solver)
    w, states = solver._work, RR.fallback
    x, g, d, free = full(get_x(solver)), RR.g_fb, RR.d_fb, RR.w_fb
    l, u = full(get_xl(solver)), full(get_xu(solver))
    @masked D free .= ifelse.(
        ((x .<= _fallback_lo.(l, u)) .& (g .> 0)) .| ((x .>= _fallback_hi.(l, u)) .& (g .< 0)),
        zero(T), one(T),
    )
    steps = gauss_newton_direction!(solver, D, d, g, free)
    gd = colmap!(w.v1, dot, D, g, d)
    for b in D
        states[b].slope = gd[b]
        w.step[b] = one(T)
    end
    rounds, L = backtrack!(solver, D, d) do b, phi_t, _
        phi_t < states[b].phi && phi_t <= states[b].phi + T(1.0e-4) * w.step[b] * min(states[b].slope, zero(T))
    end
    for b in D
        s = states[b]
        if b in L
            s.lambda *= 100
            s.lambda > 1.0e12 && drop!(D, b)
        elseif w.step[b] == 1
            s.lambda = max(s.lambda / 3, T(1.0e-12))
        end
    end
    return steps + rounds, L
end

# Backtracking along the projection of `d` onto the bounds, from the step lengths `_work.step`: at most
# 30 trials, until `accept(b, phi_t, dot(d, xt))` for ½‖c‖² `phi_t` at the trial point `xt`. Returns the
# number of trials and the instances without an accepted one.
function backtrack!(accept::F, solver::AbstractMadNLPSolver, D, d) where {F}
    w = solver._work
    states = (get_RR(solver)::RobustRestorer).fallback
    x, xt, ct = full(get_x(solver)), full(get_x_trial(solver)), get_c_trial(solver)
    l, u = full(get_xl(solver)), full(get_xu(solver))
    L = copy!(solver._masks.descent_round, D)
    cc, dx = w.v1, w.v2
    trials = 0
    while any(L) && trials < 30
        trials += 1
        @masked L xt .= clamp.(x .+ w.step .* d, _fallback_lo.(l, u), _fallback_hi.(l, u))
        eval_cons_wrapper!(solver, ct, get_x_trial(solver), L)
        colmaps!(L, (cc, dot, ct, ct), (dx, dot, d, xt))
        for b in L
            phi_t = cc[b] / 2
            if isfinite(phi_t) && accept(b, phi_t, dx[b])
                states[b].phi = phi_t
                drop!(L, b)
            else
                w.step[b] /= 2
            end
        end
    end
    return trials, L
end

"""
    gauss_newton_direction!(solver, M, d, g, free)

Approximately solve `min ‖J D d + c‖² + lambda ‖d‖²` by CGLS, where `D` is the diagonal 0/1
mask `free`, `g = J'c` and `lambda` the damping. Products `J v` are forward differences of the
constraints. Returns the number of steps.
"""
function gauss_newton_direction!(solver::AbstractMadNLPSolver{T}, M, d, g, free; maxcg = 500, cgtol = 1.0e-2) where {T}
    RR::RobustRestorer = get_RR(solver)
    w = solver._work
    x, c = full(get_x(solver)), get_c(solver)
    xt, ct = full(get_x_trial(solver)), get_c_trial(solver)
    s, p, q, r = RR.s_fb, RR.p_fb, RR.q_fb, RR.r_fb
    lambda, gamma, gamma0, step = w.v1, w.v2, w.v3, w.step
    foreach_column(fill!, M, d, zero(T))
    @masked M begin
        r .= .-c
        s .= .-g .* free
    end
    foreach_column(copyto!, M, p, s)
    # the instances whose CGLS goes on
    C = copy!(solver._masks.descent_round, M)
    colmap!(gamma, dot, C, s, s)
    for b in C
        lambda[b], gamma0[b] = RR.fallback[b].lambda, gamma[b]
        gamma0[b] > 0 || drop!(C, b)
    end
    steps = 0
    while any(C) && steps < maxcg
        steps += 1
        # q = J (free .* p) by a forward difference
        norm_x, norm_p = w.v4, w.v5
        colmaps!(C, (norm_x, norm, x, Inf), (norm_p, norm, p, Inf))
        for b in C
            step[b] = sqrt(eps(T)) * (one(T) + norm_x[b]) / max(norm_p[b], eps(T))
        end
        @masked C xt .= x .+ step .* free .* p
        eval_cons_wrapper!(solver, ct, get_x_trial(solver), C)
        @masked C q .= (ct .- c) ./ step
        qq, pp = w.v4, w.v5
        colmaps!(C, (qq, dot, q, q), (pp, dot, p, p))
        for b in C
            delta = qq[b] + lambda[b] * pp[b]
            delta > 0 || (drop!(C, b); continue)
            step[b] = gamma[b] / delta
        end
        @masked C begin
            d .+= step .* p
            r .-= step .* q
        end
        jtprod!(s, get_kkt(solver), r, C)
        @masked C s .= s .* free .- lambda .* d
        gamma_new = colmap!(w.v4, dot, C, s, s)
        for b in C
            gamma_new[b] <= cgtol^2 * gamma0[b] && (drop!(C, b); continue)
            step[b] = gamma_new[b] / gamma[b]
            gamma[b] = gamma_new[b]
        end
        @masked C p .= s .+ step .* p
    end
    return steps
end
