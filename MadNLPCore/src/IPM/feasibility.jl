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

"""
    feasibility_rescue!(solver, F)

Run the feasibility fallback of each instance `b` of the mask `F` after a failure exit with the
status `solver._work.rescue_status[b]`: from the point where the failed restoration phase started
if `solver._work.rescue_entry[b]`, otherwise from the current point. The status of the instance
becomes `REGULAR` if the regular phase resumes from the fallback's point. Otherwise the instance
is put back at the point of the failure exit, where its gradient, multipliers and error measures
still are, and takes the status of the failure exit, or the limit or stop that ended the
fallback. A solve gets at most `MAX_RESCUES` rescues.

The fallbacks of the instances run together: their evaluations and solves on the masks of the
instances whose fallback goes on. An instance that fails there keeps the status of its failure.
"""
function feasibility_rescue!(solver::AbstractMadNLPSolver{T}, F) where {T}
    RR = get_RR(solver)
    isempty(RR.f_R) && size_restorer!(RR, solver)
    failure = solver._work.rescue_status
    filter!(F) do b
        RR.n_rescues[b] < MAX_RESCUES && return true
        solver.status[b] = failure[b]
        return false
    end
    any(F) || return
    x, c = full(get_x(solver)), get_c(solver)
    for b in F
        RR.n_rescues[b] += 1
        RR.fallback[b].obj_last = solver.obj_val[b]
    end
    foreach_column(copyto!, F, RR.x_last, x)
    foreach_column(copyto!, F, RR.c_last, c)

    E = mask!(b -> solver._work.rescue_entry[b], solver._masks.rescue_round, F)
    foreach_column(copyto!, E, x, RR.x_ref)
    eval_cons_wrapper!(solver, c, get_x(solver), E)
    for b in E
        RR.fallback[b].theta_ref = RR.theta_ref[b]
        @debug(get_logger(solver), "Feasibility rescue $(RR.n_rescues[b]) after $(failure[b]), from the restoration entry point.")
    end
    N = mask!(b -> !solver._work.rescue_entry[b], solver._masks.rescue_round, F)
    theta = colmap!(solver._work.theta, get_theta, N, c)
    for b in N
        RR.fallback[b].theta_ref = theta[b]
        @debug(get_logger(solver), "Feasibility rescue $(RR.n_rescues[b]) after $(failure[b]), from the current point.")
    end
    feasibility_fallback!(solver, F)

    # the instances that do not resume the regular phase go back to the point of the failure exit
    R = mask!(b -> RR.fallback[b].result !== REGULAR, solver._masks.rescue_round, F)
    foreach_column(copyto!, R, x, RR.x_last)
    foreach_column(copyto!, R, c, RR.c_last)
    for b in R
        solver.obj_val[b] = RR.fallback[b].obj_last
    end
    # the Jacobian was last evaluated at a point of the fallback
    get_opt(solver).jacobian_constant || eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver), R)
    for b in F
        result = RR.fallback[b].result
        solver.status[b] = result === nothing ? failure[b] : result
    end
    return
end

"""
    feasibility_rescue!(solver, b, status; from_entry) -> Status

The rescue of instance `b` alone after a failure exit `status`, from the point where the failed
restoration phase started if `from_entry`: `feasibility_rescue!(solver, F)` with `F` the mask of
`b`. Return the status of the instance after it.
"""
function feasibility_rescue!(solver::AbstractMadNLPSolver, b::Integer, status::Status; from_entry::Bool)
    solver._work.rescue_entry[b] = from_entry
    solver._work.rescue_status[b] = status
    feasibility_rescue!(solver, push!(empty!(solver._masks.rescue), b))
    return solver.status[b]
end

"""
    feasibility_fallback!(solver, F)

Minimize `½‖c(x)‖²` over the bounds by projected gradient descent, from the current iterate of
each instance `b` of the mask `F`, with Barzilai-Borwein steps and a nonmonotone Armijo test over
the last 10 values. Stop once `‖c‖∞` falls by the factor `feasibility_fallback_reduction`, or after
`feasibility_fallback_max_iter` iterations. If the filter accepts the result and the
violation is below `required_infeasibility_reduction * theta_ref`, set the multipliers,
return to the regular phase, with the result `REGULAR`; otherwise the result is `nothing`. The wall
time limit and the intermediate callback are checked at every iteration, and their status is the
result when they end the fallback. The result of instance `b` is `RR.fallback[b].result`. An instance
that fails (`fail!`) leaves `F` and the fallback.
"""
function feasibility_fallback!(solver::AbstractMadNLPSolver{T}, F) where {T}
    opt = get_opt(solver)
    RR::RobustRestorer = get_RR(solver)
    w = solver._work
    kkt = get_kkt(solver)
    x, c = full(get_x(solver)), get_c(solver)
    xt, ct = full(get_x_trial(solver)), get_c_trial(solver)
    l, u = full(get_xl(solver)), full(get_xu(solver))
    gauss_newton = opt.feasibility_fallback_method === :gauss_newton
    if gauss_newton && size(RR.d_fb, 1) != size(RR.g_fb, 1)
        # the method was chosen after the workspaces were sized
        RR.d_fb, RR.s_fb, RR.p_fb, RR.w_fb = ntuple(_ -> similar_batch(RR.g_fb, size(RR.g_fb, 1)), 4)
        RR.q_fb, RR.r_fb = ntuple(_ -> similar_batch(RR.c_last, size(RR.c_last, 1)), 2)
    end
    g, gp, xp, d_fb = RR.g_fb, RR.g_prev_fb, RR.x_prev_fb, RR.d_fb
    states = RR.fallback

    norm_c, dots = w.norm, w.norm_p
    colmaps!(F, (norm_c, norm, c, Inf), (dots, dot, c, c))
    for b in F
        s = states[b]
        s.tol = max(T(opt.tol), opt.feasibility_fallback_reduction * norm_c[b])
        s.phi = dots[b] / 2
        fill!(s.hist, s.phi)
        s.tau = one(T)
        s.lambda = T(1.0e-8)
        s.have_prev = false
        s.iter = 0
        s.result = nothing
    end
    max_iter = gauss_newton ? min(opt.feasibility_fallback_max_iter, 500) : opt.feasibility_fallback_max_iter
    # D: the instances whose descent goes on; the others then take the tests of its result, unless
    # a limit or a stop ended their fallback (`stop!`)
    D = copy!(solver._masks.fallback, F)
    stop!(b, status) = (states[b].result = status; drop!(D, b))
    while any(D)
        for b in D
            s = states[b]
            if !(s.iter < max_iter && norm_c[b] > s.tol)
                drop!(D, b)
            elseif _now() - get_cnt(solver).start_time >= opt.max_wall_time
                stop!(b, MAXIMUM_WALLTIME_EXCEEDED)
            elseif !(get_intermediate_callback(solver)(instance(solver, b), UserCallbackRobust())::Bool)
                stop!(b, USER_REQUESTED_STOP)
            else
                s.iter += 1
            end
        end
        any(D) || break
        opt.jacobian_constant || eval_jac_wrapper!(solver, kkt, get_x(solver), D)
        jtprod!(g, kkt, c, D)
        # projected gradient, for a stationarity test
        @masked D xt .= x .- clamp.(x .- g, _fallback_lo.(l, u), _fallback_hi.(l, u))
        colmap!(w.norm_w, norm, D, xt, Inf)
        filter!(b -> !(w.norm_w[b] <= 1.0e-12 * max(one(T), norm_c[b])), D)
        if gauss_newton
            # Gauss-Newton step over the variables not held at a bound by the gradient.
            free = RR.w_fb
            @masked D free .= ifelse.(
                ((x .<= _fallback_lo.(l, u)) .& (g .> 0)) .| ((x .>= _fallback_hi.(l, u)) .& (g .< 0)),
                zero(T), one(T),
            )
            gauss_newton_step!(solver, D, d_fb, g, free)
            colmap!(w.norm_d, dot, D, g, d_fb)
            foreach_column(copyto!, D, xp, x)
            for b in D
                states[b].slope = w.norm_d[b]
                states[b].alpha = one(T)
            end
        else
            P = mask!(b -> states[b].have_prev, solver._masks.rescue_round, D)
            @masked P begin
                xp .= x .- xp
                gp .= g .- gp
            end
            colmaps!(P, (w.norm_w, dot, xp, gp), (w.norm_d, dot, xp, xp))
            for b in P
                s, sy = states[b], w.norm_w[b]
                s.tau = sy > 0 ? clamp(w.norm_d[b] / sy, T(1.0e-10), T(1.0e10)) : 2 * s.tau
            end
            N = mask!(b -> !states[b].have_prev, solver._masks.rescue_round, D)
            colmap!(w.norm_w, norm, N, g, Inf)
            for b in N
                states[b].tau = one(T) / max(w.norm_w[b], one(T))
            end
            foreach_column(copyto!, D, xp, x)
            foreach_column(copyto!, D, gp, g)
            colmap!(w.norm_d, dot, D, g, xp)
            for b in D
                s = states[b]
                s.have_prev = true
                s.slope = w.norm_d[b]
                s.ref = maximum(s.hist)
                s.alpha = one(T)
            end
        end
        # backtracking rounds over the instances whose line search goes on, at most 30 trials each
        L = copy!(solver._masks.rescue_round, D)
        for b in L
            states[b].trials = 0
            states[b].accepted = false
        end
        while any(L)
            # the trial point: along d_fb (Gauss-Newton) or along -tau g
            for b in L
                s = states[b]
                w.step[b] = gauss_newton ? s.alpha : -(s.alpha * s.tau)
            end
            foreach_column(_fallback_trial!, L, xt, x, gauss_newton ? d_fb : g, w.step, l, u)
            eval_cons_wrapper!(solver, ct, get_x_trial(solver), L)
            gauss_newton ? colmap!(w.norm_p, dot, L, ct, ct) : colmaps!(L, (w.norm_p, dot, ct, ct), (w.norm_w, dot, g, xt))
            for b in L
                s = states[b]
                phi_t = w.norm_p[b] / 2
                ok = gauss_newton ? phi_t < s.phi && phi_t <= s.phi + T(1.0e-4) * s.alpha * min(s.slope, zero(T)) :
                    phi_t <= s.ref - T(1.0e-4) * (s.slope - w.norm_w[b])
                if isfinite(phi_t) && ok
                    s.accepted = true
                    s.phi = phi_t
                    drop!(L, b)
                else
                    s.alpha /= 2
                    s.trials += 1
                    s.trials == 30 && drop!(L, b)
                end
            end
        end
        if gauss_newton
            for b in D
                s = states[b]
                if s.accepted
                    s.lambda = s.alpha == 1 ? max(s.lambda / 3, T(1.0e-12)) : s.lambda
                else
                    s.lambda *= 100
                    s.lambda > 1.0e12 && drop!(D, b)
                end
            end
            # an instance without an accepted step takes the next iteration with the new lambda
            A = mask!(b -> states[b].accepted, solver._masks.rescue_round, D)
        else
            A = filter!(b -> states[b].accepted, D)
        end
        foreach_column(copyto!, A, x, xt)
        foreach_column(copyto!, A, c, ct)
        for b in A
            s = states[b]
            s.hist[mod1(s.iter, 10)] = s.phi
        end
        colmap!(norm_c, norm, D, c, Inf)
    end

    # the tests of the result
    K = mask!(b -> states[b].result === nothing, solver._masks.fallback, F)
    theta = colmap!(w.theta, get_theta, K, c)
    eval_f_wrapper!(solver, solver.obj_val, get_x(solver), K)
    varphi = colmap!(w.varphi, get_varphi, K, solver.obj_val, get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), solver.mu)
    G = mask!(solver._masks.rescue_round, K) do b
        ok = is_filter_acceptable(solver.filter[b], theta[b], varphi[b]) &&
            theta[b] <= opt.required_infeasibility_reduction * states[b].theta_ref
        @debug(get_logger(solver), "Feasibility fallback: $(states[b].iter) iterations, theta $(theta[b]), accepted $ok.")
        return ok
    end
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver), G)
    opt.jacobian_constant || eval_jac_wrapper!(solver, kkt, get_x(solver), G)
    foreach_column(_fallback_duals!, G, get_zl_r(solver), get_zu_r(solver), get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), solver.mu)
    return_to_regular!(solver, G)
    for b in G
        states[b].result = REGULAR
    end
    return
end

# The trial point of the fallback of one instance, `x + step d` projected into the bounds
_fallback_trial!(xt, x, d, step, l, u) = (xt .= clamp.(x .+ step .* d, _fallback_lo.(l, u), _fallback_hi.(l, u)); xt)
# The bound multipliers at the point of a fallback of one instance
function _fallback_duals!(zl_r, zu_r, x_lr, xl_r, xu_r, x_ur, mu)
    zl_r .= mu ./ (x_lr .- xl_r)
    zu_r .= mu ./ (xu_r .- x_ur)
    return
end

"""
    gauss_newton_step!(solver, M, d, g, free)

Approximately solve `min ‖J D d + c‖² + lambda ‖d‖²` by CGLS for each instance `b` of the mask
`M`, where `D` is the diagonal 0/1 mask `free`, `g = J'c` and `lambda = RR.fallback[b].lambda`.
Products `J v` are forward differences of the constraints.
"""
function gauss_newton_step!(solver::AbstractMadNLPSolver{T}, M, d, g, free; maxcg = 500, cgtol = 1.0e-2) where {T}
    RR::RobustRestorer = get_RR(solver)
    w = solver._work
    kkt = get_kkt(solver)
    states = RR.fallback
    x, c = full(get_x(solver)), get_c(solver)
    xt, ct = full(get_x_trial(solver)), get_c_trial(solver)
    s, p, q, r = RR.s_fb, RR.p_fb, RR.q_fb, RR.r_fb
    foreach_column(fill!, M, d, zero(T))
    @masked M begin
        r .= .-c
        s .= .-g .* free
    end
    foreach_column(copyto!, M, p, s)
    # the instances whose CGLS goes on; gamma in `slope`, its first value in `ref`
    C = copy!(solver._masks.cgls, M)
    colmap!(w.norm_p, dot, C, s, s)
    for b in C
        states[b].slope = states[b].ref = w.norm_p[b]
        w.norm_p[b] > 0 || drop!(C, b)
    end
    for _ in 1:maxcg
        any(C) || break
        # q = J (free .* p) by a forward difference
        colmaps!(C, (w.norm_w, norm, x, Inf), (w.norm_d, norm, p, Inf))
        for b in C
            w.step[b] = sqrt(eps(T)) * (one(T) + w.norm_w[b]) / max(w.norm_d[b], eps(T))
        end
        foreach_column(_cgls_probe!, C, xt, x, free, p, w.step)
        eval_cons_wrapper!(solver, ct, get_x_trial(solver), C)
        foreach_column(_cgls_difference!, C, q, ct, c, w.step)
        colmaps!(C, (w.norm_w, dot, q, q), (w.norm_d, dot, p, p))
        for b in C
            delta = w.norm_w[b] + states[b].lambda * w.norm_d[b]
            delta > 0 || (drop!(C, b); continue)
            w.step[b] = states[b].slope / delta
        end
        foreach_column(_cgls_update!, C, d, r, p, q, w.step)
        jtprod!(s, kkt, r, C)
        for b in C
            w.norm_d[b] = states[b].lambda
        end
        foreach_column(_cgls_gradient!, C, s, free, d, w.norm_d)
        colmap!(w.norm_w, dot, C, s, s)
        for b in C
            st = states[b]
            gamma_new = w.norm_w[b]
            gamma_new <= cgtol^2 * st.ref && (drop!(C, b); continue)
            w.step[b] = gamma_new / st.slope
            st.slope = gamma_new
        end
        foreach_column(_cgls_direction!, C, p, s, w.step)
    end
    return d
end

# The steps of CGLS on the vectors of one instance (gauss_newton_step!)
_cgls_probe!(xt, x, free, p, h) = (xt .= x .+ h .* free .* p; xt)
_cgls_difference!(q, ct, c, h) = (q .= (ct .- c) ./ h; q)
function _cgls_update!(d, r, p, q, a)
    d .+= a .* p
    r .-= a .* q
    return
end
_cgls_gradient!(s, free, d, lambda) = (s .= s .* free .- lambda .* d; s)
_cgls_direction!(p, s, beta) = (p .= s .+ beta .* p; p)
