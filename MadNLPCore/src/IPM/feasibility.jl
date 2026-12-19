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
    feasibility_rescue!(solver, b, status; from_entry) -> Status

Run the feasibility fallback of instance `b` after a failure exit `status`: from the point where
the failed restoration phase started if `from_entry`, otherwise from the current point. Return
`REGULAR` if the regular phase resumes from the fallback's point. Otherwise put the instance back
at the point of the failure exit, where its gradient, multipliers and error measures still are,
and return `status`, or the limit or stop that ended the fallback. A solve gets at most
`MAX_RESCUES` rescues.

The rescue, the fallback and its Gauss-Newton steps run for the one instance `b`, on its vectors,
with its evaluations and solves on the mask of that instance (`solver._masks.one`). An instance
that fails there keeps the status of its failure.
"""
function feasibility_rescue!(solver::AbstractMadNLPSolver{T}, b, status; from_entry::Bool) where {T}
    RR = get_RR(solver)
    isempty(RR.f_R) && size_restorer!(RR, solver)
    RR.n_rescues[b] < MAX_RESCUES || return status
    RR.n_rescues[b] += 1
    Mb = push!(empty!(solver._masks.one), b)
    x, c = column(full(get_x(solver)), b), column(get_c(solver), b)
    x_last, c_last = column(RR.x_last, b), column(RR.c_last, b)
    copyto!(x_last, x)
    copyto!(c_last, c)
    obj_last = solver.obj_val[b]

    if from_entry
        copyto!(x, column(RR.x_ref, b))
        eval_cons_wrapper!(solver, get_c(solver), get_x(solver), Mb)
        theta_ref = RR.theta_ref[b]
    else
        theta_ref = get_theta(c)
    end
    @debug(get_logger(solver), "Feasibility rescue $(RR.n_rescues[b]) after $status, from $(from_entry ? "the restoration entry point" : "the current point").")
    result = b in Mb ? feasibility_fallback!(solver, b, theta_ref) : nothing
    result === REGULAR && return REGULAR
    b in Mb || return solver.status[b]

    copyto!(x, x_last)
    copyto!(c, c_last)
    solver.obj_val[b] = obj_last
    # the Jacobian was last evaluated at a point of the fallback
    get_opt(solver).jacobian_constant || eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver), Mb)
    b in Mb || return solver.status[b]
    return result === nothing ? status : result
end

"""
    feasibility_fallback!(solver, b, theta_ref) -> Union{Status, Nothing}

Minimize `½‖c(x)‖²` over the bounds by projected gradient descent, from the current iterate of
instance `b`, with Barzilai-Borwein steps and a nonmonotone Armijo test over the last 10 values.
Stop once `‖c‖∞` falls by the factor `feasibility_fallback_reduction`, or after
`feasibility_fallback_max_iter` iterations. If the filter accepts the result and the
violation is below `required_infeasibility_reduction * theta_ref`, set the multipliers,
return to the regular phase and return `REGULAR`; otherwise return `nothing`. The wall time
limit and the intermediate callback are checked at every iteration, and their status is
returned when they end the fallback. An instance that fails (`fail!`) returns `nothing`.
"""
function feasibility_fallback!(solver::AbstractMadNLPSolver{T}, b, theta_ref) where {T}
    opt = get_opt(solver)
    RR::RobustRestorer = get_RR(solver)
    Mb = solver._masks.one
    kkt = get_kkt(solver)
    x, c = column(get_x(solver), b), column(get_c(solver), b)
    xt, ct = column(get_x_trial(solver), b), column(get_c_trial(solver), b)
    l, u = full(column(get_xl(solver), b)), full(column(get_xu(solver), b))
    if opt.feasibility_fallback_method === :gauss_newton && size(RR.d_fb, 1) != size(RR.g_fb, 1)
        # the method was chosen after the workspaces were sized
        RR.d_fb, RR.s_fb, RR.p_fb, RR.w_fb = ntuple(_ -> similar_batch(RR.g_fb, size(RR.g_fb, 1)), 4)
        RR.q_fb, RR.r_fb = ntuple(_ -> similar_batch(RR.c_last, size(RR.c_last, 1)), 2)
    end
    g, gp, xp = column(RR.g_fb, b), column(RR.g_prev_fb, b), column(RR.x_prev_fb, b)
    d_fb = column(RR.d_fb, b)

    tol = max(T(opt.tol), opt.feasibility_fallback_reduction * norm(c, Inf))
    phi = dot(c, c) / 2
    hist = fill(phi, 10)
    tau = one(T)
    lambda = T(1.0e-8)
    have_prev = false
    iter = 0
    max_iter = opt.feasibility_fallback_method === :gauss_newton ? min(opt.feasibility_fallback_max_iter, 500) : opt.feasibility_fallback_max_iter
    while iter < max_iter && norm(c, Inf) > tol
        _now() - get_cnt(solver).start_time >= opt.max_wall_time && return MAXIMUM_WALLTIME_EXCEEDED
        !(get_intermediate_callback(solver)(instance(solver, b), UserCallbackRobust())::Bool) && return USER_REQUESTED_STOP
        iter += 1
        opt.jacobian_constant || eval_jac_wrapper!(solver, kkt, get_x(solver), Mb)
        b in Mb || return nothing
        jtprod!(g, column(kkt, b), c)
        # projected gradient, for a stationarity test
        full(xt) .= full(x) .- clamp.(full(x) .- g, _fallback_lo.(l, u), _fallback_hi.(l, u))
        norm(full(xt), Inf) <= 1.0e-12 * max(one(T), norm(c, Inf)) && break
        if opt.feasibility_fallback_method === :gauss_newton
            # Gauss-Newton step over the variables not held at a bound by the gradient.
            free = column(RR.w_fb, b)
            free .= ifelse.(
                ((full(x) .<= _fallback_lo.(l, u)) .& (g .> 0)) .| ((full(x) .>= _fallback_hi.(l, u)) .& (g .< 0)),
                zero(T), one(T),
            )
            gauss_newton_step!(solver, b, d_fb, g, free, lambda)
            b in Mb || return nothing
            dg = dot(g, d_fb)
            copyto!(xp, full(x))
            alpha = one(T)
            accepted = false
            for _ in 1:30
                full(xt) .= clamp.(full(x) .+ alpha .* d_fb, _fallback_lo.(l, u), _fallback_hi.(l, u))
                eval_cons_wrapper!(solver, get_c_trial(solver), get_x_trial(solver), Mb)
                b in Mb || return nothing
                phi_t = dot(ct, ct) / 2
                if isfinite(phi_t) && phi_t < phi && phi_t <= phi + T(1.0e-4) * alpha * min(dg, zero(T))
                    accepted = true
                    phi = phi_t
                    break
                end
                alpha /= 2
            end
            if accepted
                lambda = alpha == 1 ? max(lambda / 3, T(1.0e-12)) : lambda
            else
                lambda *= 100
                lambda > 1.0e12 && break
                continue
            end
        else
            if have_prev
                xp .= full(x) .- xp
                gp .= g .- gp
                sy = dot(xp, gp)
                tau = sy > 0 ? clamp(dot(xp, xp) / sy, T(1.0e-10), T(1.0e10)) : 2tau
            else
                tau = one(T) / max(norm(g, Inf), one(T))
            end
            copyto!(xp, full(x))
            copyto!(gp, g)
            have_prev = true
            gx = dot(g, xp)
            ref = maximum(hist)
            alpha = one(T)
            accepted = false
            for _ in 1:30
                full(xt) .= clamp.(full(x) .- alpha .* tau .* g, _fallback_lo.(l, u), _fallback_hi.(l, u))
                eval_cons_wrapper!(solver, get_c_trial(solver), get_x_trial(solver), Mb)
                b in Mb || return nothing
                phi_t = dot(ct, ct) / 2
                if isfinite(phi_t) && phi_t <= ref - T(1.0e-4) * (gx - dot(g, full(xt)))
                    accepted = true
                    phi = phi_t
                    break
                end
                alpha /= 2
            end
        end
        accepted || break
        copyto!(full(x), full(xt))
        copyto!(c, ct)
        hist[mod1(iter, 10)] = phi
    end

    theta = get_theta(c)
    eval_f_wrapper!(solver, solver.obj_val, get_x(solver), Mb)
    b in Mb || return nothing
    mu = solver.mu[b]
    x_lr, xl_r, xu_r, x_ur = column(get_x_lr(solver), b), column(get_xl_r(solver), b), column(get_xu_r(solver), b), column(get_x_ur(solver), b)
    varphi = get_varphi(solver.obj_val[b], x_lr, xl_r, xu_r, x_ur, mu)
    ok = is_filter_acceptable(solver.filter[b], theta, varphi) &&
        theta <= opt.required_infeasibility_reduction * theta_ref
    @debug(get_logger(solver), "Feasibility fallback: $iter iterations, theta $theta, accepted $ok.")
    ok || return nothing
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver), Mb)
    opt.jacobian_constant || eval_jac_wrapper!(solver, kkt, get_x(solver), Mb)
    b in Mb || return nothing
    column(get_zl_r(solver), b) .= mu ./ (x_lr .- xl_r)
    column(get_zu_r(solver), b) .= mu ./ (xu_r .- x_ur)
    return_to_regular!(solver, Mb)
    b in Mb || return nothing
    return REGULAR
end

"""
    gauss_newton_step!(solver, b, d, g, free, lambda)

Approximately solve `min ‖J D d + c‖² + lambda ‖d‖²` by CGLS for instance `b`, where `D` is the
diagonal 0/1 mask `free` and `g = J'c`. Products `J v` are forward differences of the constraints.
"""
function gauss_newton_step!(solver::AbstractMadNLPSolver{T}, b, d, g, free, lambda; maxcg = 500, cgtol = 1.0e-2) where {T}
    RR::RobustRestorer = get_RR(solver)
    Mb = solver._masks.one
    kkt = column(get_kkt(solver), b)
    x, c = column(get_x(solver), b), column(get_c(solver), b)
    xt, ct = column(get_x_trial(solver), b), column(get_c_trial(solver), b)
    s, p, q, r = column(RR.s_fb, b), column(RR.p_fb, b), column(RR.q_fb, b), column(RR.r_fb, b)
    fill!(d, zero(T))
    r .= .-c
    s .= .-g .* free
    copyto!(p, s)
    gamma = gamma0 = dot(s, s)
    gamma0 > 0 || return d
    for _ in 1:maxcg
        # q = J (free .* p) by a forward difference
        h = sqrt(eps(T)) * (one(T) + norm(full(x), Inf)) / max(norm(p, Inf), eps(T))
        full(xt) .= full(x) .+ h .* free .* p
        eval_cons_wrapper!(solver, get_c_trial(solver), get_x_trial(solver), Mb)
        b in Mb || return d
        q .= (ct .- c) ./ h
        delta = dot(q, q) + lambda * dot(p, p)
        delta > 0 || break
        a = gamma / delta
        d .+= a .* p
        r .-= a .* q
        jtprod!(s, kkt, r)
        s .= s .* free .- lambda .* d
        gamma_new = dot(s, s)
        gamma_new <= cgtol^2 * gamma0 && break
        p .= s .+ (gamma_new / gamma) .* p
        gamma = gamma_new
    end
    return d
end
