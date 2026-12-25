# GPU reductions of the measures of the robust restoration phase of MadNLPSolver

_slack_step(d, z, tau) = d < 0 ? -z * tau / d : oftype(z, Inf)
_log_barrier(x, mu) = x < 0 ? oftype(x, Inf) : mu * log(x)

column_reductions(::typeof(get_obj_val_R), p::GPUColumns{T}, n, D_R, x, x_ref, rho, zeta) where {T} = ColumnReductions(
    p,
    (
        (+, zero(T), (p, n, rho) -> rho * (p + n), p, n, rho),
        (+, zero(T), (D_R, x, x_ref, zeta) -> zeta / 2 * D_R^2 * (x - x_ref)^2, D_R, x, x_ref, zeta),
    ),
    (r, b) -> r[1] + r[2],
)

column_reductions(::typeof(get_theta_R), c::GPUColumns{T}, p, n) where {T} =
    ColumnReductions(c, ((+, zero(T), (c, p, n) -> abs(c - p + n), c, p, n),), (r, b) -> r[1])

column_reductions(::typeof(get_inf_pr_R), c::GPUColumns{T}, p, n) where {T} =
    ColumnReductions(c, ((max, zero(T), (c, p, n) -> abs(c - p + n), c, p, n),), (r, b) -> r[1])

column_reductions(::typeof(get_inf_du_R), f_R::GPUColumns{T}, l, zl, zu, jacl, zp, zn, rho, sd) where {T} = ColumnReductions(
    f_R,
    (
        (max, zero(T), (f, zl, zu, jacl) -> abs(f - zl + zu + jacl), f_R, zl, zu, jacl),
        (max, zero(T), (l, zp, rho) -> abs(rho - l - zp), l, zp, rho),
        (max, zero(T), (l, zn, rho) -> abs(rho + l - zn), l, zn, rho),
    ),
    (r, b) -> max(r[1], r[2], r[3]) / column(sd, b),
)

column_reductions(::typeof(get_inf_compl_R), x_lr::GPUColumns{T}, xl_r, zl_r, xu_r, x_ur, zu_r, pp, zp, nn, zn, mu_R, sc) where {T} = ColumnReductions(
    x_lr,
    (
        (max, zero(T), (x, xl, z, mu) -> abs((x - xl) * z - mu), x_lr, xl_r, zl_r, mu_R),
        (max, zero(T), (xu, x, z, mu) -> abs((xu - x) * z - mu), xu_r, x_ur, zu_r, mu_R),
        (max, zero(T), (p, z, mu) -> abs(p * z - mu), pp, zp, mu_R),
        (max, zero(T), (n, z, mu) -> abs(n * z - mu), nn, zn, mu_R),
    ),
    (r, b) -> max(r[1], r[2], r[3], r[4]) / column(sc, b),
)

column_reductions(::typeof(get_alpha_max_R), x::GPUColumns{T}, xl, xu, dx, pp, dpp, nn, dnn, tau_R) where {T} = ColumnReductions(
    x,
    (
        (min, one(T), (x, xl, xu, dx, tau) -> dx < 0 ? (-x + xl) * tau / dx : dx > 0 ? (-x + xu) * tau / dx : T(Inf), x, xl, xu, dx, tau_R),
        (min, one(T), (p, dp, tau) -> dp < 0 ? -p * tau / dp : T(Inf), pp, dpp, tau_R),
        (min, one(T), (n, dn, tau) -> dn < 0 ? -n * tau / dn : T(Inf), nn, dnn, tau_R),
    ),
    (r, b) -> min(r[1], r[2], r[3]),
)

column_reductions(::typeof(get_alpha_z_R), zl_r::GPUColumns{T}, zu_r, dzl, dzu, zp, dzp, zn, dzn, tau_R) where {T} = ColumnReductions(
    zl_r,
    (
        (min, one(T), _slack_step, dzl, zl_r, tau_R), (min, one(T), _slack_step, dzu, zu_r, tau_R),
        (min, one(T), _slack_step, dzp, zp, tau_R), (min, one(T), _slack_step, dzn, zn, tau_R),
    ),
    (r, b) -> min(r[1], r[2], r[3], r[4]),
)

column_reductions(::typeof(get_varphi_R), obj_val, x_lr::GPUColumns{T}, xl_r, xu_r, x_ur, pp, nn, mu_R) where {T} = ColumnReductions(
    x_lr,
    (
        (+, zero(T), (x, xl, mu) -> _log_barrier(x - xl, mu), x_lr, xl_r, mu_R),
        (+, zero(T), (xu, x, mu) -> _log_barrier(xu - x, mu), xu_r, x_ur, mu_R),
        (+, zero(T), _log_barrier, pp, mu_R), (+, zero(T), _log_barrier, nn, mu_R),
    ),
    (r, b) -> column(obj_val, b) - (r[1] + r[2] + r[3] + r[4]),
)

column_reductions(::typeof(get_varphi_d_R), f_R::GPUColumns{T}, x, xl, xu, dx, pp, nn, dpp, dnn, mu_R, rho) where {T} = ColumnReductions(
    f_R,
    (
        (+, zero(T), (f, x, xl, xu, dx, mu) -> (f - mu / (x - xl) + mu / (xu - x)) * dx, f_R, x, xl, xu, dx, mu_R),
        (+, zero(T), (p, dp, mu, rho) -> (rho - mu / p) * dp, pp, dpp, mu_R, rho),
        (+, zero(T), (n, dn, mu, rho) -> (rho - mu / n) * dn, nn, dnn, mu_R, rho),
    ),
    (r, b) -> r[1] + r[2] + r[3],
)

column_reductions(::typeof(get_F), c::GPUColumns{T}, f, zl, zu, jacl, x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, mu) where {T} = ColumnReductions(
    c,
    (
        (+, zero(T), abs, c), (+, zero(T), (f, zl, zu, jacl) -> abs(f - zl + zu + jacl), f, zl, zu, jacl),
        (+, zero(T), (x, xl, z, mu) -> x >= xl && z >= 0 ? abs((x - xl) * z - mu) : T(Inf), x_lr, xl_r, zl_r, mu),
        (+, zero(T), (xu, x, z, mu) -> xu >= x && z >= 0 ? abs((xu - x) * z - mu) : T(Inf), xu_r, x_ur, zu_r, mu),
    ),
    (r, b) -> r[1] + r[2] + r[3] + r[4],
)
get_F(c::AbstractGPUVectorOrSubVector{T}, f, zl, zu, jacl, x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, mu) where {T} =
    colmap(T, get_F, c, f, zl, zu, jacl, x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, mu)
