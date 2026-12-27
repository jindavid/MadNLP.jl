# The measures of the interior-point method on a GPU as reductions over the columns
# (`column_reductions`): one kernel computes those of all maps of a `colmaps!`, and the last function
# of a measure gives the value of column `b` from the tuple `r` of its results.

# The p-norms of the columns for p = 1, 2, Inf
struct _NormOp
    inf::Bool
end
(op::_NormOp)(a, b) = op.inf ? max(a, b) : a + b
struct _NormMap
    square::Bool
end
(f::_NormMap)(x) = f.square ? abs2(x) : abs(x)
function column_reductions(::typeof(norm), x::GPUColumns{T}, p::Real = 2) where {T}
    (p == Inf || p == 1 || p == 2) || throw(ArgumentError("the $p-norm of the columns of a batch on a GPU"))
    square = p == 2
    return ColumnReductions(x, ((_NormOp(p == Inf), zero(T), _NormMap(square), x),), (r, b) -> square ? sqrt(r[1]) : r[1])
end
column_reductions(::typeof(MadCore.get_inf_pr), c::GPUColumns) = column_reductions(norm, c, Inf)
column_reductions(::typeof(dot), x::GPUColumns{T}, y) where {T} = ColumnReductions(x, ((+, zero(T), *, x, y),), (r, b) -> r[1])
# whether the entries of each column are finite
column_reductions(::typeof(MadCore.is_valid), x::GPUColumns{T}) where {T} =
    ColumnReductions(x, ((max, zero(T), x -> isfinite(x) ? zero(T) : one(T), x),), (r, b) -> iszero(r[1]))

column_reductions(::typeof(get_inf_du), f::GPUColumns{T}, zl, zu, jacl, sd) where {T} = ColumnReductions(
    f, ((max, zero(T), (f, zl, zu, jacl) -> abs(f - zl + zu + jacl), f, zl, zu, jacl),), (r, b) -> r[1] / column(sd, b),
)

column_reductions(::typeof(get_inf_compl), x_lr::GPUColumns{T}, xl_r, zl_r, xu_r, x_ur, zu_r, mu, sc) where {T} = ColumnReductions(
    x_lr,
    (
        (max, zero(T), (x_lr, xl_r, zl_r, mu) -> abs((x_lr - xl_r) * zl_r - mu), x_lr, xl_r, zl_r, mu),
        (max, zero(T), (xu_r, x_ur, zu_r, mu) -> abs((xu_r - x_ur) * zu_r - mu), xu_r, x_ur, zu_r, mu),
    ),
    (r, b) -> max(r[1], r[2]) / column(sc, b),
)

column_reductions(::typeof(get_min_complementarity), x_lr::GPUColumns{T}, xl_r, zl_r, x_ur, xu_r, zu_r) where {T} = ColumnReductions(
    x_lr,
    (
        (min, T(Inf), (x_l, xl, zl) -> (x_l - xl) * zl, x_lr, xl_r, zl_r),
        (min, T(Inf), (x_u, xu, zu) -> (xu - x_u) * zu, x_ur, xu_r, zu_r),
    ),
    (r, b) -> min(r[1], r[2]),
)

function column_reductions(::typeof(get_average_complementarity), x_lr::GPUColumns{T}, xl_r, zl_r, x_ur, xu_r, zu_r) where {T}
    n = size(x_lr, 1) + size(x_ur, 1)
    return ColumnReductions(
        x_lr,
        (
            (+, zero(T), (x_l, xl, zl) -> (x_l - xl) * zl, x_lr, xl_r, zl_r),
            (+, zero(T), (x_u, xu, zu) -> (xu - x_u) * zu, x_ur, xu_r, zu_r),
        ),
        (r, b) -> n == 0 ? zero(T) : (r[1] + r[2]) / n,
    )
end

column_reductions(::typeof(get_alpha_max), x::GPUColumns{T}, xl, xu, dx, tau) where {T} = ColumnReductions(
    x,
    ((min, one(T), (x, xl, xu, dx, tau) -> dx < 0 ? (-x + xl) * tau / dx : dx > 0 ? (-x + xu) * tau / dx : T(Inf), x, xl, xu, dx, tau),),
    (r, b) -> r[1],
)

column_reductions(::typeof(get_alpha_z), zl_r::GPUColumns{T}, zu_r, dzl, dzu, tau) where {T} = ColumnReductions(
    zl_r,
    (
        (min, one(T), (zl_r, dzl, tau) -> dzl < 0 ? (-zl_r) * tau / dzl : T(Inf), zl_r, dzl, tau),
        (min, one(T), (zu_r, dzu, tau) -> dzu < 0 ? (-zu_r) * tau / dzu : T(Inf), zu_r, dzu, tau),
    ),
    (r, b) -> min(r[1], r[2]),
)

function column_reductions(::typeof(get_sd), l::GPUColumns{T}, zl_r, zu_r, s_max) where {T}
    n = max(1, size(l, 1) + size(zl_r, 1) + size(zu_r, 1))
    return ColumnReductions(
        l, ((+, zero(T), abs, l), (+, zero(T), abs, zl_r), (+, zero(T), abs, zu_r)), (r, b) -> max(s_max, (r[1] + r[2] + r[3]) / n) / s_max,
    )
end

function column_reductions(::typeof(get_sc), zl_r::GPUColumns{T}, zu_r, s_max) where {T}
    n = max(1, size(zl_r, 1) + size(zu_r, 1))
    return ColumnReductions(zl_r, ((+, zero(T), abs, zl_r), (+, zero(T), abs, zu_r)), (r, b) -> max(s_max, (r[1] + r[2]) / n) / s_max)
end

column_reductions(::typeof(get_theta), c::GPUColumns) = column_reductions(norm, c, 1)

column_reductions(::typeof(get_varphi), obj_val, x_lr::GPUColumns{T}, xl_r, xu_r, x_ur, mu) where {T} = ColumnReductions(
    x_lr,
    ((+, zero(T), get_barrier_term, x_lr, xl_r, mu), (+, zero(T), get_barrier_term, xu_r, x_ur, mu)),
    (r, b) -> column(obj_val, b) + r[1] + r[2],
)

column_reductions(::typeof(get_varphi_d), f::GPUColumns{T}, x, xl, xu, dx, mu) where {T} = ColumnReductions(
    f, ((+, zero(T), (f, x, xl, xu, dx, mu) -> (f - mu / (x - xl) + mu / (xu - x)) * dx, f, x, xl, xu, dx, mu),), (r, b) -> r[1],
)

column_reductions(::typeof(get_rel_search_norm), x::GPUColumns{T}, dx) where {T} =
    ColumnReductions(x, ((max, zero(T), (x, dx) -> abs(dx) / (one(T) + abs(x)), x, dx),), (r, b) -> r[1])

# The scalars of each phase of the interior-point iteration (see `get_convergence_values`), whose value
# is a `NamedTuple`

# Several measures as one, with the `NamedTuple` of their values
join_reductions(specs::NamedTuple{names}) where {names} = ColumnReductions(
    first(specs).like, MadCore._all_reductions(values(specs)), (r, b) -> NamedTuple{names}(_values(values(specs), r, b, 0)),
)
function _values(specs::Tuple, r, b, offset)
    K = length(first(specs).reductions)
    return (first(specs).finish(ntuple(k -> r[offset + k], Val(K)), b), _values(Base.tail(specs), r, b, offset + K)...)
end
_values(::Tuple{}, r, b, offset) = ()

function column_reductions(::typeof(get_convergence_values), y::GPUColumns{T}, c, x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, f, zl, zu, jacl, s_max) where {T}
    m, nb = size(y, 1), size(zl_r, 1) + size(zu_r, 1)
    return ColumnReductions(
        y,
        (
            (+, zero(T), abs, y), (+, zero(T), abs, zl_r), (+, zero(T), abs, zu_r), (max, zero(T), abs, c),
            (max, zero(T), (f, zl, zu, jacl) -> abs(f - zl + zu + jacl), f, zl, zu, jacl),
            (max, zero(T), (x_lr, xl_r, zl_r) -> abs((x_lr - xl_r) * zl_r), x_lr, xl_r, zl_r),
            (max, zero(T), (xu_r, x_ur, zu_r) -> abs((xu_r - x_ur) * zu_r), xu_r, x_ur, zu_r),
        ),
        function (r, b)
            sd = max(s_max, (r[1] + r[2] + r[3]) / max(1, m + nb)) / s_max
            sc = max(s_max, (r[2] + r[3]) / max(1, nb)) / s_max
            return (; sd, sc, inf_pr = r[4], inf_du = r[5] / sd, inf_compl = max(r[6], r[7]) / sc)
        end,
    )
end

function column_reductions(::typeof(get_line_search_values), obj_val, c::GPUColumns, x_lr, xl_r, zl_r, dzl, xu_r, x_ur, zu_r, dzu, f, x, xl, xu, dx, mu, tau)
    return join_reductions(
        (;
            theta = column_reductions(get_theta, c), varphi = column_reductions(get_varphi, obj_val, x_lr, xl_r, xu_r, x_ur, mu),
            varphi_d = column_reductions(get_varphi_d, f, x, xl, xu, dx, mu), alpha_max = column_reductions(get_alpha_max, x, xl, xu, dx, tau),
            alpha_z = column_reductions(get_alpha_z, zl_r, zu_r, dzl, dzu, tau), rel_search_norm = column_reductions(get_rel_search_norm, x, dx),
        ),
    )
end

column_reductions(::typeof(get_trial_values), obj_val, c::GPUColumns, x_lr, xl_r, xu_r, x_ur, mu) =
    join_reductions((; theta = column_reductions(get_theta, c), varphi = column_reductions(get_varphi, obj_val, x_lr, xl_r, xu_r, x_ur, mu)))

column_reductions(::typeof(get_quality_steps), x::GPUColumns, xl, xu, dx, zl_r, zu_r, dzl, dzu, tau) = join_reductions(
    (; alpha_pr = column_reductions(get_alpha_max, x, xl, xu, dx, tau), alpha_du = column_reductions(get_alpha_z, zl_r, zu_r, dzl, dzu, tau)),
)

function column_reductions(::typeof(get_quality_compl), x_lr::GPUColumns{T}, xl_r, dx_lr, zl_r, dzl, x_ur, xu_r, dx_ur, zu_r, dzu, alpha_pr, alpha_du) where {T}
    return ColumnReductions(
        x_lr,
        (
            (+, zero(T), (x, xl, dx, z, dz, ap, ad) -> ((x + ap * dx - xl) * (z + ad * dz))^2, x_lr, xl_r, dx_lr, zl_r, dzl, alpha_pr, alpha_du),
            (+, zero(T), (x, xu, dx, z, dz, ap, ad) -> ((xu - x - ap * dx) * (z + ad * dz))^2, x_ur, xu_r, dx_ur, zu_r, dzu, alpha_pr, alpha_du),
        ),
        (r, b) -> (; inf_compl_lb = r[1], inf_compl_ub = r[2]),
    )
end

# (In a vector of models, each instance has an array `con_scale` of its own: then column by column.)
function column_reductions(::typeof(get_unscaled_values), f::GPUColumns{T}, zl, zu, jacl, c, x, xl, xu, ind_eq, ind_ineq, con_scale::GPUColumns{T}, nvar) where {T}
    slacks = (nvar + 1):size(f, 1)
    parts(rows) = map(A -> _rows(A, rows), (f, zl, zu, jacl))
    return ColumnReductions(
        f,
        (
            (max, zero(T), (f, zl, zu, jacl) -> abs(f - zl + zu + jacl), parts(1:nvar)...),
            (max, zero(T), (f, zl, zu, jacl, w) -> abs(f - zl + zu + jacl) * w, parts(slacks)..., _rows(con_scale, ind_ineq)),
            (max, zero(T), (c, w) -> abs(c) / w, _rows(c, ind_eq), _rows(con_scale, ind_eq)),
            (
                max, zero(T), (c, x, xl, xu, w) -> max(xl - (c + x), (c + x) - xu, zero(T)) / w,
                _rows(c, ind_ineq), _rows(x, slacks), _rows(xl, slacks), _rows(xu, slacks), _rows(con_scale, ind_ineq),
            ),
        ),
        (r, b) -> (; inf_du = max(r[1], r[2]), constr_viol = max(r[3], r[4])),
    )
end

# the norms of a refined solve
column_reductions(::typeof(_norms_inf), w::GPUColumns, x) =
    join_reductions((; norm_w = column_reductions(norm, w, Inf), norm_x = column_reductions(norm, x, Inf)))

# The measures of one instance on its vectors, by the same reductions
const GPUVector{T} = AbstractGPUVectorOrSubVector{T}
get_inf_du(f::GPUVector, zl, zu, jacl, sd) = colmap(get_inf_du, f, zl, zu, jacl, sd)
get_inf_compl(x_lr::GPUVector, xl_r, zl_r, xu_r, x_ur, zu_r, mu, sc) = colmap(get_inf_compl, x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, mu, sc)
get_min_complementarity(args::Vararg{GPUVector{T}, 6}) where {T} = colmap(get_min_complementarity, args...)
get_average_complementarity(args::Vararg{GPUVector{T}, 6}) where {T} = colmap(get_average_complementarity, args...)
get_alpha_max(x::GPUVector{T}, xl::GPUVector{T}, xu::GPUVector{T}, dx::GPUVector{T}, tau) where {T} = colmap(get_alpha_max, x, xl, xu, dx, tau)
get_alpha_z(zl_r::GPUVector{T}, zu_r::GPUVector{T}, dzl::GPUVector{T}, dzu::GPUVector{T}, tau) where {T} = colmap(get_alpha_z, zl_r, zu_r, dzl, dzu, tau)
get_sd(l::GPUVector, zl_r, zu_r, s_max) = colmap(get_sd, l, zl_r, zu_r, s_max)
get_sc(zl_r::GPUVector, zu_r, s_max) = colmap(get_sc, zl_r, zu_r, s_max)
get_varphi(obj_val, x_lr::GPUVector, xl_r, xu_r, x_ur, mu) = colmap(get_varphi, obj_val, x_lr, xl_r, xu_r, x_ur, mu)
get_varphi_d(f::GPUVector{T}, x::GPUVector{T}, xl::GPUVector{T}, xu::GPUVector{T}, dx::GPUVector{T}, mu) where {T} =
    colmap(get_varphi_d, f, x, xl, xu, dx, mu)
get_rel_search_norm(x::GPUVector{T}, dx::GPUVector{T}) where {T} = colmap(get_rel_search_norm, x, dx)

get_convergence_values(y::GPUVector, c, x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, f, zl, zu, jacl, s_max) =
    colmap(get_convergence_values, y, c, x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, f, zl, zu, jacl, s_max)
get_line_search_values(obj_val, c::GPUVector, x_lr, xl_r, zl_r, dzl, xu_r, x_ur, zu_r, dzu, f, x, xl, xu, dx, mu, tau) =
    colmap(get_line_search_values, obj_val, c, x_lr, xl_r, zl_r, dzl, xu_r, x_ur, zu_r, dzu, f, x, xl, xu, dx, mu, tau)
get_trial_values(obj_val, c::GPUVector, x_lr, xl_r, xu_r, x_ur, mu) = colmap(get_trial_values, obj_val, c, x_lr, xl_r, xu_r, x_ur, mu)
get_quality_steps(x::GPUVector, xl, xu, dx, zl_r, zu_r, dzl, dzu, tau) = colmap(get_quality_steps, x, xl, xu, dx, zl_r, zu_r, dzl, dzu, tau)
get_quality_compl(x_lr::GPUVector, xl_r, dx_lr, zl_r, dzl, x_ur, xu_r, dx_ur, zu_r, dzu, alpha_pr, alpha_du) =
    colmap(get_quality_compl, x_lr, xl_r, dx_lr, zl_r, dzl, x_ur, xu_r, dx_ur, zu_r, dzu, alpha_pr, alpha_du)
get_unscaled_values(f::GPUVector, zl, zu, jacl, c, x, xl, xu, ind_eq, ind_ineq, con_scale, nvar) =
    colmap(get_unscaled_values, f, zl, zu, jacl, c, x, xl, xu, ind_eq, ind_ineq, con_scale, nvar)
_norms_inf(w::GPUVector, x) = colmap(_norms_inf, w, x)
