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
    (
        (min, one(T), (x, xl, dx, tau) -> dx < 0 ? (-x + xl) * tau / dx : T(Inf), x, xl, dx, tau),
        (min, one(T), (x, xu, dx, tau) -> dx > 0 ? (-x + xu) * tau / dx : T(Inf), x, xu, dx, tau),
    ),
    (r, b) -> min(r[1], r[2]),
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

# The measures of one instance on its vectors, by the same reductions
const GPUVector{T} = AbstractGPUVectorOrSubVector{T}
get_inf_du(f::GPUVector{T}, zl, zu, jacl, sd) where {T} = colmap(T, get_inf_du, f, zl, zu, jacl, sd)
get_inf_compl(x_lr::GPUVector{T}, xl_r, zl_r, xu_r, x_ur, zu_r, mu, sc) where {T} =
    colmap(T, get_inf_compl, x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, mu, sc)
get_min_complementarity(args::Vararg{GPUVector{T}, 6}) where {T} = colmap(T, get_min_complementarity, args...)
get_average_complementarity(args::Vararg{GPUVector{T}, 6}) where {T} = colmap(T, get_average_complementarity, args...)
get_alpha_max(x::GPUVector{T}, xl::GPUVector{T}, xu::GPUVector{T}, dx::GPUVector{T}, tau) where {T} = colmap(T, get_alpha_max, x, xl, xu, dx, tau)
get_alpha_z(zl_r::GPUVector{T}, zu_r::GPUVector{T}, dzl::GPUVector{T}, dzu::GPUVector{T}, tau) where {T} =
    colmap(T, get_alpha_z, zl_r, zu_r, dzl, dzu, tau)
get_sd(l::GPUVector{T}, zl_r, zu_r, s_max) where {T} = colmap(T, get_sd, l, zl_r, zu_r, s_max)
get_sc(zl_r::GPUVector{T}, zu_r, s_max) where {T} = colmap(T, get_sc, zl_r, zu_r, s_max)
