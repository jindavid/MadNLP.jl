# GPU reductions of the measures of the line search and of the barrier update

column_reductions(::typeof(get_theta), c::GPUColumns) = column_reductions(norm, c, 1)

column_reductions(::typeof(get_varphi), obj_val, x_lr::GPUColumns{T}, xl_r, xu_r, x_ur, mu) where {T} = ColumnReductions(
    x_lr,
    (
        (+, zero(T), (x1, x2, mu) -> _get_varphi(x1, x2, mu), x_lr, xl_r, mu),
        (+, zero(T), (x1, x2, mu) -> _get_varphi(x1, x2, mu), xu_r, x_ur, mu),
    ),
    (r, b) -> column(obj_val, b) + r[1] + r[2],
)
get_varphi(obj_val, x_lr::AbstractGPUVectorOrSubVector{T}, xl_r, xu_r, x_ur, mu) where {T} =
    colmap(T, get_varphi, obj_val, x_lr, xl_r, xu_r, x_ur, mu)

column_reductions(::typeof(get_varphi_d), f::GPUColumns{T}, x, xl, xu, dx, mu) where {T} = ColumnReductions(
    f, ((+, zero(T), (f, x, xl, xu, dx, mu) -> (f - mu / (x - xl) + mu / (xu - x)) * dx, f, x, xl, xu, dx, mu),), (r, b) -> r[1],
)

column_reductions(::typeof(get_rel_search_norm), x::GPUColumns{T}, dx) where {T} =
    ColumnReductions(x, ((max, zero(T), (x, dx) -> abs(dx) / (one(T) + abs(x)), x, dx),), (r, b) -> r[1])

# The quality function of the barrier update (barrier.jl)
column_reductions(::typeof(_quality_compl_lb), x_lr::GPUColumns{T}, xl_r, dx_lr, zl_r, dzl, alpha_pr, alpha_du) where {T} = ColumnReductions(
    x_lr, ((+, zero(T), (x, xl, dx, z, dz, ap, ad) -> ((x + ap * dx - xl) * (z + ad * dz))^2, x_lr, xl_r, dx_lr, zl_r, dzl, alpha_pr, alpha_du),), (r, b) -> r[1],
)
column_reductions(::typeof(_quality_compl_ub), x_ur::GPUColumns{T}, xu_r, dx_ur, zu_r, dzu, alpha_pr, alpha_du) where {T} = ColumnReductions(
    x_ur, ((+, zero(T), (x, xu, dx, z, dz, ap, ad) -> ((xu - x - ap * dx) * (z + ad * dz))^2, x_ur, xu_r, dx_ur, zu_r, dzu, alpha_pr, alpha_du),), (r, b) -> r[1],
)
