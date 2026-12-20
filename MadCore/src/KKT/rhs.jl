
"""
    AbstractKKTVector{T, VT}

Supertype for KKT's right-hand-side vectors ``(x, s, y, z, ν, w)``. The vector of a batch has
`BatchMatrix` blocks (`VT <: BatchMatrix`), one column per instance, and `column(X, b)` is the
KKT vector of instance `b`, with vector blocks of type `VT`; [`batch`](@ref) builds the batch
of one vector.
"""
abstract type AbstractKKTVector{T, VT} end

"""
    full(X::AbstractKKTVector)

Return all the values stored inside the KKT vector `X`.
"""
function full end

Base.length(rhs::AbstractKKTVector) = length(full(rhs))

"""
    number_primal(X::AbstractKKTVector)

Get total number of primal values ``(x, s)`` in KKT vector `X`.
"""
number_primal(rhs::AbstractKKTVector) = length(primal(rhs))

"""
    number_dual(X::AbstractKKTVector)

Get total number of dual values ``(y, z)`` in KKT vector `X`.
"""
number_dual(rhs::AbstractKKTVector) = length(dual(rhs))

"""
    primal(X::AbstractKKTVector)

Return the primal values ``(x, s)`` stored in the KKT vector `X`.
"""
function primal end

"""
    dual(X::AbstractKKTVector)

Return the dual values ``(y, z)`` stored in the KKT vector `X`.
"""
function dual end

"""
    primal_dual(X::AbstractKKTVector)

Return both the primal and the dual values ``(x, s, y, z)`` stored in the KKT vector `X`.
"""
function primal_dual end

"""
    dual_lb(X::AbstractKKTVector)

Return the dual values ``ν`` associated to the lower-bound
stored in the KKT vector `X`.
"""
function dual_lb end

"""
    dual_ub(X::AbstractKKTVector)

Return the dual values ``w`` associated to the upper-bound
stored in the KKT vector `X`.
"""
function dual_ub end

function Base.fill!(rhs::AbstractKKTVector{T}, val::T) where T
    fill!(full(rhs), val)
end

# Overload basic BLAS operations. On a batch they would mix the instances: the operations of a
# batch are per column (`colmap!`, `foreach_column`).
norm(X::AbstractKKTVector{T, <:AbstractVector}, p::Real = 2.0) where {T} = norm(full(X), p)
dot(X::AbstractKKTVector{T, <:AbstractVector}, Y::AbstractKKTVector{T, <:AbstractVector}) where {T} = dot(full(X), full(Y))
function axpy!(a::Number, X::AbstractKKTVector{T, <:AbstractVector}, Y::AbstractKKTVector{T, <:AbstractVector}) where {T}
    axpy!(a, full(X), full(Y))
end

nbatch(X::AbstractKKTVector) = nbatch(full(X))

#=
    UnreducedKKTVector
=#

"""
    UnreducedKKTVector{T, VT<:AbstractVecOrMat{T}} <: AbstractKKTVector{T, VT}

Full KKT vector ``(x, s, y, z, ν, w)``, associated to a [`AbstractUnreducedKKTSystem`](@ref).

"""
struct UnreducedKKTVector{T, VT <: AbstractVecOrMat{T}, VI, VS, C} <: AbstractKKTVector{T, VT}
    values::VT
    x::VT  # unsafe view
    xp::VT # unsafe view
    xp_lr::VS # SubVector{T, VT, VI}
    xp_ur::VS
    xl::VT # unsafe view
    xzl::VT # unsafe view
    xzu::VT # unsafe view
    cols::C # the vectors of the instances of a batch; `nothing` for one vector
end

function UnreducedKKTVector(
        values::VT, x::VT, xp::VT, xp_lr::SubVector{T, VT, VI}, xp_ur::SubVector{T, VT, VI}, xl::VT, xzl::VT, xzu::VT,
    ) where {T, VT <: AbstractVector{T}, VI}
    return UnreducedKKTVector{T, VT, VI, typeof(xp_lr), Nothing}(values, x, xp, xp_lr, xp_ur, xl, xzl, xzu, nothing)
end

function UnreducedKKTVector(
    ::Type{VT}, n::Int, m::Int, nlb::Int, nub::Int, ind_lb, ind_ub
) where {T, VT <: AbstractVector{T}}
    values = VT(undef,n+m+nlb+nub)
    fill!(values, zero(T))
    return UnreducedKKTVector(values, n, m, nlb, nub, ind_lb, ind_ub)
end

# The KKT vector whose values are `values`
function UnreducedKKTVector(values::AbstractVector, n::Int, m::Int, nlb::Int, nub::Int, ind_lb, ind_ub)
    # Wrap directly array x to avoid dealing with views
    x = _madnlp_unsafe_wrap(values, n + m) # Primal-Dual
    xp = _madnlp_unsafe_wrap(values, n) # Primal
    xl = _madnlp_unsafe_wrap(values, m, n + 1) # Dual
    xzl = _madnlp_unsafe_wrap(values, nlb, n + m + 1) # Lower bound
    xzu = _madnlp_unsafe_wrap(values, nub, n + m + nlb + 1) # Upper bound

    xp_lr = _column_rows(xp, ind_lb)
    xp_ur = _column_rows(xp, ind_ub)

    return UnreducedKKTVector(values, x, xp, xp_lr, xp_ur, xl, xzl, xzu)
end

function UnreducedKKTVector(kkt::AbstractKKTSystem{T, VT}) where {T, VT}
    return UnreducedKKTVector(
        VT,
        size(kkt.pr_diag, 1),
        size(kkt.du_diag, 1),
        size(kkt.l_diag, 1),
        size(kkt.u_diag, 1),
        kkt.ind_lb,
        kkt.ind_ub,
    )
end

function Base.copy(rhs::UnreducedKKTVector{T, VT}) where {T, VT}
    new_rhs = UnreducedKKTVector(
        VT,
        length(rhs.xp),
        length(rhs.xl),
        length(rhs.xzl),
        length(rhs.xzu),
        rhs.xp_lr.indices[1],
        rhs.xp_ur.indices[1],
    )
    copyto!(full(new_rhs), full(rhs))
    return new_rhs
end

function batch(v::UnreducedKKTVector{T, VT, VI, VS, Nothing}) where {T, VT, VI, VS}
    return UnreducedKKTVector{T, BatchMatrix{T, VT, Nothing}, VI, BatchMatrix{T, VS, Nothing}, Vector{typeof(v)}}(
        batch(v.values), batch(v.x), batch(v.xp), batch(v.xp_lr), batch(v.xp_ur), batch(v.xl), batch(v.xzl), batch(v.xzu), [v],
    )
end
"""
    batch(v::AbstractKKTVector, B)

A batch of `B` instances of the KKT vector `v` of one instance, each with the values of `v`: a
batch of one is `batch(v)`; a batch of several holds its values in a matrix, column `b` the
values of the KKT vector of instance `b`.
"""
function batch(v::UnreducedKKTVector{T, VT, VI, VS, Nothing}, B::Integer) where {T, VT, VI, VS}
    B == 1 && return batch(v)
    values = batch(full(v), B)
    n, m, nlb, nub = length(v.xp), length(v.xl), length(v.xzl), length(v.xzu)
    ind_lb, ind_ub = parentindices(v.xp_lr)[1], parentindices(v.xp_ur)[1]
    cols = [UnreducedKKTVector(column(values, b), n, m, nlb, nub, ind_lb, ind_ub) for b in 1:B]
    rows(r, f) = BatchMatrix(_rows(values.data, r), [f(c) for c in cols])
    xp = rows(1:n, primal)
    # the primal block is the first rows of the values
    xp_lr = BatchMatrix(_rows(values.data, ind_lb), [c.xp_lr for c in cols])
    xp_ur = BatchMatrix(_rows(values.data, ind_ub), [c.xp_ur for c in cols])
    return UnreducedKKTVector{T, typeof(xp), VI, typeof(xp_lr), typeof(cols)}(
        rows(1:(n + m + nlb + nub), full), rows(1:(n + m), primal_dual), xp, xp_lr, xp_ur,
        rows((n + 1):(n + m), dual), rows((n + m + 1):(n + m + nlb), dual_lb), rows((n + m + nlb + 1):(n + m + nlb + nub), dual_ub),
        cols,
    )
end
column(v::UnreducedKKTVector, b) = v.cols === nothing ? v : v.cols[b]
Base.copy(rhs::UnreducedKKTVector{T, <:BatchOfOne}) where {T} = batch(copy(only(rhs.cols)))
Base.copy(rhs::UnreducedKKTVector{T, <:BatchMatrix}) where {T} = batch(copy(first(rhs.cols)), length(rhs.cols))

full(rhs::UnreducedKKTVector) = rhs.values
primal(rhs::UnreducedKKTVector) = rhs.xp
dual(rhs::UnreducedKKTVector) = rhs.xl
primal_dual(rhs::UnreducedKKTVector) = rhs.x
dual_lb(rhs::UnreducedKKTVector) = rhs.xzl
dual_ub(rhs::UnreducedKKTVector) = rhs.xzu


"""
    PrimalVector{T, VT<:AbstractVecOrMat{T}} <: AbstractKKTVector{T, VT}

Primal vector ``(x, s)``.

"""
struct PrimalVector{T, VT <: AbstractVecOrMat{T}, VI, VS, C} <: AbstractKKTVector{T, VT}
    values::VT
    values_lr::VS # SubVector{T, VT, VI}
    values_ur::VS
    x::VT  # unsafe view
    s::VT # unsafe view
    cols::C # the vectors of the instances of a batch; `nothing` for one vector
end

function PrimalVector(
        values::VT, values_lr::SubVector{T, VT, VI}, values_ur::SubVector{T, VT, VI}, x::VT, s::VT,
    ) where {T, VT <: AbstractVector{T}, VI}
    return PrimalVector{T, VT, VI, typeof(values_lr), Nothing}(values, values_lr, values_ur, x, s, nothing)
end

function PrimalVector(::Type{VT}, nx::Int, ns::Int, ind_lb, ind_ub) where {T, VT <: AbstractVector{T}}
    values = VT(undef, nx+ns)
    fill!(values, zero(T))
    return PrimalVector(values, nx, ns, ind_lb, ind_ub)
end

# The primal vector whose values are `values`
function PrimalVector(values::AbstractVector, nx::Int, ns::Int, ind_lb, ind_ub)
    x = _madnlp_unsafe_wrap(values, nx)
    s = _madnlp_unsafe_wrap(values, ns, nx + 1)
    values_lr = _column_rows(values, ind_lb)
    values_ur = _column_rows(values, ind_ub)

    return PrimalVector(
        values, values_lr, values_ur, x, s,
    )
end

function batch(v::PrimalVector{T, VT, VI, VS, Nothing}) where {T, VT, VI, VS}
    return PrimalVector{T, BatchMatrix{T, VT, Nothing}, VI, BatchMatrix{T, VS, Nothing}, Vector{typeof(v)}}(
        batch(v.values), batch(v.values_lr), batch(v.values_ur), batch(v.x), batch(v.s), [v],
    )
end
function batch(v::PrimalVector{T, VT, VI, VS, Nothing}, B::Integer) where {T, VT, VI, VS}
    B == 1 && return batch(v)
    values = batch(full(v), B)
    nx, ns = length(v.x), length(v.s)
    ind_lb, ind_ub = parentindices(v.values_lr)[1], parentindices(v.values_ur)[1]
    cols = [PrimalVector(column(values, b), nx, ns, ind_lb, ind_ub) for b in 1:B]
    rows(r, f) = BatchMatrix(_rows(values.data, r), [f(c) for c in cols])
    x = rows(1:(nx + ns), full)
    x_lr = BatchMatrix(_rows(values.data, ind_lb), [c.values_lr for c in cols])
    x_ur = BatchMatrix(_rows(values.data, ind_ub), [c.values_ur for c in cols])
    return PrimalVector{T, typeof(x), VI, typeof(x_lr), typeof(cols)}(
        x, x_lr, x_ur, rows(1:nx, variable), rows((nx + 1):(nx + ns), slack), cols,
    )
end
column(v::PrimalVector, b) = v.cols === nothing ? v : v.cols[b]

full(rhs::PrimalVector) = rhs.values
primal(rhs::PrimalVector) = rhs.values
"""
    variable(rhs::PrimalVector)

Return the part of `rhs` associated with the variables of the model.
"""
variable(rhs::PrimalVector) = rhs.x
"""
    slack(rhs::PrimalVector)

Return the part of `rhs` associated with the slacks.
"""
slack(rhs::PrimalVector) = rhs.s

