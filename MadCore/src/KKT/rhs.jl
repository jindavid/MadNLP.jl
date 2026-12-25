
"""
    AbstractKKTVector{T, VT}

Supertype for KKT's right-hand-side vectors ``(x, s, y, z, ν, w)``. The vector of a batch has blocks
with a column per instance, `VT` a `BatchMatrix`, and `column(X, b)` is the vector of instance `b`.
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

# Overload basic BLAS operations.
norm(X::AbstractKKTVector, p::Real=2.0) = norm(full(X), p)
dot(X::AbstractKKTVector, Y::AbstractKKTVector) = dot(full(X), full(Y))
function axpy!(a::Number, X::AbstractKKTVector, Y::AbstractKKTVector)
    axpy!(a, full(X), full(Y))
end

nbatch(X::AbstractKKTVector) = nbatch(full(X))
column(X::AbstractKKTVector, b) = X.cols === nothing ? X : X.cols[b]
# The values of a KKT vector, those of a batch as an array of the type of their blocks
_as_block(values) = values
_as_block(values::BatchMatrix{T, <:AbstractMatrix}) where {T} = _madnlp_unsafe_wrap(values, size(values, 1))
# The KKT vectors of the instances of a batch, from its blocks
_instances(::Type{V}, blocks) where {V} = [V(map(A -> column(A, b), blocks)...) for b in allcolumns(first(blocks))]

#=
    UnreducedKKTVector
=#

"""
    UnreducedKKTVector{T, VT<:AbstractVecOrMat{T}} <: AbstractKKTVector{T, VT}

Full KKT vector ``(x, s, y, z, ν, w)``, associated to a [`AbstractUnreducedKKTSystem`](@ref).

"""
struct UnreducedKKTVector{T, VT <: AbstractVecOrMat{T}, VS, C} <: AbstractKKTVector{T, VT}
    values::VT
    x::VT  # unsafe view
    xp::VT # unsafe view
    xp_lr::VS # SubVector
    xp_ur::VS
    xl::VT # unsafe view
    xzl::VT # unsafe view
    xzu::VT # unsafe view
    cols::C # the vectors of the instances of a batch; `nothing` for one vector
end

UnreducedKKTVector(blocks::Vararg{AbstractVector, 8}) = UnreducedKKTVector(blocks..., nothing)
UnreducedKKTVector(blocks::Vararg{BatchMatrix, 8}) = UnreducedKKTVector(blocks..., _instances(UnreducedKKTVector, blocks))

function UnreducedKKTVector(
    ::Type{VT}, n::Int, m::Int, nlb::Int, nub::Int, ind_lb, ind_ub
) where {T, VT <: AbstractVector{T}}
    values = VT(undef,n+m+nlb+nub)
    fill!(values, zero(T))
    return UnreducedKKTVector(values, n, m, nlb, nub, ind_lb, ind_ub)
end

# The KKT vector whose values are `values`: a vector, or for a batch a `BatchMatrix`
function UnreducedKKTVector(values::AbstractVecOrMat, n::Int, m::Int, nlb::Int, nub::Int, ind_lb, ind_ub)
    values = _as_block(values)
    # Wrap directly array x to avoid dealing with views
    x = _madnlp_unsafe_wrap(values, n + m) # Primal-Dual
    xp = _madnlp_unsafe_wrap(values, n) # Primal
    xl = _madnlp_unsafe_wrap(values, m, n + 1) # Dual
    xzl = _madnlp_unsafe_wrap(values, nlb, n + m + 1) # Lower bound
    xzu = _madnlp_unsafe_wrap(values, nub, n + m + nlb + 1) # Upper bound

    columns = xp isa BatchMatrix ? (:,) : ()
    xp_lr = @inbounds(view(xp, ind_lb, columns...))
    xp_ur = @inbounds(view(xp, ind_ub, columns...))

    return UnreducedKKTVector(values, x, xp, xp_lr, xp_ur, xl, xzl, xzu)
end

function UnreducedKKTVector(kkt::AbstractKKTSystem{T, VT}, values = VT) where {T, VT}
    return UnreducedKKTVector(
        values,
        size(kkt.pr_diag, 1),
        size(kkt.du_diag, 1),
        size(kkt.l_diag, 1),
        size(kkt.u_diag, 1),
        kkt.ind_lb,
        kkt.ind_ub,
    )
end

function Base.copy(rhs::UnreducedKKTVector)
    return UnreducedKKTVector(
        copy(full(rhs)),
        size(rhs.xp, 1),
        size(rhs.xl, 1),
        size(rhs.xzl, 1),
        size(rhs.xzu, 1),
        parentindices(column(rhs.xp_lr, 1))[1],
        parentindices(column(rhs.xp_ur, 1))[1],
    )
end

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
struct PrimalVector{T, VT <: AbstractVecOrMat{T}, VS, C} <: AbstractKKTVector{T, VT}
    values::VT
    values_lr::VS # SubVector
    values_ur::VS
    x::VT  # unsafe view
    s::VT # unsafe view
    cols::C # the vectors of the instances of a batch; `nothing` for one vector
end

PrimalVector(blocks::Vararg{AbstractVector, 5}) = PrimalVector(blocks..., nothing)
PrimalVector(blocks::Vararg{BatchMatrix, 5}) = PrimalVector(blocks..., _instances(PrimalVector, blocks))

function PrimalVector(::Type{VT}, nx::Int, ns::Int, ind_lb, ind_ub) where {T, VT <: AbstractVector{T}}
    values = VT(undef, nx+ns)
    fill!(values, zero(T))
    return PrimalVector(values, nx, ns, ind_lb, ind_ub)
end

# The primal vector whose values are `values`: a vector, or for a batch a `BatchMatrix`
function PrimalVector(values::AbstractVecOrMat, nx::Int, ns::Int, ind_lb, ind_ub)
    values = _as_block(values)
    x = _madnlp_unsafe_wrap(values, nx)
    s = _madnlp_unsafe_wrap(values, ns, nx + 1)
    columns = values isa BatchMatrix ? (:,) : ()
    values_lr = @inbounds(view(values, ind_lb, columns...))
    values_ur = @inbounds(view(values, ind_ub, columns...))

    return PrimalVector(
        values, values_lr, values_ur, x, s,
    )
end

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

