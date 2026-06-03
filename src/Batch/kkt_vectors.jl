# Batched KKT vectors. Each is a `(dim, batch_size)` matrix whose columns are the
# per-instance vectors; the cached views slice out the primal / dual / bound-dual
# blocks once so the hot loop never re-allocates views.
# Ported from MadIPM.jl `src/batch/madnlp/rhs.jl` (uniform-batch assumption).

"""
    BatchUnreducedKKTVector(MT, VT, n, m, nlb, nub, batch_size, ind_lb, ind_ub)

Batched analogue of [`UnreducedKKTVector`](@ref): stacks `[primal; dual; dual_lb;
dual_ub]` in the rows of `values`, one column per batch instance.
"""
struct BatchUnreducedKKTVector{T, MT<:AbstractMatrix{T}, VI, SV, IV}
    values::MT
    n::Int
    m::Int
    nlb::Int
    nub::Int
    ind_lb::VI
    ind_ub::VI
    _primal::SV
    _dual::SV
    _primal_dual::SV
    _dual_lb::SV
    _dual_ub::SV
    _xp_lr::IV
    _xp_ur::IV
end

function BatchUnreducedKKTVector(
    ::Type{MT}, ::Type{VT},
    n::Int, m::Int, nlb::Int, nub::Int, batch_size::Int,
    ind_lb, ind_ub,
) where {T, MT<:AbstractMatrix{T}, VT<:AbstractVector{T}}
    total = n + m + nlb + nub
    values = MT(undef, total, batch_size)
    fill!(values, zero(T))

    prim = view(values, 1:n, :)
    xp_lr = view(values, ind_lb, :)
    SV = typeof(prim)
    IV = typeof(xp_lr)
    return BatchUnreducedKKTVector{T, MT, typeof(ind_lb), SV, IV}(
        values, n, m, nlb, nub, ind_lb, ind_ub,
        prim,
        view(values, n+1:n+m, :),
        view(values, 1:n+m, :),
        view(values, n+m+1:n+m+nlb, :),
        view(values, n+m+nlb+1:n+m+nlb+nub, :),
        xp_lr,
        view(values, ind_ub, :),
    )
end

full(bv::BatchUnreducedKKTVector)        = bv.values
primal(bv::BatchUnreducedKKTVector)      = bv._primal
dual(bv::BatchUnreducedKKTVector)        = bv._dual
primal_dual(bv::BatchUnreducedKKTVector) = bv._primal_dual
dual_lb(bv::BatchUnreducedKKTVector)     = bv._dual_lb
dual_ub(bv::BatchUnreducedKKTVector)     = bv._dual_ub
xp_lr(bv::BatchUnreducedKKTVector)       = bv._xp_lr
xp_ur(bv::BatchUnreducedKKTVector)       = bv._xp_ur

"""
    BatchPrimalVector(MT, VT, nx, ns, batch_size, ind_lb, ind_ub)

Batched analogue of [`PrimalVector`](@ref): stacks `[variable; slack]` in the rows of
`values`, one column per batch instance, with cached lower/upper bound-row views.
"""
struct BatchPrimalVector{T, MT<:AbstractMatrix{T}, VI, SV, IV}
    values::MT
    nx::Int
    ns::Int
    ind_lb::VI
    ind_ub::VI
    _variable::SV
    _slack::SV
    _lower::IV
    _upper::IV
end

function BatchPrimalVector(
    ::Type{MT}, ::Type{VT},
    nx::Int, ns::Int, batch_size::Int,
    ind_lb, ind_ub,
) where {T, MT<:AbstractMatrix{T}, VT<:AbstractVector{T}}
    total = nx + ns
    values = MT(undef, total, batch_size)
    fill!(values, zero(T))

    var = view(values, 1:nx, :)
    low = view(values, ind_lb, :)
    SV = typeof(var)
    IV = typeof(low)
    return BatchPrimalVector{T, MT, typeof(ind_lb), SV, IV}(
        values, nx, ns, ind_lb, ind_ub,
        var,
        view(values, nx+1:nx+ns, :),
        low,
        view(values, ind_ub, :),
    )
end

variable(bpv::BatchPrimalVector) = bpv._variable
slack(bpv::BatchPrimalVector)    = bpv._slack
lower(bpv::BatchPrimalVector)    = bpv._lower
upper(bpv::BatchPrimalVector)    = bpv._upper
full(bpv::BatchPrimalVector)     = bpv.values
primal(bpv::BatchPrimalVector)   = bpv.values

"""
    BatchVector(MT, VT, len, batch_size)

Plain `(len, batch_size)` batched vector (multipliers, constraints, rhs, jacl).
"""
struct BatchVector{T, MT<:AbstractMatrix{T}}
    values::MT
end

full(bv::BatchVector) = bv.values

function BatchVector(
    ::Type{MT}, ::Type{VT},
    len::Int, batch_size::Int,
) where {T, MT<:AbstractMatrix{T}, VT<:AbstractVector{T}}
    values = fill!(MT(undef, len, batch_size), zero(T))
    return BatchVector{T, MT}(values)
end
