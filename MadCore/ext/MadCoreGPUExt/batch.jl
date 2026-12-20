# The batch operations of MadCore (src/batch.jl) on GPU arrays: one kernel for the columns of all
# instances of a mask, instead of an operation per column. A mask enters a kernel as its flags,
# copied to the device when the mask has changed since the last copy.

const DEVICE_MASKS = WeakKeyDict{MadCore.Mask, Tuple{Int, Any}}()

# The flags of the mask `M` on the device of the array `like`. The caches of this file hold their
# arrays untyped; each is read back by a function whose type parameter is the type of the array
# (`proto`, an empty array of that type), so that the kernels are launched with arguments of
# known types and inferred once.
device_flags(M::MadCore.Mask, like) = _device_flags(M, similar(like, Bool, 0))
@noinline function _device_flags(M::MadCore.Mask, proto::F) where {F}
    entry = get(DEVICE_MASKS, M, nothing)
    if entry !== nothing && entry[2] isa F
        flags = entry[2]::F
        entry[1] == M.version && return flags
        copyto!(flags, M.flags)
    else
        flags = copyto!(similar(proto, length(M.flags)), M.flags)::F
    end
    DEVICE_MASKS[M] = (M.version, flags)
    return flags
end

# The data of a batch on a GPU: a matrix, or the view of some of its rows. (Signatures with
# GPUArrays' `AnyGPUMatrix`, a union over all wrappers of arrays, make the method lookups of
# the batch operations slow to infer.)
const GPUData{T} = Union{AbstractGPUMatrix{T}, SubArray{T, 2, <:AbstractGPUArray{T}}}
const GPUBatch{T} = Union{MadCore.BatchMatrix{T, <:GPUData{T}}, GPUData{T}}
_data_of(A::MadCore.BatchMatrix) = A.data
_data_of(A) = A

# The arrays of a broadcast expression on the device of `like`: a batch as its data, the values
# of the instances as a row
_device_bc(bc::Base.Broadcast.Broadcasted, like) = Base.Broadcast.broadcasted(bc.f, map(a -> _device_bc(a, like), bc.args)...)
_device_bc(x, like) = _device_arg(x, like)

# `@masked M dest .= bc` with some instances of `M` active: one kernel over the entries of `dest`
# that assigns those of the active columns. (A GPU method of a per-column call is this
# assignment, on the columns of any mask.)
MadCore.masked_broadcast!(M, dest::GPUBatch, bc::Base.Broadcast.Broadcasted) = (_assign_columns!(M, dest, bc); dest)

# `dest .= bc` on the columns of the mask `M` (a `Mask`, or all columns), in one kernel
@noinline function _assign_columns!(M, dest, bc)
    D = _data_of(dest)
    isempty(D) && return
    data = _device_bc(bc, D)
    data = data isa Base.Broadcast.Broadcasted ? data : Base.Broadcast.broadcasted(identity, data)
    style = Base.Broadcast.combine_styles(D, data)
    prepared = _extrude(Base.Broadcast.instantiate(Base.Broadcast.Broadcasted(style, data.f, data.args, axes(D))))
    _masked_assign_kernel!(get_backend(D))(D, prepared, device_flags_or_all(M, D, size(D, 2)); ndrange = size(D))
    return
end

# A broadcast with the indexing of its arrays prepared, as `Broadcast.preprocess` without its
# copies of the arguments that share memory with the destination: an entry of the destination
# is computed from the entries of its index only, and the destination and the other arrays of
# these operations are the same array or disjoint blocks of rows
_extrude(bc::Base.Broadcast.Broadcasted) = Base.Broadcast.Broadcasted(bc.style, bc.f, map(_extrude, bc.args), bc.axes)
_extrude(x::AbstractArray) = Base.Broadcast.extrude(x)
_extrude(x) = x

@kernel function _masked_assign_kernel!(dest, bc, @Const(flags))
    i, b = @index(Global, NTuple)
    @inbounds if flags[b]
        dest[i, b] = bc[CartesianIndex(i, b)]
    end
end

# The values of the instances of a batch (a `BatchVector`) as a row on the device of `like`, for a
# kernel over the columns: copied again when the values have changed since the last copy.
device_row(v::MadCore.BatchVector{T}, like) where {T} = _device_row(v, similar(like, T, 0, 0))
@noinline function _device_row(v::MadCore.BatchVector{T}, proto::R) where {T, R}
    entry = v.mirror[]
    if entry isa Tuple{Vector{T}, R}
        host, row = entry
        isequal(host, v.values) && return row
        copyto!(host, v.values)
        return copyto!(row, v.values)
    end
    row = copyto!(similar(proto, 1, length(v)), v.values)::R
    v.mirror[] = (copy(v.values), row)
    return row
end
# an argument of a kernel over the columns: a batch as its data, the values of the instances as a row
_device_arg(A::MadCore.BatchMatrix, like) = A.data
_device_arg(v::MadCore.BatchVector, like) = device_row(v, like)
_device_arg(x, like) = x

#=
    Reductions of the columns

`reduce_columns!(like, M, reductions...)`: for the active columns `b` of the mask `M`, each reduction
`(op, init, f, args...)` of the entries of column `b` of the broadcast `f.(args...)`, read on the
host in one copy: entry `(b, k)` of the matrix returned is reduction `k` of column `b`. The
columns are split into chunks of `REDUCE_GROUP * REDUCE_ITEMS` rows: a first kernel reduces each
chunk of each column with a workgroup (strided partial results of its work items, combined in
local memory by halves), a second the chunks of a column in order. The chunks depend on the
number of rows only, so that the result of a column does not depend on the other columns.
=#
const REDUCE_GROUP = 256
const REDUCE_ITEMS = 4
const REDUCE_CHUNK = REDUCE_GROUP * REDUCE_ITEMS

const REDUCE_BUFFERS = Dict{Any, Any}()

# the partial results, the results and their copy on the host, of the types of `proto_vector`
# and `proto_matrix`
function _reduce_buffers(proto_vector::P, proto_matrix::R, ::Type{T}, npartials, B, K) where {P, R, T}
    key = (P, R)
    partials, results, host = get!(() -> (similar(proto_vector, 0), similar(proto_matrix, 0, 0), Matrix{T}(undef, 0, 0)), REDUCE_BUFFERS, key)::Tuple{P, R, Matrix{T}}
    length(partials) < npartials && (partials = similar(proto_vector, npartials))
    size(results) == (B, K) || (results = similar(proto_matrix, B, K); host = Matrix{T}(undef, B, K))
    REDUCE_BUFFERS[key] = (partials, results, host)
    return partials, results, host
end

# the offsets of the workgroups of each reduction: `B` columns of `chunks[k]` chunks each
_offsets(chunks::NTuple{K, Int}, B) where {K} = ntuple(k -> B * _sum_first(chunks, k - 1), Val(K))
_sum_first(chunks, j) = j == 0 ? 0 : chunks[j] + _sum_first(chunks, j - 1)

@noinline function MadCore.reduce_columns!(like::Union{AbstractGPUArray, SubArray{<:Any, <:Any, <:AbstractGPUArray}}, M, reductions::Vararg{Tuple, K}) where {K}
    T = promote_type(map(r -> typeof(r[2]), reductions)...)
    prepared = map(reductions) do (op, init, f, args...)
        mapped = _extrude(Base.Broadcast.instantiate(Base.Broadcast.broadcasted(f, map(a -> _device_arg(a, like), args)...)))
        n = length(axes(mapped)[1])
        (op, convert(T, init), mapped, n, max(1, cld(n, REDUCE_CHUNK)))
    end
    B = length(axes(first(prepared)[3])[2])
    chunks = map(p -> p[5], prepared)
    offsets = _offsets(chunks, B)
    partials, results, host = _reduce_buffers(similar(like, T, 0), similar(like, T, 0, 0), T, sum(chunks) * B, B, K)
    isempty(M) && return host
    flags = device_flags_or_all(M, like, B)
    backend = get_backend(like)
    _reduce_chunks_kernel!(backend, REDUCE_GROUP)(partials, prepared, offsets, flags, B; ndrange = REDUCE_GROUP * sum(chunks) * B)
    _reduce_partials_kernel!(backend)(results, partials, prepared, offsets, flags, B; ndrange = (B, K))
    return copyto!(host, results)
end

# The flags of the mask `M` on the device; all columns for a mask of all columns
device_flags_or_all(M::MadCore.Mask, like, B) = device_flags(M, like)
device_flags_or_all(M, like, B) = _all_flags(similar(like, Bool, 0), B)
@noinline _all_flags(proto::F, B) where {F} = get!(() -> fill!(similar(proto, B), true), DEVICE_MASKS_ALL, (F, B))::F
const DEVICE_MASKS_ALL = Dict{Any, Any}()

# The reduction `k` of the tuple, by recursion over it: its partial result in the work item `t`
# of chunk `c` of column `b`
@inline _chunk_partial(::Tuple{}, k, c, b, t, ::Type{T}) where {T} = zero(T)
@inline function _chunk_partial(prepared::Tuple, k, c, b, t, ::Type{T}) where {T}
    k == 1 || return _chunk_partial(Base.tail(prepared), k - 1, c, b, t, T)
    op, init, mapped, n, _ = first(prepared)
    acc = init
    i = (c - 1) * REDUCE_CHUNK + t
    last_row = min(c * REDUCE_CHUNK, n)
    @inbounds while i <= last_row
        acc = op(acc, mapped[i, b])
        i += REDUCE_GROUP
    end
    return convert(T, acc)
end
@inline _combine(::Tuple{}, k, x, y) = x
@inline _combine(prepared::Tuple, k, x, y) = k == 1 ? first(prepared)[1](x, y) : _combine(Base.tail(prepared), k - 1, x, y)
@inline _chunks(prepared::Tuple, k) = k == 1 ? first(prepared)[5] : _chunks(Base.tail(prepared), k - 1)
@inline _chunks(::Tuple{}, k) = 1
@inline _init(prepared::Tuple, k) = k == 1 ? first(prepared)[2] : _init(Base.tail(prepared), k - 1)
@inline _init(::Tuple{}, k) = 0

@kernel function _reduce_chunks_kernel!(partials, prepared, offsets, @Const(flags), B)
    g = @index(Group, Linear)
    t = @index(Local, Linear)
    # the reduction `k` of the workgroup, its column `b` and chunk `c`
    k = 1
    while k < length(offsets) && g > offsets[k + 1]
        k += 1
    end
    nc = _chunks(prepared, k)
    r = g - offsets[k] - 1
    b = r ÷ nc + 1
    c = r % nc + 1
    shared = @localmem eltype(partials) (REDUCE_GROUP,)
    @inbounds shared[t] = flags[b] ? _chunk_partial(prepared, k, c, b, t, eltype(partials)) : convert(eltype(partials), _init(prepared, k))
    @synchronize
    s = REDUCE_GROUP ÷ 2
    while s > 0
        @inbounds t <= s && (shared[t] = _combine(prepared, k, shared[t], shared[t + s]))
        @synchronize
        s ÷= 2
    end
    @inbounds t == 1 && (partials[g] = shared[1])
end

@kernel function _reduce_partials_kernel!(results, @Const(partials), prepared, offsets, @Const(flags), B)
    b, k = @index(Global, NTuple)
    nc = _chunks(prepared, k)
    first_partial = offsets[k] + (b - 1) * nc
    @inbounds begin
        acc = partials[first_partial + 1]
        for c in 2:nc
            acc = _combine(prepared, k, acc, partials[first_partial + c])
        end
        results[b, k] = acc
    end
end

#=
    The reductions of one instance (colmap!) on the columns of a batch of several instances, each
    with the operations of its GPU method for one instance (IPM/kernels.jl): the reductions of
    its arrays in one call of `reduce_columns!`, the arithmetic of the scalars on the host.
=#
const GPUColumns{T} = MadCore.BatchMatrix{T, <:GPUData{T}}
_value(x, b) = x
_value(v::MadCore.BatchVector, b) = v[b]

function MadCore.colmap!(out::AbstractVector, ::typeof(norm), M, x::GPUColumns{T}, p::Real) where {T}
    R = if p == Inf
        MadCore.reduce_columns!(x.data, M, (max, zero(T), abs, x))
    elseif p == 1
        MadCore.reduce_columns!(x.data, M, (+, zero(T), abs, x))
    else
        p == 2 || return invoke(MadCore.colmap!, Tuple{AbstractVector, Any, Any, Vararg{Any}}, out, norm, M, x, p)
        MadCore.reduce_columns!(x.data, M, (+, zero(T), abs2, x))
    end
    for b in M
        out[b] = p == 2 ? sqrt(R[b, 1]) : R[b, 1]
    end
    return out
end
MadCore.colmap!(out::AbstractVector, ::typeof(norm), M, x::GPUColumns) = MadCore.colmap!(out, norm, M, x, 2)
MadCore.colmap!(out::AbstractVector, ::typeof(MadCore.get_inf_pr), M, c::GPUColumns) = MadCore.colmap!(out, norm, M, c, Inf)
function MadCore.colmap!(out::AbstractVector, ::typeof(dot), M, x::GPUColumns{T}, y::GPUColumns{T}) where {T}
    R = MadCore.reduce_columns!(x.data, M, (+, zero(T), *, x, y))
    for b in M
        out[b] = R[b, 1]
    end
    return out
end

function MadCore.colmap!(out::AbstractVector, ::typeof(MadCore.get_inf_du), M, f::GPUColumns{T}, zl, zu, jacl, sd) where {T}
    R = MadCore.reduce_columns!(f.data, M, (max, zero(T), (f, zl, zu, jacl) -> abs(f - zl + zu + jacl), f, zl, zu, jacl))
    for b in M
        out[b] = R[b, 1] / _value(sd, b)
    end
    return out
end

function MadCore.colmap!(out::AbstractVector, ::typeof(MadCore.get_inf_compl), M, x_lr::GPUColumns{T}, xl_r, zl_r, xu_r, x_ur, zu_r, mu, sc) where {T}
    R = MadCore.reduce_columns!(
        x_lr.data, M,
        (max, zero(T), (x_lr, xl_r, zl_r, mu) -> abs((x_lr - xl_r) * zl_r - mu), x_lr, xl_r, zl_r, mu),
        (max, zero(T), (xu_r, x_ur, zu_r, mu) -> abs((xu_r - x_ur) * zu_r - mu), xu_r, x_ur, zu_r, mu),
    )
    for b in M
        out[b] = max(R[b, 1], R[b, 2]) / _value(sc, b)
    end
    return out
end

function MadCore.colmap!(out::AbstractVector, ::typeof(MadCore.get_min_complementarity), M, x_lr::GPUColumns{T}, xl_r, zl_r, x_ur, xu_r, zu_r) where {T}
    R = MadCore.reduce_columns!(
        x_lr.data, M,
        (min, T(Inf), (x_l, xl, zl) -> (x_l - xl) * zl, x_lr, xl_r, zl_r),
        (min, T(Inf), (x_u, xu, zu) -> (xu - x_u) * zu, x_ur, xu_r, zu_r),
    )
    for b in M
        out[b] = min(R[b, 1], R[b, 2])
    end
    return out
end

function MadCore.colmap!(out::AbstractVector, ::typeof(MadCore.get_average_complementarity), M, x_lr::GPUColumns{T}, xl_r, zl_r, x_ur, xu_r, zu_r) where {T}
    n_lb, n_ub = size(x_lr, 1), size(x_ur, 1)
    if n_lb + n_ub == 0
        foreach(b -> out[b] = zero(T), M)
        return out
    end
    R = MadCore.reduce_columns!(
        x_lr.data, M,
        (+, zero(T), (x_l, xl, zl) -> (x_l - xl) * zl, x_lr, xl_r, zl_r),
        (+, zero(T), (x_u, xu, zu) -> (xu - x_u) * zu, x_ur, xu_r, zu_r),
    )
    for b in M
        out[b] = (R[b, 1] + R[b, 2]) / (n_lb + n_ub)
    end
    return out
end

function MadCore.colmap!(out::AbstractVector, ::typeof(MadCore.get_alpha_max), M, x::GPUColumns{T}, xl, xu, dx, tau) where {T}
    R = MadCore.reduce_columns!(
        x.data, M,
        (min, one(T), (x, xl, dx, tau) -> dx < 0 ? (-x + xl) * tau / dx : T(Inf), x, xl, dx, tau),
        (min, one(T), (x, xu, dx, tau) -> dx > 0 ? (-x + xu) * tau / dx : T(Inf), x, xu, dx, tau),
    )
    for b in M
        out[b] = min(R[b, 1], R[b, 2])
    end
    return out
end

function MadCore.colmap!(out::AbstractVector, ::typeof(MadCore.get_alpha_z), M, zl_r::GPUColumns{T}, zu_r, dzl, dzu, tau) where {T}
    R = MadCore.reduce_columns!(
        zl_r.data, M,
        (min, one(T), (zl_r, dzl, tau) -> dzl < 0 ? (-zl_r) * tau / dzl : T(Inf), zl_r, dzl, tau),
        (min, one(T), (zu_r, dzu, tau) -> dzu < 0 ? (-zu_r) * tau / dzu : T(Inf), zu_r, dzu, tau),
    )
    for b in M
        out[b] = min(R[b, 1], R[b, 2])
    end
    return out
end

function MadCore.colmap!(out::AbstractVector, ::typeof(MadCore.get_sd), M, l::GPUColumns{T}, zl_r, zu_r, s_max) where {T}
    R = MadCore.reduce_columns!(l.data, M, (+, zero(T), abs, l), (+, zero(T), abs, zl_r), (+, zero(T), abs, zu_r))
    n = max(1, size(l, 1) + size(zl_r, 1) + size(zu_r, 1))
    for b in M
        out[b] = max(s_max, (R[b, 1] + R[b, 2] + R[b, 3]) / n) / s_max
    end
    return out
end

function MadCore.colmap!(out::AbstractVector, ::typeof(MadCore.get_sc), M, zl_r::GPUColumns{T}, zu_r, s_max) where {T}
    R = MadCore.reduce_columns!(zl_r.data, M, (+, zero(T), abs, zl_r), (+, zero(T), abs, zu_r))
    n = max(1, size(zl_r, 1) + size(zu_r, 1))
    for b in M
        out[b] = max(s_max, (R[b, 1] + R[b, 2]) / n) / s_max
    end
    return out
end

#=
    The per-column calls (foreach_column) on the columns of a batch of several instances: one
    kernel for the active columns, with the element arithmetic of the call for one instance.
=#
MadCore.foreach_column(::typeof(copyto!), M, dest::GPUColumns, src::GPUColumns) =
    _assign_columns!(M, dest, Base.Broadcast.broadcasted(identity, src))
MadCore.foreach_column(::typeof(fill!), M, dest::GPUColumns, v) = _assign_columns!(M, dest, Base.Broadcast.broadcasted(identity, v))
MadCore.foreach_column(::typeof(LinearAlgebra.axpy!), M, a, x::GPUColumns, y::GPUColumns) =
    _assign_columns!(M, y, Base.Broadcast.broadcasted(muladd, a, x, y))
MadCore.foreach_column(::typeof(MadCore._kaxpy!), M, a, x::GPUColumns, y::GPUColumns) =
    _assign_columns!(M, y, Base.Broadcast.broadcasted(muladd, a, x, y))
MadCore.foreach_column(::typeof(MadCore._kdivcopy!), M, y::GPUColumns, x::GPUColumns, s) =
    _assign_columns!(M, y, Base.Broadcast.broadcasted(/, x, s))

function MadCore.foreach_column(::typeof(MadCore.adjust_boundary!), M, x_lr::GPUColumns{T}, xl_r, x_ur, xu_r, mu) where {T}
    c2 = eps(T)^T(3 / 4)
    _assign_columns!(M, xl_r, Base.Broadcast.broadcasted((x_lr, xl_r, mu) -> (x_lr - xl_r < eps(T) * mu) ? (xl_r - c2 * max(1, abs(x_lr))) : xl_r, x_lr, xl_r, mu))
    _assign_columns!(M, xu_r, Base.Broadcast.broadcasted((xu_r, x_ur, mu) -> (xu_r - x_ur < eps(T) * mu) ? (xu_r + c2 * max(1, abs(x_ur))) : xu_r, xu_r, x_ur, mu))
    return
end
MadCore.foreach_column(::typeof(MadCore.reset_bound_dual!), M, z::GPUColumns, x::GPUColumns, mu, kappa_sigma) =
    _assign_columns!(M, z, Base.Broadcast.broadcasted((z, x, mu) -> max(min(z, (kappa_sigma * mu) / x), (mu / kappa_sigma) / x), z, x, mu))
MadCore.foreach_column(::typeof(MadCore.reset_bound_dual!), M, z::GPUColumns, x1::GPUColumns, x2::GPUColumns, mu, kappa_sigma) =
    _assign_columns!(M, z, Base.Broadcast.broadcasted((z, x1, x2, mu) -> max(min(z, (kappa_sigma * mu) / (x1 - x2)), (mu / kappa_sigma) / (x1 - x2)), z, x1, x2, mu))

# GMRES (LinearSolvers/gmres.jl)
MadCore.colmap!(out::AbstractVector, ::typeof(MadCore._kdot), M, x::GPUColumns, y::GPUColumns) = MadCore.colmap!(out, dot, M, x, y)
MadCore.colmap!(out::AbstractVector, ::typeof(MadCore._knorm), M, x::GPUColumns) = MadCore.colmap!(out, norm, M, x, 2)

# The right-hand side of the complementarity rows (IPM/kernels.jl)
function MadCore.foreach_column(::typeof(MadCore._set_compl_rhs!), M, pzl::GPUColumns, pzu::GPUColumns, xl_r, x_lr, zl_r, xu_r, x_ur, zu_r, mu)
    _assign_columns!(M, pzl, Base.Broadcast.broadcasted((l, x, z, mu) -> (l - x) * z + mu, xl_r, x_lr, zl_r, mu))
    _assign_columns!(M, pzu, Base.Broadcast.broadcasted((u, x, z, mu) -> (u - x) * z - mu, xu_r, x_ur, zu_r, mu))
    return
end
function MadCore.foreach_column(::typeof(MadCore.dual_inf_perturbation!), M, px::GPUColumns, ind_llb, ind_uub, mu, kappa_d)
    p_llb, p_uub = MadCore._rows(px.data, ind_llb), MadCore._rows(px.data, ind_uub)
    _assign_columns!(M, p_llb, Base.Broadcast.broadcasted((p, mu) -> p - mu * kappa_d, p_llb, mu))
    _assign_columns!(M, p_uub, Base.Broadcast.broadcasted((p, mu) -> p + mu * kappa_d, p_uub, mu))
    return
end
