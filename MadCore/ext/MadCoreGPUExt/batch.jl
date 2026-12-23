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

# The assignments of `masked_broadcasts!` in one kernel over the rows of the longest destination:
# a work item assigns entry (i, b) of each destination with an entry i
@noinline function MadCore.masked_broadcasts!(M, assignments::Tuple{Tuple{G, Any}, Vararg{Tuple}}) where {G <: GPUBatch}
    like = _data_of(first(first(assignments)))
    prepared = map(assignments) do (dest, bc)
        D = _data_of(dest)
        data = _device_bc(bc, D)
        style = Base.Broadcast.combine_styles(D, data)
        (D, _extrude(Base.Broadcast.instantiate(Base.Broadcast.Broadcasted(style, data.f, data.args, axes(D)))))
    end
    rows = maximum(p -> size(p[1], 1), prepared)
    (rows == 0 || isempty(M)) && return
    _masked_assigns_kernel!(get_backend(like))(prepared, device_flags_or_all(M, like, size(like, 2)); ndrange = (rows, size(like, 2)))
    return
end
@kernel function _masked_assigns_kernel!(prepared, @Const(flags))
    i, b = @index(Global, NTuple)
    @inbounds if flags[b]
        _assign_entries!(prepared, i, b)
    end
end
@inline _assign_entries!(::Tuple{}, i, b) = nothing
@inline function _assign_entries!(prepared::Tuple, i, b)
    dest, bc = first(prepared)
    @inbounds i <= size(dest, 1) && (dest[i, b] = bc[CartesianIndex(i, b)])
    return _assign_entries!(Base.tail(prepared), i, b)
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
columns are split into chunks of `REDUCE_GROUP * REDUCE_ITEMS` rows: a kernel reduces each chunk
of each column with a workgroup (strided partial results of its work items, combined in local
memory by halves), and the host combines the chunks of a column in order, after one copy of the
partial results (a few per column). The chunks depend on the number of rows only, so that the
result of a column does not depend on the other columns.
=#
const REDUCE_GROUP = 256
const REDUCE_ITEMS = 4
const REDUCE_CHUNK = REDUCE_GROUP * REDUCE_ITEMS

const REDUCE_BUFFERS = Dict{Any, Any}()

# the partial results on the device (of the type of `proto`) and on the host, and the results
function _reduce_buffers(proto::P, ::Type{T}, npartials, B, K) where {P, T}
    partials, host_partials, host = get!(() -> (similar(proto, 0), T[], Matrix{T}(undef, 0, 0)), REDUCE_BUFFERS, P)::Tuple{P, Vector{T}, Matrix{T}}
    length(partials) < npartials && (partials = similar(proto, npartials); host_partials = Vector{T}(undef, npartials))
    size(host) == (B, K) || (host = Matrix{T}(undef, B, K))
    REDUCE_BUFFERS[P] = (partials, host_partials, host)
    return partials, host_partials, host
end

# the offsets of the workgroups of each reduction: `B` columns of `chunks[k]` chunks each
_offsets(chunks::NTuple{K, Int}, B) where {K} = ntuple(k -> B * _sum_first(chunks, k - 1), Val(K))
_sum_first(chunks, j) = j == 0 ? 0 : chunks[j] + _sum_first(chunks, j - 1)

@noinline function MadCore.reduce_columns!(like::Union{AbstractGPUArray, SubArray{<:Any, <:Any, <:AbstractGPUArray}}, M, reductions::Vararg{Tuple, K}) where {K}
    T = promote_type(map(r -> typeof(r[2]), reductions)...)
    prepared, B, chunks, offsets, npartials = _prepare_reductions(like, T, reductions)
    partials, host_partials, host = _reduce_buffers(similar(like, T, 0), T, npartials, B, K)
    isempty(M) && return host
    flags = device_flags_or_all(M, like, B)
    _reduce_chunks_kernel!(get_backend(like), REDUCE_GROUP)(partials, prepared, offsets, flags, B, 0; ndrange = REDUCE_GROUP * npartials)
    copyto!(host_partials, 1, partials, 1, npartials)
    _combine_partials!(host, host_partials, prepared, chunks, offsets, B, 0, 0)
    return host
end

# The reductions with their arrays on the device of `like`, the number of columns, the chunks of a
# column of each reduction, the offsets of the workgroups of each reduction, and their number
function _prepare_reductions(like, ::Type{T}, reductions) where {T}
    prepared = map(reductions) do (op, init, f, args...)
        mapped = _extrude(Base.Broadcast.instantiate(Base.Broadcast.broadcasted(f, map(a -> _device_arg(a, like), args)...)))
        n = length(axes(mapped)[1])
        (op, convert(T, init), mapped, n, max(1, cld(n, REDUCE_CHUNK)))
    end
    B = length(axes(first(prepared)[3])[2])
    chunks = map(p -> p[5], prepared)
    offsets = _offsets(chunks, B)
    return prepared, B, chunks, offsets, sum(chunks) * B
end

# host[b, first_result + k] = reduction `k` of column `b`, from its partial results in
# `host_partials`, after position `base`, combined in the order of the chunks
function _combine_partials!(host, host_partials, prepared::NTuple{K, Any}, chunks, offsets, B, base, first_result) where {K}
    for k in 1:K, b in 1:B
        nc, first_partial = chunks[k], base + offsets[k] + (b - 1) * chunks[k]
        acc = host_partials[first_partial + 1]
        for c in 2:nc
            acc = _combine(prepared, k, acc, host_partials[first_partial + c])
        end
        host[b, first_result + k] = acc
    end
    return host
end

# The flags of the mask `M` on the device; for a mask of all columns, the flags of all columns,
# which are copied to the device once
device_flags_or_all(M::MadCore.Mask, like, B) = MadCore.all_active(M) ? device_flags_or_all(nothing, like, B) : device_flags(M, like)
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

@kernel function _reduce_chunks_kernel!(partials, prepared, offsets, @Const(flags), B, base)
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
    @inbounds t == 1 && (partials[base + g] = shared[1])
end

#=
    The reductions of one instance (colmap!) on the columns of a batch of several instances, each
    with the operations of its GPU method for one instance (IPM/kernels.jl): the reductions of
    its arrays over the columns (`column_reductions`), computed together with those of the other
    `colmap!`s of a `colmaps!` in one call of `reduce_columns!`, and the arithmetic of the scalars
    on the host (`finish`).
=#
const GPUColumns{T} = MadCore.BatchMatrix{T, <:GPUData{T}}
_value(x, b) = x
_value(v::MadCore.BatchVector, b) = v[b]
const ColumnReductions = MadCore.ColumnReductions

# colmaps_chain!: the values of the maps of `maps₁` on the device, written by a kernel over the
# columns into the device rows of their `out` (whose finish uses no value of the host), for the
# kernel of `maps₂`; the partial results of both read in one copy. The host gives the values of
# `maps₁` the same arithmetic, and then marks the device rows as holding them.
function MadCore._colmaps_chain!(specs₁::Tuple{Vararg{ColumnReductions}}, specs₂::Tuple{Vararg{ColumnReductions}}, M, maps₁, maps₂)
    finishes = map(spec -> spec.finish, specs₁)
    isbits(finishes) || return invoke(MadCore._colmaps_chain!, Tuple{Any, Any, Any, Any, Any}, specs₁, specs₂, M, maps₁, maps₂)
    isempty(M) && return
    like = first(specs₁).like
    pairs₁, pairs₂ = map((spec, m) -> (spec, m[1]), specs₁, maps₁), map((spec, m) -> (spec, m[1]), specs₂, maps₂)
    reductions₁, reductions₂ = MadCore._all_reductions(pairs₁), MadCore._all_reductions(pairs₂)
    T = promote_type(map(r -> typeof(r[2]), (reductions₁..., reductions₂...))...)
    # the device rows of the values of maps₁, holding the values of the host
    rows = map(m -> device_row(m[1], like), maps₁)
    prepared₁, B, chunks₁, offsets₁, n₁ = _prepare_reductions(like, T, reductions₁)
    prepared₂, _, chunks₂, offsets₂, n₂ = _prepare_reductions(like, T, reductions₂)
    partials, host_partials, host = _reduce_buffers(similar(like, T, 0), T, n₁ + n₂, B, length(reductions₁) + length(reductions₂))
    flags = device_flags_or_all(M, like, B)
    backend = get_backend(like)
    _reduce_chunks_kernel!(backend, REDUCE_GROUP)(partials, prepared₁, offsets₁, flags, B, 0; ndrange = REDUCE_GROUP * n₁)
    counts = map(spec -> Val(length(spec.reductions)), specs₁)
    _finish_kernel!(backend)(rows, partials, prepared₁, offsets₁, finishes, counts, flags; ndrange = B)
    _reduce_chunks_kernel!(backend, REDUCE_GROUP)(partials, prepared₂, offsets₂, flags, B, n₁; ndrange = REDUCE_GROUP * n₂)
    copyto!(host_partials, 1, partials, 1, n₁ + n₂)
    _combine_partials!(host, host_partials, prepared₁, chunks₁, offsets₁, B, 0, 0)
    _combine_partials!(host, host_partials, prepared₂, chunks₂, offsets₂, B, n₁, length(reductions₁))
    MadCore._finish!(pairs₁, host, M, 0)
    foreach(m -> _mark_device_row!(m[1], M), maps₁)
    MadCore._finish!(pairs₂, host, M, length(reductions₁))
    return
end

# rows[j][1, b] = the value of map `j` of column `b`, from the partial results of its reductions
@kernel function _finish_kernel!(rows, @Const(partials), prepared, offsets, finishes, counts, @Const(flags))
    b = @index(Global, Linear)
    @inbounds if flags[b]
        _finish_maps!(rows, partials, prepared, offsets, finishes, counts, b, 0)
    end
end
@inline _finish_maps!(::Tuple{}, partials, prepared, offsets, finishes, counts, b, k0) = nothing
@inline function _finish_maps!(rows::Tuple, partials, prepared, offsets, finishes, counts::Tuple{Val{K}, Vararg}, b, k0) where {K}
    r = ntuple(k -> _combined(partials, prepared, offsets, k0 + k, b), Val(K))
    @inbounds first(rows)[1, b] = first(finishes)(r, b)
    return _finish_maps!(Base.tail(rows), partials, prepared, offsets, Base.tail(finishes), Base.tail(counts), b, k0 + K)
end
# reduction `k` of column `b` from its partial results, combined in the order of the chunks
@inline function _combined(partials, prepared, offsets, k, b)
    nc = _chunks(prepared, k)
    first_partial = offsets[k] + (b - 1) * nc
    @inbounds acc = partials[first_partial + 1]
    for c in 2:nc
        @inbounds acc = _combine(prepared, k, acc, partials[first_partial + c])
    end
    return acc
end
# The device row of the values `v` holds those of the host for the columns of `M`.
function _mark_device_row!(v::MadCore.BatchVector, M)
    host, _ = v.mirror[]
    for b in M
        host[b] = v.values[b]
    end
    return
end

# The p-norms of the columns for p = 1, 2, Inf
struct _NormOp
    inf::Bool
end
(op::_NormOp)(a, b) = op.inf ? max(a, b) : a + b
struct _NormMap
    square::Bool
end
(f::_NormMap)(x) = f.square ? abs2(x) : abs(x)
function MadCore.column_reductions(::typeof(norm), x::GPUColumns{T}, p::Real) where {T}
    (p == Inf || p == 1 || p == 2) || throw(ArgumentError("the $p-norm of the columns of a batch on a GPU"))
    square = p == 2
    return ColumnReductions(x, ((_NormOp(p == Inf), zero(T), _NormMap(square), x),), (r, b) -> square ? sqrt(r[1]) : r[1])
end
MadCore.column_reductions(::typeof(norm), x::GPUColumns) = MadCore.column_reductions(norm, x, 2)
MadCore.column_reductions(::typeof(MadCore.get_inf_pr), c::GPUColumns) = MadCore.column_reductions(norm, c, Inf)
MadCore.column_reductions(::typeof(dot), x::GPUColumns{T}, y::GPUColumns{T}) where {T} =
    ColumnReductions(x, ((+, zero(T), *, x, y),), (r, b) -> r[1])

MadCore.column_reductions(::typeof(MadCore.get_inf_du), f::GPUColumns{T}, zl, zu, jacl, sd) where {T} = ColumnReductions(
    f, ((max, zero(T), (f, zl, zu, jacl) -> abs(f - zl + zu + jacl), f, zl, zu, jacl),), (r, b) -> r[1] / _value(sd, b),
)

MadCore.column_reductions(::typeof(MadCore.get_inf_compl), x_lr::GPUColumns{T}, xl_r, zl_r, xu_r, x_ur, zu_r, mu, sc) where {T} = ColumnReductions(
    x_lr,
    (
        (max, zero(T), (x_lr, xl_r, zl_r, mu) -> abs((x_lr - xl_r) * zl_r - mu), x_lr, xl_r, zl_r, mu),
        (max, zero(T), (xu_r, x_ur, zu_r, mu) -> abs((xu_r - x_ur) * zu_r - mu), xu_r, x_ur, zu_r, mu),
    ),
    (r, b) -> max(r[1], r[2]) / _value(sc, b),
)

MadCore.column_reductions(::typeof(MadCore.get_min_complementarity), x_lr::GPUColumns{T}, xl_r, zl_r, x_ur, xu_r, zu_r) where {T} = ColumnReductions(
    x_lr,
    (
        (min, T(Inf), (x_l, xl, zl) -> (x_l - xl) * zl, x_lr, xl_r, zl_r),
        (min, T(Inf), (x_u, xu, zu) -> (xu - x_u) * zu, x_ur, xu_r, zu_r),
    ),
    (r, b) -> min(r[1], r[2]),
)

function MadCore.column_reductions(::typeof(MadCore.get_average_complementarity), x_lr::GPUColumns{T}, xl_r, zl_r, x_ur, xu_r, zu_r) where {T}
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

MadCore.column_reductions(::typeof(MadCore.get_alpha_max), x::GPUColumns{T}, xl, xu, dx, tau) where {T} = ColumnReductions(
    x,
    (
        (min, one(T), (x, xl, dx, tau) -> dx < 0 ? (-x + xl) * tau / dx : T(Inf), x, xl, dx, tau),
        (min, one(T), (x, xu, dx, tau) -> dx > 0 ? (-x + xu) * tau / dx : T(Inf), x, xu, dx, tau),
    ),
    (r, b) -> min(r[1], r[2]),
)

MadCore.column_reductions(::typeof(MadCore.get_alpha_z), zl_r::GPUColumns{T}, zu_r, dzl, dzu, tau) where {T} = ColumnReductions(
    zl_r,
    (
        (min, one(T), (zl_r, dzl, tau) -> dzl < 0 ? (-zl_r) * tau / dzl : T(Inf), zl_r, dzl, tau),
        (min, one(T), (zu_r, dzu, tau) -> dzu < 0 ? (-zu_r) * tau / dzu : T(Inf), zu_r, dzu, tau),
    ),
    (r, b) -> min(r[1], r[2]),
)

function MadCore.column_reductions(::typeof(MadCore.get_sd), l::GPUColumns{T}, zl_r, zu_r, s_max) where {T}
    n = max(1, size(l, 1) + size(zl_r, 1) + size(zu_r, 1))
    return ColumnReductions(
        l, ((+, zero(T), abs, l), (+, zero(T), abs, zl_r), (+, zero(T), abs, zu_r)), (r, b) -> max(s_max, (r[1] + r[2] + r[3]) / n) / s_max,
    )
end

function MadCore.column_reductions(::typeof(MadCore.get_sc), zl_r::GPUColumns{T}, zu_r, s_max) where {T}
    n = max(1, size(zl_r, 1) + size(zu_r, 1))
    return ColumnReductions(zl_r, ((+, zero(T), abs, zl_r), (+, zero(T), abs, zu_r)), (r, b) -> max(s_max, (r[1] + r[2]) / n) / s_max)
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
# x ← x + w and w ← b in one kernel: each entry of `w` is read, then assigned
MadCore.foreach_column(::typeof(MadCore._add_and_reset!), M, x::GPUColumns{T}, w::GPUColumns{T}, b::GPUColumns{T}) where {T} =
    MadCore.masked_broadcasts!(M, ((x, Base.Broadcast.broadcasted(muladd, one(T), w, x)), (w, Base.Broadcast.broadcasted(identity, b))))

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

#=
    GMRES (LinearSolvers/gmres.jl)

The modified Gram–Schmidt process of a step runs on the device: each inner product hᵢₖ = vᵢᵀq of
the runs is reduced by chunks of rows (`_column_partials_kernel!`, at most `MGS_CHUNKS` chunks per
column, so that the update q ← q - hᵢₖvᵢ, in `_mgs_update_kernel!`, adds the partial results of
its column in order), and the host reads the partial results of all inner products and of ‖q‖²
of the step in one copy, and adds them in the same order.
=#
MadCore.column_reductions(::typeof(MadCore._kdot), x::GPUColumns, y::GPUColumns) = MadCore.column_reductions(dot, x, y)
MadCore.column_reductions(::typeof(MadCore._knorm), x::GPUColumns) = MadCore.column_reductions(norm, x, 2)

const MGS_GROUP = 256
const MGS_CHUNKS = 8
const MGS_BUFFERS = Dict{Any, Any}()

# the partial results of `slots` reductions of `B` columns on the device (of the type of `proto`)
# and on the host
function _mgs_buffers(proto::P, ::Type{T}, nc, B, slots) where {P, T}
    D, H = get!(() -> (similar(proto, 0, 0, 0), Array{T, 3}(undef, 0, 0, 0)), MGS_BUFFERS, P)::Tuple{P, Array{T, 3}}
    same = size(D, 1) == nc && size(D, 2) == B
    if !same || size(D, 3) < slots
        # room for more steps of the same batch; a batch of another shape starts over
        D = similar(proto, nc, B, same ? max(slots, 2 * size(D, 3)) : slots)
        H = Array{T, 3}(undef, size(D))
        MGS_BUFFERS[P] = (D, H)
    end
    return D, H
end

# partials[c, b, slot] = Σ u[i, b] v[i, b] over the rows i of chunk c of column b (`len` rows)
@kernel function _column_partials_kernel!(partials, slot, @Const(u), @Const(v), @Const(flags), nc, len)
    g = @index(Group, Linear)
    t = @index(Local, Linear)
    c = (g - 1) % nc + 1
    b = (g - 1) ÷ nc + 1
    shared = @localmem eltype(partials) (MGS_GROUP,)
    acc = zero(eltype(partials))
    @inbounds if flags[b]
        i = (c - 1) * len + t
        last_row = min(c * len, size(u, 1))
        while i <= last_row
            acc += u[i, b] * v[i, b]
            i += MGS_GROUP
        end
    end
    @inbounds shared[t] = acc
    @synchronize
    s = MGS_GROUP ÷ 2
    while s > 0
        @inbounds t <= s && (shared[t] += shared[t + s])
        @synchronize
        s ÷= 2
    end
    @inbounds t == 1 && (partials[c, b, slot] = shared[1])
end

# q ← q - hv for the active columns, h the sum of the partial results of the column, in order
@kernel function _mgs_update_kernel!(q, @Const(v), @Const(partials), slot, @Const(flags))
    i, b = @index(Global, NTuple)
    @inbounds if flags[b]
        h = partials[1, b, slot]
        for c in 2:size(partials, 1)
            h += partials[c, b, slot]
        end
        q[i, b] = muladd(-h, v[i, b], q[i, b])
    end
end

function MadCore._orthogonalize!(h, runs, running, V, q::GPUColumns{T}, k) where {T}
    Q = q.data
    n, B = size(Q)
    nc = clamp(cld(n, 4 * MGS_GROUP), 1, MGS_CHUNKS)
    len = cld(n, nc)
    D, H = _mgs_buffers(similar(Q, T, 0, 0, 0), T, nc, B, k + 1)
    flags = device_flags_or_all(running, Q, B)
    backend = get_backend(Q)
    for i in 1:k
        Vi = V[i].data
        _column_partials_kernel!(backend, MGS_GROUP)(D, i, Vi, Q, flags, nc, len; ndrange = MGS_GROUP * nc * B)
        _mgs_update_kernel!(backend)(Q, Vi, D, i, flags; ndrange = (n, B))
    end
    _column_partials_kernel!(backend, MGS_GROUP)(D, k + 1, Q, Q, flags, nc, len; ndrange = MGS_GROUP * nc * B)
    copyto!(H, 1, D, 1, nc * B * (k + 1))
    nr = (k * (k - 1)) ÷ 2
    for b in running
        for i in 1:k
            r = H[1, b, i]
            for c in 2:nc
                r += H[c, b, i]
            end
            runs[b].R[nr + i] = r
        end
        s = H[1, b, k + 1]
        for c in 2:nc
            s += H[c, b, k + 1]
        end
        h[b] = sqrt(s)
    end
    return h
end

# p ← p + Σᵢ yᵢuᵢ: the coefficients of all terms copied to the device at once, with the number of
# terms of each run in the last row (a column of a run without the term i is left as it is)
@kernel function _combination_kernel!(p, @Const(u), @Const(Y), i, @Const(flags))
    r, b = @index(Global, NTuple)
    @inbounds if flags[b] && i <= Y[end, b]
        p[r, b] = muladd(Y[i, b], u[r, b], p[r, b])
    end
end
function MadCore._add_combination!(p::GPUColumns{T}, U, runs, started, k, h, terms) where {T}
    P = p.data
    n, B = size(P)
    Y, Yh = _combination_buffers(similar(P, T, 0, 0), T, k + 1, B)
    for b in 1:B
        steps = b in started ? runs[b].steps : 0
        for i in 1:k
            Yh[i, b] = i <= steps ? runs[b].z[i] : zero(T)
        end
        Yh[k + 1, b] = steps
    end
    copyto!(Y, Yh)
    flags = device_flags_or_all(started, P, B)
    for i in 1:k
        _combination_kernel!(get_backend(P))(P, MadCore._values(U[i]).data, Y, i, flags; ndrange = (n, B))
    end
    return p
end
const COMBINATION_BUFFERS = Dict{Any, Any}()
function _combination_buffers(proto::P, ::Type{T}, m, B) where {P, T}
    Y, Yh = get!(() -> (similar(proto, 0, 0), Matrix{T}(undef, 0, 0)), COMBINATION_BUFFERS, P)::Tuple{P, Matrix{T}}
    if size(Y) != (m, B)
        Y, Yh = similar(proto, m, B), Matrix{T}(undef, m, B)
        COMBINATION_BUFFERS[P] = (Y, Yh)
    end
    return Y, Yh
end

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

# whether the entries of each column are finite (is_valid of each instance)
MadCore.column_reductions(::typeof(MadCore.is_valid), x::GPUColumns{T}) where {T} =
    ColumnReductions(x, ((max, zero(T), x -> isfinite(x) ? zero(T) : one(T), x),), (r, b) -> iszero(r[1]))

#=
    The initialization and the scaling of the instances of a model of the batch API on a GPU
    (Callbacks/batch.jl): the steps of one instance (initialize_point!, initialize_slacks!,
    apply_scaling!) on the columns of all instances of the mask at once, from the data of the
    batch model, instead of column by column.
=#
const GPUPrimalBatch{T} = MadCore.PrimalVector{T, <:GPUColumns{T}}
_bc(f, args...) = Base.Broadcast.broadcasted(f, args...)
# the rows of the variables seen by the solver, of an n_full × B array of the batch model
_free_rows(E, A) = E.free === nothing ? A : MadCore._rows(A, E.free.variables)
_equality_rhs(::MadCore.EnforceEquality, l, u) = (l == u) * l
_equality_rhs(::MadCore.RelaxEquality, l, u) = zero(l)
function _initial_bounds!(M, l, u, tol)
    tol > 0 || return
    _assign_columns!(M, l, _bc((x, tol) -> isfinite(x) ? x - max(one(x), abs(x)) * tol : x, l, tol))
    _assign_columns!(M, u, _bc((x, tol) -> isfinite(x) ? x + max(one(x), abs(x)) * tol : x, u, tol))
    return
end
_initialize_variables!(M, x, l, u, bound_push, bound_fac) =
    _assign_columns!(M, x, _bc((x, l, u, p, f) -> MadCore.initialize_variable(x, l, u, p, f), x, l, u, bound_push, bound_fac))

function MadCore.initialize!(
        cb::MadCore.BatchCallback{T, VT, FH, CB, <:MadCore.BatchEvaluation}, x::GPUPrimalBatch{T}, xl, xu, y, rhs, ind_ineq, M;
        tol, bound_push, bound_fac,
    ) where {T, VT, FH, CB}
    E, meta = cb.evaluation, cb.evaluation.nlp.meta
    # initialize_point!
    x0, lvar, uvar = MadCore.variable(x), MadCore.variable(xl), MadCore.variable(xu)
    _assign_columns!(M, x0, _bc(identity, _free_rows(E, meta.x0)))
    _assign_columns!(M, y, _bc(identity, meta.y0))
    _assign_columns!(M, lvar, _bc(identity, _free_rows(E, meta.lvar)))
    _assign_columns!(M, uvar, _bc(identity, _free_rows(E, meta.uvar)))
    _initial_bounds!(M, lvar, uvar, tol)
    _initialize_variables!(M, x0, lvar, uvar, bound_push, bound_fac)
    # the constraints at the starting points
    NLPModels.cons!(E.nlp, MadCore._full_point(E, cb, x0), E.con_buffer.data)
    E.con_buffer .*= E.con_scale
    # initialize_slacks!
    s, sl, su = MadCore.slack(x), MadCore.slack(xl), MadCore.slack(xu)
    _assign_columns!(M, sl, _bc(identity, MadCore._rows(meta.lcon, ind_ineq)))
    _assign_columns!(M, su, _bc(identity, MadCore._rows(meta.ucon, ind_ineq)))
    handler = cb.equality_handler
    _assign_columns!(M, rhs, _bc((l, u) -> _equality_rhs(handler, l, u), meta.lcon, meta.ucon))
    _assign_columns!(M, s, _bc(identity, MadCore._rows(E.con_buffer.data, ind_ineq)))
    _initial_bounds!(M, sl, su, tol)
    _initialize_variables!(M, s, sl, su, bound_push, bound_fac)
    return
end

function MadCore.set_scaling!(
        cb::MadCore.BatchCallback{T, VT, FH, CB, <:MadCore.BatchEvaluation}, x::GPUPrimalBatch{T}, xl, xu, y, rhs, ind_ineq,
        max_gradient, M,
    ) where {T, VT, FH, CB}
    E = cb.evaluation
    X = MadCore._full_point(E, cb, MadCore.variable(x))
    NLPModels.jac_coord!(E.nlp, X, E.jac_buffer.data)
    NLPModels.grad!(E.nlp, X, (E.g_full === nothing ? E.grad_buffer : E.g_full).data)
    # the Jacobians and the gradients of the variables seen by the solver
    J = E.free === nothing ? E.jac_buffer.data : MadCore._rows(E.jac_buffer.data, E.free.ind_jac)
    E.free === nothing || _assign_columns!(M, E.grad_buffer, _bc(identity, E.free.g))
    # apply_scaling!: the scaling of the rows of the Jacobian, of its nonzeros and of the objective
    con_scale, jac_scale = E.con_scale, E.jac_scale
    _assign_columns!(M, con_scale, _bc(identity, one(T)))
    _batch_row_max!(con_scale.data, cb.jac_I, J, M)
    _assign_columns!(M, con_scale, _bc((c, g) -> min(one(T), g / c), con_scale, max_gradient))
    _assign_columns!(M, jac_scale, _bc(identity, MadCore._rows(con_scale.data, cb.jac_I)))
    norms = MadCore.colmap!(Vector{T}(undef, MadCore.nbatch(cb)), norm, M, E.grad_buffer, Inf)
    for b in M
        MadCore.column(cb, b).obj_scale[] = min(one(T), max_gradient / norms[b])
    end
    copyto!(E.obj_scale.data, [MadCore.column(cb, b).obj_scale[] for b in 1:MadCore.nbatch(cb)])
    # the scaling of the multipliers, the right-hand side and the slacks
    cs = MadCore._rows(con_scale.data, ind_ineq)
    _assign_columns!(M, y, _bc(/, y, con_scale))
    _assign_columns!(M, rhs, _bc(*, rhs, con_scale))
    _assign_columns!(M, MadCore.slack(x), _bc(*, MadCore.slack(x), cs))
    _assign_columns!(M, MadCore.slack(xl), _bc(MadCore._scale_bound, MadCore.slack(xl), cs))
    _assign_columns!(M, MadCore.slack(xu), _bc(MadCore._scale_bound, MadCore.slack(xu), cs))
    return
end

# `C[row, b] = max(C[row, b], abs(V[k, b]))` over the nonzeros `k` of each row (`rows[k] = row`),
# for the columns `b` of the mask `M`: update_con_scale_sparse! of each instance
function _batch_row_max!(C, rows, V, M)
    isempty(rows) && return
    inds = map((i, k) -> (i, k), rows, Adapt.adapt(get_backend(rows), collect(1:length(rows))))
    MadCore._sort_tuples!(inds)
    ptr = MadCore.getptr(inds; by = ((x1, x2), (y1, y2)) -> x1 != y1)
    length(ptr) > 1 && _batch_row_max_kernel!(get_backend(C))(C, ptr, inds, V, _flags_of(M, C); ndrange = (length(ptr) - 1, size(C, 2)))
    return
end
_flags_of(M, C) = device_flags_or_all(M, C, size(C, 2))
@kernel function _batch_row_max_kernel!(C, @Const(ptr), @Const(inds), @Const(V), @Const(flags))
    index, b = @index(Global, NTuple)
    @inbounds if flags[b]
        for k in ptr[index]:(ptr[index + 1] - 1)
            row, i = inds[k]
            C[row, b] = max(C[row, b], abs(V[i, b]))
        end
    end
end
