# The operations of a batch (src/batch.jl) on GPU arrays: one kernel for the columns of a mask. The
# columns of the mask and the values of the instances enter the kernel as rows on the device, copied
# when they have changed. Each `Mask` and `BatchVector` keeps its own row, and a mask the work
# arrays of the kernels over its columns: solvers that run at the same time share none.

# The data of a batch on a GPU: a matrix, or the view of some of its rows. (Signatures with
# GPUArrays' `AnyGPUMatrix`, a union over all wrappers of arrays, make the method lookups of
# the batch operations slow to infer.)
const GPUData{T} = Union{AbstractGPUMatrix{T}, SubArray{T, 2, <:AbstractGPUArray{T}}}
const GPUBatch{T} = MadCore.BatchMatrix{T, <:GPUData{T}}
# The arrays of the KKT systems: the vectors of one instance, or those of a batch
const GPUValues{T} = Union{AbstractGPUVector{T}, GPUBatch{T}}
# The columns that a kernel reduces: those of a batch of any size, and the vector of one instance
const GPUColumns{T} = Union{GPUBatch{T}, MadCore.BatchMatrix{T, <:AbstractGPUVectorOrSubVector{T}}, AbstractGPUVectorOrSubVector{T}}
MadCore.owned_column(A::GPUBatch, b) = column(A, b)
_data_of(A::MadCore.BatchMatrix) = A.data
_data_of(A) = A

@noinline function MadCore.masked_broadcast!(M, dest::Union{GPUBatch, GPUData}, bc::MadCore.LazyBroadcast)
    D = _data_of(dest)
    isempty(D) && return
    data = _device_arg(bc, D)
    data = data isa Base.Broadcast.Broadcasted ? data : Base.Broadcast.broadcasted(identity, data)
    style = Base.Broadcast.combine_styles(D, data)
    prepared = _extrude(Base.Broadcast.instantiate(Base.Broadcast.Broadcasted(style, data.f, data.args, axes(D))))
    _masked_assign_kernel!(get_backend(D))(D, prepared, device_columns(M, D); ndrange = (size(D, 1), length(M)))
    return
end

# `Broadcast.preprocess` without its copies of the arguments that share memory with the destination:
# in these operations, an argument is the destination itself or a disjoint block of rows
_extrude(bc::Base.Broadcast.Broadcasted) = Base.Broadcast.Broadcasted(bc.style, bc.f, map(_extrude, bc.args), bc.axes)
_extrude(x::AbstractArray) = Base.Broadcast.extrude(x)
_extrude(x) = x

@kernel function _masked_assign_kernel!(dest, bc, @Const(columns))
    i, c = @index(Global, NTuple)
    @inbounds let b = columns[c]
        dest[i, b] = bc[CartesianIndex(i, b)]
    end
end

# The values of the instances as a row on the device of `like`. The row is kept untyped; `proto`, an empty
# array of its type, makes the type known where it is read.
device_row(v::MadCore.BatchVector{T}, like) where {T} = _device_row(v, similar(like, T, 0, 0))
@noinline function _device_row(v::MadCore.BatchVector{T}, proto::R) where {T, R}
    entry = v.mirror[]
    if entry isa Tuple{Vector{T}, R}
        host, row = entry
        _same_values(host, v.values) && return row
        copyto!(host, v.values)
        return copyto!(row, v.values)
    end
    row = copyto!(similar(proto, 1, length(v)), v.values)::R
    v.mirror[] = (copy(v.values), row)
    return row
end
# (without an early exit, so that the loop takes vector instructions)
function _same_values(a, b)
    same = true
    @inbounds @simd for i in eachindex(a, b)
        same &= a[i] === b[i]
    end
    return same
end
# The columns of the mask `M`, which is not empty, for a kernel over `length(M)` columns, which finds the
# column of its index `c` as `b = columns[c]`: a row on the device, or for a mask of all columns an
# object that says so
struct AllColumns end
@inline Base.getindex(::AllColumns, c) = c
function device_columns(M::MadCore.Mask, like)
    for (c, b) in enumerate(M)
        M.columns[c] = b
    end
    return device_row(M.columns, like)
end
device_columns(M::Union{MadCore.Mask{true}, Base.OneTo}, like) = AllColumns()

# The work array `name` of the mask `M`, of the type of `proto` and of the size `dims`, or longer in the
# last dimension. (A `Base.OneTo`, which a solver uses for its setup only, keeps none.)
@noinline function work_array(M::MadCore.Mask, name::Symbol, proto::A, dims::Integer...) where {A}
    a = get(M.buffers, name, nothing)
    a isa A && Base.front(size(a)) == Base.front(dims) && last(size(a)) >= last(dims) && return a
    return (M.buffers[name] = similar(proto, dims))::A
end
work_array(M::Base.OneTo, name::Symbol, proto, dims::Integer...) = similar(proto, dims)

# An argument of a kernel over the columns: a batch as its data, the values of the instances as a
# row, or as the number of one instance, whose data is a vector; an expression with these arguments
_device_arg(A::MadCore.BatchMatrix, like) = A.data
_device_arg(v::MadCore.BatchVector, like) = device_row(v, like)
_device_arg(v::MadCore.BatchVector, like::AbstractVector) = v[1]
_device_arg(bc::MadCore.LazyBroadcast, like) = Base.Broadcast.broadcasted(bc.f, map(a -> _device_arg(a, like), bc.args)...)
_device_arg(x, like) = x

#=
    Reductions of the columns

A kernel reduces the columns in chunks of `REDUCE_GROUP * REDUCE_ITEMS` rows, each chunk in a
workgroup: strided partial results of its work items, combined by halves in local memory. The host
reads the results of the chunks in one copy and combines those of a column in order. The chunks
depend on the number of rows only, so that a column has the same result in any batch.
=#
const REDUCE_GROUP = 256
const REDUCE_ITEMS = 4
const REDUCE_CHUNK = REDUCE_GROUP * REDUCE_ITEMS

# The offsets of the workgroups of each reduction: `B` columns of `chunks[k]` chunks each
_offsets(chunks::NTuple{K, Int}, B) where {K} = ntuple(k -> B * _sum_first(chunks, k - 1), Val(K))
_sum_first(chunks, j) = j == 0 ? 0 : chunks[j] + _sum_first(chunks, j - 1)

@noinline function MadCore.reduce_columns!(like::Union{AbstractGPUArray, SubArray{<:Any, <:Any, <:AbstractGPUArray}}, M, reductions::Vararg{Tuple, K}) where {K}
    T = promote_type(map(r -> typeof(r[2]), reductions)...)
    prepared = map(reductions) do (op, init, f, args...)
        mapped = _extrude(Base.Broadcast.instantiate(Base.Broadcast.broadcasted(f, map(a -> _device_arg(a, like), args)...)))
        n = length(axes(mapped)[1])
        (op, convert(T, init), mapped, n, max(1, cld(n, REDUCE_CHUNK)))
    end
    B = size(like, 2)
    chunks = map(p -> p[5], prepared)
    offsets = _offsets(chunks, length(M))
    npartials = sum(chunks) * length(M)
    host = Matrix{T}(undef, B, K)
    isempty(M) && return host
    # the partial results on the device and on the host
    partials = work_array(M, :partials, similar(like, T, 0), sum(chunks) * B)
    host_partials = work_array(M, :host_partials, T[], sum(chunks) * B)
    _reduce_chunks_kernel!(get_backend(like), REDUCE_GROUP)(partials, prepared, offsets, device_columns(M, like); ndrange = REDUCE_GROUP * npartials)
    copyto!(host_partials, 1, partials, 1, npartials)
    for k in 1:K, (i, b) in enumerate(M)
        nc, first_partial = chunks[k], offsets[k] + (i - 1) * chunks[k]
        acc = host_partials[first_partial + 1]
        for c in 2:nc
            acc = _combine(prepared, k, acc, host_partials[first_partial + c])
        end
        host[b, k] = acc
    end
    return host
end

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

@kernel function _reduce_chunks_kernel!(partials, prepared, offsets, @Const(columns))
    g = @index(Group, Linear)
    t = @index(Local, Linear)
    # the reduction `k` of the workgroup, its column `b` and chunk `c`
    k = 1
    while k < length(offsets) && g > offsets[k + 1]
        k += 1
    end
    nc = _chunks(prepared, k)
    r = g - offsets[k] - 1
    b = @inbounds columns[r ÷ nc + 1]
    c = r % nc + 1
    shared = @localmem eltype(partials) (REDUCE_GROUP,)
    @inbounds shared[t] = _chunk_partial(prepared, k, c, b, t, eltype(partials))
    @synchronize
    s = REDUCE_GROUP ÷ 2
    while s > 0
        @inbounds t <= s && (shared[t] = _combine(prepared, k, shared[t], shared[t + s]))
        @synchronize
        s ÷= 2
    end
    @inbounds t == 1 && (partials[g] = shared[1])
end

# The BLAS-1 calls on the vectors of several instances, each in one kernel
foreach_column(::typeof(copyto!), M, dest::GPUBatch, src::GPUBatch) = @masked M dest .= src
foreach_column(::typeof(fill!), M, dest::GPUBatch, v) = @masked M dest .= v
foreach_column(::Union{typeof(LinearAlgebra.axpy!), typeof(MadCore._kaxpy!)}, M, a, x::GPUBatch, y::GPUBatch) = @masked M y .= muladd.(a, x, y)
