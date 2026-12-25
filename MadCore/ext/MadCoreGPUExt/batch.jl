# The operations of a batch (src/batch.jl) on GPU arrays: one kernel for the columns of a mask. The
# columns of the mask and the values of the instances enter the kernel as rows on the device, copied
# when they have changed. Each `Mask` and `BatchVector` keeps its own row, so that solvers that run at
# the same time share none.

# The data of a batch on a GPU: a matrix, or the view of some of its rows. (Signatures with
# GPUArrays' `AnyGPUMatrix`, a union over all wrappers of arrays, make the method lookups of
# the batch operations slow to infer.)
const GPUData{T} = Union{AbstractGPUMatrix{T}, SubArray{T, 2, <:AbstractGPUArray{T}}}
const GPUBatch{T} = MadCore.BatchMatrix{T, <:GPUData{T}}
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

# An argument of a kernel over the columns: a batch as its data, the values of the instances as a
# row; an expression with these arguments
_device_arg(A::MadCore.BatchMatrix, like) = A.data
_device_arg(v::MadCore.BatchVector, like) = device_row(v, like)
_device_arg(bc::MadCore.LazyBroadcast, like) = Base.Broadcast.broadcasted(bc.f, map(a -> _device_arg(a, like), bc.args)...)
_device_arg(x, like) = x

# The BLAS-1 calls on the vectors of several instances, each in one kernel
foreach_column(::typeof(copyto!), M, dest::GPUBatch, src::GPUBatch) = @masked M dest .= src
foreach_column(::typeof(fill!), M, dest::GPUBatch, v) = @masked M dest .= v
foreach_column(::Union{typeof(LinearAlgebra.axpy!), typeof(MadCore._kaxpy!)}, M, a, x::GPUBatch, y::GPUBatch) = @masked M y .= muladd.(a, x, y)
