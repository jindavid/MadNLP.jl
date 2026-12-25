# GPU sparse CSC to dense matrix (uses _csc_to_dense_kernel! from kernels_sparse.jl).
function MadCore.copy_to_dense!(y::AbstractGPUMatrix{T}, x::AbstractGPUSparseMatrixCSC{T}) where {T}
    n = size(y, 2)
    fill!(y, zero(T))
    backend = get_backend(y)
    _csc_to_dense_kernel!(backend)(y, getcolptr(x), rowvals(x), nonzeros(x), ndrange = n)
    return y
end

# Workaround for broken norm() on views of GPU arrays.
# See: https://github.com/JuliaGPU/CUDA.jl/issues/2811
#      https://github.com/JuliaGPU/AMDGPU.jl/issues/607
if VERSION > v"1.11"
    _my1norm(x) = mapreduce(abs, +, x)
    function MadCore.get_sd(l::AbstractGPUVector{T}, zl_r, zu_r, s_max) where {T}
        return max(
            s_max,
            (_my1norm(l) + _my1norm(zl_r) + _my1norm(zu_r)) / max(1, (length(l) + length(zl_r) + length(zu_r))),
        ) / s_max
    end
    function MadCore.get_sc(zl_r::SubArray{T, 1, VT}, zu_r, s_max) where {T, VT <: AbstractGPUVector{T}}
        return max(
            s_max,
            (_my1norm(zl_r) + _my1norm(zu_r)) / max(1, length(zl_r) + length(zu_r)),
        ) / s_max
    end
end

# A batch of GPU arrays enters a kernel as its data, on the backend of its data.
Adapt.adapt_structure(to, A::MadCore.BatchMatrix) = Adapt.adapt(to, A.data)
KernelAbstractions.get_backend(A::MadCore.BatchMatrix) = get_backend(A.data)

# (a view of a column is an array of the type of the matrix)
MadCore._column_object(A::AbstractGPUMatrix, b) = view(A, :, b)

# Rows of a GPU matrix as a `SubArray` whatever the rows: GPUArrays makes a view of all rows an array,
# which would give the blocks of a KKT vector different types.
MadCore._rows(A::AbstractGPUMatrix, rows::AbstractUnitRange) = SubArray(A, (rows, Base.Slice(axes(A, 2))))
# The indices `rows .+ shift`, computed where they are read: rows of a view of rows, in its matrix
struct ShiftedRows{V <: AbstractVector{<:Integer}} <: AbstractVector{Int}
    rows::V
    shift::Int
end
Base.size(r::ShiftedRows) = size(r.rows)
Base.IndexStyle(::Type{<:ShiftedRows}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(r::ShiftedRows, i::Int) = Int(r.rows[i]) + r.shift
Adapt.adapt_structure(to, r::ShiftedRows) = ShiftedRows(Adapt.adapt(to, r.rows), r.shift)
MadCore._rows(A::SubArray{T, 2, <:AbstractGPUMatrix, <:Tuple{AbstractUnitRange, Base.Slice}}, rows::AbstractUnitRange) where {T} =
    MadCore._rows(parent(A), parentindices(A)[1][rows])
MadCore._rows(A::SubArray{T, 2, <:AbstractGPUMatrix, <:Tuple{AbstractUnitRange, Base.Slice}}, rows::AbstractVector{<:Integer}) where {T} =
    MadCore._rows(parent(A), ShiftedRows(rows, first(parentindices(A)[1]) - 1))
# Rows given by an index array of the solver, which is in bounds: its check would cost a kernel and a
# copy to the host at each view
MadCore._rows(A::AbstractGPUMatrix, rows::AbstractGPUVector{<:Integer}) = MadCore._rows(A, ShiftedRows(rows, 0))
MadCore._rows(A::AbstractGPUMatrix, rows::ShiftedRows) = @inbounds view(A, rows, :)
MadCore._rows(c::AbstractVector, rows::AbstractGPUVector{<:Integer}) = @inbounds view(c, rows)
# (a column of these rows, as the rows of the column)
MadCore._column_broadcast(A::SubArray{T, 2, <:AbstractGPUMatrix, <:Tuple{ShiftedRows, Base.Slice}}, b) where {T} =
    @inbounds view(view(parent(A), :, b), parentindices(A)[1])
