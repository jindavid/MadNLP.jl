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

# A column of a GPU matrix as a vector of the type of a single solve: GPUArrays makes the
# contiguous view an array of the type of the matrix, which shares its memory.
MadCore._column_object(A::AbstractGPUMatrix, b) = view(A, :, b)

# Rows of a GPU matrix as a `SubArray`, as on the CPU: GPUArrays makes a view of contiguous
# memory (all rows) an array of the type of the matrix, which would give the batches of the
# blocks of a KKT vector different types.
MadCore._rows(A::AbstractGPUMatrix, rows::AbstractUnitRange) = SubArray(A, (rows, Base.Slice(axes(A, 2))))
# The indices `rows .+ shift`, computed where they are read: the rows `rows` of a view of rows of a
# matrix, in the matrix, without an array of the indices for each such view
struct ShiftedRows{V <: AbstractVector{<:Integer}} <: AbstractVector{Int}
    rows::V
    shift::Int
end
Base.size(r::ShiftedRows) = size(r.rows)
Base.IndexStyle(::Type{<:ShiftedRows}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(r::ShiftedRows, i::Int) = Int(r.rows[i]) + r.shift
Adapt.adapt_structure(to, r::ShiftedRows) = ShiftedRows(Adapt.adapt(to, r.rows), r.shift)
# Some rows of rows of a GPU matrix: the view of the matrix with the composed row indices (a view
# of the view would compose them on the host)
MadCore._rows(A::SubArray{T, 2, <:AbstractGPUMatrix, <:Tuple{AbstractUnitRange, Base.Slice}}, rows::AbstractUnitRange) where {T} =
    MadCore._rows(parent(A), parentindices(A)[1][rows])
MadCore._rows(A::SubArray{T, 2, <:AbstractGPUMatrix, <:Tuple{AbstractUnitRange, Base.Slice}}, rows::AbstractVector{<:Integer}) where {T} =
    MadCore._rows(parent(A), ShiftedRows(rows, first(parentindices(A)[1]) - 1))
# Rows of a GPU matrix, or of a column, given by an index array of the solver, which is in bounds
# by construction: the bounds check of an index array on the device would cost a kernel and a
# copy to the host at each view. (The rows of a matrix have the type of the rows of a view of
# rows, a `ShiftedRows`.)
MadCore._rows(A::AbstractGPUMatrix, rows::AbstractGPUVector{<:Integer}) = MadCore._rows(A, ShiftedRows(rows, 0))
MadCore._rows(A::AbstractGPUMatrix, rows::ShiftedRows) = @inbounds view(A, rows, :)
MadCore._column_rows(c::AbstractVector, rows::AbstractGPUVector{<:Integer}) = @inbounds view(c, rows)
