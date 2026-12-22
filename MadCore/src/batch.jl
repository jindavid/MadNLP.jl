#=
    Batches

A batch holds B instances of one problem structure; a single solve is a batch of one. An array
with one column per instance is a `BatchMatrix`, and a KKT vector of a batch has `BatchMatrix`
blocks; a value per instance (a number, a flag, a small object) is an entry of a `BatchVector`.
Three kinds of operations run on a batch:
- broadcasts over its arrays, on all columns or, with `@masked`, on the columns of a mask;
- per-column reductions, `colmap!(out, f, M, args...)`, whose `f` is the function of one instance;
- per-column calls, `foreach_column(f!, M, args...)`: BLAS-1, sparse products, linear solvers.
The column of an array is an object of the type a single solve uses, so the per-column methods
call the functions of one instance on the objects of one instance: a batch of one runs the
operations of a single solve.
=#

"""
    BatchMatrix{T, D, C} <: AbstractMatrix{T}

An `n × B` array with one column per instance of a batch. Its columns are vectors of the type a
single solve uses that share its memory: [`column`](@ref)`(A, b)`. With `B = 1`, the array
holds that vector itself (`A.data`, and `A.cols` is `nothing`); with `B > 1`, it holds the
`n × B` matrix and its cached columns (`A.cols`). A broadcast runs on `A.data`, so on a batch of
one it is the broadcast of a single solve, on the same vectors.
"""
struct BatchMatrix{T, D <: AbstractVecOrMat{T}, C} <: AbstractMatrix{T}
    data::D
    cols::C
end

BatchMatrix(v::AbstractVector) = BatchMatrix(v, nothing)
BatchMatrix(A::AbstractMatrix) = BatchMatrix(A, [_column_object(A, b) for b in axes(A, 2)])

# A column of a matrix as a vector sharing its memory: a `Vector` for a column of a CPU array.
_column_object(A::AbstractMatrix, b) = view(A, :, b)
_column_object(A::StridedMatrix{T}, b) where {T} =
    stride(A, 1) == 1 ? unsafe_wrap(Vector{T}, pointer(view(A, :, b)), size(A, 1)) : view(A, :, b)

const BatchOfOne{T, D <: AbstractVector{T}} = BatchMatrix{T, D, Nothing}

Base.size(A::BatchMatrix) = (size(A.data, 1), nbatch(A))
Base.IndexStyle(::Type{<:BatchMatrix{T, D}}) where {T, D} = IndexStyle(D)
Base.@propagate_inbounds Base.getindex(A::BatchMatrix, i::Int) = A.data[i]
Base.@propagate_inbounds Base.getindex(A::BatchMatrix, i::Int, j::Int) = A.data[i, j]
Base.@propagate_inbounds Base.setindex!(A::BatchMatrix, v, i::Int) = (A.data[i] = v; A)
Base.@propagate_inbounds Base.setindex!(A::BatchMatrix, v, i::Int, j::Int) = (A.data[i, j] = v; A)
Base.dataids(A::BatchMatrix) = Base.dataids(A.data)

# Whole-array operations run on the data.
Base.fill!(A::BatchMatrix, x) = (fill!(A.data, x); A)
Base.copyto!(dest::BatchMatrix, src::BatchMatrix) = (copyto!(dest.data, src.data); dest)
Base.copyto!(dest::BatchMatrix, src::AbstractArray) = (copyto!(dest.data, src); dest)
Base.copyto!(dest::AbstractArray, src::BatchMatrix) = copyto!(dest, src.data)

Base.Broadcast.broadcastable(A::BatchMatrix) = A.data
@inline Base.Broadcast.materialize!(dest::BatchMatrix, bc::Base.Broadcast.Broadcasted) =
    (Base.Broadcast.materialize!(dest.data, bc); dest)

# Rows of a batch: `view(A, rows, :)` and `_madnlp_unsafe_wrap(A, n, shift)` are the batches of
# those rows of the columns. On a batch of one, `view(A, rows)` is the view of the vector, as in
# a single solve.
Base.view(A::BatchOfOne, rows::Union{AbstractVector, Colon}) = view(A.data, rows)
Base.view(A::BatchOfOne, rows::Union{AbstractVector, Colon}, ::Colon) = BatchMatrix(view(A.data, rows))
Base.view(A::BatchMatrix, rows::Union{AbstractVector, Colon}, ::Colon) =
    BatchMatrix(_rows(A.data, rows), [_column_rows(c, rows) for c in A.cols])

# The rows `rows` of all columns of the matrix `A`, as a view of `A`, and of a column `c`. (The
# GPU extension makes them a `SubArray` of the matrix whatever the rows, as on the CPU, and skips
# the bounds check of the index arrays of the solver.)
_rows(A::AbstractMatrix, rows) = view(A, rows, :)
_column_rows(c::AbstractVector, rows) = view(c, rows)
_madnlp_unsafe_wrap(A::BatchOfOne, n, shift = 1) = BatchMatrix(_madnlp_unsafe_wrap(A.data, n, shift))

"""
    similar_batch(A::BatchMatrix, n)

A new batch of as many instances as `A`, with columns of length `n` of the type of `A`'s columns.
"""
similar_batch(A::BatchOfOne, n::Integer) = batch(similar(A.data, n))
similar_batch(A::BatchMatrix, n::Integer) = BatchMatrix(similar(A.data, n, nbatch(A)))

"""
    BatchVector{T} <: AbstractVector{T}

A value per instance of a batch: entry `b` belongs to instance `b`, and `column(v, b)` is
`v[b]`, so that [`colmap!`](@ref) and [`foreach_column`](@ref) pass each instance its own value.
The numbers of a batch solver (its barrier parameter, step lengths, measures), its flags and
its small objects of one instance (filters, counters) are batch vectors; a batch of one has
vectors of length one.
"""
struct BatchVector{T} <: AbstractVector{T}
    values::Vector{T}
    mirror::Base.RefValue{Any} # the values as a row on a device, for the GPU kernels over a batch
end
BatchVector(values::Vector{T}) where {T} = BatchVector{T}(values)
BatchVector{T}(values::AbstractVector) where {T} = BatchVector{T}(values, Ref{Any}(nothing))
BatchVector{T}(B::Integer) where {T} = BatchVector(Vector{T}(undef, B))

Base.size(v::BatchVector) = size(v.values)
Base.IndexStyle(::Type{<:BatchVector}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(v::BatchVector, b::Int) = v.values[b]
Base.@propagate_inbounds Base.setindex!(v::BatchVector, x, b::Int) = (v.values[b] = x; v)
Base.dataids(v::BatchVector) = Base.dataids(v.values)

"""
    nbatch(x)

The number of columns (instances) of the batch `x`; 1 for an object that is not a batch.
"""
nbatch(x) = 1
nbatch(A::BatchOfOne) = 1
nbatch(A::BatchMatrix) = size(A.data, 2)
nbatch(v::BatchVector) = length(v.values)

"""
    column(x, b)

The object of column `b` of the batch `x`, of the type a single solve uses and sharing its
memory: for a `BatchMatrix` a vector, for a KKT vector a KKT vector; for a `BatchVector` the
value of instance `b`. An object that is not a batch is shared by all columns: `column(x, b) === x`.
"""
column(x, b) = x
column(A::BatchOfOne, b) = A.data
column(A::BatchMatrix, b) = A.cols[b]
column(v::BatchVector, b) = v.values[b]

"""
    batch(x)

The batch of one instance whose column is `x`, sharing its memory: `column(batch(x), 1) === x`.
"""
batch(v::AbstractVector) = BatchMatrix(v)

"""
    batch(x, B)

A batch of `B` instances of `x`, each with the values of `x`: a batch of one is `batch(x)`.
"""
batch(v::AbstractVector, B::Integer) = B == 1 ? batch(v) : BatchMatrix(repeat(v, 1, B))

"""
    allcolumns(x)

The mask of all columns of the batch `x`.
"""
allcolumns(x) = Base.OneTo(nbatch(x))

"""
    Mask(B::Integer)
    Mask(flags::AbstractVector{Bool})

A set of columns `b` of a batch of `B` columns: the active columns of an operation. Iterating
over a mask gives its columns in increasing order. `Base.OneTo(B)` ([`allcolumns`](@ref)) is
the mask of all `B` columns.

A mask is changed in place, without allocation: [`drop!`](@ref) removes a column, also while a
loop iterates over the mask (the loop then skips it), `filter!` removes the columns without a
property, and [`mask!`](@ref), `copy!`, `empty!` and `push!` (in increasing order) build it anew.
The loops of a batch solver run over masks that shrink as instances finish: `while any(M)`.

The mask of a batch of one, a `Mask{true}`, holds column 1 or no column: a loop over it runs
once, for column 1, or not at all, and is compiled as the code of that column.
"""
mutable struct Mask{One}
    const flags::Vector{Bool}
    const active::Vector{Int} # the columns of the mask and the columns dropped since it was built
    count::Int
    version::Int # changes with the columns, for the copy of `flags` that a GPU kernel reads
end
Mask(B::Integer) = Mask{B == 1}(fill(false, B), sizehint!(Int[], B), 0, 0)
function Mask(flags::AbstractVector{Bool})
    M = Mask(length(flags))
    for b in eachindex(flags)
        flags[b] && push!(M, b)
    end
    return M
end
@inline function Base.iterate(M::Mask, i::Int = 1)
    active, flags = M.active, M.flags
    @inbounds while i <= length(active)
        b = active[i]
        flags[b] && return (b, i + 1)
        i += 1
    end
    return nothing
end
@inline Base.iterate(M::Mask{true}, i::Int = 1) = i == 1 && M.count == 1 ? (1, 2) : nothing
Base.length(M::Mask) = M.count
Base.eltype(::Type{<:Mask}) = Int
Base.in(b::Integer, M::Mask) = M.flags[b]
Base.any(M::Mask) = M.count > 0
Base.isempty(M::Mask) = M.count == 0

"Remove every column from the mask `M`."
function Base.empty!(M::Mask)
    for b in M.active
        M.flags[b] = false
    end
    empty!(M.active)
    M.count = 0
    M.version += 1
    return M
end

"Add the column `b` to the mask `M` being built: after `empty!`, in increasing order."
function Base.push!(M::Mask, b::Integer)
    isempty(M.active) || last(M.active) < b || throw(ArgumentError("columns are added to a mask in increasing order"))
    M.flags[b] = true
    push!(M.active, b)
    M.count += 1
    M.version += 1
    return M
end

# The mask of a batch of one keeps its flag and its count; its loops read the count.
function Base.empty!(M::Mask{true})
    M.flags[1] = false
    M.count = 0
    return M
end
function Base.push!(M::Mask{true}, b::Integer)
    M.count == 0 || throw(ArgumentError("columns are added to a mask in increasing order"))
    M.flags[b] = true
    M.count = 1
    return M
end

"""
    drop!(M::Mask, b)

Remove the column `b` from the mask `M`. A loop over `M` in progress skips it.
"""
function drop!(M::Mask, b::Integer)
    if M.flags[b]
        M.flags[b] = false
        M.count -= 1
        M.version += 1
    end
    return M
end

"The mask `M` with the columns of the mask `N`."
function Base.copy!(M::Mask, N)
    empty!(M)
    for b in N
        push!(M, b)
    end
    return M
end

"""
    mask!(f, M::Mask, N)

The mask `M` with the columns `b` of the mask `N` with `f(b)`.
"""
@inline function mask!(f::F, M::Mask, N) where {F}
    empty!(M)
    for b in N
        f(b) && push!(M, b)
    end
    return M
end

"Remove from the mask `M` the columns `b` without `f(b)`."
@inline function Base.filter!(f::F, M::Mask) where {F}
    for b in M
        f(b) || drop!(M, b)
    end
    return M
end

"Whether the mask `M` has all columns of its batch active."
all_active(M::Mask) = M.count == length(M.flags)
all_active(::Base.OneTo) = true

"""
    colmap!(out, f, M, args...)

For each column `b` of the mask `M`, `out[b] = f(column(args[1], b), column(args[2], b), ...)`;
the other entries of `out` are left as they are. `f` is the function of one instance, on the
objects of one instance, so `out[b]` is the value of a single solve, bit for bit. (A batch of
several instances on a GPU computes the reductions of `f` for all columns in one kernel instead:
[`column_reductions`](@ref).)
"""
@inline colmap!(out::AbstractVector, f::F, M, args::Vararg{Any, N}) where {F, N} =
    _colmap!(column_reductions(f, args...), out, f, M, args...)
@inline function _colmap!(::Nothing, out::AbstractVector, f::F, M, args::Vararg{Any, N}) where {F, N}
    for b in M
        out[b] = f(map(a -> column(a, b), args)...)
    end
    return out
end

"""
    colmaps!(M, (out₁, f₁, args₁...), (out₂, f₂, args₂...), ...)

`colmap!(outₖ, fₖ, M, argsₖ...)` for k = 1, 2, ..., in this order: the reductions of a stage on
the columns of one mask. A batch of several instances on a GPU computes them in one kernel and
reads them in one copy, so the arguments of `fₖ` on the device must not depend on an earlier
`outⱼ`; `fₖ` may use the value `outⱼ[b]` on the host, after its reductions.
"""
@inline colmaps!(M, maps::Vararg{Tuple, K}) where {K} = _colmaps!(map(_column_reductions, maps), M, maps)
@inline function _colmaps!(specs, M, maps::Tuple)
    map(m -> colmap!(m[1], m[2], M, Base.tail(Base.tail(m))...), maps)
    return
end
# the reductions of the map `(out, f, args...)`
_column_reductions(m::Tuple) = column_reductions(m[2], Base.tail(Base.tail(m))...)

"""
    colmaps_chain!(M, maps₁, maps₂)

`colmaps!(M, maps₁...)`, then `colmaps!(M, maps₂...)`, whose arguments may hold the values `out`
of the maps of `maps₁` (tuples of `(out, f, args...)`). A batch of several instances on a GPU keeps
the values of `maps₁` on the device for the kernel of `maps₂`, and reads the results of both in one
copy.
"""
@inline colmaps_chain!(M, maps₁::Tuple, maps₂::Tuple) =
    _colmaps_chain!(map(_column_reductions, maps₁), map(_column_reductions, maps₂), M, maps₁, maps₂)
@inline function _colmaps_chain!(specs₁, specs₂, M, maps₁, maps₂)
    _colmaps!(specs₁, M, maps₁)
    _colmaps!(specs₂, M, maps₂)
    return
end

"""
    column_reductions(f, args...)

The reductions over the columns that give `colmap!(out, f, M, args...)` on a batch whose columns a
kernel reduces together (a batch of several instances on a GPU), or `nothing`: then `colmap!`
calls `f` column by column.
"""
column_reductions(f, args...) = nothing

"""
    ColumnReductions(like, reductions, finish)

The reductions over the columns of a `colmap!` on a batch whose data is on the device of the
array `like` (a `BatchMatrix`: its data): the tuple `reductions` of `(op, init, f, args...)`, as
[`reduce_columns!`](@ref) takes them, and the function `finish(r, b)` that gives the value of
column `b` from the tuple `r` of its results.
"""
struct ColumnReductions{L, R <: Tuple, F}
    like::L
    reductions::R
    finish::F
end
ColumnReductions(x::BatchMatrix, reductions::Tuple, finish) = ColumnReductions(x.data, reductions, finish)

_colmap!(spec::ColumnReductions, out::AbstractVector, f, M, args...) = (_reduce_together!(M, ((spec, out),)); out)
_colmaps!(specs::Tuple{Vararg{ColumnReductions}}, M, maps::Tuple) = _reduce_together!(M, map((spec, m) -> (spec, m[1]), specs, maps))

# The reductions of the pairs `(spec, out)` in one call of `reduce_columns!`, then the values of
# each pair, in their order
function _reduce_together!(M, pairs)
    isempty(M) && return
    R = reduce_columns!(first(first(pairs)).like, M, _all_reductions(pairs)...)
    _finish!(pairs, R, M, 0)
    return
end
_all_reductions(pairs::Tuple) = (first(pairs)[1].reductions..., _all_reductions(Base.tail(pairs))...)
_all_reductions(::Tuple{}) = ()
function _finish!(pairs::Tuple, R, M, offset)
    spec, out = first(pairs)
    K = length(spec.reductions)
    for b in M
        out[b] = spec.finish(ntuple(k -> R[b, offset + k], Val(K)), b)
    end
    return _finish!(Base.tail(pairs), R, M, offset + K)
end
_finish!(::Tuple{}, R, M, offset) = nothing

"""
    reduce_columns!(like, M, reductions...)

For each active column `b` of the mask `M` and each reduction `(op, init, f, args...)`, the
reduction by `op` from `init` of column `b` of the broadcast `f.(args...)`, whose arguments are
batches, values per instance (`BatchVector`) and shared values: entry `(b, k)` of the matrix
returned for reduction `k`. A batch of several instances on a GPU (`like` an array of the
device) computes them in one kernel for all columns and reads them in one copy; the methods of
`colmap!` for such batches are built on it.
"""
function reduce_columns! end

"""
    foreach_column(f!, M, args...)

Call `f!(column(args[1], b), column(args[2], b), ...)` for each column `b` of the mask `M`:
the per-column BLAS-1, sparse and linear-solver calls.
"""
@inline function foreach_column(f!::F, M, args::Vararg{Any, N}) where {F, N}
    for b in M
        f!(map(a -> column(a, b), args)...)
    end
    return
end

# The `Broadcasted` of a dotted expression (`f.(args...)`, `a .+ b`), its dotted arguments
# included, with the batches among its arguments kept as batches (`broadcasted` would take
# their data), so that it can be split into columns.
_lazy_broadcast(ex) = ex
function _lazy_broadcast(ex::Expr)
    if ex.head === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple)
        return :(Base.Broadcast.Broadcasted($(ex.args[1]), ($(map(_lazy_broadcast, ex.args[2].args)...),)))
    elseif ex.head === :call && ex.args[1] isa Symbol && (s = string(ex.args[1]); length(s) > 1 && first(s) == '.')
        return :(Base.Broadcast.Broadcasted($(Symbol(s[2:end])), ($(map(_lazy_broadcast, ex.args[2:end])...),)))
    end
    return ex
end
function _lazy_assignment_rhs(ex)
    bc = _lazy_broadcast(ex)
    return bc === ex ? :(Base.Broadcast.Broadcasted(identity, ($ex,))) : bc
end

# The pairs (destination, `Broadcasted`) of the assignments `dest .= ex` and `dest .op= ex`
function _masked_assignments(ex)
    stmts = Meta.isexpr(ex, :block) ? filter(s -> !(s isa LineNumberNode), ex.args) : [ex]
    return map(stmts) do s
        Meta.isexpr(s, :(.=)) && return (s.args[1], _lazy_assignment_rhs(s.args[2]))
        op = s isa Expr ? string(s.head) : ""
        if length(op) > 2 && startswith(op, '.') && endswith(op, '=')
            return (s.args[1], :(Base.Broadcast.Broadcasted($(Symbol(op[2:(end - 1)])), ($(s.args[1]), $(_lazy_broadcast(s.args[2]))))))
        end
        throw(ArgumentError("@masked takes broadcast assignments `dest .= ex`, not $s"))
    end
end

"""
    @masked M dest .= ex
    @masked M begin
        dest₁ .= ex₁
        dest₂ .+= ex₂
    end

The broadcast assignments on the columns of the mask `M` only. With all columns active, the
broadcasts themselves; with none, nothing. Otherwise each assignment runs on the columns of the
active instances, column by column: an inactive column is neither read nor written.
"""
macro masked(M, ex)
    m = gensym(:mask)
    partial = [:($masked_broadcast!($m, $(esc(d)), $(esc(bc)))) for (d, bc) in _masked_assignments(ex)]
    return quote
        $m = $(esc(M))
        if $all_active($m)
            $(esc(ex))
        elseif !$isempty($m)
            $(partial...)
        end
        nothing
    end
end

# The assignment `dest .= bc` on the active columns of `M`, column by column. A mask of a batch of
# one holds its column or none, so that `@masked` runs the broadcast itself or nothing, and this
# code is not compiled for a batch of one (its type gives `nbatch`).
@noinline function masked_broadcast!(M, dest, bc::Base.Broadcast.Broadcasted)
    nbatch(dest) == 1 && throw(ArgumentError("a mask of a batch of one holds its column or none"))
    for b in M
        Base.Broadcast.materialize!(column(dest, b), _column_broadcast(bc, b))
    end
    return dest
end
_column_broadcast(bc::Base.Broadcast.Broadcasted, b) =
    Base.Broadcast.broadcasted(bc.f, map(a -> _column_broadcast(a, b), bc.args)...)
_column_broadcast(x, b) = column(x, b)

"""
    masked_broadcasts!(M, ((dest₁, bc₁), (dest₂, bc₂), ...))

The assignments `destₖ .= bcₖ` (`bcₖ` a `Broadcasted`) on the columns of the mask `M` of a
batch of several instances, of which no assignment reads an array that another one writes. A
batch on a GPU runs them in one kernel.
"""
function masked_broadcasts!(M, assignments::Tuple)
    foreach(((dest, bc),) -> masked_broadcast!(M, dest, bc), assignments)
    return
end

"""
    BatchCSC(A, nzval)

The sparse matrices of the instances of a batch, of one sparsity pattern: that of the CSC matrix
`A`, with the values of instance `b` in column `b` of the matrix `nzval` (`nonzeros`). A linear
solver that factorizes the matrices of a batch together is built on it.
"""
struct BatchCSC{T, MT <: AbstractSparseMatrix{T}, VM <: AbstractMatrix{T}}
    pattern::MT
    nzval::VM
end
Base.size(A::BatchCSC) = size(A.pattern)
Base.size(A::BatchCSC, i) = size(A.pattern, i)
Base.eltype(::BatchCSC{T}) where {T} = T
Base.copy(A::BatchCSC) = BatchCSC(A.pattern, copy(A.nzval))
SparseArrays.nnz(A::BatchCSC) = nnz(A.pattern)
SparseArrays.nonzeros(A::BatchCSC) = A.nzval
SparseArrays.getcolptr(A::BatchCSC) = getcolptr(A.pattern)
SparseArrays.rowvals(A::BatchCSC) = rowvals(A.pattern)
nbatch(A::BatchCSC) = size(A.nzval, 2)
device_array(A::BatchCSC, v::Vector) = device_array(A.pattern, v)
