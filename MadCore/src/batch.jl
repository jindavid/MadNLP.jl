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
    BatchMatrix(view(A.data, rows, :), [view(c, rows) for c in A.cols])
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
end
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
    allcolumns(x)

The mask of all columns of the batch `x`.
"""
allcolumns(x) = Base.OneTo(nbatch(x))

"""
    Mask(flags::AbstractVector{Bool})

The columns `b` of a batch with `flags[b]`, the active columns of an operation. Iterating over
a mask gives the active columns in increasing order. `Base.OneTo(B)` ([`allcolumns`](@ref)) is
the mask of all `B` columns.
"""
struct Mask
    flags::Vector{Bool}
    active::Vector{Int}
end
Mask(flags::AbstractVector{Bool}) = Mask(collect(flags), findall(flags))
Base.iterate(M::Mask, state...) = iterate(M.active, state...)
Base.length(M::Mask) = length(M.active)
Base.eltype(::Type{Mask}) = Int

"Whether the mask `M` has all columns of its batch active."
all_active(M::Mask) = length(M.active) == length(M.flags)
all_active(::Base.OneTo) = true

"""
    colmap!(out, f, M, args...)

For each column `b` of the mask `M`, `out[b] = f(column(args[1], b), column(args[2], b), ...)`;
the other entries of `out` are left as they are. `f` is the function of one instance, on the
objects of one instance, so `out[b]` is the value of a single solve, bit for bit.
"""
@inline function colmap!(out::AbstractVector, f::F, M, args::Vararg{Any, N}) where {F, N}
    for b in M
        out[b] = f(map(a -> column(a, b), args)...)
    end
    return out
end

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

"""
    onecolumn(f, args...)

`f` of the columns of `args`, which form a batch of one: the value that `colmap!` stores for
it. For the reductions whose results are still scalars of the solver, which has one instance.
"""
@inline function onecolumn(f::F, args::Vararg{Any, N}) where {F, N}
    all(a -> nbatch(a) == 1, args) || throw(ArgumentError("onecolumn takes a batch of one"))
    return f(map(a -> column(a, 1), args)...)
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
broadcasts themselves. Otherwise each assignment runs on the columns of the active instances,
column by column: an inactive column is neither read nor written.
"""
macro masked(M, ex)
    m = gensym(:mask)
    partial = [:($masked_broadcast!($m, $(esc(d)), $(esc(bc)))) for (d, bc) in _masked_assignments(ex)]
    return quote
        $m = $(esc(M))
        if $all_active($m)
            $(esc(ex))
        else
            $(partial...)
        end
        nothing
    end
end

# The assignment `dest .= bc` on the active columns of `M`, column by column
@noinline function masked_broadcast!(M, dest, bc::Base.Broadcast.Broadcasted)
    for b in M
        Base.Broadcast.materialize!(column(dest, b), _column_broadcast(bc, b))
    end
    return dest
end
_column_broadcast(bc::Base.Broadcast.Broadcasted, b) =
    Base.Broadcast.broadcasted(bc.f, map(a -> _column_broadcast(a, b), bc.args)...)
_column_broadcast(x, b) = column(x, b)
