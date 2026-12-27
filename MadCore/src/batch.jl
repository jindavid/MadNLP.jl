#=
    Batches

A batch holds B instances of one problem structure; the solver of one model holds a batch of one.
An array with one column per instance is a `BatchMatrix`, a KKT vector of a batch has `BatchMatrix`
blocks, and a value per instance (a number, a flag, a small object) is an entry of a `BatchVector`.
Column `b` of an array is a vector of the type that one model has, so that the functions of one
instance run on it.

The functions of a batch take the instances to work on as an argument `M`, a `Mask`, and leave the
columns of the others as they are. Three kinds of operations run on a mask:
- broadcasts over the arrays, `@masked M y .+= a .* x`;
- reductions, `colmap!(out, f, M, args...)`, whose `f` is the function of one instance;
- calls of the functions of one instance, `foreach_column(f!, M, args...)`.
On the CPU they run column by column, so that an instance gets the results of the solve of its
model alone, bit for bit. On a GPU, one kernel runs over the columns.
=#

"""
    BatchMatrix{T, D, C} <: AbstractMatrix{T}

An `n × B` array with one column per instance of a batch, [`column`](@ref)`(A, b)`. For `B = 1`,
`A.data` is that column, a vector, and `A.cols` is `nothing`; for `B > 1`, `A.data` is a matrix,
and `A.cols` its columns as vectors that share its memory. A broadcast runs on `A.data`.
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

# Whole-array operations run on the data. (Sparse and permuted arrays have methods of `copyto!` of their own.)
Base.fill!(A::BatchMatrix, x) = (fill!(A.data, x); A)
Base.copyto!(dest::BatchMatrix, src::BatchMatrix) = (copyto!(dest.data, src.data); dest)
Base.copyto!(dest::BatchMatrix, src::Union{DenseArray, SubArray}) = (copyto!(dest.data, src); dest)
Base.copyto!(dest::Union{DenseArray, SubArray}, src::BatchMatrix) = copyto!(dest, src.data)
Base.copy(A::BatchMatrix) = BatchMatrix(copy(A.data))

Base.Broadcast.broadcastable(A::BatchMatrix) = A.data
@inline Base.Broadcast.materialize!(dest::BatchMatrix, bc::Base.Broadcast.Broadcasted) =
    (Base.Broadcast.materialize!(dest.data, bc); dest)

# The batches of some rows of the columns: `view(A, rows, :)` and `_madnlp_unsafe_wrap(A, n, shift)`.
# On a batch of one, `view(A, rows)` is the view of its vector.
Base.@propagate_inbounds Base.view(A::BatchOfOne, rows::Union{AbstractVector, Colon}) = view(A.data, rows)
Base.view(A::BatchOfOne, rows::Union{AbstractVector, Colon}, ::Colon) = BatchMatrix(_rows(A.data, rows))
Base.view(A::BatchMatrix, rows::Union{AbstractVector, Colon}, ::Colon) =
    BatchMatrix(_rows(A.data, rows), [_rows(c, rows) for c in A.cols])

# Some rows of the columns of `A`, a batch, a matrix or a vector, as the argument of a broadcast: a
# view of its data. The rows are not checked: on a GPU, the check of an index vector waits for the device.
# (The GPU extension has methods for its arrays.)
_rows(A::BatchMatrix, rows) = _rows(A.data, rows)
_rows(A::AbstractMatrix, rows) = @inbounds(view(A, rows, :))
_rows(v::AbstractVector, rows) = @inbounds(view(v, rows))
_madnlp_unsafe_wrap(A::BatchOfOne, n, shift = 1) = BatchMatrix(_madnlp_unsafe_wrap(A.data, n, shift))
_madnlp_unsafe_wrap(A::BatchMatrix, n, shift = 1) =
    BatchMatrix(_rows(A.data, shift:(shift + n - 1)), [_madnlp_unsafe_wrap(c, n, shift) for c in A.cols])

# A new batch of as many instances as `A`, with columns of length `n`; `similar(A, n)` for a vector
similar_batch(A::BatchOfOne, n::Integer) = batch(similar(A.data, n))
similar_batch(v::AbstractVector, n::Integer) = similar(v, n)
similar_batch(A::BatchMatrix, n::Integer) = BatchMatrix(similar(A.data, n, nbatch(A)))

"""
    BatchVector{T} <: AbstractVector{T}

A value per instance of a batch: numbers, flags, or small objects such as filters and counters.
The operations of a batch pass each instance its own value, `column(v, b) = v[b]`.

A comparison with one value, `solver.status == SOLVE_SUCCEEDED`, compares that of a batch of one, and
throws for a batch of several instances.
"""
struct BatchVector{T} <: AbstractVector{T}
    values::Vector{T}
    mirror::Base.RefValue{Any} # the values as a row on a device, for the GPU kernels
end
BatchVector(values::Vector{T}) where {T} = BatchVector{T}(values)
BatchVector{T}(values::AbstractVector) where {T} = BatchVector{T}(values, Ref{Any}(nothing))
BatchVector{T}(B::Integer) where {T} = BatchVector(Vector{T}(undef, B))

Base.size(v::BatchVector) = size(v.values)
Base.IndexStyle(::Type{<:BatchVector}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(v::BatchVector, b::Int) = v.values[b]
Base.@propagate_inbounds Base.setindex!(v::BatchVector, x, b::Int) = (v.values[b] = x; v)
Base.dataids(v::BatchVector) = Base.dataids(v.values)
function Base.:(==)(v::BatchVector, x::Union{Number, Enum, AbstractString})
    length(v) == 1 && return v[1] == x
    throw(ArgumentError("this field has a value for each of the $(length(v)) instances of the batch: compare that of instance `b`, `instance(solver, b)`"))
end
Base.:(==)(x::Union{Number, Enum, AbstractString}, v::BatchVector) = v == x

"""
    nbatch(x)

The number of instances of the batch `x`; 1 for an object that is not a batch.
"""
nbatch(x) = 1
nbatch(A::BatchOfOne) = 1
nbatch(A::BatchMatrix) = size(A.data, 2)
nbatch(v::BatchVector) = length(v.values)

"""
    column(x, b)

Column `b` of the batch `x`, of the type that one model has and sharing its memory; for a
`BatchVector` the value of instance `b`. An object that is not a batch is the same for all
instances: `column(x, b) === x`.
"""
column(x, b) = x
column(A::BatchOfOne, b) = A.data
column(A::BatchMatrix, b) = A.cols[b]
column(v::BatchVector, b) = v.values[b]

# Column `b` of `A` for a use that outlives `A`: a copy where a column does not keep the memory of `A`
# (on the CPU), otherwise the column itself
owned_column(A::BatchOfOne, b) = A.data
owned_column(A::BatchMatrix, b) = A.data[:, b]

"""
    batch(x)
    batch(x, B)

The batch of one whose column is `x`, sharing its memory, and a batch of `B` instances with the
values of `x` each.
"""
batch(v::AbstractVector) = BatchMatrix(v)
batch(v::AbstractVector, B::Integer) = B == 1 ? batch(v) : BatchMatrix(repeat(v, 1, B))

# The mask of all columns of the batch `x`
allcolumns(x) = Base.OneTo(nbatch(x))

"""
    Mask(B::Integer)
    Mask(flags::AbstractVector{Bool})

A set of columns of a batch of `B` columns, empty at first or those with a flag. A loop over a
mask gives its columns in increasing order. `Base.OneTo(B)` is the mask of all columns.

A mask changes in place, without allocation: [`drop!`](@ref) removes a column, also in a loop
over the mask, which then skips it; `filter!` keeps the columns with a property; and
[`mask!`](@ref), `copy!`, `empty!` and `push!` (in increasing order) build it anew. The loops of a
batch solver run over masks that shrink as instances finish: `while any(M)`.

The mask of a batch of one, a `Mask{true}`, holds column 1 or no column, so that a loop over it
is compiled as the code of that column.
"""
mutable struct Mask{One}
    const flags::Vector{Bool}
    const active::Vector{Int} # the columns of the mask and the columns dropped since it was built
    count::Int
    const columns::BatchVector{Int32} # the columns of the mask, for the GPU kernels over them
    const buffers::Dict{Symbol, Any} # the work arrays of these kernels
end
Mask(B::Integer) = Mask{B == 1}(fill(false, B), sizehint!(Int[], B), 0, BatchVector(zeros(Int32, B)), Dict{Symbol, Any}())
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

function Base.empty!(M::Mask)
    for b in M.active
        M.flags[b] = false
    end
    empty!(M.active)
    M.count = 0
    return M
end

# (columns are added after `empty!`, in increasing order)
function Base.push!(M::Mask, b::Integer)
    isempty(M.active) || last(M.active) < b || throw(ArgumentError("columns are added to a mask in increasing order"))
    M.flags[b] = true
    push!(M.active, b)
    M.count += 1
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
    end
    return M
end

# The mask `M` with the columns of the mask `N`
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

@inline function Base.filter!(f::F, M::Mask) where {F}
    for b in M
        f(b) || drop!(M, b)
    end
    return M
end

"""
    colmap!(out, f, M, args...)

For each column `b` of the mask `M`, `out[b] = f(column(args[1], b), column(args[2], b), ...)`. On a
GPU, one kernel computes the reductions of `f` for all columns ([`column_reductions`](@ref)).
If the value of `f` is a `NamedTuple`, `out` is a `NamedTuple` with the same names, and each entry of
the value goes into the vector of its name.
"""
@inline colmap!(out::Union{AbstractVector, NamedTuple}, f::F, M, args::Vararg{Any, N}) where {F, N} =
    _colmap!(column_reductions(f, args...), out, f, M, args...)
@inline function _colmap!(::Nothing, out, f::F, M, args::Vararg{Any, N}) where {F, N}
    for b in M
        _store!(out, b, f(map(a -> column(a, b), args)...))
    end
    return out
end

@inline _store!(out::AbstractVector, b, value) = (out[b] = value; nothing)
@inline _store!(out::NamedTuple{names}, b, value) where {names} =
    (map((o, v) -> o[b] = v, out, NamedTuple{names}(value)); nothing)

"""
    colmaps!(M, (out₁, f₁, args₁...), (out₂, f₂, args₂...), ...)

`colmap!(outₖ, fₖ, M, argsₖ...)` for k = 1, 2, ..., in this order. On a GPU, one kernel computes
their reductions and the host reads them in one copy: the device arguments of `fₖ` must not
depend on an earlier `outⱼ`, but `fₖ` may use the number `outⱼ[b]` after its reductions.
"""
@inline colmaps!(M, maps::Vararg{Tuple, K}) where {K} = _colmaps!(map(_column_reductions, maps), M, maps)
@inline function _colmaps!(specs, M, maps::Tuple)
    map(m -> colmap!(m[1], m[2], M, Base.tail(Base.tail(m))...), maps)
    return
end
# the reductions of the map `(out, f, args...)`
_column_reductions(m::Tuple) = column_reductions(m[2], Base.tail(Base.tail(m))...)

"""
    column_reductions(f, args...)

The reductions of `colmap!(out, f, M, args...)` on arrays whose columns a kernel reduces (those of
a GPU), a [`ColumnReductions`](@ref), or `nothing`: then `colmap!` calls `f` column by column.
"""
column_reductions(f, args...) = nothing

"""
    ColumnReductions(like, reductions, finish)

The reductions of a measure on the device of the array `like`: the tuple `reductions` of
`(op, init, f, args...)`, as [`reduce_columns!`](@ref) takes them, and the function `finish(r, b)`
that gives the value of column `b` from the tuple `r` of its results.
"""
struct ColumnReductions{L, R <: Tuple, F}
    like::L
    reductions::R
    finish::F
end
ColumnReductions(x::BatchMatrix, reductions::Tuple, finish) = ColumnReductions(x.data, reductions, finish)

_colmap!(spec::ColumnReductions, out, f, M, args...) = (_reduce_together!(M, ((spec, out),)); out)
_colmaps!(specs::Tuple{Vararg{ColumnReductions}}, M, maps::Tuple) = _reduce_together!(M, map((spec, m) -> (spec, m[1]), specs, maps))

# The reductions of the pairs `(spec, out)` in one call of `reduce_columns!`, then their values
function _reduce_together!(M, pairs)
    isempty(M) && return
    R = reduce_columns!(first(first(pairs)).like, M, _all_reductions(map(first, pairs))...)
    _finish!(pairs, R, M, 0)
    return
end
_all_reductions(specs::Tuple) = (first(specs).reductions..., _all_reductions(Base.tail(specs))...)
_all_reductions(::Tuple{}) = ()
function _finish!(pairs::Tuple, R, M, offset)
    spec, out = first(pairs)
    K = length(spec.reductions)
    for b in M
        _store!(out, b, spec.finish(ntuple(k -> R[b, offset + k], Val(K)), b))
    end
    return _finish!(Base.tail(pairs), R, M, offset + K)
end
_finish!(::Tuple{}, R, M, offset) = nothing

# The value `f(args...)` for the arrays of one instance, by the reductions of `colmap!`
function colmap(f::F, args::Vararg{Any, N}) where {F, N}
    spec = column_reductions(f, args...)
    R = reduce_columns!(spec.like, Base.OneTo(1), spec.reductions...)
    return spec.finish(ntuple(k -> R[1, k], Val(length(spec.reductions))), 1)
end

"""
    reduce_columns!(like, M, reductions...)

For each column `b` of the mask `M` and each reduction `(op, init, f, args...)`, the reduction by
`op` from `init` of column `b` of the broadcast `f.(args...)`: entry `(b, k)` of the matrix returned,
on the host, for reduction `k`. `like` is an array of the device.
"""
function reduce_columns! end

"""
    foreach_column(f!, M, args...)

Call `f!(column(args[1], b), column(args[2], b), ...)` for each column `b` of the mask `M`.
"""
@inline function foreach_column(f!::F, M, args::Vararg{Any, N}) where {F, N}
    for b in M
        f!(map(a -> column(a, b), args)...)
    end
    return
end

"""
    @masked M dest .= ex
    @masked M begin
        dest₁ .= ex₁
        dest₂ .+= ex₂
    end

The broadcast assignments on the columns of the mask `M`; the other columns are neither read nor
written. The arguments of a dotted expression are batches (matrices with a column per instance), a
number per instance (a `BatchVector`) and values shared by the instances. Each instance gets the
broadcast on its vectors and numbers; on a GPU, one kernel assigns the columns.
"""
macro masked(M, ex)
    m = gensym(:mask)
    stmts = Meta.isexpr(ex, :block) ? filter(s -> !(s isa LineNumberNode), ex.args) : [ex]
    return quote
        $m = $(esc(M))
        if !$isempty($m)
            $((_masked_assignment(m, s) for s in stmts)...)
        end
        nothing
    end
end

# The call of the assignment `s`, `dest .= ex` or `dest .op= ex`, on the columns of the mask `m`
function _masked_assignment(m, s)
    op = s isa Expr && length(s.args) == 2 ? string(s.head) : ""
    startswith(op, '.') && endswith(op, '=') || throw(ArgumentError("@masked takes broadcast assignments `dest .= ex`, not $s"))
    dest, ex = s.args
    bc = _lazy_broadcast(ex)
    op == ".=" || return :($_masked_update!($(esc(Symbol(chop(op; head = 1, tail = 1)))), $m, $(esc(dest)), $(esc(bc))))
    bc === ex && (bc = :($LazyBroadcast($identity, ($ex,))))
    return :($masked_broadcast!($m, $(esc(dest)), $(esc(bc))))
end
_masked_update!(op::F, M, dest, x) where {F} = masked_broadcast!(M, dest, LazyBroadcast(op, (dest, x)))

# The broadcast `f.(args...)` with the batches among its arguments as they are, to be split into columns.
# (With the `Broadcasted` of Base in its place, MadNLP loads more slowly.)
struct LazyBroadcast{F, Args <: Tuple}
    f::F
    args::Args
end
# that of the dotted expression `ex`, `f.(args...)` or `a .+ b` (`x .^ 2` takes its power as Julia lowers it)
_lazy_broadcast(ex) = ex
function _lazy_broadcast(ex::Expr)
    if ex.head === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple)
        return :($LazyBroadcast($(ex.args[1]), ($(map(_lazy_broadcast, ex.args[2].args)...),)))
    elseif ex.head === :call && ex.args[1] isa Symbol && startswith(string(ex.args[1]), '.')
        f, args = Symbol(string(ex.args[1])[2:end]), map(_lazy_broadcast, ex.args[2:end])
        f === :^ && args[2] isa Integer && return :($LazyBroadcast($(Base.literal_pow), ($^, $(args[1]), $(Val(args[2])))))
        return :($LazyBroadcast($f, ($(args...),)))
    end
    return ex
end

# The assignment `dest .= bc` on the columns of the mask `M` of a batch, or of a matrix with a column
# per instance. (Not inlined, so that the solvers of all types share its compiled code.)
@noinline function masked_broadcast!(M, dest, bc::LazyBroadcast)
    for b in M
        Base.Broadcast.materialize!(_column_broadcast(dest, b), _column_broadcast(bc, b))
    end
    return
end
_column_broadcast(bc::LazyBroadcast, b) =
    Base.Broadcast.broadcasted(bc.f, map(a -> _column_broadcast(a, b), bc.args)...)
_column_broadcast(x, b) = column(x, b)
_column_broadcast(A::AbstractMatrix, b) = A isa BatchMatrix ? column(A, b) : view(A, :, b)
