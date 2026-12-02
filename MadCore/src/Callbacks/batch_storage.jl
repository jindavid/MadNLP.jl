# The storage of a batch: the vectors of its instances, side by side.
#
# Each instance of a batch is a solver of its own, built by the code that builds a single
# solver. The vectors that this code allocates with `create_array(model, n)` are, for the
# instances of a batch, the columns of arrays that the batch owns: the k-th vector that an
# instance allocates is column `b` of slot `k`, an array with one column per instance. The
# instances are built one after the other by the same code, so the first instance defines the
# slots and the others replay them. Code that works on one instance sees ordinary vectors; code
# that works on the batch gets the matrix of a vector of all instances with `batch_array`.

"""
    BatchStorage(like::AbstractVector, nbatch)

The storage of the vectors of the `nbatch` instances of a batch, in arrays of the array type of
`like`. Slot `k` holds the `k`-th vector that each instance allocates while it is built
([`build_instance!`](@ref)), instance after instance: the vector of instance `b` is column `b`
of the slot, seen as a matrix with `nbatch` columns ([`batch_array`](@ref)).

The vectors of the instances share the memory of the slots without owning it: a vector, or an
object that holds one (a KKT system, a KKT vector), must not be used after the storage is
released. The models of the instances and the batch solver hold the storage; whoever keeps
such a vector apart from them must keep the storage too.
"""
mutable struct BatchStorage{VT <: AbstractVector}
    const nbatch::Int
    const like::VT          # an empty vector of the array type of the slots
    const slots::Vector{VT}
    building::Int           # the instance that is being built, 0 if none
    built::Int              # the number of instances built
    next::Int               # the slot of the next vector of the instance that is being built
end

function BatchStorage(like::AbstractVector, nbatch::Integer)
    nbatch >= 1 || throw(ArgumentError("a batch needs at least one instance"))
    like = similar(like, 0)
    return BatchStorage{typeof(like)}(nbatch, like, typeof(like)[], 0, 0, 1)
end

Base.show(io::IO, storage::BatchStorage) = print(
    io, "BatchStorage of ", length(storage.slots), " vectors for ", storage.nbatch, " instances (",
    storage.built, " built)",
)

structure_mismatch(storage::BatchStorage) = ArgumentError(
    "the instances of a batch must have one structure: the solver of instance $(storage.building) " *
        "does not allocate the vectors that the solver of instance 1 allocates",
)

"""
    build_instance!(f, storage::BatchStorage, b)

Call `f()`, which builds instance `b` of the batch, and return its result. The vectors that
`f` allocates with `create_array(model, n)`, for `model` the [`BatchInstanceModel`](@ref) of
the instance, are stored in `storage`. The instances are built in order, each once: the first
one defines the slots of the storage, and the others must allocate vectors of the same
lengths in the same order. Outside of this call, `create_array` allocates ordinary arrays.
"""
function build_instance!(f, storage::BatchStorage, b::Integer)
    storage.building == 0 || throw(ArgumentError("an instance of the batch is being built"))
    b == storage.built + 1 && b <= storage.nbatch ||
        throw(ArgumentError("the instances of a batch are built in order, each once"))
    b == 1 && empty!(storage.slots)
    storage.building = b
    storage.next = 1
    try
        result = f()
        storage.next == length(storage.slots) + 1 || throw(structure_mismatch(storage))
        storage.built = b
        return result
    finally
        storage.building = 0
    end
end

# The next vector, of length `n`, of the instance that is being built.
function allocate_vector!(storage::BatchStorage, n::Integer)
    b, k = storage.building, storage.next
    if b == 1
        push!(storage.slots, similar(storage.like, n * storage.nbatch))
    elseif k > length(storage.slots) || length(storage.slots[k]) != n * storage.nbatch
        throw(structure_mismatch(storage))
    end
    storage.next = k + 1
    # an empty vector shares nothing: each instance gets its own, which it may resize
    n == 0 && return similar(storage.like, 0)
    return _madnlp_unsafe_wrap(storage.slots[k], n, (b - 1) * n + 1)
end

"""
    batch_array(storage::BatchStorage, a::AbstractVector)

The matrix whose column `b` is, for each instance `b` of the batch, the vector that `a` is for
instance 1. `a` is a vector of instance 1 that is stored in `storage`, or a contiguous part of
one that is an array of its own (`kkt.pr_diag` in the values of the KKT matrix, `primal(x)` in
`full(x)`). The matrix shares the memory of the vectors: it is a slot of the storage reshaped,
or a view of some of its rows. An empty `a` gives a matrix without rows. A view of such a
vector by a vector of indices (`x_lr`, a `SubVector`) gives the view of the rows of its matrix
at these indices; a view by a range (`view(x, 1:2:5)`) is not accepted.

The position of `a` in the storage is found from the addresses of the arrays, so the layout of
the vectors is not described anywhere else.
"""
function batch_array(storage::BatchStorage, a::AbstractVector)
    a isa DenseVector || throw(
        ArgumentError("batch_array needs a vector of the batch storage or a contiguous part of one, not a $(nameof(typeof(a)))"),
    )
    nbatch = storage.nbatch
    isempty(a) && return similar(storage.like, 0, nbatch)
    for slot in storage.slots
        n = length(slot) ÷ nbatch
        n == 0 && continue
        offset = memory_offset(slot, a)
        (offset === nothing || offset + length(a) > n) && continue
        matrix = reshape(slot, n, nbatch)
        return offset == 0 && length(a) == n ? matrix : view(matrix, (offset + 1):(offset + length(a)), :)
    end
    throw(ArgumentError("the vector is not stored in the batch storage as a vector of instance 1"))
end

# A view of a vector of instance 1 by indices (`x_lr` in `full(x)`): the rows of the matrix of
# that vector at these indices, which the instances share.
batch_array(storage::BatchStorage, a::SubVector) = batch_rows(batch_array(storage, parent(a)), only(parentindices(a)))

"""
    batch_rows(A::AbstractMatrix, ind::AbstractVector)

The view of the rows `ind` of `A`, the matrix of a vector of the instances of a batch
([`batch_array`](@ref)): the entries `ind` of that vector of every instance. Where `A` is itself
a view of some rows of an array of the storage, the result is a view of that array, with the
indices shifted (a view of a view by indices would index a range with `ind`, entry by entry).
"""
batch_rows(A::AbstractMatrix, ind::AbstractVector) = view(A, ind, :)
batch_rows(A::SubArray{<:Any, 2, <:AbstractMatrix, <:Tuple{AbstractUnitRange, Base.Slice}}, ind::AbstractVector) =
    view(parent(A), ind .+ (first(parentindices(A)[1]) - 1), :)

"""
    memory_offset(slot::AbstractVector, a::AbstractVector)

The number of elements between the first element of `slot` and the first element of `a`, an
array that shares the memory of `slot` from there on, or `nothing` if `a` does not start in
the memory of `slot`. The default compares the addresses `UInt(pointer(a))`; an array type
whose pointers do not convert to `UInt` adds a method.
"""
function memory_offset(slot::AbstractVector{T}, a::AbstractVector{T}) where {T}
    base, address = UInt(pointer(slot)), UInt(pointer(a))
    (base <= address < base + sizeof(T) * length(slot)) || return nothing
    bytes = Int(address - base)
    return bytes % sizeof(T) == 0 ? bytes ÷ sizeof(T) : nothing
end
memory_offset(slot::AbstractVector, a::AbstractVector) = nothing
