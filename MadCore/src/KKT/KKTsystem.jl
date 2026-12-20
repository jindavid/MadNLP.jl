
"""
    AbstractKKTSystem{T, VT<:AbstractVector{T}, MT<:AbstractMatrix{T}, QN<:AbstractHessian{T, VT}}

Abstract type for KKT system.
"""
abstract type AbstractKKTSystem{T, VT, MT<:AbstractMatrix{T}, QN<:AbstractHessian{T, VT}} end

"""
    AbstractUnreducedKKTSystem{T, VT, MT, QN} <: AbstractKKTSystem{T, VT, MT, QN}

Augmented KKT system associated to the linearization of the KKT
conditions at the current primal-dual iterate ``(x, s, y, z, ν, w)``.

The associated matrix is
```
[Wₓₓ  0   Aₑ'  Aᵢ' V½  0  ]  [Δx]
[0    0   0   -I   0   W½ ]  [Δs]
[Aₑ   0   0    0   0   0  ]  [Δy]
[Aᵢ  -I   0    0   0   0  ]  [Δz]
[V½   0   0    0  -X   0  ]  [Δτ]
[0    W½  0    0   0  -S  ]  [Δρ]
```
with
* ``Wₓₓ``: Hessian of the Lagrangian.
* ``Aₑ``: Jacobian of the equality constraints
* ``Aᵢ``: Jacobian of the inequality constraints
* ``X = diag(x)``
* ``S = diag(s)``
* ``V = diag(ν)``
* ``W = diag(w)``
* ``Δτ = -W^{-½}Δν``
* ``Δρ = -W^{-½}Δw``
"""
abstract type AbstractUnreducedKKTSystem{T, VT, MT, QN} <: AbstractKKTSystem{T, VT, MT, QN} end

"""
    AbstractReducedKKTSystem{T, VT, MT, QN} <: AbstractKKTSystem{T, VT, MT, QN}

The reduced KKT system is a simplification of the original Augmented KKT system.
Compared to [`AbstractUnreducedKKTSystem`](@ref), `AbstractReducedKKTSystem` removes
the two last rows associated to the bounds' duals ``(ν, w)``.

At a primal-dual iterate ``(x, s, y, z)``, the matrix writes
```
[Wₓₓ + Σₓ   0    Aₑ'   Aᵢ']  [Δx]
[0          Σₛ    0    -I ]  [Δs]
[Aₑ         0     0     0 ]  [Δy]
[Aᵢ        -I     0     0 ]  [Δz]
```
with
* ``Wₓₓ``: Hessian of the Lagrangian.
* ``Aₑ``: Jacobian of the equality constraints
* ``Aᵢ``: Jacobian of the inequality constraints
* ``Σₓ = X⁻¹ V``
* ``Σₛ = S⁻¹ W``

"""
abstract type AbstractReducedKKTSystem{T, VT, MT, QN} <: AbstractKKTSystem{T, VT, MT, QN} end

"""
    AbstractCondensedKKTSystem{T, VT, MT, QN} <: AbstractKKTSystem{T, VT, MT, QN}

The condensed KKT system simplifies further the [`AbstractReducedKKTSystem`](@ref)
by removing the rows associated to the slack variables ``s`` and the inequalities.

At the primal-dual iterate ``(x, y)``, the matrix writes
```
[Wₓₓ + Σₓ + Aᵢ' Σₛ Aᵢ    Aₑ']  [Δx]
[         Aₑ              0 ]  [Δy]
```
with
* ``Wₓₓ``: Hessian of the Lagrangian.
* ``Aₑ``: Jacobian of the equality constraints
* ``Aᵢ``: Jacobian of the inequality constraints
* ``Σₓ = X⁻¹ V``
* ``Σₛ = S⁻¹ W``
"""
abstract type AbstractCondensedKKTSystem{T, VT, MT, QN} <: AbstractKKTSystem{T, VT, MT, QN} end


#=
    Templates
=#

"""
    create_kkt_system(
        ::Type{KKT},
        cb::AbstractCallback,
        linear_solver::Type{LinSol};
        opt_linear_solver=default_options(linear_solver),
        hessian_approximation=ExactHessian,
        qn_options=QuasiNewtonOptions(),
    ) where {KKT<:AbstractKKTSystem, LinSol<:AbstractLinearSolver}

Instantiate a new KKT system with type `KKT`, associated to
the nonlinear program encoded inside the callback `cb`. The callback
also stores the indexes of the equality and inequality constraints
and of the variables' bounds. In addition, the user should pass
the linear solver `linear_solver` that will be used to solve the KKT system
after it has been assembled.

"""
function create_kkt_system end

"Number of primal variables (including slacks) associated to the KKT system."
function num_variables end

"""
    get_kkt(kkt::AbstractKKTSystem)::AbstractMatrix

Return a pointer to the KKT matrix implemented in `kkt`.
The pointer is passed afterward to a linear solver.
"""
function get_kkt end

"Get Jacobian matrix"
function get_jacobian end

"Get Hessian matrix"
function get_hessian end

"""
    initialize!(kkt::AbstractKKTSystem)

Initialize KKT system with default values.
Called when we initialize the `MadNLPSolver` storing the current KKT system `kkt`.
"""
function initialize! end

"""
    build_kkt!(kkt::AbstractKKTSystem)

Assemble the KKT matrix before calling the factorization routine.

"""
function build_kkt! end

"""
    factorize_kkt!(kkt::AbstractKKTSystem)

Factorize the KKT matrix using the linear solver stored in `kkt`.

"""
function factorize_kkt! end

"""
    compress_hessian!(kkt::AbstractKKTSystem)

Compress the Hessian inside `kkt`'s internals.
This function is called every time a new Hessian is evaluated.

Default implementation does nothing.

"""
function compress_hessian! end

"""
    compress_jacobian!(kkt::AbstractKKTSystem)

Compress the Jacobian inside `kkt`'s internals.
This function is called every time a new Jacobian is evaluated.

By default, the function updates in the Jacobian the coefficients
associated to the slack variables.

"""
function compress_jacobian! end

"""
    jtprod!(y::AbstractVector, kkt::AbstractKKTSystem, x::AbstractVector)

Multiply with transpose of Jacobian and store the result
in `y`, such that ``y = A' x`` (with ``A`` current Jacobian).
"""
function jtprod! end

"""
    solve_kkt!(kkt::AbstractKKTSystem, w::AbstractKKTVector)

Solve the KKT system ``K x = w`` with the linear solver stored
inside `kkt` and stores the result inplace inside the `AbstractKKTVector` `w`.

"""
function solve_kkt! end

"""
    regularize_diagonal!(kkt::AbstractKKTSystem, primal_values::Number, dual_values::Number)

Regularize the values in the diagonal of the KKT system in an incremental fashion.
Called internally inside the interior-point routine.
"""
function regularize_diagonal! end

"""
    inertia_retry!(kkt::AbstractKKTSystem, k, inf_pr, tol)

Called when the factorization of iteration `k` has a wrong inertia, before the Hessian is
perturbed, with the primal infeasibility `inf_pr` and the tolerance `tol`: a KKT system that can
change the matrix it factorizes (`SparseCondensedKKTSystem` raises its equality shift) does so and
returns `true`, and the caller rebuilds and refactorizes it. `false` here.
"""
inertia_retry!(::AbstractKKTSystem, k, inf_pr, tol) = false

"""
    is_inertia_correct(kkt::AbstractKKTSystem, n::Int, m::Int, p::Int)

Check if the inertia ``(n, m, p)`` returned by the linear solver is adapted
to the KKT system implemented in `kkt`.

"""
function is_inertia_correct end

"Nonzero in Jacobian"
function nnz_jacobian end

#=
    Generic functions
=#
function initialize!(kkt::AbstractKKTSystem{T}) where T
    fill!(kkt.reg, one(T))
    fill!(kkt.pr_diag, one(T))
    fill!(kkt.du_diag, zero(T))
    fill!(kkt.hess, zero(T))
    fill!(kkt.l_lower, zero(T))
    fill!(kkt.u_lower, zero(T))
    fill!(kkt.l_diag, one(T))
    fill!(kkt.u_diag, one(T))
    return
end

function factorize_kkt!(kkt::AbstractKKTSystem)
    return factorize!(kkt.linear_solver)
end

function regularize_diagonal!(kkt::AbstractKKTSystem, primal, dual)
    kkt.reg .+= primal
    kkt.pr_diag .+= primal
    kkt.du_diag .-= dual
end

Base.size(kkt::AbstractKKTSystem) = size(kkt.aug_com)
Base.size(kkt::AbstractKKTSystem, dim::Int) = size(kkt.aug_com, dim)

# Getters
get_kkt(kkt::AbstractKKTSystem) = kkt.aug_com
get_jacobian(kkt::AbstractKKTSystem) = kkt.jac
get_hessian(kkt::AbstractKKTSystem) = kkt.hess

"""
        is_inertia_correct(kkt::AbstractKKTSystem, num_pos, num_zero, num_neg)

Check if the inertia ``(num_pos, num_zero, num_neg)`` returned by the linear solver
ensures the desired conditions
"""
function is_inertia_correct(kkt::AbstractKKTSystem, num_pos, num_zero, num_neg)
    return (num_zero == 0) && (num_pos == num_variables(kkt))
end

"""
    block_structure(kkt::AbstractKKTSystem) -> (n_primal, n_dual)

Saddle-point partition of the matrix handed to the linear solver. The matrix is
laid out `[primal; dual]`: the leading `n_primal` rows and columns carry the
primal block (positive definite once regularized), the trailing `n_dual` rows and
columns the dual block. A definite system, such as the condensed KKT system,
returns `(n, 0)`.

This is the same partition whose inertia [`is_inertia_correct`](@ref) checks. It
is handed to the linear solver through [`set_block_structure!`](@ref) *before* the
solver is constructed, so a solver that can exploit it (signed static pivot
perturbation, block-aware pivoting, lazy dual regularization) already has it
during the symbolic analysis.
"""
block_structure(kkt::AbstractKKTSystem) =
    (num_variables(kkt), size(kkt, 1) - num_variables(kkt))

"""
        should_regularize_dual(kkt::AbstractKKTSystem, num_pos, num_zero, num_neg)

Check if the inertia ``(num_pos, num_zero, num_neg)`` returned by the linear solver
necessitates the dual regularization of the KKT system.
"""
function should_regularize_dual(kkt::AbstractKKTSystem, num_pos, num_zero, num_neg)
    return num_zero != 0
end

compress_hessian!(kkt::AbstractKKTSystem) = nothing

include("scalers.jl")
include("orderings.jl")
include("rhs.jl")
include("Dense/augmented.jl")
include("Dense/condensed.jl")
include("Dense/utils.jl")
include("Sparse/unreduced.jl")
include("Sparse/augmented.jl")
include("Sparse/condensed.jl")
include("Sparse/scaled_augmented.jl")
include("Sparse/utils.jl")
include("Schur/schur.jl")

#=
    Batches of KKT systems
=#

# The sparse KKT systems hold their values in fields of the vector type `VT`: in a batch, these
# are `BatchMatrix`es, and `cols` holds the KKT system of each instance.
const SparseBatchKKTSystem = Union{SparseKKTSystem, SparseUnreducedKKTSystem, SparseCondensedKKTSystem, ScaledSparseKKTSystem}

"""
    batch(kkt::AbstractKKTSystem)

The batch of one KKT system `kkt`, sharing its memory, with `column(batch(kkt), 1) === kkt`: its
arrays of values (reg, pr_diag, du_diag, ..., the Hessian and Jacobian values) as batches of one;
its structure, maps and linear solver shared. A KKT system without a batch form (the dense and
Schur-complement systems) is its own batch of one.
"""
batch(kkt::AbstractKKTSystem) = kkt
function batch(kkt::K) where {K <: SparseBatchKKTSystem}
    kkt.cols === nothing || throw(ArgumentError("batch takes the KKT system of one instance"))
    VT = _vector_type(kkt)
    fields = ntuple(Val(fieldcount(K))) do i
        f = getfield(kkt, i)
        fieldname(K, i) === :cols ? [kkt] : (f isa VT ? batch(f) : f)
    end
    return K.name.wrapper(fields...)
end
"""
    batch(kkt::AbstractKKTSystem, B, linear_solver)

A batch of `B` instances of the KKT system `kkt` of one instance; a batch of one is `batch(kkt)`.
In a batch of several, each array of values of `kkt` (its fields of the vector type, the values
of its sparse matrices) becomes a matrix with a column per instance. The KKT system of instance
`b`, `column(kkt, b)`, has the type of `kkt`: its arrays of values are views of column `b` (an
array that is a part of another one, such as the diagonal in the values of the augmented
matrix, is the same part of its column), its structure is that of `kkt`, its equality shift its
own, and its linear solver `linear_solver(A, n_primal)`, of its matrix `A` with `n_primal` rows
in the primal block. The arrays are those of `kkt`: CPU or GPU arrays.

With `together = true`, a KKT system whose solve has a form for a batch
([`solves_together`](@ref)) has one linear solver for all instances instead,
`linear_solver(A, n_primal)` of the matrices `A` of the instances (a [`BatchCSC`](@ref)), which
factorizes and solves them together; the linear solver of instance `b` is its member `b`.
"""
batch(kkt::AbstractKKTSystem, B::Integer, linear_solver; together::Bool = false) =
    B == 1 ? batch(kkt) : throw(ArgumentError("$(nameof(typeof(kkt))) has no batch of several instances"))
function batch(kkt::K, B::Integer, linear_solver; together::Bool = false) where {K <: SparseBatchKKTSystem}
    B == 1 && return batch(kkt)
    kkt.cols === nothing || throw(ArgumentError("batch takes the KKT system of one instance"))
    kkt.quasi_newton isa ExactHessian || throw(ArgumentError("a batch of several instances needs the exact Hessian"))
    VT = _vector_type(kkt)
    n_primal = first(block_structure(kkt))
    # the arrays of values that are not a part of another one, and their matrices of the batch
    roots = _value_roots(kkt, VT)
    store = IdDict{Any, Any}(r => repeat(r, 1, B) for r in roots)
    # where the array `a` of values lies: its root and its offset there
    function place(a)
        r = roots[findfirst(r -> _within(a, r), roots)]
        return r, Int((UInt(pointer(a)) - UInt(pointer(r))) ÷ sizeof(eltype(a)))
    end
    # array `a` of values in instance `b`
    function relocate(a, b)
        a isa VT || return a
        r, offset = place(a)
        return unsafe_wrap(VT, pointer(store[r], (b - 1) * length(r) + offset + 1), length(a))
    end
    relocate(f::SparseMatrixCOO, b) = SparseMatrixCOO(f.m, f.n, f.I, f.J, relocate(f.V, b))
    relocate(f::AbstractSparseMatrix, b) = _get_sparse_csc(size(f), getcolptr(f), rowvals(f), relocate(nonzeros(f), b))
    relocate(f::EqualityShift, b) = deepcopy(f)
    # the linear solver of all instances, of the matrices whose values are the columns of a
    # matrix of the batch
    batch_solver = if together && solves_together(kkt)
        aug = getfield(kkt, :aug_com)
        batch_linear_solver(linear_solver(BatchCSC(relocate(aug, 1), store[first(place(nonzeros(aug)))]), n_primal))
    end
    cols = map(1:B) do b
        # (an inference barrier: a field of a varying index is a union of many types)
        fields = Any[relocate(Base.inferencebarrier(getfield(kkt, i)), b) for i in 1:fieldcount(K)]
        fields[Base.fieldindex(K, :linear_solver)] = batch_solver === nothing ?
            LinearSolverBarrier(linear_solver(fields[Base.fieldindex(K, :aug_com)], n_primal)) : member(batch_solver, b)
        fields[Base.fieldindex(K, :cols)] = nothing
        K(fields...)
    end
    # the batch: its arrays of values with a column per instance; its structure that of instance 1.
    # (Its fields are built untyped: inferred, they would be unions of all the field types, which
    # make the inference of the constructor slow, mostly for GPU arrays.)
    fields = map(1:fieldcount(K)) do i
        name, f = fieldname(K, i), Base.inferencebarrier(getfield(kkt, i))
        if name === :cols
            # the data that the GPU methods of the operations of the batch keep
            (; systems = cols, storage = map(r -> store[r], roots), cache = Dict{Symbol, Any}())
        elseif name === :linear_solver
            batch_solver === nothing ? LinearSolverBarrier([c.linear_solver for c in cols]) : batch_solver
        elseif f isa VT
            r, offset = place(f)
            BatchMatrix(_rows(store[r], (offset + 1):(offset + length(f))), [getfield(c, i) for c in cols])
        else
            Base.inferencebarrier(getfield(cols[1], i))
        end
    end
    return K.name.wrapper(fields...)
end

# The arrays of values of the KKT system `kkt` of one instance (of type `VT`) that are not a part
# of another one
function _value_roots(kkt, VT)
    arrays = []
    for i in 1:fieldcount(typeof(kkt))
        f = Base.inferencebarrier(getfield(kkt, i))
        a = f isa SparseMatrixCOO ? f.V : f isa AbstractSparseMatrix ? nonzeros(f) : f
        a isa VT && push!(arrays, a)
    end
    roots = []
    for a in sort!(unique(objectid, arrays); by = length, rev = true)
        any(r -> _within(a, r), roots) || push!(roots, a)
    end
    return roots
end
# whether the array `a` lies in the memory of the array `r`
_within(a, r) = a === r || (
    !isempty(a) && UInt(pointer(r)) <= UInt(pointer(a)) && UInt(pointer(a)) + sizeof(a) <= UInt(pointer(r)) + sizeof(r)
)
# `cols` holds the KKT systems of the instances; in a batch of several instances, with the
# matrices of their values, which their arrays view and which the batch keeps alive
_systems(cols::AbstractVector) = cols
_systems(cols::NamedTuple) = cols.systems
column(kkt::SparseBatchKKTSystem, b) = kkt.cols === nothing ? kkt : _systems(kkt.cols)[b]

"""
    batch_values(kkt, a)

The values of the KKT systems of the batch `kkt` of several instances whose array of values is
`a` in instance 1 (`column(kkt, 1)`, whose arrays the batch shares as its structure: the
nonzeros of its sparse matrices, the values of its COO matrices): a matrix with a column per
instance. The batched kernels of the GPU extension read the values of a sparse matrix of the
instances this way.
"""
function batch_values(kkt::SparseBatchKKTSystem, a::AbstractVector)
    for S in kkt.cols.storage
        UInt(pointer(S)) <= UInt(pointer(a)) || continue
        offset = Int((UInt(pointer(a)) - UInt(pointer(S))) ÷ sizeof(eltype(a)))
        offset + length(a) <= size(S, 1) && return _rows(S, (offset + 1):(offset + length(a)))
    end
    throw(ArgumentError("the array is not an array of values of instance 1 of the batch"))
end
nbatch(kkt::SparseBatchKKTSystem) = kkt.cols === nothing ? 1 : length(_systems(kkt.cols))
_vector_type(::AbstractKKTSystem{T, VT}) where {T, VT} = VT

# The operations of a batch of KKT systems on the instances of a mask `M`: each on the KKT system
# and vectors of an instance.
# In a batch of several instances, the exception of a solve is kept by the linear solver of its
# instance (`record_error!`), and ends only that instance. (A batch of one is known from the type
# of `w`, so that its code has no such handler.)
function solve_kkt!(kkt::AbstractKKTSystem, w::AbstractKKTVector, M)
    nbatch(w) == 1 && return (foreach_column(solve_kkt!, M, kkt, w); w)
    is_batched(kkt.linear_solver) && return solve_kkt_together!(kkt, w, M)
    for b in M
        kkt_b = column(kkt, b)
        try
            solve_kkt!(kkt_b, column(w, b))
        catch e
            record_error!(kkt_b.linear_solver, e)
        end
    end
    return w
end
mul!(w::AbstractKKTVector, kkt::AbstractKKTSystem, x::AbstractKKTVector, alpha, beta, M) =
    (foreach_column(mul!, M, w, kkt, x, alpha, beta); w)
jtprod!(y, kkt::AbstractKKTSystem, x, M) = (foreach_column(jtprod!, M, y, kkt, x); y)
build_kkt!(kkt::AbstractKKTSystem, M) = foreach_column(build_kkt!, M, kkt)
compress_jacobian!(kkt::AbstractKKTSystem, M) = foreach_column(compress_jacobian!, M, kkt)
compress_hessian!(kkt::AbstractKKTSystem, M) = foreach_column(compress_hessian!, M, kkt)

"""
    solves_together(kkt::AbstractKKTSystem)

Whether the KKT system `kkt` has a solve of the instances of a batch with one linear solver
for all of them, [`solve_kkt_together!`](@ref): the right-hand sides of the instances are
reduced, solved together, and the solutions completed.
"""
solves_together(::AbstractKKTSystem) = false
solves_together(::Union{SparseKKTSystem, SparseCondensedKKTSystem}) = true

"""
    solve_kkt_together!(kkt, w, M)

Solve the KKT systems of the instances of the mask `M` of the batch `kkt` with the linear solver
of all instances: the operations of `solve_kkt!` of one instance before and after its linear
solve, on each instance, and one solve of the linear systems of the instances together. An
instance whose solve fails (its `member_error`) keeps its right-hand side as it was reduced.
"""
function solve_kkt_together!(kkt::AbstractReducedKKTSystem, w::AbstractKKTVector, M)
    foreach_column(reduce_rhs!, M, kkt, w)
    solve!(kkt.linear_solver, _rows(full(w).data, 1:size(primal_dual(w), 1)), M)
    for b in M
        member_error(kkt.linear_solver, b) === nothing && finish_aug_solve!(column(kkt, b), column(w, b))
    end
    return w
end
function solve_kkt_together!(kkt::SparseCondensedKKTSystem, w::AbstractKKTVector, M)
    foreach_column(condense_rhs!, M, kkt, w)
    solve!(kkt.linear_solver, _rows(full(w).data, 1:size(kkt.hess_com, 1)), M)
    for b in M
        if member_error(kkt.linear_solver, b) === nothing
            kkt_b, w_b = column(kkt, b), column(w, b)
            expand_solution!(kkt_b, w_b, _madnlp_unsafe_wrap(full(w_b), size(kkt.hess_com, 1)))
        end
    end
    return w
end
