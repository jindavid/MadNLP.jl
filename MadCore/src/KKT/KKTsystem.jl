
"""
    AbstractKKTSystem{T, VT, MT, QN<:AbstractHessian{T}}

Abstract type for KKT system, with vectors of type `VT` and matrices of type `MT`. For a batch of
several instances, these are a `BatchMatrix` and a [`BatchCSC`](@ref), which is not an `AbstractMatrix`.
"""
abstract type AbstractKKTSystem{T, VT, MT, QN <: AbstractHessian{T}} end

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

The solver calls the positional form `create_kkt_system(KKT, cb, linear_solver,
hessian_approximation, opt_linear_solver, qn_options; kwargs...)`, which lets the compiler infer
the type of the KKT system it returns. A new KKT system only needs to implement the keyword form
above: the positional form falls back to it.

"""
function create_kkt_system end
# Positional form, called by the solver. Types passed as keyword arguments are not inferred,
# so the linear solver and Hessian approximation types are passed positionally here. KKT systems
# that implement only the keyword form fall back to it through this method.
create_kkt_system(::Type{KKT}, cb, ::Type{LS}, ::Type{HA}, opt_linear_solver, qn_options; kwargs...) where {KKT, LS, HA} =
    create_kkt_system(KKT, cb, LS; opt_linear_solver, hessian_approximation = HA, qn_options, kwargs...)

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
# At the start of another solve: a retry whose factorization did not follow is off
forget_inertia_retry!(::AbstractKKTSystem) = nothing
# At the start of another instance in the place of the last one: as `forget_inertia_retry!`, and all that the retries keep
reset!(::AbstractKKTSystem) = nothing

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

regularize_diagonal!(kkt::AbstractKKTSystem, primal, dual) = _regularize_diagonal!(kkt, primal, dual, allcolumns(kkt))
function _regularize_diagonal!(kkt::AbstractKKTSystem, primal, dual, M)
    @masked M begin
        kkt.reg .+= primal
        kkt.pr_diag .+= primal
        kkt.du_diag .-= dual
    end
    return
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


"""
    hess_op(kkt::AbstractKKTSystem, transa::Char = 'N')

The stored Hessian block of `kkt` (`transa = 'N'`), or its transpose (`'T'`) or adjoint
(`'C'`), as an object `mul!(y, op, x, alpha, beta)` applies.

A sparse KKT system stores only the lower triangle `L` of the symmetric Hessian `H`, including
the diagonal, and `hess_op` is `L`, not `H`. Since both `L` and `Lᵀ` contain the diagonal,
`H x = L x + Lᵀ x - diag(H) x`: a product with `H` applies `hess_op(kkt)` and
`hess_op(kkt, 'T')` and subtracts the diagonal once, as the sparse KKT systems' `mul!` do.

Each KKT system defines it for its storage; a GPU backend may return an operator that keeps
the sparse library's setup across products. The KKT system of a batch has those of each instance,
`hess_op(column(kkt, b))`.
"""
function hess_op end

"""
    jac_op(kkt::AbstractKKTSystem, transa::Char = 'N')

The constraint Jacobian `J` of `kkt` (`transa = 'N'`), or its transpose (`'T'`) or adjoint
(`'C'`), as an object `mul!(y, op, x, alpha, beta)` applies. See [`hess_op`](@ref).
"""
function jac_op end

"""
    operator(A, transa::Char = 'N')

`A` (`transa = 'N'`), its transpose (`'T'`) or its adjoint (`'C'`), as an object that
`mul!(y, op, x, alpha, beta)` applies. The sparse KKT systems make their operators once, when
they are created (see [`KKTOperators`](@ref)), and reuse them for every product. This method
returns `A`, `transpose(A)` or `adjoint(A)`; a backend may add a method that returns an
operator keeping the sparse library's setup across products.
"""
operator(A, transa::Char = 'N') = transa == 'N' ? A : transa == 'T' ? transpose(A) : adjoint(A)

"""
    KKTOperators

The operators a sparse KKT system multiplies with, made once with [`operator`](@ref): the
stored Hessian block (`hess`) and its transpose (`hess_t`), and the Jacobian (`jac`) and its
transpose (`jac_t`). [`hess_op`](@ref) and [`jac_op`](@ref) return them.
"""
struct KKTOperators{H, HT, J, JT}
    hess::H
    hess_t::HT
    jac::J
    jac_t::JT
end

#=
    Batches of KKT systems

`create_kkt_system(KKT, cb, linear_solver; batch_size = B)` builds the KKT system of a batch of `B`
instances with the structure of the callback `cb` and the exact Hessian. Its arrays of values are
`BatchMatrix`es, its sparse matrices `BatchCSC`s, and `column(kkt, b)` is the KKT system of instance
`b`: that of a solve of its model alone, on column `b` of these arrays.
=#

# The KKT systems that have batches
const SparseBatchKKTSystem = Union{SparseKKTSystem, SparseUnreducedKKTSystem, SparseCondensedKKTSystem, ScaledSparseKKTSystem}

# An array of `n` values of a KKT system, or of the instances of a batch: there, of the type of its blocks
kkt_array(::Type{VT}, ::Nothing, n) where {VT} = VT(undef, n)
kkt_array(::Type{VT}, B::Integer, n) where {VT} = _madnlp_unsafe_wrap(BatchMatrix(similar(VT(undef, 0), n, B)), n)

# The KKT system of type `K` with the fields `fields` and, in a batch, the KKT systems of its instances
kkt_system(::Type{K}, ::Nothing, fields::Vararg{Any, N}) where {K, N} = K(fields..., nothing)
function kkt_system(::Type{K}, B::Integer, fields::Vararg{Any, N}) where {K, N}
    cols = [K(ntuple(i -> column(fields[i], b), Val(N))..., nothing) for b in 1:B]
    return K(fields..., cols)
end
column(kkt::SparseBatchKKTSystem, b) = kkt.cols === nothing ? kkt : kkt.cols[b]
nbatch(kkt::SparseBatchKKTSystem) = kkt.cols === nothing ? 1 : length(kkt.cols)

# The operators of a KKT system of a batch: those of each instance, its matrices or their transposes.
# (Not the operators of a backend, which would keep the setup of the sparse library once per instance.)
operator(A::BatchCSC, transa::Char = 'N') =
    BatchVector([invoke(operator, Tuple{Any, Char}, column(A, b), transa) for b in 1:nbatch(A)])
column(ops::KKTOperators, b) = KKTOperators(column(ops.hess, b), column(ops.hess_t, b), column(ops.jac, b), column(ops.jac_t, b))

# The linear solver of a KKT system for its matrix `A`. In a batch, each instance has one, or all have
# one if the KKT system solves them `together` and the linear solver factorizes batches.
kkt_linear_solver(linear_solver::Type{LS}, A, n_primal; linear_solver_barrier::Val = Val(true), together = false, options...) where {LS} =
    _barrier(linear_solver_barrier, create_kkt_linear_solver(linear_solver, A, n_primal; options...))
function kkt_linear_solver(
        linear_solver::Type{LS}, A::BatchCSC, n_primal;
        opt, linear_solver_barrier::Val{true} = Val(true), together = false, options...,
    ) where {LS}
    solver(A) = create_kkt_linear_solver(linear_solver, A, n_primal; opt, options...)
    together && factorizes_batches(linear_solver, opt) && return BatchLinearSolver(solver(A))
    return BatchLinearSolver([LinearSolverBarrier(solver(column(A, b))) for b in 1:nbatch(A)])
end

"""
    kernel_rows(like, ind_lb, ind_ub, hess, jac)

The maps that the kernels of a GPU over the rows of a KKT system need, for the arrays of the type of
`like`: `nothing` on the CPU.
"""
kernel_rows(like, ind_lb, ind_ub, hess, jac) = nothing

# The operations of the KKT systems of the instances. (The solve of a batch of one, which is known
# from the type of `w`, throws its exceptions.)
function solve_kkt!(kkt::AbstractKKTSystem, w::AbstractKKTVector, M)
    nbatch(w) == 1 && return (foreach_column(solve_kkt!, M, kkt, w); w)
    ls = kkt.linear_solver
    ls.together === nothing || return solve_kkt_together!(kkt, w, M)
    foreach(b -> keep_error!(() -> solve_kkt!(column(kkt, b), column(w, b)), ls, b), M)
    return w
end
mul!(w::AbstractKKTVector, kkt::AbstractKKTSystem, x::AbstractKKTVector, alpha, beta, M) =
    (foreach_column(mul!, M, w, kkt, x, alpha, beta); w)
jtprod!(y, kkt::AbstractKKTSystem, x, M) = (foreach_column(jtprod!, M, y, kkt, x); y)
initialize!(kkt::AbstractKKTSystem, M) = foreach_column(initialize!, M, kkt)
build_kkt!(kkt::AbstractKKTSystem, M) = foreach_column(build_kkt!, M, kkt)
compress_jacobian!(kkt::AbstractKKTSystem, M) = foreach_column(compress_jacobian!, M, kkt)
compress_hessian!(kkt::AbstractKKTSystem, M) = foreach_column(compress_hessian!, M, kkt)
regularize_diagonal!(kkt::AbstractKKTSystem, primal, dual, M) = foreach_column(regularize_diagonal!, M, kkt, primal, dual)
mul_hess_blk!(wx, kkt::AbstractKKTSystem, t, M) = foreach_column(mul_hess_blk!, M, wx, kkt, t)
reduce_rhs!(kkt::AbstractKKTSystem, w::AbstractKKTVector, M) = foreach_column(reduce_rhs!, M, kkt, w)
finish_aug_solve!(kkt::AbstractKKTSystem, w::AbstractKKTVector, M) = foreach_column(finish_aug_solve!, M, kkt, w)
set_aug_diagonal!(kkt::AbstractKKTSystem, M) = foreach_column(set_aug_diagonal!, M, kkt)
set_aug_diagonal!(kkt::AbstractKKTSystem, reg, du, x_lr, xl_r, x_ur, xu_r, zl_r, zu_r, M) =
    foreach_column(set_aug_diagonal!, M, kkt, reg, du, x_lr, xl_r, x_ur, xu_r, zl_r, zu_r)

"""
    solve_kkt_together!(kkt, w, M)

Solve the KKT systems of the batch `kkt` with the linear solver of all instances: reduce the
right-hand sides, solve the linear systems together, and complete the solutions. The result of
an instance whose solve fails (its `member_error`) is not a solution.
"""
function solve_kkt_together!(kkt::AbstractReducedKKTSystem, w::AbstractKKTVector, M)
    reduce_rhs!(kkt, w, M)
    solve!(kkt.linear_solver, _rows(full(w), 1:size(primal_dual(w), 1)), M)
    finish_aug_solve!(kkt, w, M)
    return w
end
function solve_kkt_together!(kkt::SparseCondensedKKTSystem, w::AbstractKKTVector, M)
    condense_rhs!(kkt, w, M)
    solve!(kkt.linear_solver, _rows(full(w), 1:size(kkt.hess_com, 1)), M)
    expand_solution!(kkt, w, M)
    return w
end
