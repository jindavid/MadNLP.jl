#=
    LinearSolver's interface
=#
"""
    AbstractLinearSolver

Abstract type for linear solver targeting
the resolution of the linear system ``Ax=b``.
"""
abstract type AbstractLinearSolver{T} end
abstract type AbstractLapackSolver{T, Alg} <: AbstractLinearSolver{T} end

"""
    introduce(::AbstractLinearSolver)

Print the name of the linear solver.
"""
function introduce end

"""
    factorize!(::AbstractLinearSolver)

Factorize the matrix ``A`` and updates the factors
inside the `AbstractLinearSolver` instance.
"""
function factorize! end

"""
    solve_linear_system!(::AbstractLinearSolver, x::AbstractVector)

Solve the linear system ``Ax = b``.

This function assumes the linear system has been
factorized previously with [`factorize!`](@ref).
"""
function solve_linear_system! end

"""
    is_supported(solver,T)

Return `true` if `solver` supports the floating point
number type `T`.

# Examples
```julia-repl
julia> is_supported(UmfpackSolver,Float64)
true

julia> is_supported(LDLSolver,Float32)
true
```
"""
function is_supported(::Type{LS},::Type{T}) where {LS <: AbstractLinearSolver, T <: AbstractFloat}
    return false
end

"""
    is_async(::AbstractLinearSolver)

Return `true` if the linear solver runs asynchronously
i.e., the `factorize!` and `solve_linear_system!` functions return before
the factorization and solve operations are completed.
"""
function is_async(::AbstractLinearSolver)
    return false
end

"""
    is_factorized(::AbstractLinearSolver)

Return `true` if the last call to [`factorize!`](@ref) succeeded. The default
returns `true`; solvers that can detect a failed factorization overload it.
MadNLPCore does not call it; MadIPM uses it to detect a failed factorization.
"""
is_factorized(::AbstractLinearSolver) = true

"""
    is_inertia(::AbstractLinearSolver)

Return `true` if the linear solver supports the
computation of the inertia of the linear system.
"""
function is_inertia end

"""
    inertia(::AbstractLinearSolver)

Return the inertia `(num_pos, num_zero, num_neg)` of the linear system
as a tuple.

### Note
The inertia is defined as a tuple ``(num_pos, num_zero, num_neg)``,
with
- ``num_pos``: number of positive eigenvalues
- ``num_zero``: number of zero eigenvalues
- ``num_neg``: number of negative eigenvalues
"""
function inertia end

"""
    improve!(::AbstractLinearSolver)::Bool

Improve the factorization after a refined solve with it has failed. Return whether it changed: the
solve is then tried again.
"""
function improve! end

"""
    reset!(::AbstractLinearSolver)

Undo [`improve!`](@ref), and forget what earlier factorizations left for the next one, such as their pivots: another
instance of a batch, with a matrix of the same sparsity pattern, takes the place of the one that has ended. The
default does nothing.
"""
reset!(::AbstractLinearSolver) = nothing

"""
    analyze!(::AbstractLinearSolver)::Bool

Run the reordering and symbolic factorization now, if the solver would otherwise run them at
its next [`factorize!`](@ref), so that they are timed apart from the numeric factorization.
Return whether it ran them. The default runs nothing, and a solver's own symbolic phase then
counts in its factorization or its construction.
"""
analyze!(::AbstractLinearSolver) = false

"""
    set_block_structure!(opt, n_primal::Integer, n_dual::Integer) -> opt

Declare to a linear solver's option object the saddle-point partition
`(n_primal, n_dual)` of the matrix it is about to factorize (see
[`block_structure`](@ref)). The KKT system calls this *before* constructing the
solver, so the partition is available to the symbolic analysis and not only to
the numeric phase.

A solver that can exploit the partition declares mutable `n_primal` and/or
`n_dual` option fields, which are filled in here; for every other solver this is
a no-op, so no existing option type has to change.
"""
function set_block_structure!(opt, n_primal::Integer, n_dual::Integer)
    ismutable(opt) || return opt
    hasproperty(opt, :n_primal) && setproperty!(opt, :n_primal, Int(n_primal))
    hasproperty(opt, :n_dual)   && setproperty!(opt, :n_dual,   Int(n_dual))
    return opt
end

# Default function for AbstractKKTVector
function solve_linear_system!(s::AbstractLinearSolver, x::AbstractKKTVector)
    solve_linear_system!(s, full(x))
end

function solve_linear_system!(s::AbstractLinearSolver{T}, X::AbstractMatrix) where T
    n, nrhs = size(X)
    x = zeros(T, n)
    for i in 1:nrhs
        copyto!(x, 1, X, (i-1)*n + 1, n)
        solve_linear_system!(s, x)
        copyto!(X, (i-1)*n + 1, x, 1, n)
    end
end

"""
    LinearSolverBarrier{T} <: AbstractLinearSolver{T}

Wraps a linear solver behind an abstractly typed field, so a KKT system that stores it
has the same type for every linear solver. The interior-point code, which is specialized
on the KKT system type, is then compiled once and shared by all linear solvers; only the
calls forwarded below dispatch dynamically, a few times per iteration. They forward
through `Base.invokelatest`, so linear solver methods added by packages loaded later do
not invalidate the compiled interior-point code. Fields of the
wrapped solver are reachable as fields of the barrier; the solver itself is `wrapped`.

Once [`attach_counters!`](@ref) has given the barrier a `MadNLPCounters`, every
`solve_linear_system!` through it is counted in `triangular_solve_cnt` and timed in
`triangular_solve_time`.
"""
struct LinearSolverBarrier{T} <: AbstractLinearSolver{T}
    wrapped::AbstractLinearSolver{T}
    counters::Base.RefValue{Union{Nothing, MadNLPCounters}}
end
LinearSolverBarrier(s::AbstractLinearSolver{T}) where {T} =
    LinearSolverBarrier{T}(s, Ref{Union{Nothing, MadNLPCounters}}(nothing))
LinearSolverBarrier(s::LinearSolverBarrier) = s

# KKT system option `linear_solver_barrier`. With `Val(true)` (the default), the linear solver is
# wrapped in a `LinearSolverBarrier`. With `Val(false)`, it is stored with its own type, so calls
# on it are dispatched statically, as `juliac --trim` requires. Triangular solves are then not
# counted.
_barrier(::Val{true}, s) = LinearSolverBarrier(s)
_barrier(::Val{false}, s) = s

Base.getproperty(s::LinearSolverBarrier, name::Symbol) =
    name === :wrapped ? getfield(s, :wrapped) : getproperty(getfield(s, :wrapped), name)
Base.hasproperty(s::LinearSolverBarrier, name::Symbol) =
    name === :wrapped || hasproperty(getfield(s, :wrapped), name)

"""
    attach_counters!(linear_solver, cnt::MadNLPCounters)

Count and time the triangular solves of `linear_solver` in `cnt`. Only a
[`LinearSolverBarrier`](@ref) records them; for other solvers this does nothing.
"""
attach_counters!(s::LinearSolverBarrier, cnt::MadNLPCounters) = (getfield(s, :counters)[] = cnt; nothing)
attach_counters!(s, cnt) = nothing

function _timed_triangular_solve!(s::LinearSolverBarrier, x)
    cnt = getfield(s, :counters)[]
    cnt === nothing && return Base.invokelatest(solve_linear_system!, s.wrapped, x)
    cnt.triangular_solve_cnt += 1
    return @timed_region cnt :triangular_solve_time Base.invokelatest(solve_linear_system!, s.wrapped, x)
end

introduce(s::LinearSolverBarrier) = Base.invokelatest(introduce, s.wrapped)
factorize!(s::LinearSolverBarrier) = (Base.invokelatest(factorize!, s.wrapped); s)
solve_linear_system!(s::LinearSolverBarrier, x::AbstractVector) = _timed_triangular_solve!(s, x)
solve_linear_system!(s::LinearSolverBarrier, x::AbstractKKTVector) = _timed_triangular_solve!(s, x)
solve_linear_system!(s::LinearSolverBarrier, X::AbstractMatrix) = _timed_triangular_solve!(s, X)
is_factorized(s::LinearSolverBarrier) = Base.invokelatest(is_factorized, s.wrapped)::Bool
is_inertia(s::LinearSolverBarrier) = Base.invokelatest(is_inertia, s.wrapped)::Bool
inertia(s::LinearSolverBarrier) = Base.invokelatest(inertia, s.wrapped)
improve!(s::LinearSolverBarrier) = Base.invokelatest(improve!, s.wrapped)::Bool
reset!(s::LinearSolverBarrier) = Base.invokelatest(reset!, s.wrapped)
analyze!(s::LinearSolverBarrier) = Base.invokelatest(analyze!, s.wrapped)::Bool
is_async(s::LinearSolverBarrier) = Base.invokelatest(is_async, s.wrapped)::Bool

#=
    The linear solver of a batch

The calls of a batch take a mask `M` of instances, or an instance `b`. The linear solver of a batch
of one is that of its instance; the linear solver of several instances is a `BatchLinearSolver`.
=#
function factorize!(ls::AbstractLinearSolver, M)
    for b in M
        factorize!(column(ls, b))
    end
    return ls
end
is_factorized(ls::AbstractLinearSolver, b) = is_factorized(column(ls, b))
inertia(ls::AbstractLinearSolver, b) = inertia(column(ls, b))
improve!(ls::AbstractLinearSolver, b) = improve!(column(ls, b))
reset!(ls::AbstractLinearSolver, b) = reset!(column(ls, b))
member_error(::AbstractLinearSolver, b) = nothing
forget_errors!(::AbstractLinearSolver) = nothing

"""
    BatchLinearSolver{T} <: AbstractLinearSolver{T}

The linear solver of a batch of several instances. Each instance has a linear solver of its own,
`column(ls, b)`, or all have one, `ls.together`, that factorizes and solves their matrices in one
call ([`factorizes_batches`](@ref)); the members are then barriers of that solver, with the counters
of their instances.

An exception of a linear solver ends only the instances of its call: `member_error(ls, b)` is that
of the last factorization or solve of instance `b`, or `nothing`.
"""
struct BatchLinearSolver{T} <: AbstractLinearSolver{T}
    members::Vector{LinearSolverBarrier{T}}
    together::Union{Nothing, AbstractLinearSolver{T}}
    errors::Vector{Any}
end
BatchLinearSolver(members::Vector{LinearSolverBarrier{T}}, together = nothing) where {T} =
    BatchLinearSolver{T}(members, together, Vector{Any}(nothing, length(members)))
BatchLinearSolver(ls::AbstractLinearSolver) = BatchLinearSolver([LinearSolverBarrier(ls) for _ in 1:nbatch(ls)], ls)

"""
    factorizes_batches(linear_solver::Type, opt)

Whether the linear solver `linear_solver` with the options `opt` factorizes the matrices of the
instances of a batch together. By default (`false`), each instance has a linear solver of its own.
A linear solver for which it is `true` implements, besides the methods for one matrix:

- `create_linear_solver(linear_solver, A::BatchCSC; opt, logger)`, the solver `ls` of the matrices
  of the instances ([`BatchCSC`](@ref)), whose values a factorization reads in `nonzeros(A)`, and
  its number of instances `nbatch(ls)`;
- `factorize!(ls, M)`, for the instances `b` in `M`, and `solve!(ls, X, M)`, which overwrites the
  columns `b` of the matrix `X` with the solutions of their systems; the factors and the columns of
  the other instances do not change;
- `is_factorized(ls, b)`, `inertia(ls, b)` and `improve!(ls, b)`, for instance `b`;
- `introduce(ls)` and `is_inertia(ls)`, and if it runs asynchronously `is_async(ls)`;
- optionally `reset!(ls, b)`, for instance `b`, and [`solve_scaled!`](@ref).

The uniform batch of cuDSS (`CUDSSSolver`) is such a solver.
"""
factorizes_batches(linear_solver, opt) = false

nbatch(ls::BatchLinearSolver) = length(ls.members)
column(ls::BatchLinearSolver, b) = ls.members[b]
member_error(ls::BatchLinearSolver, b) = ls.errors[b]
# at the start of another solve, whose first step may be a solve with the last factorization
forget_errors!(ls::BatchLinearSolver) = fill!(ls.errors, nothing)

# Call `f()` and keep its exception, but not an interrupt, as that of the instances `M`.
function keep_error!(f, ls::BatchLinearSolver, M)
    try
        f()
    catch e
        e isa InterruptException && rethrow()
        foreach(b -> ls.errors[b] = e, M)
    end
    return
end
function factorize!(ls::BatchLinearSolver, M)
    foreach(b -> ls.errors[b] = nothing, M)
    if ls.together === nothing
        foreach(b -> keep_error!(() -> factorize!(ls.members[b]), ls, b), M)
    else
        keep_error!(() -> Base.invokelatest(factorize!, ls.together, M), ls, M)
    end
    return ls
end
# with the linear solver of all instances
function solve!(ls::BatchLinearSolver, X, M)
    for b in M
        cnt = getfield(ls.members[b], :counters)[]
        cnt === nothing || (cnt.triangular_solve_cnt += 1)
    end
    keep_error!(() -> Base.invokelatest(solve!, ls.together, X, M), ls, M)
    return X
end
_of_instance(f, ls::BatchLinearSolver, b) = ls.together === nothing ? f(ls.members[b]) : Base.invokelatest(f, ls.together, b)
is_factorized(ls::BatchLinearSolver, b) = _of_instance(is_factorized, ls, b)::Bool
inertia(ls::BatchLinearSolver, b) = _of_instance(inertia, ls, b)
improve!(ls::BatchLinearSolver, b) = _of_instance(improve!, ls, b)::Bool
reset!(ls::BatchLinearSolver, b) = _of_instance(reset!, ls, b)
introduce(ls::BatchLinearSolver) = introduce(first(ls.members))
is_inertia(ls::BatchLinearSolver) = is_inertia(first(ls.members))
is_async(ls::BatchLinearSolver) = is_async(first(ls.members))

#=
    Iterator's interface
=#
abstract type AbstractIterator{T} end

# For an iterator whose refinements may stop early (`waiting` in solve_refine!)
is_unfinished(::AbstractIterator, b) = false
forget_unfinished!(::AbstractIterator) = nothing
# For the instances `M` that start in the place of others
reset!(::AbstractIterator, M) = nothing

"""
    solve_refine!(x::VT, ::AbstractIterator, b::VT, w::VT; max_iter_factor = 1) where {VT <: AbstractKKTVector}
    solve_refine!(x::VT, ::AbstractIterator, b::VT, w::VT, M; max_iter_factor = 1, waiting = 0) where {VT <: AbstractKKTVector}

Solve the linear system ``Ax = b`` using iterative
refinement. The object `AbstractIterator` stores an instance
of a [`AbstractLinearSolver`](@ref) for the backsolve
operations. Return whether the solve succeeded. The iterator multiplies the largest number of its
refinement steps by `max_iter_factor`, and sets the number of steps in the field `ir` of the
`MadNLPCounters` with which it is built.

The method with a mask `M` solves the systems of these instances of a batch and returns a vector with
whether the solve of each instance succeeded; `max_iter_factor` is a number, or a `BatchVector` with a
number per instance. An iterator that has only the first method refines the solves of one problem.

The method with a mask takes the keyword `waiting`. It may ignore its value, or stop when at most `waiting`
instances need more steps. Then `is_unfinished(iterator, b)` is true for these, the next call for them goes on
from their `x` and `w`, and `forget_unfinished!(iterator)` ends all such refinements.

### Notes
This function assumes the matrix stored in the linear solver
has been factorized previously.

"""
function solve_refine! end

# LinearSolverExceptions
struct SymbolicException <: Exception end
struct FactorizationException <: Exception end
struct SolveException <: Exception end
struct InertiaException <: Exception end
LinearSolverException=Union{SymbolicException,FactorizationException,SolveException,InertiaException}

@enum(
    LinearFactorization::Int,
    BUNCHKAUFMAN = 1,
    LU = 2,
    QR = 3,
    CHOLESKY = 4,
    LDL = 5,
    EVD = 6,
)

# iterative solvers
include("backsolve.jl")
include("gmres.jl")

# The iterators that refine the solves of a batch. For a batch of one, the result is whether its solve succeeded.
const BatchIterator = Union{RichardsonIterator, KrylovIterator}
solve_refine!(x::VT, iterator::BatchIterator, b::VT, w::VT; max_iter_factor = 1) where {VT} =
    only(solve_refine!(x, iterator, b, w, allcolumns(x); max_iter_factor))

# The flags of `B` instances for the refined solves of a solver: whether the last solve succeeded, and
# whether it is tried again
refinement_flags(iterator::BatchIterator, B) = (iterator.solved, iterator.retry)
refinement_flags(::AbstractIterator, B) = (BatchVector(fill(false, B)), Mask(B))

# An iterator with the method for one system only refines the solves of one instance.
function solve_refine!(x::VT, iterator::AbstractIterator, b::VT, w::VT, M; max_iter_factor = 1, waiting = 0) where {VT}
    nbatch(x) == 1 || throw(ArgumentError("$(nameof(typeof(iterator))) refines the solve of one instance. For a batch, it needs a method `solve_refine!(x, iterator, b, w, M)`"))
    return BatchVector([solve_refine!(column(x, 1), iterator, column(b, 1), column(w, 1); max_iter_factor = column(max_iter_factor, 1))])
end

#=
    DEFAULT SOLVERS
=#

# dense solvers
include("lapack_common.jl")
include("gesdd.jl")
include("lapack.jl")
include("syevr.jl")

# sparse solvers, implemented in package extensions
include("markers.jl")
include("scaling.jl")
include("ordering.jl")
