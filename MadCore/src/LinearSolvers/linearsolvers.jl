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


function improve! end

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

#=
    The linear solver of a batch

The KKT systems of the instances of a batch share their structure; a linear solver of a batch
has one member per instance, and member `b` factorizes the matrix of instance `b`. A linear
solver is a batch of one, its own member: on a batch of one, the calls below are the calls of
a single solve.
=#

"""
    member(ls::AbstractLinearSolver, b)

The linear solver of instance `b`. A linear solver is the batch of one solver, itself.
"""
member(ls::AbstractLinearSolver, b) = (b == 1 || throw(BoundsError(ls, b)); ls)

"""
    factorize!(ls::AbstractLinearSolver, M)

Factorize the matrices of the instances of the mask `M`; the other members keep their factors.
The status of member `b` is then [`is_factorized`](@ref)`(ls, b)` and [`inertia`](@ref)`(ls, b)`.
"""
function factorize!(ls::AbstractLinearSolver, M)
    for b in M
        factorize!(member(ls, b))
    end
    return ls
end

"""
    solve!(ls::AbstractLinearSolver, X, M)

For each instance `b` of the mask `M`, overwrite column `b` of the batch `X` with the solution
of the system of instance `b`, factorized before; the other columns are not changed. (A matrix
`X` that is not a batch holds several right-hand sides of one system:
`solve_linear_system!(ls, X)`.)
"""
function solve!(ls::AbstractLinearSolver, X, M)
    for b in M
        solve_linear_system!(member(ls, b), column(X, b))
    end
    return X
end

is_factorized(ls::AbstractLinearSolver, b) = is_factorized(member(ls, b))
inertia(ls::AbstractLinearSolver, b) = inertia(member(ls, b))
improve!(ls::AbstractLinearSolver, b) = improve!(member(ls, b))

"""
    member_error(ls::AbstractLinearSolver, b)

The exception that the last factorization or a solve of member `b` threw, in a batch of several
instances, where the exception of a member ends only its instance; otherwise `nothing`. A linear
solver of one instance throws its exceptions.
"""
member_error(::AbstractLinearSolver, b) = nothing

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
    # The linear solvers of the instances of a batch of several instances, each the barrier of
    # one solver; empty for one solver. `wrapped` is then that of member 1, or, if `batched`,
    # the linear solver of all instances, whose members are its `BatchMember`s.
    members::Vector{LinearSolverBarrier{T}}
    error::Base.RefValue{Any} # the exception of a member, see member_error
    batched::Bool
end
LinearSolverBarrier(s::AbstractLinearSolver{T}) where {T} =
    LinearSolverBarrier{T}(s, Ref{Union{Nothing, MadNLPCounters}}(nothing), LinearSolverBarrier{T}[], Ref{Any}(nothing), false)
LinearSolverBarrier(s::LinearSolverBarrier) = s
"""
    LinearSolverBarrier(members::Vector{LinearSolverBarrier{T}})

The linear solver of a batch of several instances, member `b` the linear solver of instance `b`.
The exception of a member, in its factorization ([`factorize!`](@ref)`(ls, M)`) or in a solve of
the KKT system of its instance, is caught and kept ([`member_error`](@ref)): it ends only that
instance.
"""
LinearSolverBarrier(members::Vector{LinearSolverBarrier{T}}) where {T} =
    LinearSolverBarrier{T}(first(members).wrapped, Ref{Union{Nothing, MadNLPCounters}}(nothing), members, Ref{Any}(nothing), false)

"""
    batch_linear_solver(s::AbstractLinearSolver)

The barrier of the linear solver `s` of all instances of a batch, which factorizes
([`factorize!`](@ref)`(s, M)`) and solves ([`solve!`](@ref)`(s, X, M)`) the matrices of the
instances of a mask together, `X` a matrix with a column per instance. Its member `b` is
`BatchMember(s, b)`, with the result of instance `b`. An exception of `s` ends the instances of
its call.
"""
function batch_linear_solver(s::AbstractLinearSolver{T}) where {T}
    members = [LinearSolverBarrier(BatchMember(s, b)) for b in 1:nbatch(s)]
    return LinearSolverBarrier{T}(s, Ref{Union{Nothing, MadNLPCounters}}(nothing), members, Ref{Any}(nothing), true)
end

"""
    BatchMember(ls, b)

Member `b` of the linear solver `ls` of the instances of a batch: its status and inertia are
those of instance `b` in the last factorization of `ls` that took it ([`is_factorized`](@ref)`(ls, b)`,
[`inertia`](@ref)`(ls, b)`). It factorizes and solves within `ls` only.
"""
struct BatchMember{T, LS <: AbstractLinearSolver{T}} <: AbstractLinearSolver{T}
    batch::LS
    b::Int
end
is_factorized(m::BatchMember) = is_factorized(m.batch, m.b)
inertia(m::BatchMember) = inertia(m.batch, m.b)
improve!(m::BatchMember) = improve!(m.batch, m.b)
is_inertia(m::BatchMember) = is_inertia(m.batch)
introduce(m::BatchMember) = introduce(m.batch)
is_async(m::BatchMember) = is_async(m.batch)
factorize!(m::BatchMember) = throw(ArgumentError("a member of the linear solver of a batch is factorized by factorize!(ls, M)"))
solve_linear_system!(m::BatchMember, x::AbstractVector) =
    throw(ArgumentError("a member of the linear solver of a batch solves by solve!(ls, X, M)"))

"""
    is_batched(ls)

Whether `ls` is the barrier of a linear solver of all instances of a batch
([`batch_linear_solver`](@ref)).
"""
is_batched(ls) = false
is_batched(s::LinearSolverBarrier) = getfield(s, :batched)

"""
    factorizes_batches(linear_solver::Type, opt)

Whether the linear solver `linear_solver` with the options `opt` factorizes the matrices of the
instances of a batch together: its `create_linear_solver` takes a [`BatchCSC`](@ref). The default
is `false`: each instance has a linear solver of its own.
"""
factorizes_batches(linear_solver, opt) = false

Base.getproperty(s::LinearSolverBarrier, name::Symbol) =
    name === :wrapped ? getfield(s, :wrapped) : getproperty(getfield(s, :wrapped), name)
Base.hasproperty(s::LinearSolverBarrier, name::Symbol) =
    name === :wrapped || hasproperty(getfield(s, :wrapped), name)

_members(s::LinearSolverBarrier) = getfield(s, :members)
nbatch(s::LinearSolverBarrier) = max(1, length(_members(s)))
member(s::LinearSolverBarrier, b) = isempty(_members(s)) ? (b == 1 || throw(BoundsError(s, b)); s) : _members(s)[b]
member_error(s::LinearSolverBarrier, b) = getfield(member(s, b), :error)[]
function factorize!(s::LinearSolverBarrier, M)
    if isempty(_members(s))
        for b in M
            factorize!(member(s, b))
        end
        return s
    end
    if is_batched(s)
        for b in M
            getfield(_members(s)[b], :error)[] = nothing
        end
        try
            Base.invokelatest(factorize!, s.wrapped, M)
        catch e
            foreach(b -> record_error!(_members(s)[b], e), M)
        end
        return s
    end
    for b in M
        m = _members(s)[b]
        getfield(m, :error)[] = nothing
        try
            factorize!(m)
        catch e
            record_error!(m, e)
        end
    end
    return s
end

# The solves of the linear solver of all instances: counted for each instance, an exception kept
# by the members of the mask
function solve!(s::LinearSolverBarrier, X, M)
    is_batched(s) || return invoke(solve!, Tuple{AbstractLinearSolver, Any, Any}, s, X, M)
    for b in M
        cnt = getfield(_members(s)[b], :counters)[]
        cnt === nothing || (cnt.triangular_solve_cnt += 1)
    end
    try
        Base.invokelatest(solve!, s.wrapped, X, M)
    catch e
        foreach(b -> record_error!(_members(s)[b], e), M)
    end
    return X
end

"""
    record_error!(ls, e)

Keep the exception `e` of a solve with the linear solver `ls` of an instance of a batch of
several instances ([`member_error`](@ref)). An interrupt is thrown again.
"""
function record_error!(s::LinearSolverBarrier, e)
    e isa InterruptException && throw(e)
    getfield(s, :error)[] = e
    return
end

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
analyze!(s::LinearSolverBarrier) = Base.invokelatest(analyze!, s.wrapped)::Bool
is_async(s::LinearSolverBarrier) = Base.invokelatest(is_async, s.wrapped)::Bool

#=
    Iterator's interface
=#
abstract type AbstractIterator{T} end

"""
    solve_refine!(x::VT, ::AbstractIterator, b::VT, w::VT) where {VT <: AbstractKKTVector}

Solve the linear system ``Ax = b`` using iterative
refinement. The object `AbstractIterator` stores an instance
of a [`AbstractLinearSolver`](@ref) for the backsolve
operations.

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

#=
    DEFAULT SOLVERS
=#

# dense solvers
include("lapack_common.jl")
include("lapack.jl")

# sparse solvers, implemented in package extensions
include("markers.jl")
include("scaling.jl")
include("ordering.jl")
