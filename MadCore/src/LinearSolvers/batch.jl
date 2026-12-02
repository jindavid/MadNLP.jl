# Linear solvers of the instances of a batch, factorized and solved together.
#
# The instances of a batch run their per-instance code as tasks (`run_tasks!`). The linear
# solver of an instance is a member of a batch linear solver: a factorization or a solve is a
# request that waits until every task of the batch waits on a request or has finished, and then
# the waiting requests run together, in one call of the batch linear solver per kind of request.
# The inertia correction and the iterative refinement of each instance are those of a solve
# alone; they run in rounds over the instances that need them.

"""
    BatchScheduler()

Runs a function of each instance of a batch as a task ([`run_tasks!`](@ref)) and runs the
requests of the tasks ([`request!`](@ref)) together, once every task waits on a request or has
finished.
"""
mutable struct BatchScheduler
    active::Bool
    running::Int # tasks neither waiting on a request nor finished
    requests::Vector{Any}
    resumed::Condition
end
BatchScheduler() = BatchScheduler(false, 0, Any[], Condition())

struct BatchRequest
    run!::Any
    batch::Any
    item::Any
    error::Base.RefValue{Any}
end

"""
    run_tasks!(f, scheduler::BatchScheduler, items)

Call `f(item)` for each of `items`, each in a task, and wait for all of them. Then rethrow the
first exception that a task did not catch.
"""
function run_tasks!(f, scheduler::BatchScheduler, items)
    scheduler.active && throw(ArgumentError("the tasks of a batch scheduler do not nest"))
    tasks = [Task(() -> _run_task(f, scheduler, item)) for item in items]
    scheduler.active = true
    scheduler.running = length(tasks)
    failed = nothing
    try
        foreach(schedule, tasks)
        for task in tasks
            try
                wait(task)
            catch e
                e isa TaskFailedException || rethrow()
                failed === nothing && (failed = e.task)
            end
        end
    finally
        scheduler.active = false
        scheduler.running = 0
        empty!(scheduler.requests)
    end
    failed === nothing || throw(failed.result)
    return
end

function _run_task(f, scheduler::BatchScheduler, item)
    try
        f(item)
    finally
        scheduler.running -= 1
        scheduler.running == 0 && !isempty(scheduler.requests) && _run_requests!(scheduler)
    end
    return
end

"""
    request!(run!, scheduler::BatchScheduler, batch, item)

Run `run!(batch, items)` for `item` together with the items of the other requests with the same
`run!` and `batch`, once every task of [`run_tasks!`](@ref) waits on a request or has finished.
Outside of `run_tasks!`, run `run!(batch, (item,))` at once. An exception of `run!` is rethrown
by each of its requests.
"""
function request!(run!, scheduler::BatchScheduler, batch, item)
    if !scheduler.active
        run!(batch, (item,))
        return
    end
    request = BatchRequest(run!, batch, item, Ref{Any}(nothing))
    push!(scheduler.requests, request)
    scheduler.running -= 1
    if scheduler.running == 0
        _run_requests!(scheduler)
    else
        wait(scheduler.resumed)
    end
    request.error[] === nothing || throw(request.error[])
    return
end

# Run the waiting requests, one call per `run!` and `batch`, in the order of their first request,
# then resume the tasks that wait on them.
function _run_requests!(scheduler::BatchScheduler)
    requests = scheduler.requests
    scheduler.requests = Any[]
    scheduler.running += length(requests)
    try
        while !isempty(requests)
            first_request = first(requests)
            same(r) = r.run! === first_request.run! && r.batch === first_request.batch
            group = filter(same, requests)
            requests = filter(!same, requests)
            try
                first_request.run!(first_request.batch, [r.item for r in group])
            catch e
                foreach(r -> r.error[] = e, group)
            end
        end
    finally
        notify(scheduler.resumed)
    end
    return
end

"""
    AbstractBatchLinearSolver{T}

The linear solver of a batch: the linear solver of each instance is a member of it
([`BatchMemberSolver`](@ref)), and the factorizations and solves of the members run together.
A subtype `BLS` is built as `BLS{T}(scheduler::BatchScheduler)`, has the field `scheduler`, and
implements

  - `add_member!(batch, linear_solver, A; opt, logger)`: a new member for the matrix `A`,
    which an instance alone would factorize with `create_linear_solver(linear_solver, A; opt, logger)`;
  - `factorize_members!(batch, members)` and `solve_members!(batch, members)`: factorize the
    matrices of `members`, and solve their systems (right-hand side `member.rhs`, overwritten);
  - `is_inertia(batch)`, `inertia(batch, member)`, `improve!(batch, member)`, `introduce(batch)`,
    and optionally `is_factorized(batch, member)` (default `true`) and `analyze!(batch, member)`
    (default `false`).

An exception for one member only is stored in `member.error`, and rethrown by that member.

A subtype may also factorize and solve on arrays with one column per member
([`batch_values`](@ref), [`factorize_batch!`](@ref), [`solve_batch!`](@ref)), and set itself up
on the task that runs the batch ([`prepare_batch!`](@ref)).
"""
abstract type AbstractBatchLinearSolver{T} end

"""
    BatchMember{LS}

Selects, as the option `linear_solver` of an instance of a batch, a member of a batch linear
solver for the linear solver `LS`. Its options are [`BatchMemberOptions`](@ref).
"""
struct BatchMember{LS} end

"""
    BatchMemberOptions(batch::AbstractBatchLinearSolver, options)

The options of [`BatchMember`](@ref): the batch linear solver, and the options of the linear
solver of the instances. A copy of these options belongs to the same batch.
"""
struct BatchMemberOptions{O} <: AbstractOptions
    batch::AbstractBatchLinearSolver
    inner::O
end

Base.deepcopy_internal(o::BatchMemberOptions, dict::IdDict) =
    BatchMemberOptions(o.batch, Base.deepcopy_internal(o.inner, dict))
set_block_structure!(o::BatchMemberOptions, n_primal::Integer, n_dual::Integer) =
    (set_block_structure!(o.inner, n_primal, n_dual); o)
set_permutation!(o::BatchMemberOptions, perm) = BatchMemberOptions(o.batch, set_permutation!(o.inner, perm))

input_type(::Type{BatchMember{LS}}) where {LS} = input_type(LS)
is_supported(::Type{BatchMember{LS}}, ::Type{T}) where {LS, T <: AbstractFloat} = is_supported(LS, T)
create_linear_solver(::Type{BatchMember{LS}}, A; opt::BatchMemberOptions, logger = MadNLPLogger()) where {LS} =
    add_member!(opt.batch, LS, A; opt = opt.inner, logger)

"""
    BatchMemberSolver

The linear solver of one instance of a batch: its factorizations and solves are requests
([`request!`](@ref)) to its batch linear solver.
"""
mutable struct BatchMemberSolver{T, B <: AbstractBatchLinearSolver{T}} <: AbstractLinearSolver{T}
    batch::B
    index::Int
    rhs::Any
    error::Any
end
BatchMemberSolver(batch::AbstractBatchLinearSolver{T}, index::Integer) where {T} =
    BatchMemberSolver{T, typeof(batch)}(batch, index, nothing, nothing)

function _request!(run!, member::BatchMemberSolver)
    request!(run!, member.batch.scheduler, member.batch, member)
    e = member.error
    e === nothing && return
    member.error = nothing
    throw(e)
end

factorize!(member::BatchMemberSolver) = (_request!(factorize_members!, member); member)
function _solve_member!(member::BatchMemberSolver, x::AbstractVecOrMat)
    member.rhs = x
    try
        _request!(solve_members!, member)
    finally
        member.rhs = nothing
    end
    return x
end
# a vector and a matrix apart: the method of AbstractLinearSolver for a matrix would be ambiguous
solve_linear_system!(member::BatchMemberSolver, x::AbstractVector) = _solve_member!(member, x)
solve_linear_system!(member::BatchMemberSolver, X::AbstractMatrix) = _solve_member!(member, X)
is_inertia(member::BatchMemberSolver) = is_inertia(member.batch)
inertia(member::BatchMemberSolver) = inertia(member.batch, member)
improve!(member::BatchMemberSolver) = improve!(member.batch, member)
is_factorized(member::BatchMemberSolver) = is_factorized(member.batch, member)
analyze!(member::BatchMemberSolver) = analyze!(member.batch, member)
introduce(member::BatchMemberSolver) = introduce(member.batch)
is_factorized(::AbstractBatchLinearSolver, member) = true
analyze!(::AbstractBatchLinearSolver, member) = false

"""
    LoopBatchSolver{T}(scheduler::BatchScheduler)

The batch linear solver whose members factorize and solve with their own linear solver, one
after the other, each as in a solve of its instance alone. The reference for batch linear
solvers.
"""
struct LoopBatchSolver{T} <: AbstractBatchLinearSolver{T}
    scheduler::BatchScheduler
    solvers::Vector{AbstractLinearSolver{T}}
    members::Vector{BatchMemberSolver{T}}  # the member of each solver
    matrices::Vector{Any}                  # and its matrix
    values::Base.RefValue{Any}             # `batch_values` and whether the matrices share it, once it is taken
    last::Vector{Int}                      # the members of the last `factorize_batch!`
end
LoopBatchSolver{T}(scheduler::BatchScheduler) where {T} =
    LoopBatchSolver{T}(scheduler, AbstractLinearSolver{T}[], BatchMemberSolver{T}[], Any[], Ref{Any}(nothing), Int[])

function add_member!(batch::LoopBatchSolver, linear_solver, A; opt, logger = MadNLPLogger())
    batch.values[] === nothing ||
        throw(ArgumentError("a LoopBatchSolver takes no new member once its values are taken (batch_values)"))
    push!(batch.solvers, create_linear_solver(linear_solver, A; opt, logger))
    push!(batch.matrices, A)
    push!(batch.members, BatchMemberSolver(batch, length(batch.solvers)))
    return last(batch.members)
end

function _foreach_member(f, members)
    for member in members
        try
            f(member)
        catch e
            member.error = e
        end
    end
    return
end
factorize_members!(batch::LoopBatchSolver, members) =
    _foreach_member(m -> factorize!(batch.solvers[m.index]), members)
solve_members!(batch::LoopBatchSolver, members) =
    _foreach_member(m -> solve_linear_system!(batch.solvers[m.index], m.rhs), members)

is_inertia(batch::LoopBatchSolver) = all(is_inertia, batch.solvers)
inertia(batch::LoopBatchSolver, member::BatchMemberSolver) = inertia(batch.solvers[member.index])
improve!(batch::LoopBatchSolver, member::BatchMemberSolver) = improve!(batch.solvers[member.index])
is_factorized(batch::LoopBatchSolver, member::BatchMemberSolver) = is_factorized(batch.solvers[member.index])
analyze!(batch::LoopBatchSolver, member::BatchMemberSolver) = analyze!(batch.solvers[member.index])
introduce(batch::LoopBatchSolver) =
    isempty(batch.solvers) ? "batch of linear solvers" : "batch of $(introduce(first(batch.solvers)))"

# The batched interface: a batch linear solver that keeps the data of its members in arrays with
# one column per member also factorizes and solves on these arrays, in one call each.

"""
    prepare_batch!(batch::AbstractBatchLinearSolver)

Called once all members of `batch` are added, on the task that will run the batch: a batch
linear solver whose calls are cheaper on the task that set it up sets itself up here. Does
nothing by default.
"""
prepare_batch!(::AbstractBatchLinearSolver) = nothing

"""
    batch_values(batch::AbstractBatchLinearSolver)

The values of the matrices of the members, as the matrix that `batch` factorizes: column `b` is
the values of the matrix of member `b`, in the order of its nonzeros. It may be the memory of the
matrices of the members themselves. Once it is taken, no member can be added.
"""
function batch_values end

"""
    factorize_batch!(batch::AbstractBatchLinearSolver, active::AbstractVector{<:Integer}) -> all_ok::Bool

Factorize together the matrices of the members `active` (their indices), with the values in
[`batch_values`](@ref), and return whether every factorization succeeded. The other members keep
their factorization. Unlike `factorize_members!`, it does not find out which members failed nor
the inertia of each: after a failure every member of `active` counts as not factorized, and
[`batch_inertia`](@ref) gives the sum of the inertias, which is the inertia of a member only if
it is alone in `active`. Where [`has_member_inertia`](@ref) holds, `inertia` of each member of a
call that succeeded is that of its own matrix.
"""
function factorize_batch! end

"""
    has_member_inertia(batch::AbstractBatchLinearSolver) -> Bool

Whether, after a [`factorize_batch!`](@ref) of any number of members that succeeded, `inertia`
of each of these members is the inertia of its own matrix, as after `factorize_members!`.
`false` by default: a caller that needs the inertia of each member then factorizes with
`factorize_members!`.
"""
has_member_inertia(::AbstractBatchLinearSolver) = false

"""
    batch_inertia(batch::AbstractBatchLinearSolver) -> (num_pos, num_neg)

The numbers of positive and of negative eigenvalues of the matrices of the last
[`factorize_batch!`](@ref), summed over its members, if it succeeded.
"""
function batch_inertia end

"""
    solve_batch!(batch::AbstractBatchLinearSolver, X::AbstractMatrix, active::AbstractVector{<:Integer}) -> X

Solve together the systems of the members `active` (their indices), factorized before: column
`b` of `X`, which has one column per member of `batch`, is the right-hand side of member `b` and
is overwritten with its solution. The other columns are not changed. A batch linear solver that
solves member by member stores an exception for one member only in the `error` of that member,
which the caller takes ([`take_error!`](@ref)).
"""
function solve_batch! end

"""
    take_error!(member::BatchMemberSolver)

The exception that the last call stored for `member` alone, or `nothing`; the member no longer
holds it.
"""
function take_error!(member::BatchMemberSolver)
    e = member.error
    member.error = nothing
    return e
end

# The batched interface of the LoopBatchSolver: each member is factorized and solved by its own
# solver, as in `factorize_members!` and `solve_members!`, on the columns of the arrays.

# The values of the matrix of a member, as a vector that shares its memory.
_member_values(A::AbstractSparseMatrix) = nonzeros(A)
_member_values(A::AbstractMatrix) = vec(A)

# The vectors `columns` as the columns of one matrix that shares their memory, if they are
# `Vector`s that lie in memory one after the other; `nothing` otherwise.
function _adjacent_columns(columns::Vector)
    v = first(columns)
    n = length(v)
    (n > 0 && all(c -> c isa Vector && length(c) == n, columns)) || return nothing
    for (b, c) in enumerate(columns)
        UInt(pointer(c)) == UInt(pointer(v)) + (b - 1) * n * sizeof(eltype(v)) || return nothing
    end
    return reshape(_madnlp_unsafe_wrap(v, n * length(columns)), n, length(columns))
end

"""
    batch_values(batch::LoopBatchSolver)

The values of the matrices of the members as one matrix. It is the memory of the matrices
themselves if their values lie in memory one after the other, member after member, as those of
the instances of a batch model do; otherwise [`factorize_batch!`](@ref) copies the column of a
member to its matrix before it factorizes it.
"""
function batch_values(batch::LoopBatchSolver)
    batch.values[] === nothing || return first(batch.values[])
    isempty(batch.matrices) && throw(ArgumentError("a LoopBatchSolver without members has no values"))
    columns = map(_member_values, batch.matrices)
    all(c -> length(c) == length(first(columns)), columns) ||
        throw(ArgumentError("batch_values of a LoopBatchSolver needs members whose matrices have one sparsity pattern"))
    values = _adjacent_columns(columns)
    shared = values !== nothing
    if !shared
        values = similar(first(columns), length(first(columns)), length(columns))
        foreach((b, c) -> copyto!(view(values, :, b), c), eachindex(columns), columns)
    end
    batch.values[] = (values, shared)
    return values
end

# Each member is factorized by its own solver: its result and its inertia are those of its matrix.
has_member_inertia(::LoopBatchSolver) = true

function factorize_batch!(batch::LoopBatchSolver, active::AbstractVector{<:Integer})
    values = batch_values(batch)
    shared = last(batch.values[])::Bool
    copyto!(resize!(batch.last, length(active)), active)
    all_ok = true
    for b in active
        try
            shared || copyto!(_member_values(batch.matrices[b]), view(values, :, b))
            factorize!(batch.solvers[b])
        catch e
            e isa InterruptException && rethrow()
            # `factorize_members!` finds the member that failed, and its exception
            all_ok = false
        end
    end
    return all_ok
end

function batch_inertia(batch::LoopBatchSolver)
    num_pos, num_neg = 0, 0
    for b in batch.last
        member_pos, _, member_neg = inertia(batch.solvers[b])
        num_pos += member_pos
        num_neg += member_neg
    end
    return (num_pos, num_neg)
end

# Column `b` of `X` as a vector that shares its memory, of the type of the vectors of the members.
_member_column(X::DenseMatrix, b::Integer) = _madnlp_unsafe_wrap(vec(X), size(X, 1), (b - 1) * size(X, 1) + 1)
_member_column(X::AbstractMatrix, b::Integer) = view(X, :, b)

function solve_batch!(batch::LoopBatchSolver, X::AbstractMatrix, active::AbstractVector{<:Integer})
    size(X, 2) == length(batch.solvers) || throw(
        DimensionMismatch("the right-hand sides of a LoopBatchSolver have one column per member: got $(size(X, 2)) columns for $(length(batch.solvers)) members"),
    )
    for b in active
        try
            solve_linear_system!(batch.solvers[b], _member_column(X, b))
        catch e
            e isa InterruptException && rethrow()
            batch.members[b].error = e
        end
    end
    return X
end

"""
    CUDSSBatchSolver{T}(scheduler::BatchScheduler)

The batch linear solver of cuDSS on NVIDIA GPUs, for members with the linear solver
[`CUDSSSolver`](@ref) whose matrices have one sparsity pattern: they are the matrices of one
uniform batch of cuDSS, so a factorization or a solve of any number of members can be one call
of cuDSS. It is the option `batch_linear_solver = CUDSSBatchSolver` of a batch of models on an
NVIDIA GPU. Implemented in the extension loaded by CUDACore, cuBLAS, cuSOLVER, cuSPARSE and CUDSS.

The options of the members are those of `CUDSSSolver`, the same for all members; the Cholesky
and the LDLᵀ factorizations are supported, and the options that redo the analysis for one
matrix are not (`cudss_analysis_each_factorization`, `cudss_reanalyze_on_improve`). cuDSS is set
up when all members are known, by [`prepare_batch!`](@ref) on the task that runs the batch or at
the first factorization: it analyses and factorizes every matrix once at that factorization (as
with `cudss_deferred_analysis`), and factorizes the members it is asked for from then on.

If the values of the matrices of the members lie side by side in one array, member after member,
cuDSS reads them there; otherwise the values of the members that are factorized are copied to
an array of the solver. The right-hand sides of a solve are read in place under the same
condition, when every member is solved.

`factorize_members!` reports the success and the inertia of each member as `CUDSSSolver` does
for its matrix alone. cuDSS reports them for the matrices of a call together (whether a
factorization failed, and the sum of the inertias), so:

  - Cholesky: one call if every member succeeds. A call that fails is repeated on the halves of
    its members, down to the members that failed: at most `1 + 2 f ⌈log₂ k⌉` calls for `f`
    failures among `k` members, and one host read each.
  - LDLᵀ: one call for each member, with two host reads, since the sum of the inertias does not
    tell the inertia of each matrix.

`solve_members!` is one call of cuDSS for each column of the right-hand sides. Members whose
factorization failed are not solved: their right-hand side is left as it is. Under the batch
scheduler, where the task of each member works on a stream of its own, the device is
synchronized before and after each call of cuDSS.

[`batch_values`](@ref), [`factorize_batch!`](@ref), [`batch_inertia`](@ref) and
[`solve_batch!`](@ref) factorize and solve in one call of cuDSS each, on arrays with one column
per member, for callers that can tell from the sum of the inertias what they need. After a
Cholesky factorization of several members that succeeded, each has the inertia of a positive
definite matrix ([`has_member_inertia`](@ref)). On the task that set cuDSS up, these calls do
not synchronize the device.
"""
abstract type CUDSSBatchSolver{T} <: AbstractBatchLinearSolver{T} end
backend_package(::Type{<:CUDSSBatchSolver}) = "CUDA and CUDSS"
_extension_marker(::Type{<:CUDSSBatchSolver}, ::BatchScheduler) = CUDSSBatchSolver
