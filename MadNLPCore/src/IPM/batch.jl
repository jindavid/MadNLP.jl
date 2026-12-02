"""
    MadNLPBatchSolver(models; batch_linear_solver = nothing, options...)

A batch of problem instances solved together: one [`MadNLPSolver`](@ref) per model in
`models`, each built with the same `options`. [`solve!`](@ref) sweeps over the instances, each
running instance taking one step of the interior-point method per sweep, and returns one
[`MadNLPExecutionStats`](@ref) per instance. Each instance follows the iterations of its own
solve: the results are those of `madnlp` on each model. An exception stops only the instance
that raised it, with the status a solve of that instance alone would end with.

With `batch_linear_solver`, a subtype of [`AbstractBatchLinearSolver`](@ref) such as
[`LoopBatchSolver`](@ref), the linear solver of each instance is a member of one batch linear
solver of that type, and the instances run their steps as tasks whose factorizations and solves
run together (see [`BatchScheduler`](@ref)).
"""
struct MadNLPBatchSolver{S <: AbstractMadNLPSolver, LS}
    instances::Vector{S}
    linear_solver::LS # the batch linear solver, or nothing
    scheduler::BatchScheduler
    model::Union{Nothing, NLPModels.AbstractBatchNLPModel} # the batch model, or nothing for a batch of models
    storage::Union{Nothing, BatchStorage} # the storage of the vectors of the instances of `model`
    stages::Union{Nothing, BatchStages} # the workspace of the batched stages, or nothing if the stages loop over the instances
end
MadNLPBatchSolver(instances::AbstractVector{<:AbstractMadNLPSolver}) =
    MadNLPBatchSolver(collect(instances), nothing, BatchScheduler(), nothing, nothing, nothing)

function MadNLPBatchSolver(
        models::AbstractVector{<:AbstractNLPModel{T}};
        batch_linear_solver = nothing, batch_stages::Union{Bool, Nothing} = nothing, kwargs...,
    ) where {T}
    isempty(models) && throw(ArgumentError("a batch needs at least one model"))
    batch_stages === true && throw(
        ArgumentError(
            "batch_stages = true needs a batch model (an NLPModels.AbstractBatchNLPModel, such as " *
                "BatchedModels(models)): the vectors of the solvers of a vector of models are not stored side by side",
        ),
    )
    scheduler = BatchScheduler()
    linear_solver = batch_linear_solver === nothing ? nothing : batch_linear_solver{T}(scheduler)
    # Each model is wrapped in a ModelBarrier, as in `madnlp`, so all instances share one
    # solver type and its compiled code.
    solvers = map(models) do model
        model = ModelBarrier(model)
        options = load_options(model; instance_options(kwargs)...)
        linear_solver === nothing || (options = batch_member_options(options, linear_solver))
        return build_solver(model, options)
    end
    linear_solver === nothing || prepare_batch!(linear_solver)
    return MadNLPBatchSolver(identity.(solvers), linear_solver, scheduler, nothing, nothing, nothing)
end

# The options of an instance whose linear solver is a member of `linear_solver`.
function batch_member_options(options, linear_solver::AbstractBatchLinearSolver)
    options.interior_point.linear_solver = BatchMember{options.interior_point.linear_solver}
    return merge(options, (linear_solver = BatchMemberOptions(linear_solver, options.linear_solver),))
end

# The options of one instance. A barrier rule keeps the state of a solve (its free or
# monotone mode), so each instance gets its own copy of one passed as an option.
instance_options(kwargs) = map(v -> v isa AbstractBarrierUpdate ? deepcopy(v) : v, NamedTuple(kwargs))

"""
    MadNLPBatchSolver(model::AbstractBatchNLPModel; batch_linear_solver = nothing, batch_stages = nothing, options...)

The batch of the instances of `model`, an `NLPModels.AbstractBatchNLPModel`, with the vectors
of its instances stored side by side. Each instance is a [`MadNLPSolver`](@ref) of a
[`BatchInstanceModel`](@ref) and runs the code of a single solve, but the vectors of its
callback, of its KKT system and of the solver itself that are allocated when it is built are
columns of arrays of `batch.storage`, a [`BatchStorage`](@ref) that holds each of them for
every instance: [`batch_array`](@ref) gives the matrix of a vector of the first instance.
(The values of the compressed KKT matrices, the vectors of a Krylov iterator and of the Schur
complement KKT system, and what the linear solver allocates are not stored there.)
`batch.model` is `model`.

The bounds of the instances must have one structure, so that their solvers have one layout:
an `ArgumentError` is thrown if a bound is infinite, a variable fixed or a constraint an
equality in some instances only.

With batched stages, the stages of the regular iteration that have a batched twin (the
evaluation of the derivatives with the termination tests, the line search, and the update of
the iterate) run each of their operations once, on the matrices of the storage, for all
instances in the regular phase, and evaluate `model` through the NLPModels batch API; the
instances follow the iterations of their own solves, with reductions over the vectors of an
instance rounded as the reduction over a matrix rounds them. An instance whose line search
leaves its ordinary path (the watchdog, a second order correction, a line search that fails)
runs the line search of one instance. `batch_stages = nothing` runs the stages batched where the
arrays of `model` are not `Array`s (on a GPU, where each operation is a kernel launch) and the
options are covered: a `SparseCallback` with a `SparseKKTSystem` or a
`SparseCondensedKKTSystem` and an exact Hessian (the default options, `ShiftedPreset` and
`CondensedPreset` on a sparse model). `batch_stages = true` runs them batched on any arrays,
and throws an `ArgumentError` for options that are not covered; `batch_stages = false` loops
over the instances. `batch.stages` is the workspace of the batched stages
([`BatchStages`](@ref)), or `nothing`.
"""
function MadNLPBatchSolver(
        model::NLPModels.AbstractBatchNLPModel{T};
        batch_linear_solver = nothing, batch_stages::Union{Bool, Nothing} = nothing, kwargs...,
    ) where {T}
    check_bound_structure(model)
    scheduler = BatchScheduler()
    linear_solver = batch_linear_solver === nothing ? nothing : batch_linear_solver{T}(scheduler)
    storage = BatchStorage(model)
    # A BatchInstanceModel calls its instance through a field of abstract type, as a
    # ModelBarrier does, so all instances share one solver type and its compiled code.
    solvers = map(batch_instances(model, storage)) do instance
        loaded = load_options(instance; instance_options(kwargs)...)
        options = linear_solver === nothing ? loaded : batch_member_options(loaded, linear_solver)
        return build_instance!(() -> build_solver(instance, options), storage, instance.index)
    end
    instances = identity.(solvers)
    # its members are known: the batch linear solver sets itself up on the task of the batch
    linear_solver === nothing || prepare_batch!(linear_solver)
    stages = create_batch_stages(batch_stages, instances, model, storage)
    return MadNLPBatchSolver(instances, linear_solver, scheduler, model, storage, stages)
end

instances(batch::MadNLPBatchSolver) = batch.instances
foreach_instance(f, batch::MadNLPBatchSolver) =
    batch.linear_solver === nothing ? foreach(f, batch.instances) : run_tasks!(f, batch.scheduler, batch.instances)
batch_size(batch::MadNLPBatchSolver) = length(batch.instances)

# The evaluate, step and update stages run batched (batch_ops.jl, batch_step.jl) where the batch
# has the workspace of the batched stages; otherwise they loop over the instances, as the other
# stages do.
function regular_stage!(stage!::typeof(evaluate_stage!), batch::MadNLPBatchSolver)
    stages = batch.stages
    stages === nothing ? invoke(regular_stage!, Tuple{Any, Any}, stage!, batch) : batched_evaluate_stage!(batch, stages)
    return
end
function regular_stage!(stage!::typeof(step_stage!), batch::MadNLPBatchSolver)
    stages = batch.stages
    stages === nothing ? invoke(regular_stage!, Tuple{Any, Any}, stage!, batch) : batched_step_stage!(batch, stages)
    return
end
function regular_stage!(stage!::typeof(update_stage!), batch::MadNLPBatchSolver)
    stages = batch.stages
    stages === nothing ? invoke(regular_stage!, Tuple{Any, Any}, stage!, batch) : batched_update_stage!(batch, stages)
    return
end

"""
    madnlp(models::AbstractVector{<:AbstractNLPModel}; options...)
    madnlp(model::AbstractBatchNLPModel; options...)

Solve the models, or the instances of a batch model, as a [`MadNLPBatchSolver`](@ref). Return
one [`MadNLPExecutionStats`](@ref) per instance.
"""
madnlp(models::AbstractVector{<:AbstractNLPModel}; kwargs...) = solve!(MadNLPBatchSolver(models; kwargs...))
madnlp(model::NLPModels.AbstractBatchNLPModel; kwargs...) = solve!(MadNLPBatchSolver(model; kwargs...))

function solve!(batch::MadNLPBatchSolver)
    all_stats = [MadNLPExecutionStats(instance) for instance in instances(batch)]
    # an instance without free variable is not solved, as in `solve!` of that instance
    started = [get_n(instance) > 0 for instance in instances(batch)]
    batch.stages === nothing || _reset_regions!(batch.stages.cnt)
    try
        foreach_instance(batch) do instance
            get_n(instance) > 0 || return
            _reset_regions!(get_cnt(instance))
            guarded!(start!, instance)
        end
        while any(is_running, instances(batch))
            sweep!(batch)
        end
    finally
        flush_stage_times!(batch)
        for (instance, stats, start) in zip(instances(batch), all_stats, started)
            start ? finish!(instance, stats) : update!(stats, instance)
        end
    end
    return all_stats
end
