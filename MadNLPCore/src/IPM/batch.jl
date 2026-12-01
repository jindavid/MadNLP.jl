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
end
MadNLPBatchSolver(instances::AbstractVector{<:AbstractMadNLPSolver}) =
    MadNLPBatchSolver(collect(instances), nothing, BatchScheduler())

function MadNLPBatchSolver(
        models::AbstractVector{<:AbstractNLPModel{T}}; batch_linear_solver = nothing, kwargs...,
    ) where {T}
    isempty(models) && throw(ArgumentError("a batch needs at least one model"))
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
    return MadNLPBatchSolver(identity.(solvers), linear_solver, scheduler)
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
    MadNLPBatchSolver(model::AbstractBatchNLPModel; options...)

The batch of the instances of `model`, an `NLPModels.AbstractBatchNLPModel`.
"""
MadNLPBatchSolver(model::NLPModels.AbstractBatchNLPModel; kwargs...) =
    MadNLPBatchSolver([instance_model(model, b) for b in 1:NLPModels.get_nbatch(model)]; kwargs...)

instances(batch::MadNLPBatchSolver) = batch.instances
foreach_instance(f, batch::MadNLPBatchSolver) =
    batch.linear_solver === nothing ? foreach(f, batch.instances) : run_tasks!(f, batch.scheduler, batch.instances)
batch_size(batch::MadNLPBatchSolver) = length(batch.instances)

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
        for (instance, stats, start) in zip(instances(batch), all_stats, started)
            start ? finish!(instance, stats) : update!(stats, instance)
        end
    end
    return all_stats
end
