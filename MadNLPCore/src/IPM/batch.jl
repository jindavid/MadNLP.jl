"""
    MadNLPBatchSolver(models; options...)

A batch of problem instances solved together: one [`MadNLPSolver`](@ref) per model in
`models`, each built with the same `options`. [`solve!`](@ref) sweeps over the instances, each
running instance taking one step of the interior-point method per sweep, and returns one
[`MadNLPExecutionStats`](@ref) per instance. Each instance follows the iterations of its own
solve: the results are those of `madnlp` on each model. An exception stops only the instance
that raised it, with the status a solve of that instance alone would end with.
"""
struct MadNLPBatchSolver{S <: AbstractMadNLPSolver}
    instances::Vector{S}
end

function MadNLPBatchSolver(models::AbstractVector{<:AbstractNLPModel}; kwargs...)
    isempty(models) && throw(ArgumentError("a batch needs at least one model"))
    # Each model is wrapped in a ModelBarrier, as in `madnlp`, so all instances share one
    # solver type and its compiled code.
    solvers = [MadNLPSolver(ModelBarrier(model); instance_options(kwargs)...) for model in models]
    return MadNLPBatchSolver(identity.(solvers))
end

# The options of one instance. A barrier rule keeps the state of a solve (its free or
# monotone mode), so each instance gets its own copy of one passed as an option.
instance_options(kwargs) = map(v -> v isa AbstractBarrierUpdate ? deepcopy(v) : v, NamedTuple(kwargs))

instances(batch::MadNLPBatchSolver) = batch.instances
batch_size(batch::MadNLPBatchSolver) = length(batch.instances)

"""
    madnlp(models::AbstractVector{<:AbstractNLPModel}; options...)

Solve the models as a [`MadNLPBatchSolver`](@ref). Return one
[`MadNLPExecutionStats`](@ref) per model.
"""
madnlp(models::AbstractVector{<:AbstractNLPModel}; kwargs...) = solve!(MadNLPBatchSolver(models; kwargs...))

function solve!(batch::MadNLPBatchSolver)
    all_stats = [MadNLPExecutionStats(instance) for instance in instances(batch)]
    # an instance without free variable is not solved, as in `solve!` of that instance
    started = [get_n(instance) > 0 for instance in instances(batch)]
    try
        for (instance, start) in zip(instances(batch), started)
            start || continue
            _reset_regions!(get_cnt(instance))
            guarded!(start!, instance)
        end
        # Sweeps over the instances, one step of each running instance per sweep.
        while any(is_running, instances(batch))
            for instance in instances(batch)
                is_running(instance) && guarded!(step!, instance)
            end
        end
    finally
        for (instance, stats, start) in zip(instances(batch), all_stats, started)
            start ? finish!(instance, stats) : update!(stats, instance)
        end
    end
    return all_stats
end

# Run `f(instance)`. An exception sets the status of that instance only, and is rethrown when
# the options ask for it.
function guarded!(f, instance::AbstractMadNLPSolver)
    try
        f(instance)
    catch e
        set_exception_status!(instance, e) && rethrow()
    end
    return
end
