# Solving a batch of models

```@meta
CurrentModule = MadNLP
```
```@setup batch
using NLPModels
using MadNLP
include("hs15.jl")

```

MadNLP can solve several models of one structure together, as one batch. The models must have:
- the same numbers of variables and constraints;
- the same sparsity patterns of the Jacobian and of the Hessian;
- the same sense of optimization;
- the same variables and constraints with finite lower and upper bounds, the same fixed variables and
  the same equality constraints.
The starting points, the values of the bounds and the values of the functions may differ. The
instances of a parameterized model are such a batch.

## Solving a vector of models

We use the parameterized version of HS15 of the [warm-start tutorial](warmstart.md), whose
objective is ``p_1 (x_2 - x_1^2)^2 + (p_2 - x_1)^2``, with four values of ``p_1``:
```@example batch
p1 = [100.0, 30.0, 10.0, 1.0]
models = map(p1) do p
    nlp = HS15Model()
    nlp.params[1] = p
    nlp
end
results = madnlp(models)
nothing
```
`madnlp` returns a vector of [`MadNLPExecutionStats`](@ref), the result of each model:
```@example batch
[(r.status, r.iter, r.objective) for r in results]
```
On the CPU, the result of each model is the one that `madnlp` returns for that model alone.

The models share the options of the solve. A batch takes any of the presets `AugmentedPreset`,
`ShiftedPreset` and `CondensedPreset`. It needs a sparse KKT system (`SparseKKTSystem`,
`SparseCondensedKKTSystem`, `SparseUnreducedKKTSystem` or `ScaledSparseKKTSystem`) and the exact
Hessian; `madnlp` throws an `ArgumentError` for other options.

The tolerances of the termination test are shared too, but each instance has its own scaling: it ends when
its scaled KKT error is below `tol` and the measures of its own unscaled problem are below `dual_inf_tol`,
`constr_viol_tol` and `compl_inf_tol`.

## Solving a batch on a GPU

Batches are made for GPUs. Load the package of the GPU, such as `using CuMadNLP`, and give models on the
GPU, such as the models of ExaModels on `CUDABackend()` (see the [GPU tutorial](gpu.md)). One kernel
then runs each operation for all instances, and one call of cuDSS factorizes or solves their KKT systems,
in its uniform batch mode. This holds for the KKT systems of the presets, `SparseKKTSystem` and
`SparseCondensedKKTSystem`. With `SparseUnreducedKKTSystem` and `ScaledSparseKKTSystem`, the operations on
the KKT systems and their linear solves run one instance after the other. The option
`cudss_uniform_batch = false` gives each instance a cuDSS solver of its own, and so do the options that the
uniform batch does not have: `cudss_deterministic`, `cudss_ir`, `cudss_analysis_each_factorization` and
`cudss_reanalyze_on_improve`. The uniform batch has two defaults of its own: the Cholesky factorization
`"algo1"` of cuDSS, which `cudss_factorization_alg` replaces, and nested dissection down to leaves of about
four rows, which `cudss_reordering_alg` replaces.

GMRES refines the solves of `ShiftedPreset`. A batch of several instances on a GPU uses its flexible
form, which takes fewer solves and more memory; `krylov_flexible = false` selects the form of a
single solve (see [`KrylovIterator`](@ref)).

## Evaluating the models in one call

`madnlp(models)` evaluates the models one after the other. A model of the batch API of NLPModels, an
`AbstractBatchNLPModel`, evaluates all instances in one call instead, on matrices with a column per
instance. For the batch above:
```@example batch
struct BatchHS15Model <: AbstractBatchNLPModel{Float64, Matrix{Float64}}
    meta::BatchNLPModelMeta{Float64, Matrix{Float64}}
    p1::Vector{Float64} # the parameters of the instances in the columns
    all_p1::Vector{Float64} # and of all instances
end
# with at most `b` columns
function BatchHS15Model(all_p1, b = length(all_p1))
    p1 = all_p1[1:min(b, length(all_p1))]
    columns(v) = repeat(v, 1, length(p1))
    meta = BatchNLPModelMeta{Float64, Matrix{Float64}}(
        length(p1), 2; ncon = 2, nnzj = 4, nnzh = 3, jtprod_available = false,
        uvar = columns([0.5, Inf]), lcon = columns([1.0, 0.0]),
    )
    return BatchHS15Model(meta, p1, all_p1)
end

function NLPModels.obj!(nlp::BatchHS15Model, X::AbstractMatrix, F::AbstractVector)
    x1, x2 = eachrow(X)
    F .= nlp.p1 .* (x2 .- x1 .^ 2) .^ 2 .+ (1 .- x1) .^ 2
    return F
end
function NLPModels.grad!(nlp::BatchHS15Model, X::AbstractMatrix, G::AbstractMatrix)
    x1, x2 = eachrow(X)
    G[1, :] .= -4 .* nlp.p1 .* (x2 .- x1 .^ 2) .* x1 .- 2 .* (1 .- x1)
    G[2, :] .= 2 .* nlp.p1 .* (x2 .- x1 .^ 2)
    return G
end
function NLPModels.cons!(nlp::BatchHS15Model, X::AbstractMatrix, C::AbstractMatrix)
    x1, x2 = eachrow(X)
    C[1, :] .= x1 .* x2
    C[2, :] .= x1 .+ x2 .^ 2
    return C
end
NLPModels.jac_structure!(nlp::BatchHS15Model, rows::AbstractVector, cols::AbstractVector) =
    (copyto!(rows, [1, 1, 2, 2]), copyto!(cols, [1, 2, 1, 2]))
function NLPModels.jac_coord!(nlp::BatchHS15Model, X::AbstractMatrix, J::AbstractMatrix)
    x1, x2 = eachrow(X)
    J[1, :] .= x2
    J[2, :] .= x1
    J[3, :] .= 1
    J[4, :] .= 2 .* x2
    return J
end
NLPModels.hess_structure!(nlp::BatchHS15Model, rows::AbstractVector, cols::AbstractVector) =
    (copyto!(rows, [1, 2, 2]), copyto!(cols, [1, 1, 2]))
# the weights `w` of the objectives and the multipliers `Y`
function NLPModels.hess_coord!(nlp::BatchHS15Model, X::AbstractMatrix, Y::AbstractMatrix, w::AbstractVector, H::AbstractMatrix)
    x1, x2 = eachrow(X)
    y1, y2 = eachrow(Y)
    H[1, :] .= w .* (nlp.p1 .* (12 .* x1 .^ 2 .- 4 .* x2) .+ 2)
    H[2, :] .= y1 .- 4 .* w .* nlp.p1 .* x1
    H[3, :] .= 2 .* w .* nlp.p1 .+ 2 .* y2
    return H
end

results = madnlp(BatchHS15Model(p1); print_level = MadNLP.ERROR)
[(r.status, r.iter, r.objective) for r in results]
```

## Running a part of the instances at a time

The solver of a batch has memory for every instance. If the instances do not all fit on the GPU, `max_running`
limits the number of those that run at a time:
```@example batch
many_p1 = 10 .^ range(0, 3; length = 100)
many_models = map(many_p1) do p
    nlp = HS15Model()
    nlp.params[1] = p
    nlp
end
results = madnlp(many_models; max_running = 16, print_level = MadNLP.ERROR)
count(r -> r.status == MadNLP.SOLVE_SUCCEEDED, results)
```
The solver has the memory for 16 instances. The others wait in a queue, and when instances end, the next ones
take their place, beside those that still run. `results[k]` is the result of `many_models[k]`. It does not depend
on `max_running` on the CPU, and on a GPU no more than on the size of a batch. With a queue, the vectors of the
results are on the host, also those of models on a GPU.

The models take memory too. Of thousands of models, a vector can build each one when it is read. The solver
reads `models[k]` when instance `k` starts, and keeps the models of the running instances only:
```@example batch
struct ManyModels <: AbstractVector{HS15Model{Float64}}
    p1::Vector{Float64}
end
Base.size(models::ManyModels) = size(models.p1)
function Base.getindex(models::ManyModels, k::Int)
    nlp = HS15Model()
    nlp.params[1] = models.p1[k]
    return nlp
end
results = madnlp(ManyModels(many_p1); max_running = 16, print_level = MadNLP.ERROR)
count(r -> r.status == MadNLP.SOLVE_SUCCEEDED, results)
```
The first model gives the structure of all. If another model cannot be read or has another structure, its
instance ends alone with the status `INTERNAL_ERROR`, and a warning in the log has its number.

A model of the batch API has a queue if it has more instances than columns, without an option. The columns hold
the data of the running instances, and the solver asks the model to load the next ones. The model has two more
methods for that: `ninstances`, the number of all instances, and `load_instances!`, which puts instances into
columns. For the model above with 16 columns:
```@example batch
MadNLP.ninstances(nlp::BatchHS15Model) = length(nlp.all_p1)
function MadNLP.load_instances!(nlp::BatchHS15Model, slots, instances)
    nlp.p1[slots] = nlp.all_p1[instances]
    return nlp
end

results = madnlp(BatchHS15Model(many_p1, 16); print_level = MadNLP.ERROR)
count(r -> r.status == MadNLP.SOLVE_SUCCEEDED, results)
```
If the starting points or the bounds differ, `load_instances!` also sets the columns `slots` of `nlp.meta.x0`,
`nlp.meta.lvar`, and so on.

More instances at a time use a GPU better, until it is busy. So take as many as fit, or fewer once more of them
make the solve no faster. For thousands of small instances, write a batch model: the models of a vector are
evaluated one after the other, which can take most of the time of the solve.

The queue does not start an instance as soon as another one ends: a start makes the running instances wait, and
the sweeps of instances that start together take less time. The solver collects the free columns until they have
cost as much as 24 sweeps of all columns, or suffice for all instances that wait, or no instance runs, or only
instances in a feasibility rescue. Separate batches of `max_running` instances, one after the other, take about as long as the queue
if all instances need a similar number of iterations. If a few need many more, the queue is faster, since the next
instances run beside them.

After an exception that ends the whole solve, such as an interrupt, `madnlp` throws it, and the results are lost.
With `rethrow_error = false`, `madnlp` returns the results so far instead, and `solve!(solver, results)` writes them
into `results` in both cases. An instance that has not started has the status `INITIAL`.

## How a batch runs

The instances run their iterations together. Each sweep of the solve takes every instance one
iteration further, in its own phase (regular, or restoration), until the instance ends.

Two kinds of long work are divided, so that the other instances do not wait for them:
- In the regular phase, the refinement of the Newton step of a few instances may need more runs of
  GMRES, or fail and need another factorization. If they are fewer than a quarter of the instances in
  this phase (never with four or fewer), their refinement goes on in the next sweep, and their
  iteration takes several sweeps. (This saves time only in a batch where many instances need such solves.)
- The feasibility rescue of an instance, which follows a failed phase, can take thousands of
  iterations. It advances by a few trial points per sweep. (An iteration with
  `feasibility_fallback_method = :gauss_newton` is not divided.)
The other repeated steps of an iteration run within the sweep: the factorizations after a wrong
inertia, the trial steps and second-order corrections of the line search, and the refinements in
the restoration phases.

An instance that fails, by an invalid number at its first point or by an exception of its model or
of its linear solver, ends with its status, and the others run on. A model of the batch API evaluates
all instances in one call, so an exception there ends all of them: return `NaN` or `Inf` for an
instance that cannot be evaluated at a point, and the line search takes a shorter step.

At the print level `INFO`, the log has a line per sweep: the numbers of instances in the regular phase,
in a restoration phase and finished, and the largest primal and dual infeasibility of those in the
regular phase. The level `DEBUG` adds the iteration line of each instance, after its number. The
summary has a line per instance, or with a queue a line per status, with the numbers of some of the
instances that are not solved.

## Using the solver of a batch

[`MadNLPSolver`](@ref) takes a batch as it takes one model, and [`solve!`](@ref) returns the vector of
results. [`instance`](@ref)`(solver, b)` gives instance `b`, with the fields and the getters of the
solver of one model:
```@example batch
solver = MadNLPSolver(models; print_level = MadNLP.ERROR)
results = solve!(solver)
MadNLP.get_obj_val(MadNLP.instance(solver, 2))
```
`solve!(solver, results)` writes into the results of an earlier solve. Those of a model of the batch API
get new vectors, and on a GPU the vectors of all instances share their memory: `copy` a vector to keep
it without the others.

The solver calls the option `intermediate_callback` for each instance in turn, at each of its
iterations, with this instance; [`instance_index`](@ref) gives its number. If the callback returns
`false`, the instance ends with the status `USER_REQUESTED_STOP`, and the others run on. The time limit
`max_wall_time` counts from the start of the batch: when it is reached, all instances still running end.
With a queue, it counts from the start of each instance. The other limits, such as `max_iter`, hold for each
instance.
```@example batch
# stop instance 2 after three iterations
callback(s, mode) = MadNLP.instance_index(s) != 2 || MadNLP.get_cnt(s).k < 3
results = madnlp(models; intermediate_callback = callback, print_level = MadNLP.ERROR)
[r.status for r in results]
```

The counters of an instance, `results[b].counters`, hold its iterations and evaluations, but no times: the
instances share the times of the batch, which are in `MadNLP.get_cnt(solver)`.
