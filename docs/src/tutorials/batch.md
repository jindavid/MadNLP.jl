# Solving a batch of models

```@meta
CurrentModule = MadNLP
```
```@setup batch
using NLPModels
using MadNLP
include("hs15.jl")

```

MadNLP solves several models of one structure together, as one batch. The models must have
the same numbers of variables and constraints, the same sparsity patterns of the Jacobian and of
the Hessian, the same sense of optimization, and bounds of the same classes: the same variables
and constraints have finite lower and upper bounds, and the same ones are fixed or equalities.
Their data may differ: the starting points, the values of the bounds, the values of their
functions. A family of instances of one parameterized model is such a batch.

We use the parameterized version of HS15 of the [warm-start tutorial](warmstart.md), whose
objective is ``p_1 (x_2 - x_1^2)^2 + (p_2 - x_1)^2``, with four values of ``p_1``:
```@example batch
models = [HS15Model() for _ in 1:4]
for (nlp, p1) in zip(models, (100.0, 30.0, 10.0, 1.0))
    nlp.params[1] = p1
end
results = madnlp(models)
nothing
```
`madnlp` returns a vector of [`MadNLPExecutionStats`](@ref), the result of each model:
```@example batch
[(r.status, r.iter, r.objective) for r in results]
```
On the CPU the result of each model is the one that `madnlp` returns for that model alone.

The models share the options of the solve. A batch needs a sparse KKT system with the exact
Hessian; `madnlp` throws an `ArgumentError` for an option that a batch does not support. The
models may also be on a GPU (for instance models of ExaModels on `CUDABackend()`): the
operations of the instances then run as one kernel for all of them, and cuDSS factorizes their
KKT matrices together, in its uniform batch mode (`cudss_uniform_batch = false` gives each
instance a solver of its own, as does `cudss_deterministic = true`).
With `linear_solver = RoutedCholeskyBatchSolver`, CUDA kernels factorize the KKT matrices of the
instances instead, each in thread blocks of its own, and cuDSS those of the calls of few
instances. A model of the batch API of NLPModels, an
`NLPModels.AbstractBatchNLPModel` whose evaluations take a matrix with a column per instance,
is solved by `madnlp(nlp)` in the same way, with one call of the model for all instances at
each evaluation. The instances run their iterations together: each sweep of the solve takes every
instance that runs one iteration further, in its own phase (regular, restoration). At the
`INFO` print level, the log has a line per sweep: the numbers of instances in the regular phase,
in a restoration phase and finished, and the largest primal and dual infeasibility of the
instances in the regular phase. At the `DEBUG` level, the iteration line of each instance
follows, after its number. The summary has a line per instance. An instance that fails (an
invalid number in its functions, an exception of its model or of its linear solver) ends with
its status, and the others run on.

The solver of a batch is built from the vector of models, and [`solve!`](@ref) returns the
vector of results. `MadNLP.instance(solver, b)` is instance `b` as the solver of one model, with
the fields and getters of a single solve:
```@example batch
solver = MadNLPSolver(models; print_level = MadNLP.ERROR)
results = MadNLP.solve!(solver)
MadNLP.get_obj_val(MadNLP.instance(solver, 2))
```
