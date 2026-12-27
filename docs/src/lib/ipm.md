```@meta
CurrentModule = MadNLP
```

# MadNLP solver

MadNLP takes as input a nonlinear program encoded as
a `AbstractNLPModel` and solves it using an interior-point method.
The main entry point is the function `madnlp`:
```@docs
madnlp
madsuite
MadNLPExecutionStats
```

In detail, the function [`madnlp`](@ref) builds a `MadNLPSolver` storing all
the required structures in the solution algorithm. Once the
`MadNLPSolver` instantiated, the function `solve!` is applied to solve the
nonlinear program with MadNLP's interior-point algorithm.

```@docs
MadNLPSolver
solve!
instance
instance_index

```

Users can also define a termination criteria by using the `intermediate_callback` solver option.
Besides termination, this is also useful for accessing the internal state of the solver and custom logging.
The callback is called as `callback(solver, mode)` at each iteration, where `solver` is the one [`instance`](@ref)
of the solver, with its fields and its getters, and `mode` tells whether the solver is in its regular,
restoration or robust phase. The solver stops with `USER_REQUESTED_STOP` when it returns `false`. For a batch of
models, the callback is called for each running instance in turn, and `false` stops this instance only;
[`instance_index`](@ref) gives its number. Any function with this signature can be passed:
```julia
madnlp(nlp; intermediate_callback = (solver, mode) -> solver.cnt.k < 10)
```
A callback can also be a type of its own. If it restricts the type of its argument, it uses `AbstractMadNLPSolver`:
```julia
struct StopAtObjective <: MadNLP.AbstractUserCallback
    objective::Float64
end
# go on as long as the objective is above the target
(cb::StopAtObjective)(solver::MadNLP.AbstractMadNLPSolver, mode) = MadNLP.get_obj_val(solver) > cb.objective

madnlp(nlp; intermediate_callback = StopAtObjective(1.0))
```
