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
running_capacity

```

Users can also define a termination criteria by using the `intermediate_callback` solver option.
Besides termination, this is also useful for accessing the internal state of the solver and custom logging.
The callback is called at each iteration with the [`instance`](@ref) of the solver, which has its fields and
its getters. A callback that restricts the type of this argument uses `AbstractMadNLPSolver`:
```julia
struct StopAtObjective <: MadNLP.AbstractUserCallback
    objective::Float64
end
# go on as long as the objective is above the target
(cb::StopAtObjective)(solver::MadNLP.AbstractMadNLPSolver, mode) = MadNLP.get_obj_val(solver) > cb.objective

madnlp(nlp; intermediate_callback = StopAtObjective(1.0))
```
