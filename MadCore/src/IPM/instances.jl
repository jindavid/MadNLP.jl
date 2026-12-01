# The problem instances of a solver.
#
# A solver holds one problem instance, or a batch of instances that are solved together. The
# solve loop sweeps over the instances: each takes one step in its phase per sweep, until every
# instance has a final status. A solver of one problem is its own instance, so a single solve
# runs the same steps, in the same order, as a loop over one instance.

"""
    instances(solver)

The solvers of the problem instances that `solver` holds, each with the state of one instance.
A solver holds one instance, itself, unless its type defines otherwise.
"""
instances(solver::AbstractMadNLPSolver) = (solver,)

"""
    batch_size(solver)

The number of problem instances that `solver` holds.
"""
batch_size(solver::AbstractMadNLPSolver) = length(instances(solver))

"""
    foreach_instance(f, solver)

Call `f(instance)` for each instance of `solver`, in the order of [`instances`](@ref). A batch
may run the calls as tasks whose factorizations and solves run together (see
[`BatchScheduler`](@ref)); the calls of one instance are in the same order either way.
"""
foreach_instance(f, solver) = foreach(f, instances(solver))
