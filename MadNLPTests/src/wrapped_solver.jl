"""
    WrappedSolver

The linear solver MUMPS for the tests of failures: a factorization throws if its matrix is not
finite, `shape(x)` changes the solution `x` of each solve, and `solves` counts the solves.
"""
mutable struct WrappedSolver{T, S <: MadNLP.AbstractLinearSolver{T}, MT} <: MadNLP.AbstractLinearSolver{T}
    inner::S
    A::MT
    shape::Any
    solves::Int
end
function MadNLP.create_linear_solver(::Type{WrappedSolver}, A; opt = MadNLP.default_options(WrappedSolver), logger = MadNLP.MadNLPLogger())
    return WrappedSolver(MadNLP.create_linear_solver(MadNLP.MumpsSolver, A; opt, logger), A, identity, 0)
end
MadNLP.default_options(::Type{WrappedSolver}) = MadNLP.default_options(MadNLP.MumpsSolver)
MadNLP.input_type(::Type{WrappedSolver}) = MadNLP.input_type(MadNLP.MumpsSolver)
MadNLP.is_supported(::Type{WrappedSolver}, ::Type{Float64}) = true
MadNLP.introduce(s::WrappedSolver) = "wrapped " * MadNLP.introduce(s.inner)
function MadNLP.factorize!(s::WrappedSolver)
    all(isfinite, nonzeros(s.A)) || throw(MadNLP.FactorizationException())
    MadNLP.factorize!(s.inner)
    return s
end
MadNLP.is_inertia(s::WrappedSolver) = MadNLP.is_inertia(s.inner)
MadNLP.inertia(s::WrappedSolver) = MadNLP.inertia(s.inner)
MadNLP.is_factorized(s::WrappedSolver) = MadNLP.is_factorized(s.inner)
MadNLP.improve!(s::WrappedSolver) = MadNLP.improve!(s.inner)
MadNLP.reset!(s::WrappedSolver) = MadNLP.reset!(s.inner)
function MadNLP.solve_linear_system!(s::WrappedSolver, x::AbstractVector)
    s.solves += 1
    MadNLP.solve_linear_system!(s.inner, x)
    s.shape(x)
    return x
end
