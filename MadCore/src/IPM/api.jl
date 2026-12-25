# API for getting internal members of IPM
# The idea here is that a subtype of AbstractMadNLPSolver may specialize
# some or all of these and the core functionality of the IPM in MadCore
# should function as normal.

# Fields that every solver built on MadCore has. Each field `x` has a getter `get_x(solver)`
# and a setter `set_x!(solver, val)`, which read and write the field of the same name. A
# solver with a different layout overloads the getters it needs, and a solver with more
# fields generates their accessors itself.
const SOLVER_FIELDS = (
    :nlp, :cb, :kkt, :opt, :cnt, :logger, :n, :m, :nlb, :nub, :x, :y, :zl, :zu, :xl,
    :xu, :obj_val, :f, :c, :jacl, :d, :p, :_w1, :_w2, :rhs, :ind_ineq, :ind_fixed,
    :ind_llb, :ind_uub, :x_lr, :x_ur, :xl_r, :xu_r, :zl_r, :zu_r, :dx_lr, :dx_ur,
    :inf_pr, :inf_du, :inf_compl, :mu, :del_w, :del_c, :status,
)

"""
    define_solver_accessors(mod::Module, S::Type, fields; per_instance = false)

Define in `mod`, for each field `x` in `fields`, the getter `get_x(solver::S)` and the setter
`set_x!(solver::S, val)`, which read and write the field of the same name. A getter or setter
that `mod` imports from MadCore gets a new method.

With `per_instance = true`, the fields hold a value per instance (a [`BatchVector`](@ref)), and the
getters and setters read and write the value of a solver of one instance.
"""
function define_solver_accessors(mod::Module, S::Type, fields; per_instance::Bool = false)
    get, set = per_instance ? (_get_only, _set_only!) : (getfield, setfield!)
    for attribute in fields
        getter = Symbol("get_", attribute)
        setter = Symbol("set_", attribute, "!")
        accessors = quote
            @inline $getter(solver::$S) = $get(solver, $(QuoteNode(attribute)))
            @inline $setter(solver::$S, rhs) = $set(solver, $(QuoteNode(attribute)), rhs)
        end
        Core.eval(mod, accessors)
    end
    return
end

# The value of the field `name` of a batch of one, a `BatchVector`
@inline _get_only(solver, name::Symbol) = only(getfield(solver, name))
@inline function _set_only!(solver, name::Symbol, x)
    v = getfield(solver, name)
    nbatch(v) == 1 || throw(ArgumentError("the solver holds $(nbatch(v)) instances, not one"))
    return v[1] = x
end

define_solver_accessors(@__MODULE__, AbstractMadNLPSolver, SOLVER_FIELDS)

# Getter of a field that only some solvers have, used by `solve_refine_wrapper!`. The solver
# that has the field adds the method.
function get_iterator end

# Computed quantities
# TODO(@anton) I now think these would be useful to have, but which quantities are wrapped this way is a good question
get_inf_compl(solver::AbstractMadNLPSolver{T}, sc::T; mu=get_mu(solver)) where {T} = get_inf_compl(get_x_lr(solver),get_xl_r(solver),get_zl_r(solver),get_xu_r(solver),get_x_ur(solver),get_zu_r(solver), mu, sc)

# The number of instances that the solver holds, the columns of the iterate, and that of its model
nbatch(solver::AbstractMadNLPSolver) = nbatch(get_x(solver))
ninstances(solver::AbstractMadNLPSolver) = ninstances(get_nlp(solver))
# Whether the instances of the solver start from a queue, and whether it solves one problem and no batch
has_queue(::AbstractMadNLPSolver) = false
is_single(solver::AbstractMadNLPSolver) = ninstances(solver) == 1 && !has_queue(solver)
