"""
    eval_f_wrapper(solver::AbstractMadNLPSolver, x::PrimalVector)

Return the objective at `x` as a minimization objective, with its scaling, and record the
evaluation in the counters of `solver`.
"""
function eval_f_wrapper(solver::AbstractMadNLPSolver{T}, x::PrimalVector{T}) where T
    nlp = get_nlp(solver)
    cnt = get_cnt(solver)
    @trace(get_logger(solver),"Evaluating objective.")
    @timed_region cnt :eval_function_time @timed_region cnt :eval_obj_time begin
        # NOTE: we flip the objective here so the rest of MadNLP internals
        # are the same, between min and max. when showing the objective value
        # to the user (in MadNLPExecutionStats) we flip it back (#517).
        sense = (get_minimize(nlp) ? one(T) : -one(T))
        obj_val = sense * eval_f_callback(get_cb(solver), variable(x))
    end
    cnt.obj_cnt += 1
    if cnt.obj_cnt == 1 && !is_valid(obj_val)
        throw(InvalidNumberException(:obj))
    end
    return obj_val
end

"""
    fail!(solver::AbstractMadNLPSolver, b, e::Exception)

Instance `b` of `solver` fails with the exception `e`. The solver of a batch ends the instance; the
default throws `e`.

In a batch of several instances, an exception of a model or of a linear solver ends the instances of the
call that throws it, and the others go on. An interrupt, or an exception of any other code such as the
intermediate callback, ends the solve. With one instance, each exception ends the solve. An invalid number
at the first point (`InvalidNumberException`) ends the instance in both cases.
"""
fail!(::AbstractMadNLPSolver, b, e::Exception) = throw(e)

"""
    get_cnt(solver::AbstractMadNLPSolver, b)

The counters of the iterations, evaluations, factorizations and backsolves of instance `b`.
"""
get_cnt(solver::AbstractMadNLPSolver, b) = get_cnt(solver)

# Call `f()`. In a batch of several instances, an exception ends only the instances `M` (`fail!`).
@inline function or_fail!(f::F, solver::AbstractMadNLPSolver, M) where {F}
    nbatch(solver) == 1 && return f()
    try
        f()
    catch e
        e isa InterruptException && rethrow()
        foreach(b -> fail!(solver, b, e), M)
    end
    return
end
# Call `f(b)` for each instance `b` of the mask `M`, which ends alone with its exception.
@inline function foreach_instance!(f::F, solver::AbstractMadNLPSolver, M) where {F}
    for b in M
        or_fail!(() -> f(b), solver, b)
    end
    return
end

# `foreach_column(f!, M, args...)`, or `colmap!(out, f!, M, args...)`, for the evaluation `f!` of a model
@inline function _eval_columns!(solver::AbstractMadNLPSolver, out, f!::F, M, args::Vararg{Any, N}) where {F, N}
    foreach_instance!(solver, M) do b
        r = f!(map(a -> column(a, b), args)...)
        out === nothing || (out[b] = r)
        return
    end
    return
end
# A batch model evaluates its instances in one call: an exception ends those of the mask.
function _eval_columns!(solver::AbstractMadNLPSolver, out, f!::F, M, cb::TogetherCallback, args::Vararg{Any, N}) where {F, N}
    or_fail!(solver, M) do
        out === nothing ? foreach_column(f!, M, cb, args...) : colmap!(out, f!, M, cb, args...)
        return
    end
    return
end

"""
    prepare_models!(f!, solver, M, args...)

Prepare the models of the instances of the mask `M` for a solve: `f!(cb, args...)` for each instance,
with its callback and its columns of `args`, or `f!(cb, args..., M)` for a batch model. `f!` is
[`set_scaling!`](@ref) or the `initialize!` of a callback, which evaluate the model.
"""
function prepare_models!(f!::F, solver::AbstractMadNLPSolver, M, args::Vararg{Any, N}) where {F, N}
    cb = get_cb(solver)
    cb isa TogetherCallback && return isempty(M) || or_fail!(() -> f!(cb, args..., M), solver, M)
    return foreach_instance!(b -> f!(column(cb, b), map(a -> column(a, b), args)...), solver, M)
end

# Count the evaluation of `callback` (`:obj`, ...), whose results are the columns of `out`, in the
# counter `field` of each instance. The first evaluation of an instance must give valid numbers. If
# it is the first one of all instances of `M`, as at the start, one `colmap!` tests all of them.
@inline function _count_evaluations!(solver::AbstractMadNLPSolver, M, ::Val{field}, callback::Symbol, out) where {field}
    first, count = 0, 0
    for b in M
        cnt = get_cnt(solver, b)
        n = getfield(cnt, field) + 1
        setfield!(cnt, field, n)
        first += n == 1
        count += 1
    end
    first == 0 && return
    if nbatch(out) > 1 && first == count
        valid = colmap!(BatchVector{Bool}(nbatch(out)), is_valid, M, out)
        for b in M
            valid[b] || fail!(solver, b, InvalidNumberException(callback))
        end
    else
        for b in M
            getfield(get_cnt(solver, b), field) == 1 && !is_valid(column(out, b)) && fail!(solver, b, InvalidNumberException(callback))
        end
    end
    return
end

"""
    eval_f_wrapper!(solver::AbstractMadNLPSolver, f, x::PrimalVector, M = allcolumns(x))

Store in `f[b]` the objective of [`eval_f_wrapper`](@ref) at column `b` of `x`, for `b` in `M`.
"""
function eval_f_wrapper!(solver::AbstractMadNLPSolver{T}, f::AbstractVector{T}, x::PrimalVector{T}, M = allcolumns(x)) where {T}
    isempty(M) && return f
    nlp = get_nlp(solver)
    cnt = get_cnt(solver)
    @trace(get_logger(solver), "Evaluating objective.")
    @timed_region cnt :eval_function_time @timed_region cnt :eval_obj_time begin
        sense = (get_minimize(nlp) ? one(T) : -one(T))
        _eval_columns!(solver, f, _eval_f_signed, M, get_cb(solver), variable(x), sense)
    end
    _count_evaluations!(solver, M, Val(:obj_cnt), :obj, f)
    return f
end

"""
    eval_grad_f_wrapper!(solver::AbstractMadNLPSolver, f::PrimalVector, x::PrimalVector, M = allcolumns(x))

Store in `f` the gradient of the objective of [`eval_f_wrapper`](@ref) at `x`.
"""
function eval_grad_f_wrapper!(solver::AbstractMadNLPSolver, f::PrimalVector{T}, x::PrimalVector{T}, M = allcolumns(x)) where {T}
    isempty(M) && return f
    nlp = get_nlp(solver)
    cnt = get_cnt(solver)
    @trace(get_logger(solver),"Evaluating objective gradient.")
    @timed_region cnt :eval_function_time @timed_region cnt :eval_grad_time _eval_columns!(
        solver,
        nothing,
        eval_grad_f_callback!,
        M,
        get_cb(solver),
        variable(x),
        variable(f),
    )
    if !get_minimize(nlp)
        @masked M variable(f) .*= -one(T)
    end
    _count_evaluations!(solver, M, Val(:obj_grad_cnt), :grad, full(f))
    return f
end

"""
    eval_cons_wrapper!(solver::AbstractMadNLPSolver, c, x::PrimalVector, M = allcolumns(x))

Store in `c` the residual of the constraints at `x`, including the slacks and the right-hand side.
"""
function eval_cons_wrapper!(solver::AbstractMadNLPSolver, c::AbstractVecOrMat{T}, x::PrimalVector{T}, M = allcolumns(x)) where {T}
    isempty(M) && return c
    nlp = get_nlp(solver)
    cnt = get_cnt(solver)
    @trace(get_logger(solver), "Evaluating constraints.")
    @timed_region cnt :eval_function_time @timed_region cnt :eval_cons_time _eval_columns!(
        solver,
        nothing,
        eval_cons_callback!,
        M,
        get_cb(solver),
        variable(x),
        c,
    )
    @masked M begin
        _rows(c, get_ind_ineq(solver)) .-= slack(x)
        c .-= get_rhs(solver)
    end
    _count_evaluations!(solver, M, Val(:con_cnt), :cons, c)
    return c
end

"""
    eval_jac_wrapper!(solver::AbstractMadNLPSolver, kkt::AbstractKKTSystem, x::PrimalVector, M = allcolumns(x))

Evaluate the Jacobian at `x` and store it in `kkt`.
"""
function eval_jac_wrapper!(solver::AbstractMadNLPSolver, kkt::AbstractKKTSystem, x::PrimalVector{T}, M = allcolumns(x)) where {T}
    jac = get_jacobian(kkt)
    isempty(M) && return jac
    nlp = get_nlp(solver)
    cnt = get_cnt(solver)
    ns = length(get_ind_ineq(solver))
    @trace(get_logger(solver), "Evaluating constraint Jacobian.")
    @timed_region cnt :eval_function_time @timed_region cnt :eval_jac_time _eval_columns!(
        solver,
        nothing,
        eval_jac_callback!,
        M,
        get_cb(solver),
        variable(x),
        jac,
    )
    compress_jacobian!(kkt, M)
    _count_evaluations!(solver, M, Val(:con_jac_cnt), :jac, jac)
    @trace(get_logger(solver),"Constraint Jacobian evaluation finished.")
    return jac
end

"""
    eval_lag_hess_wrapper!(solver::AbstractMadNLPSolver, kkt::AbstractKKTSystem, x::PrimalVector, l, M = allcolumns(x); is_resto = false)

Evaluate the Hessian of the Lagrangian at `(x, l)` and store it in `kkt`. With
`is_resto = true`, the objective is dropped, as in the restoration phase.
"""
function eval_lag_hess_wrapper!(solver::AbstractMadNLPSolver, kkt::AbstractKKTSystem, x::PrimalVector{T}, l::AbstractVecOrMat{T}, M = allcolumns(x); is_resto = false) where {T}
    hess = get_hessian(kkt)
    isempty(M) && return hess
    nlp = get_nlp(solver)
    cnt = get_cnt(solver)
    @trace(get_logger(solver), "Evaluating Lagrangian Hessian.")
    scale = (get_minimize(nlp) ? one(T) : -one(T)) * (is_resto ? zero(T) : one(T))
    @timed_region cnt :eval_function_time @timed_region cnt :eval_hess_time _eval_columns!(
        solver, nothing, _eval_lag_hess!, M, get_cb(solver), variable(x), l, hess, scale,
    )
    compress_hessian!(kkt, M)
    _count_evaluations!(solver, M, Val(:lag_hess_cnt), :hess, hess)
    return hess
end

function eval_lag_hess_wrapper!(
        solver::AbstractMadNLPSolver,
        kkt::AbstractKKTSystem{T, VT, MT, QN},
        x::PrimalVector{T},
        l::AbstractVecOrMat{T},
        M = allcolumns(x);
        is_resto = false,
    ) where {T, VT, MT <: AbstractMatrix{T}, QN <: AbstractQuasiNewton{T, VT}}
    isempty(M) && return get_hessian(kkt)
    cb = get_cb(solver)
    cnt = get_cnt(solver)
    @trace(get_logger(solver), "Update BFGS matrices.")

    # (of the solver of one instance)
    qn = kkt.quasi_newton
    Bk = column(kkt.hess, 1)
    x = column(variable(get_x(solver)), 1)
    g = column(variable(get_f(solver)), 1)
    jacl = column(get_jacl(solver), 1)
    l = column(l, 1)
    sk, yk = qn.sk, qn.yk
    n = length(qn.sk)
    m = size(kkt.jac, 1)

    if cnt.obj_grad_cnt >= 2
        # Build sk = x+ - x
        copyto!(sk, 1, x, 1, n)   # sₖ = x₊
        axpy!(-one(T), qn.last_x, sk)              # sₖ = x₊ - x
        # Build yk = ∇L+ - ∇L
        copyto!(yk, 1, g, 1, n)   # yₖ = ∇f₊
        axpy!(-one(T), qn.last_g, yk)              # yₖ = ∇f₊ - ∇f
        if m > 0
            jtprod!(jacl, kkt, l)
            yk .+= @view(jacl[1:n])         # yₖ += J₊ᵀ l₊
            _eval_jtprod_wrapper!(cb, qn.last_x, l, qn.last_jv)
            axpy!(-one(T), qn.last_jv, yk)         # yₖ += J₊ᵀ l₊ - Jᵀ l₊
        end
        # Update quasi-Newton approximation.
        update!(qn, Bk, sk, yk)
    else
        # Init quasi-Newton approximation
        f0 = get_obj_val(solver)
        init!(qn, Bk, g, f0)
    end

    # Backup data for next step
    copyto!(qn.last_x, 1, x, 1, n)
    copyto!(qn.last_g, 1, g, 1, n)

    compress_hessian!(kkt, M)
    return get_hessian(kkt)
end
