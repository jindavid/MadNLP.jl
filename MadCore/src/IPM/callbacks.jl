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

Instance `b` of `solver` fails with the exception `e`: an evaluation of its first point with an
invalid number (`InvalidNumberException`), or an exception of its model or of its linear solver
in a batch of several instances. A solver of a batch sets the status of the instance and leaves
the other instances running; the default throws `e`, which ends the solve.
"""
fail!(::AbstractMadNLPSolver, b, e::Exception) = throw(e)

"""
    get_cnt(solver::AbstractMadNLPSolver, b)

The counters of instance `b` of `solver`: its iterations, evaluations, factorizations and
backsolves. A solver of one instance has one set of counters, `get_cnt(solver)`.
"""
get_cnt(solver::AbstractMadNLPSolver, b) = get_cnt(solver)

# `f!(column(args[1], b), ...)` for each column `b` of the mask `M`, the evaluation of a model
# (`out === nothing`), or `out[b] = f!(...)`. In a batch of several instances, an exception of
# instance `b` ends only that instance (`fail!`); a solver of one instance throws it.
@inline function _eval_columns!(solver::AbstractMadNLPSolver, out, f!::F, M, args::Vararg{Any, N}) where {F, N}
    if nbatch(solver) == 1
        out === nothing ? foreach_column(f!, M, args...) : colmap!(out, f!, M, args...)
        return
    end
    for b in M
        try
            r = f!(map(a -> column(a, b), args)...)
            out === nothing || (out[b] = r)
        catch e
            e isa InterruptException && rethrow()
            fail!(solver, b, e)
        end
    end
    return
end

# A batch model: one evaluation of all instances (the batch API has no mask), and the results of
# the instances of the mask. An exception ends the instances of the mask.
function _eval_columns!(
        solver::AbstractMadNLPSolver, out, f!::F, M, cb::BatchCallback{T, VT, FH, CB, <:BatchEvaluation}, args::Vararg{Any, N},
    ) where {F, T, VT, FH, CB, N}
    try
        eval_together!(cb, out, f!, M, args...)
    catch e
        e isa InterruptException && rethrow()
        foreach(b -> fail!(solver, b, e), M)
    end
    return
end

# An evaluation of `callback` (`:obj`, ...) of each instance of the mask `M`, counted in
# `getfield(cnt, field)` of its counters; its first evaluation must give valid numbers, the
# columns of `out`, or the instance fails. In a batch of several instances whose first
# evaluation is that of all instances of `M`, as at the start, the numbers of all of them are
# tested at once (`colmap!`).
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

Store in `f[b]` the objective of [`eval_f_wrapper`](@ref) at column `b` of the batch `x`, for
each instance `b` of the mask `M`.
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
# the objective of one instance as a minimization objective
_eval_f_signed(cb, x, sense) = sense * eval_f_callback(cb, x)

"""
    eval_grad_f_wrapper!(solver::AbstractMadNLPSolver, f::PrimalVector, x::PrimalVector, M = allcolumns(x))

Store in `f` the gradient of the objective of [`eval_f_wrapper`](@ref) at `x`, for the instances
of the mask `M`.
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

Store in `c` the residual of the constraints at `x`, including the slacks and the right-hand
side, for the instances of the mask `M`.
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
        view(c, get_ind_ineq(solver), :) .-= slack(x)
        c .-= get_rhs(solver)
    end
    _count_evaluations!(solver, M, Val(:con_cnt), :cons, c)
    return c
end

"""
    eval_jac_wrapper!(solver::AbstractMadNLPSolver, kkt::AbstractKKTSystem, x::PrimalVector, M = allcolumns(x))

Evaluate the Jacobian at `x` and store it in `kkt`, for the instances of the mask `M`.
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

Evaluate the Hessian of the Lagrangian at `(x, l)` and store it in `kkt`, for the instances of
the mask `M`. With `is_resto = true`, the objective is dropped, as in the restoration phase.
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
_eval_lag_hess!(cb, x, l, hess, scale) = eval_lag_hess_callback!(cb, x, l, hess; obj_weight = scale)

function eval_lag_hess_wrapper!(
    solver::AbstractMadNLPSolver,
    kkt::AbstractKKTSystem{T, VT, MT, QN},
    x::PrimalVector{T},
        l::AbstractVecOrMat{T},
        M = allcolumns(x);
    is_resto=false,
) where {T, VT, MT<:AbstractMatrix{T}, QN<:AbstractQuasiNewton{T, VT}}
    isempty(M) && return get_hessian(kkt)
    cb = get_cb(solver)
    cnt = get_cnt(solver)
    @trace(get_logger(solver), "Update BFGS matrices.")

    # a quasi-Newton approximation is of one instance: the KKT system's and the iterate's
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

# The evaluations of the instances of a batch model, with the arithmetic of the callbacks of one
# instance (eval_f_callback, eval_grad_f_callback!, ...) in each column
@noinline function eval_together!(cb::BatchCallback, f, ::typeof(_eval_f_signed), M, x, sense)
    E = cb.evaluation
    NLPModels.obj!(E.nlp, _full_point(E, cb, x), E.obj)
    copyto!(E.obj_host, E.obj)
    for b in M
        f[b] = sense * (E.obj_host[b] * column(cb, b).obj_scale[])
    end
    return
end
@noinline function eval_together!(cb::BatchCallback, ::Nothing, ::typeof(eval_grad_f_callback!), M, x, g)
    E = cb.evaluation
    if E.g_full === nothing
        NLPModels.grad!(E.nlp, x.data, E.grad_buffer.data)
        @masked M g .= E.grad_buffer .* E.obj_scale
    else
        NLPModels.grad!(E.nlp, _full_point(E, cb, x), E.g_full.data)
        @masked M g .= E.free.g .* E.obj_scale
    end
    return
end
@noinline function eval_together!(cb::BatchCallback, ::Nothing, ::typeof(eval_cons_callback!), M, x, c)
    E = cb.evaluation
    NLPModels.cons!(E.nlp, _full_point(E, cb, x), E.con_buffer.data)
    @masked M c .= E.con_buffer .* E.con_scale
    return
end
@noinline function eval_together!(cb::BatchCallback, ::Nothing, ::typeof(eval_jac_callback!), M, x, jac)
    E = cb.evaluation
    NLPModels.jac_coord!(E.nlp, _full_point(E, cb, x), E.jac_buffer.data)
    if E.free === nothing
        @masked M jac .= E.jac_buffer .* E.jac_scale
    else
        @masked M jac .= E.free.jac .* E.jac_scale
    end
    return
end
@noinline function eval_together!(cb::BatchCallback, ::Nothing, ::typeof(_eval_lag_hess!), M, x, l, hess, scale)
    E = cb.evaluation
    E.con_buffer .= l .* E.con_scale
    for b in 1:nbatch(cb)
        E.weights_host[b] = scale * column(cb, b).obj_scale[]
    end
    copyto!(E.weights, E.weights_host)
    NLPModels.hess_coord!(E.nlp, _full_point(E, cb, x), E.con_buffer.data, E.weights, E.hess_buffer.data)
    if E.free === nothing
        @masked M hess .= E.hess_buffer
    else
        @masked M hess .= E.free.hess
    end
    return
end
