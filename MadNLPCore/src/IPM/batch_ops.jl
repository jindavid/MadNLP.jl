# Batched stages: stages of the regular iteration that run once for all instances of a batch.
#
# A batch built from a batch model stores the vectors of its instances side by side
# (`BatchStorage`), so an operation on a vector of every instance is an operation on a matrix
# with one column per instance: one broadcast, one reduction over the rows, one evaluation of the
# batch model or one kernel, whatever the number of instances. A batched stage is the twin of
# the stage of one instance (`evaluate_stage!` and `update_stage!` in solver.jl), which stays the
# reference:
# - it runs the operations of that stage in the same order, each once, for the instances that
#   the loop over the instances would run: those in the regular phase whose iteration goes on;
# - every write is masked: the columns of the other instances are left as they are;
# - the scalars of an instance (step lengths, barrier parameter, counters, status) stay in the
#   instance: those that the operations need are uploaded once per stage, the reductions of a
#   stage are read from the device once, and the decisions are taken instance by instance on
#   the host, by the code that the stage of one instance runs.
# The operations are broadcasts and reductions over the rows of the matrices, which run on
# `Array`s as on GPU arrays. Those that are neither (COO to CSC transfers, sparse products) are
# functions of MadCore, with a method for `Array`s and a kernel for GPU arrays. On `Array`s the
# batched stages give the results of the stages of each instance bit for bit, but for the sums
# in the scaling of the dual infeasibility and of the complementarity (see `convergence_tests!`).

"""
    BatchStages

The workspace of the batched stages of a `MadNLPBatchSolver`: the matrices of the
vectors of its instances that the stages work on (`arrays`, found once with
[`batch_array`](@ref) from the vectors of the first instance), the mask of the instances that
the current operation runs, buffers for the scalars of the instances and for the reductions,
and the matrices in which the batch model is evaluated.
"""
struct BatchStages{T, VT <: AbstractVector{T}, MT <: AbstractMatrix{T}, MB <: AbstractMatrix{Bool}, A <: NamedTuple, R}
    arrays::A                  # the matrices of the vectors of the instances
    active::Vector{Int}        # the instances that the current operation runs
    mask_host::Vector{Bool}    # whether each instance is one of them
    mask::MB                   # the same on the device, 1 × nbatch
    scalars_host::Matrix{T}    # the scalars of the instances that the operations need, one column per instance
    scalars::MT                # the same on the device
    reductions::MT             # the reductions over the rows of the matrices, one row per instance
    reductions_host::Matrix{T} # the same on the host
    weights_host::Vector{T}    # the objective weights of the Hessians of the Lagrangian
    weights::VT                # the same on the device
    x::MT                      # the points at which the batch model is evaluated
    grad::MT                   # its gradients,
    jac::MT                    # Jacobians
    hess::MT                   # and Hessians of the Lagrangian
    at_iterate::Vector{Bool}   # whether the column of `x` of each instance holds its iterate
    jt::R                      # the rows of the transposed Jacobian of the KKT system (SparseRows)
    cnt::MadNLPCounters        # the times of the batched operations, until they are shared
    work::Dict{Symbol, Any}    # the workspaces of the other batched stages, built at their first use
end

# Rows of `scalars` in the update stage, and columns of `reductions` in the evaluate stage.
const N_STAGE_SCALARS = 6
const N_STAGE_REDUCTIONS = 9

function BatchStages(instances, model::NLPModels.AbstractBatchNLPModel{T}, storage::BatchStorage{VT}) where {T, VT}
    nbatch = storage.nbatch
    meta = model.meta
    matrix(n) = fill!(similar(storage.like, n, nbatch), zero(T))
    x, grad, jac, hess = matrix(meta.nvar), matrix(meta.nvar), matrix(meta.nnzj), matrix(meta.nnzh)
    mask_host = fill(false, nbatch)
    mask = copyto!(similar(storage.like, Bool, 1, nbatch), mask_host)
    return BatchStages(
        stage_arrays(first(instances), storage, (; x0 = meta.x0, grad, jac, hess)),
        Int[], mask_host, mask,
        zeros(T, N_STAGE_SCALARS, nbatch), matrix(N_STAGE_SCALARS),
        fill!(similar(storage.like, nbatch, N_STAGE_REDUCTIONS), zero(T)), zeros(T, nbatch, N_STAGE_REDUCTIONS),
        ones(T, nbatch), fill!(similar(storage.like, nbatch), one(T)),
        x, grad, jac, hess, fill(false, nbatch),
        jacobian_transpose_rows(get_kkt(first(instances)), storage.like),
        MadNLPCounters(start_time = _now(), timer = create_timer(VT)),
        Dict{Symbol, Any}(),
    )
end

"""
    stage_work!(create, stages::BatchStages, name::Symbol)

The workspace `name` of a batched stage, built with `create()` at its first use. A stage keeps
its own matrices and buffers there, apart from those of the other stages.
"""
stage_work!(create, stages::BatchStages, name::Symbol) = get!(create, stages.work, name)

# The matrices of the vectors of the instances that the batched stages work on, named after
# the vectors of an instance. Each is found from the vector of the first instance `s`: the
# layout of the vectors is that of the instance, and is not repeated here. `model` holds the
# starting points of the batch model and the matrices of its results.
function stage_arrays(s::AbstractMadNLPSolver, storage::BatchStorage, model)
    A(a) = batch_array(storage, a)
    cb, ind_ineq = get_cb(s), get_ind_ineq(s)
    c, y, w4 = A(get_c(s)), A(get_y(s)), A(dual(get__w4(s)))
    return (;
        # iterate, bounds, multipliers
        x = A(full(get_x(s))), x_variable = A(variable(get_x(s))), x_slack = A(slack(get_x(s))),
        x_lr = A(get_x_lr(s)), x_ur = A(get_x_ur(s)), x_trial = A(full(get_x_trial(s))),
        xl = A(full(get_xl(s))), xl_r = A(get_xl_r(s)), xl_slack = A(slack(get_xl(s))),
        xu = A(full(get_xu(s))), xu_r = A(get_xu_r(s)), xu_slack = A(slack(get_xu(s))),
        zl = A(full(get_zl(s))), zl_r = A(get_zl_r(s)), zu = A(full(get_zu(s))), zu_r = A(get_zu_r(s)),
        y, y_ineq = MadCore.batch_rows(y, ind_ineq),
        # objective gradient, constraints, product with the transposed Jacobian
        f = A(full(get_f(s))), f_variable = A(variable(get_f(s))),
        c, c_ineq = MadCore.batch_rows(c, ind_ineq), c_trial = A(get_c_trial(s)), jacl = A(get_jacl(s)),
        # step
        d_dual = A(dual(get_d(s))), d_dual_lb = A(dual_lb(get_d(s))), d_dual_ub = A(dual_ub(get_d(s))),
        # scratch of get_inf_pr_orig
        w4, w4_ineq = MadCore.batch_rows(w4, ind_ineq),
        # callback
        con_scale = A(cb.con_scale), jac_scale = A(cb.jac_scale), con_buffer = A(cb.con_buffer),
        x0 = model.x0, fixed_handler_arrays(cb.fixed_handler, cb, A, model)...,
        kkt_arrays(get_kkt(s), A)...,
    )
end

# The model evaluates all its variables: without removed variables, its results are those of
# the callback.
fixed_handler_arrays(::AbstractFixedVariableTreatment, cb, A, model) =
    (; grad_free = model.grad, jac_free = model.jac, hess_free = model.hess)
# With the fixed variables removed (`MakeParameter`): the buffers of the handler in which the
# callback evaluates the model, and the entries of the free variables in the results.
function fixed_handler_arrays(handler::MakeParameter, cb, A, model)
    x_full = A(handler.x_full)
    return (;
        x_full, x_full_free = view(x_full, handler.free, :), g_full = A(handler.g_full),
        jac_buffer = A(cb.jac_buffer), hess_buffer = A(cb.hess_buffer),
        grad_free = view(model.grad, handler.free, :), jac_free = view(model.jac, handler.ind_jac_free, :),
        hess_free = view(model.hess, handler.ind_hess_free, :),
    )
end

# The Jacobian and the Hessian of a sparse KKT system: the COO values that `compress_jacobian!`
# and `compress_hessian!` transfer (`jac_coo`, `hess_coo`), of which the callback fills
# `jac_callback` and `hess_coo`, and the nonzeros of the compressed matrices. The augmented
# system keeps the entries of the slacks after those of the callback.
function kkt_arrays(kkt::SparseKKTSystem, A)
    jac_coo = A(kkt.jac_raw.V)
    ns, n_jac = length(kkt.ind_ineq), size(jac_coo, 1)
    return (;
        jac_callback = A(get_jacobian(kkt)), jac_coo, jac_slack = view(jac_coo, (n_jac - ns + 1):n_jac, :),
        jac_nz = A(MadCore.nonzeros(kkt.jac_com)),
        hess_coo = A(get_hessian(kkt)), hess_nz = A(MadCore.nonzeros(kkt.hess_com)),
    )
end
# The condensed system compresses the transposed Jacobian, and `jtprod!` fills the entries of
# the slacks in `jacl` (`jacl_slack`) apart.
function kkt_arrays(kkt::SparseCondensedKKTSystem, A)
    n = size(kkt.hess_com, 1)
    return (;
        jac_callback = A(get_jacobian(kkt)), jac_coo = A(kkt.jt_coo.V), jac_nz = A(MadCore.nonzeros(kkt.jt_csc)),
        hess_coo = A(get_hessian(kkt)), hess_nz = A(MadCore.nonzeros(kkt.hess_com)),
        n_condensed = n,
    )
end

# The matrix that `jtprod!` multiplies by, row by row: the adjoint of the compressed Jacobian
# of the augmented system, the compressed transposed Jacobian of the condensed one.
jacobian_transpose_rows(kkt::SparseKKTSystem, like) = MadCore.sparse_rows(kkt.jac_com', like)
jacobian_transpose_rows(kkt::SparseCondensedKKTSystem, like) = MadCore.sparse_rows(kkt.jt_csc, like)
jacobian_csc_map(kkt::SparseKKTSystem) = kkt.jac_csc_map
jacobian_csc_map(kkt::SparseCondensedKKTSystem) = kkt.jt_csc_map

"""
    batch_stages_obstacle(solver::AbstractMadNLPSolver)

Why the stages of a batch of instances like `solver` cannot run batched, as a `String`, or
`nothing` if they can. The batched stages cover a `MadNLPSolver` with a `SparseCallback`, an
exact Hessian and a `SparseKKTSystem` or a `SparseCondensedKKTSystem` (the default options,
`ShiftedPreset` and `CondensedPreset` on a sparse model), with either treatment of the fixed
variables.
"""
function batch_stages_obstacle(solver::AbstractMadNLPSolver)
    solver isa MadNLPSolver || return "the instances are not `MadNLPSolver`s"
    cb, kkt = get_cb(solver), get_kkt(solver)
    cb isa SparseCallback ||
        return "the callback of the instances is a $(nameof(typeof(cb))), not a SparseCallback (the model declares a dense Jacobian and Hessian)"
    kkt isa Union{SparseKKTSystem, SparseCondensedKKTSystem} ||
        return "the KKT system of the instances is a $(nameof(typeof(kkt))), not a SparseKKTSystem or a SparseCondensedKKTSystem"
    kkt.quasi_newton isa ExactHessian || return "the Hessian of the instances is a quasi-Newton approximation"
    (jacobian_csc_map(kkt) === nothing || kkt.hess_csc_map === nothing) &&
        return "the Jacobian and the Hessian of the KKT system of the instances are not compressed in CSC format"
    return nothing
end

# The workspace of the batched stages of a batch, or `nothing` if its stages loop over the
# instances. `choice` is the keyword `batch_stages` of `MadNLPBatchSolver`.
function create_batch_stages(choice::Union{Bool, Nothing}, instances, model, storage::BatchStorage)
    choice === false && return nothing
    obstacle = batch_stages_obstacle(first(instances))
    if obstacle !== nothing
        choice === true && throw(ArgumentError("batch_stages = true, but the stages of this batch cannot run batched: " * obstacle))
        return nothing
    end
    # by default, where an operation is a kernel launch: on arrays that are not `Array`s
    choice === nothing && storage.like isa Array && return nothing
    return BatchStages(instances, model, storage)
end

# The instances that the current operation runs --------------------------------

"""
    activate!(f, stages::BatchStages, instances)

Make the instances that the next operations of a batched stage run those that the loop over
the instances would run, in the regular phase with an iteration that goes on, and for which
`f(instance)` holds. Their indices are `stages.active`; the mask on the device is updated if
they changed. Return their number.
"""
function activate!(f, stages::BatchStages, instances)
    empty!(stages.active)
    for (b, instance) in enumerate(instances)
        get_status(instance) == REGULAR && !get_cnt(instance).ended && f(instance) && push!(stages.active, b)
    end
    isempty(stages.active) && return 0
    mask = stages.mask_host
    current = count(mask) == length(stages.active) && all(b -> mask[b], stages.active)
    if !current
        fill!(mask, false)
        mask[stages.active] .= true
        copyto!(stages.mask, mask)
    end
    return length(stages.active)
end

# Row `i` of the scalars of the instances on the device, as a matrix with one row.
scalar_row(stages::BatchStages, i::Int) = view(stages.scalars, i:i, :)

# Add the times of the batched operations measured so far to the counters of the instances
# `targets`, in equal shares.
const SHARED_TIMES = (
    :eval_function_time, :eval_obj_time, :eval_grad_time, :eval_cons_time, :eval_jac_time, :eval_hess_time,
    :convergence_time, :line_search_time, :update_time,
)
function share_times!(stages::BatchStages, instances, targets = stages.active)
    isempty(targets) && return
    for field in SHARED_TIMES
        time = getfield(stages.cnt, field)::Float64
        time == 0 && continue
        setfield!(stages.cnt, field, 0.0)
        for b in targets
            cnt = get_cnt(instances[b])
            setfield!(cnt, field, getfield(cnt, field)::Float64 + time / length(targets))
        end
    end
    return
end

# Masked operations and reductions ----------------------------------------------

# The value of an entry after a masked operation: the result where the mask of the instance is
# set, the old value elsewhere. The expressions are those of the operations of one instance.
@inline masked(m::Bool, new, old) = m ? new : old
@inline masked_product(m::Bool, a, b, old) = m ? a * b : old
@inline masked_negation(m::Bool, a, old) = m ? -a : old
# eval_grad_f_wrapper!: the scaling, then the sense of the objective
@inline masked_gradient(m::Bool, g, obj_scale, sense, old) = m ? (g * obj_scale) * sense : old
# get_inf_pr_orig
@inline masked_violation(m::Bool, c, s, sl, su, y, old) = m ? max(bound_violation(c + s, sl, su), abs(y) * abs(c)) : old
# adjust_boundary!
@inline adjusted_lower(m::Bool, x, xl, c1, c2) = m ? ((x - xl < c1) ? (xl - c2 * max(1, abs(x))) : xl) : xl
@inline adjusted_upper(m::Bool, xu, x, c1, c2) = m ? ((xu - x < c1) ? (xu + c2 * max(1, abs(x))) : xu) : xu
# the steps of the multipliers
@inline stepped(m::Bool, z, alpha, d) = m ? z + alpha * d : z
@inline stepped_fused(m::Bool, y, alpha, d) = m ? muladd(alpha, d, y) : y
# reset_bound_dual!, with kappa_sigma * mu and mu / kappa_sigma
@inline reset_dual(m::Bool, z, x1, x2, ks_mu, mu_ks) = m ? max(min(z, ks_mu / (x1 - x2)), mu_ks / (x1 - x2)) : z
# get_inf_du and get_inf_compl
@inline dual_residual(f, zl, zu, jacl) = abs(f - zl + zu + jacl)
@inline lower_complementarity(x_lr, xl_r, zl_r, mu) = abs((x_lr - xl_r) * zl_r - mu)
@inline upper_complementarity(xu_r, x_ur, zu_r, mu) = abs((xu_r - x_ur) * zu_r - mu)

"""
    reduce_columns!(R, k, op, init, f, arrays...)

Reduce `f.(arrays...)` over the rows with `op`, from `init`, for every instance (column), and
store the results in column `k` of `R`, which has one row per instance: one reduction for all
instances, whose results stay on the device until the stage reads `R`.
"""
function reduce_columns!(R::AbstractMatrix, k::Int, op, init, f, arrays...)
    nbatch = size(R, 1)
    if any(isempty, arrays)
        fill!(view(R, :, k), init)
    else
        mapped = Broadcast.instantiate(Broadcast.broadcasted(f, arrays...))
        copyto!(R, (k - 1) * nbatch + 1, mapreduce(identity, op, mapped; dims = 1, init), 1, nbatch)
    end
    return
end

"""
    step_constraint_multipliers!(y, d, stages::BatchStages)

The step of the constraint multipliers `y` of the instances of the operation along `d`, of the
length in row 1 of the scalars of the instances: `axpy!(alpha, d, y)` for one instance. One
masked broadcast, except on `Array`s. There, the step of one instance is an `axpy!` of BLAS,
which rounds as its kernel for the processor does (with fused multiply-adds for the entries
that it vectorizes, or for all of them), so that no broadcast gives its result on every
processor: each instance takes the `axpy!` of its own solve, on its columns.
"""
function step_constraint_multipliers!(y::AbstractMatrix, d::AbstractMatrix, stages::BatchStages)
    y .= stepped_fused.(stages.mask, y, scalar_row(stages, 1), d)
    return
end
function step_constraint_multipliers!(y::Matrix, d::AbstractMatrix, stages::BatchStages)
    for b in stages.active
        axpy!(stages.scalars_host[1, b], view(d, :, b), view(y, :, b))
    end
    return
end

# Evaluations of the batch model -------------------------------------------------

# Set the points at which the batch model is evaluated: the iterates of the instances of the
# operation, and the starting point of the model in the columns of the other instances, whose
# vectors may hold a point at which the model is not defined.
function evaluation_point!(::AbstractFixedVariableTreatment, batch, stages::BatchStages)
    a = stages.arrays
    stages.x .= masked.(stages.mask, a.x_variable, a.x0)
    return mark_point!(stages)
end
# With the fixed variables removed, as `update_x!`: the free variables in the point of the
# handler, which holds the fixed ones. `update_x!` skips a point whose norm it has seen; the
# instances are told that they have not seen this one.
function evaluation_point!(::MakeParameter, batch, stages::BatchStages)
    a = stages.arrays
    a.x_full_free .= masked.(stages.mask, a.x_variable, a.x_full_free)
    stages.x .= masked.(stages.mask, a.x_full, a.x0)
    for b in stages.active
        get_cb(batch.instances[b]).fixed_handler.hash_x[] = NaN
    end
    return mark_point!(stages)
end
function mark_point!(stages::BatchStages)
    fill!(stages.at_iterate, false)
    stages.at_iterate[stages.active] .= true
    return
end

# Call `evaluate()`, an evaluation of the batch model, and return whether it returned. If it
# throws, the model failed at the point of some instance: the caller then evaluates the
# instances one by one, so that the exception stops the instance that raises it only, as in the
# loop over the instances. An interruption stops every instance of the operation, as it stops a
# solve of one instance.
function model_evaluated(evaluate, batch, stages::BatchStages)
    try
        evaluate()
        return true
    catch e
        e isa InterruptException || return false
        any([set_exception_status!(batch.instances[b], e) for b in stages.active]) && rethrow()
        empty!(stages.active) # they have stopped: no instance is left to evaluate
        return false
    end
end

# The Jacobian of the callback from that of the model, as eval_jac_callback!: with its scaling
# and, where the fixed variables are removed, without their entries.
function callback_jacobian!(handler, stages::BatchStages)
    a = stages.arrays
    handler isa MakeParameter && (a.jac_buffer .= masked.(stages.mask, stages.jac, a.jac_buffer))
    a.jac_callback .= masked_product.(stages.mask, a.jac_free, a.jac_scale, a.jac_callback)
    return
end
# The Hessian of the callback, as eval_lag_hess_callback!
function callback_hessian!(handler, stages::BatchStages)
    a = stages.arrays
    handler isa MakeParameter && (a.hess_buffer .= masked.(stages.mask, stages.hess, a.hess_buffer))
    a.hess_coo .= masked.(stages.mask, a.hess_free, a.hess_coo)
    return
end
# The gradient of the callback, as eval_grad_f_callback!, with the sense of the objective
function callback_gradient!(handler, stages::BatchStages, obj_scale, sense)
    a = stages.arrays
    handler isa MakeParameter && (a.g_full .= masked.(stages.mask, stages.grad, a.g_full))
    a.f_variable .= masked_gradient.(stages.mask, a.grad_free, obj_scale, sense, a.f_variable)
    return
end

# compress_jacobian! and jtprod! of the two KKT systems
function batch_compress_jacobian!(kkt::SparseKKTSystem{T}, stages::BatchStages) where {T}
    a = stages.arrays
    isempty(a.jac_slack) || (a.jac_slack .= masked.(stages.mask, -one(T), a.jac_slack))
    MadCore.batch_coo_to_csc_values!(a.jac_nz, a.jac_coo, kkt.jac_csc_map, stages.mask)
    return
end
function batch_compress_jacobian!(kkt::SparseCondensedKKTSystem, stages::BatchStages)
    a = stages.arrays
    MadCore.batch_coo_to_csc_values!(a.jac_nz, a.jac_coo, kkt.jt_csc_map, stages.mask)
    return
end
function batch_jtprod!(kkt::SparseKKTSystem, stages::BatchStages)
    a = stages.arrays
    MadCore.batch_mul!(a.jacl, stages.jt, a.jac_nz, a.y, stages.mask)
    return
end
function batch_jtprod!(kkt::SparseCondensedKKTSystem, stages::BatchStages)
    a = stages.arrays
    MadCore.batch_mul!(a.jacl, stages.jt, a.jac_nz, a.y, stages.mask)
    jacl_slack = view(a.jacl, (a.n_condensed + 1):size(a.jacl, 1), :)
    isempty(jacl_slack) || (jacl_slack .= masked_negation.(stages.mask, a.y_ineq, jacl_slack))
    return
end

# The evaluate stage ---------------------------------------------------------------

# The twin of `evaluate_stage!`: the Jacobians, the residuals and the termination tests, then
# the Hessians of the Lagrangian of the instances that go on.
function batched_evaluate_stage!(batch, stages::BatchStages)
    instances = batch.instances
    fill!(stages.at_iterate, false)
    if activate!(i -> get_cnt(i).k != 0 && !get_opt(i).jacobian_constant, stages, instances) > 0
        batched_eval_jac!(batch, stages)
        share_times!(stages, instances)
    end
    if activate!(Returns(true), stages, instances) > 0
        @phase_region stages.cnt :convergence_time batched_check_convergence!(batch, stages)
        share_times!(stages, instances)
    end
    if activate!(i -> get_cnt(i).k != 0 && !get_opt(i).hessian_constant, stages, instances) > 0
        batched_eval_lag_hess!(batch, stages)
        share_times!(stages, instances)
    end
    return
end

# The twin of `eval_jac_wrapper!`
function batched_eval_jac!(batch, stages::BatchStages)
    instances = batch.instances
    cb, kkt = get_cb(first(instances)), get_kkt(first(instances))
    evaluated = @timed_region stages.cnt :eval_function_time @timed_region stages.cnt :eval_jac_time begin
        evaluation_point!(cb.fixed_handler, batch, stages)
        done = model_evaluated(batch, stages) do
            Base.invokelatest(NLPModels.jac_coord!, batch.model, stages.x, stages.jac)
        end
        done && callback_jacobian!(cb.fixed_handler, stages)
        done
    end
    evaluated && batch_compress_jacobian!(kkt, stages)
    for b in stages.active
        guarded!(instances[b]) do instance
            evaluated || return eval_jac_wrapper!(instance, get_kkt(instance), get_x(instance))
            cnt = get_cnt(instance)
            cnt.con_jac_cnt += 1
            if cnt.con_jac_cnt == 1 && !is_valid(get_jacobian(get_kkt(instance)))
                throw(InvalidNumberException(:jac))
            end
        end
    end
    return
end

# The twin of `_check_convergence!`: the residuals of all instances, read once, then the
# termination tests of each instance.
function batched_check_convergence!(batch, stages::BatchStages{T}) where {T}
    instances = batch.instances
    a, mask, R = stages.arrays, stages.mask, stages.reductions
    batch_jtprod!(get_kkt(first(instances)), stages)
    # the 1-norms of get_sd and get_sc
    reduce_columns!(R, 1, +, zero(T), abs, a.y)
    reduce_columns!(R, 2, +, zero(T), abs, a.zl_r)
    reduce_columns!(R, 3, +, zero(T), abs, a.zu_r)
    # get_inf_pr, get_inf_du and get_inf_compl, before their scaling
    reduce_columns!(R, 4, max, zero(T), abs, a.c)
    reduce_columns!(R, 5, max, zero(T), dual_residual, a.f, a.zl, a.zu, a.jacl)
    reduce_columns!(R, 6, max, zero(T), lower_complementarity, a.x_lr, a.xl_r, a.zl_r, zero(T))
    reduce_columns!(R, 7, max, zero(T), upper_complementarity, a.xu_r, a.x_ur, a.zu_r, zero(T))
    # get_inf_pr_orig, in its scratch vector
    a.w4 .= masked.(mask, a.c, a.w4)
    isempty(a.w4_ineq) ||
        (a.w4_ineq .= masked_violation.(mask, a.c_ineq, a.x_slack, a.xl_slack, a.xu_slack, a.y_ineq, a.w4_ineq))
    reduce_columns!(R, 8, max, zero(T), abs, a.w4)
    # the norm of the primal variables of the divergence test
    reduce_columns!(R, 9, max, zero(T), abs, a.x_variable)
    copyto!(stages.reductions_host, R)
    for b in stages.active
        guarded!(instances[b]) do instance
            status = convergence_tests!(instance, view(stages.reductions_host, b, :))
            status === nothing || leave_regular!(instance, status)
        end
    end
    return
end

# The part of `_check_convergence!` of one instance that follows the reductions `r` over its
# vectors: the residuals, the iteration line and the termination tests. Returns the status that
# ends the regular phase of the instance, or `nothing`.
function convergence_tests!(solver::AbstractMadNLPSolver{T}, r::AbstractVector{T}) where {T}
    s_max = T(get_opt(solver).s_max)
    n_y, n_zl, n_zu = length(get_y(solver)), length(get_zl_r(solver)), length(get_zu_r(solver))
    # get_sd and get_sc, from the 1-norms. The reduction over the rows of a matrix adds the
    # entries in another order than `norm(v, 1)`, so the two scalings, where they are not 1,
    # and with them inf_du and inf_compl, may differ in their last bits from those of the
    # stage of one instance.
    sd = max(s_max, (r[1] + r[2] + r[3]) / max(1, (n_y + n_zl + n_zu))) / s_max
    sc = max(s_max, (r[2] + r[3]) / max(1, n_zl + n_zu)) / s_max
    set_inf_pr!(solver, r[4])
    set_inf_du!(solver, r[5] / sd)
    set_inf_compl!(solver, max(r[6], r[7]) / sc)
    inf_pr_orig, x_norm = r[8], r[9]
    print_iter(solver, inf_pr_orig)
    return termination_status!(solver, inf_pr_orig, x_norm)
end

# The twin of `eval_lag_hess_wrapper!`
function batched_eval_lag_hess!(batch, stages::BatchStages{T}) where {T}
    instances = batch.instances
    cb, kkt = get_cb(first(instances)), get_kkt(first(instances))
    a = stages.arrays
    evaluated = @timed_region stages.cnt :eval_function_time @timed_region stages.cnt :eval_hess_time begin
        # the Jacobians of this stage were evaluated at the same points
        all(b -> stages.at_iterate[b], stages.active) || evaluation_point!(cb.fixed_handler, batch, stages)
        a.con_buffer .= masked_product.(stages.mask, a.y, a.con_scale, a.con_buffer)
        for b in stages.active
            instance = instances[b]
            # the sense of the objective, then the scaling of the callback
            scale = NLPModels.get_minimize(get_nlp(instance)) ? one(T) : -one(T)
            stages.weights_host[b] = scale * get_cb(instance).obj_scale[]
        end
        copyto!(stages.weights, stages.weights_host)
        done = model_evaluated(batch, stages) do
            Base.invokelatest(NLPModels.hess_coord!, batch.model, stages.x, a.con_buffer, stages.weights, stages.hess)
        end
        done && callback_hessian!(cb.fixed_handler, stages)
        done
    end
    evaluated && MadCore.batch_coo_to_csc_values!(a.hess_nz, a.hess_coo, kkt.hess_csc_map, stages.mask)
    for b in stages.active
        guarded!(instances[b]) do instance
            evaluated || return eval_lag_hess_wrapper!(instance, get_kkt(instance), get_x(instance), get_y(instance))
            cnt = get_cnt(instance)
            cnt.lag_hess_cnt += 1
            if cnt.lag_hess_cnt == 1 && !is_valid(get_hessian(get_kkt(instance)))
                throw(InvalidNumberException(:hess))
            end
        end
    end
    return
end

# The update stage -----------------------------------------------------------------

# The twin of `update_stage!`: the accepted steps taken, and the objective gradients at the
# next iterates.
function batched_update_stage!(batch, stages::BatchStages{T}) where {T}
    instances = batch.instances
    fill!(stages.at_iterate, false)
    activate!(Returns(true), stages, instances) > 0 || return
    cb = get_cb(first(instances))
    # the scalars of the instances that the operations need
    S = stages.scalars_host
    for b in stages.active
        instance = instances[b]
        mu, kappa_sigma = get_mu(instance), get_opt(instance).kappa_sigma
        S[1, b] = get_alpha(instance)
        S[2, b] = get_alpha_z(instance)
        S[3, b] = eps(T) * mu           # c1 of adjust_boundary!
        S[4, b] = kappa_sigma * mu      # the bounds of reset_bound_dual!
        S[5, b] = mu / kappa_sigma
        S[6, b] = get_cb(instance).obj_scale[]
    end
    copyto!(stages.scalars, S)
    @phase_region stages.cnt :update_time batched_update_iterate!(batch, stages)
    sense = NLPModels.get_minimize(get_nlp(first(instances))) ? one(T) : -one(T)
    evaluated = @timed_region stages.cnt :eval_function_time @timed_region stages.cnt :eval_grad_time begin
        evaluation_point!(cb.fixed_handler, batch, stages)
        done = model_evaluated(batch, stages) do
            Base.invokelatest(NLPModels.grad!, batch.model, stages.x, stages.grad)
        end
        done && callback_gradient!(cb.fixed_handler, stages, scalar_row(stages, 6), sense)
        done
    end
    for b in stages.active
        guarded!(instances[b]) do instance
            if evaluated
                cnt = get_cnt(instance)
                cnt.obj_grad_cnt += 1
                if cnt.obj_grad_cnt == 1 && !is_valid(full(get_f(instance)))
                    throw(InvalidNumberException(:grad))
                end
            else
                eval_grad_f_wrapper!(instance, get_f(instance), get_x(instance))
            end
            next_iteration!(instance)
        end
    end
    share_times!(stages, instances)
    return
end

# The twin of `_update_iterate!`
function batched_update_iterate!(batch, stages::BatchStages{T}) where {T}
    a, mask = stages.arrays, stages.mask
    alpha_z, c1, ks_mu, mu_ks = scalar_row(stages, 2), scalar_row(stages, 3), scalar_row(stages, 4), scalar_row(stages, 5)
    a.x .= masked.(mask, a.x_trial, a.x)
    a.c .= masked.(mask, a.c_trial, a.c)
    for b in stages.active
        set_obj_val!(batch.instances[b], get_obj_val_trial(batch.instances[b]))
    end
    # adjust_boundary! moves the bounds that the iterate has reached. Here on all entries: an
    # infinite bound is not within c1 of the iterate, and stays as it is.
    c2 = eps(T)^T(3 / 4)
    a.xl .= adjusted_lower.(mask, a.x, a.xl, c1, c2)
    a.xu .= adjusted_upper.(mask, a.xu, a.x, c1, c2)

    step_constraint_multipliers!(a.y, a.d_dual, stages)

    isempty(a.zl_r) || (a.zl_r .= stepped.(mask, a.zl_r, alpha_z, a.d_dual_lb))
    isempty(a.zu_r) || (a.zu_r .= stepped.(mask, a.zu_r, alpha_z, a.d_dual_ub))
    a.zl .= reset_dual.(mask, a.zl, a.x, a.xl, ks_mu, mu_ks)
    a.zu .= reset_dual.(mask, a.zu, a.xu, a.x, ks_mu, mu_ks)
    return
end

# The times of the batched operations that are still being measured (on a device), at the end
# of a solve: shared between the instances of the last operation.
function flush_stage_times!(batch)
    stages = batch.stages
    stages === nothing && return
    timer_flush!(stages.cnt.timer, stages.cnt)
    share_times!(stages, batch.instances, isempty(stages.active) ? eachindex(batch.instances) : stages.active)
    return
end
