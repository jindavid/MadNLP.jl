# Batched direction stage: the linear algebra of the direction stage, once for all instances.
#
# The twin of `direction_stage!` (solver.jl) for a batch with batched stages whose instances
# share a batch linear solver. The barrier update and the setup of the step (the diagonal and
# the right-hand side of the KKT system) run for all instances together (batch_barrier.jl).
# The inertia correction, with its factorizations, its solves and their iterative refinement,
# runs for all instances together, in rounds:
# - a round regularizes, builds and factorizes the KKT matrices of the instances that wait for
#   a factorization (one batched factorization), tests their inertias, solves the systems of
#   those with the correct inertia by iterative refinement (one batched solve and one batched
#   product with the KKT matrices per refinement step, for the instances that still iterate),
#   and takes for each instance the decision that `inertia_correction!` takes (a retry with a
#   larger equality shift, a perturbation, the end, or the restoration phase);
# - the instances that need another factorization form the next round.
# So an instance goes through the factorizations and the solves of its own inertia correction,
# and a stage costs as many rounds as the instance that needs the most of them.
#
# As in batch_ops.jl, every write is masked by the instances of the operation, the scalars of
# the instances stay in the instances (those that the operations need are uploaded once per
# round, the reductions are read once per refinement step) and the decisions are taken on the
# host with the expressions of the code of one instance. The batch linear solver factorizes and
# solves on arrays with one column per instance (`factorize_batch!`, `solve_batch!`); when it
# cannot tell the result of each instance, the round falls back on `factorize_members!`, which
# can. On `Array`s the stage gives the results of the stage of each instance bit for bit.
#
# Covered: `SparseCondensedKKTSystem` and `SparseKKTSystem` with the inertia-based correction
# and Richardson refinement, with or without the scaled and shifted factorization
# (`kkt_scaler`, `primal_shift`, `dual_shift`). For other options the stage loops over the
# instances (`direction_stage_obstacle`).

# The factorization that an instance of the inertia correction waits for.
const FIRST_FACTORIZATION = 1  # of the KKT matrix as it is
const SHIFT_RETRY = 2          # with a larger equality shift (inertia_retry!)
const PERTURBATION = 3         # with a perturbation of the diagonal

# Rows of the scalars of the instances that a round uploads, and the number of reductions.
const DIRECTION_DEL_W = 1      # the increments of regularize_diagonal!
const DIRECTION_DEL_C = 2
const DIRECTION_REGULARIZE = 3 # 1 for the instances that regularize in this round
const DIRECTION_SHIFT = 4      # the equality shift of the condensed KKT system
const N_DIRECTION_SCALARS = 4
const N_DIRECTION_REDUCTIONS = 3

# The state of the inertia correction of each instance between the rounds: the local
# variables of `inertia_correction!`.
struct InertiaStates{T}
    alive::Vector{Bool}       # the instance goes on with the inertia correction of this stage
    waits_for::Vector{Int}    # the factorization that it waits for
    regularize::Vector{Bool}  # its diagonal is regularized before that factorization
    del_w_prev::Vector{T}
    del_c_prev::Vector{T}
    dc::Vector{T}
    started_dw::Vector{Bool}
    num_pos::Vector{Int}      # the inertia of its last factorization
    num_zero::Vector{Int}
    num_neg::Vector{Int}
    inertia_ok::Vector{Bool}
    solve_status::Vector{Bool}
    max_iter_factor::Vector{Int}  # of the refinement of its next solve
    norm_b::Vector{T}             # the norm of the right-hand side of that solve
    queued::Vector{Bool}          # it is one of the instances of the next round
end
InertiaStates{T}(n::Int) where {T} = InertiaStates{T}(
    fill(false, n), fill(FIRST_FACTORIZATION, n), fill(false, n), zeros(T, n), zeros(T, n), zeros(T, n), fill(false, n),
    zeros(Int, n), zeros(Int, n), zeros(Int, n), fill(false, n), fill(false, n), ones(Int, n), zeros(T, n), fill(false, n),
)

"""
    DirectionCalls

The batched operations of the direction stages of a batch so far: the calls of the batch
linear solver (`factorizations` of `factorize_batch!`, `member_factorizations` of the fallback
on `factorize_members!`, `solves` of `solve_batch!`), the `products` with the KKT matrices, the
`reads` of reductions from the device, and the `rounds` of the inertia corrections. None grows
with the number of instances of a round. And the instances that ran the start of the stage
with the functions of one instance, stage after stage: `barrier_fallbacks` for the barrier
update (`_update_barrier_parameter!`) and `setup_fallbacks` for the setup of the step, which
have batched twins (batch_barrier.jl) where the batch has their workspace and the barrier
rule is covered.
"""
mutable struct DirectionCalls
    rounds::Int
    factorizations::Int
    member_factorizations::Int
    solves::Int
    products::Int
    reads::Int
    barrier_fallbacks::Int
    setup_fallbacks::Int
end
DirectionCalls() = DirectionCalls(0, 0, 0, 0, 0, 0, 0, 0)

"""
    DirectionWork

The workspace of the batched direction stage of a `MadNLPBatchSolver`
(`stage_work!(…, stages, :direction)`): the matrices of the vectors of the instances that the
stage works on, the parts of the KKT vectors, the patterns of the KKT matrices, the scaled
factorization of the instances, buffers for the scalars of the instances and for the
reductions, and the state of the inertia correction of each instance.
"""
struct DirectionWork{T, MT <: AbstractMatrix{T}, A <: NamedTuple, V <: NamedTuple, P <: NamedTuple, S}
    arrays::A                  # the matrices of the vectors of the instances
    w::V                       # the parts of the KKT vector of the refinement (_w4),
    d::V                       # of the direction (d)
    w3::V                      # and of the residual of accurate_solve (_w3)
    pattern::P                 # the patterns of the matrices of the KKT system
    scaling::S                 # the scaled factorization of the instances (ScaledFactorizations), or nothing
    copy_values::Bool          # the batch linear solver keeps the values of its matrices in an array of its own
    member_inertia::Bool       # a batched factorization tells the inertia of each instance
    rhs::MT                    # the right-hand sides of the batch linear solver
    scalars_host::Matrix{T}    # the scalars of the instances that a round needs, one column per instance
    scalars::MT                # the same on the device
    reductions::MT             # the reductions over the rows of the matrices, one row per instance
    reductions_host::Matrix{T} # the same on the host
    state::InertiaStates{T}
    members::Vector{MadCore.BatchMemberSolver}  # the member of the batch linear solver of each instance
    entered::Vector{Int}       # the instances of the inertia correction of this stage,
    round::Vector{Int}         # those of the current round, of the next one,
    next::Vector{Int}
    solving::Vector{Int}       # those that solve, that refine, that check the accuracy of their solve
    running::Vector{Int}
    checking::Vector{Int}
    cnt::MadNLPCounters        # the times of the batched operations of a stage, until they are shared
    error::Base.RefValue{Any}  # the first exception of an instance that the options ask to rethrow
    calls::DirectionCalls
end

# The scaled and shifted factorization of the instances (`MadCore.ScaledShiftedSolver`): its
# options, and the matrices of its vectors (`arrays`). The scaling of an instance is in one of
# its two vectors (`vectors`), which alternate at each sweep: `arrays.d[k]` holds vector `k` of
# every instance.
struct ScaledFactorizations{T, LS, V, SC, A <: NamedTuple}
    solvers::Vector{LS}            # the solver of each instance
    vectors::Vector{NTuple{2, V}}  # its two vectors of the scaling
    scaler::SC
    sweeps::Int
    primal_shift::T
    dual_shift::T
    arrays::A
    current::Base.RefValue{Int}    # the vector that holds the scaling of the instances of the round
end

# The instances of the batched operations --------------------------------------

# Make the instances `list` those of the next operations: their indices are `stages.active`,
# and the mask on the device is updated if they changed.
function activate!(stages::BatchStages, list::Vector{Int})
    active = stages.active
    active === list || copyto!(resize!(active, length(list)), list)
    mask = stages.mask_host
    current = count(mask) == length(active) && all(b -> mask[b], active)
    if !current
        fill!(mask, false)
        mask[active] .= true
        copyto!(stages.mask, mask)
    end
    return
end

scalar_row(work::DirectionWork, i::Int) = view(work.scalars, i:i, :)

function read_reductions!(work::DirectionWork)
    copyto!(work.reductions_host, work.reductions)
    work.calls.reads += 1
    return
end

# Run `f(instance)` for instance `b`, as `guarded!`: an exception sets the status of that
# instance only, which leaves the inertia correction. An exception that the options ask to
# rethrow is kept until the stage has run for the other instances, as when the instances run
# as tasks. Returns whether `f` returned.
function guard!(f, work::DirectionWork, instances, b::Int)
    try
        f(instances[b])
        return true
    catch e
        fail!(work, instances, b, e)
        return false
    end
end
function fail!(work::DirectionWork, instances, b::Int, e)
    work.state.alive[b] = false
    set_exception_status!(instances[b], e) && work.error[] === nothing && (work.error[] = e)
    return
end
# an exception of a call of the batch linear solver for the instances `list` is one of each
fail!(work::DirectionWork, instances, list::Vector{Int}, e) = foreach(b -> fail!(work, instances, b, e), copy(list))

# Keep the instances of `list` that go on with the inertia correction. Returns whether some left.
function keep_alive!(list::Vector{Int}, work::DirectionWork)
    n = length(list)
    filter!(b -> work.state.alive[b], list)
    return length(list) < n
end

# Masked operations ---------------------------------------------------------------

# The value of an entry after a masked operation, as in batch_ops.jl: the expressions are
# those of the operations of one instance.
@inline masked_sum(m::Bool, a, b) = m ? a + b : a
@inline masked_difference(m::Bool, a, b) = m ? a - b : a
@inline masked_abs(m::Bool, a, old) = m ? abs(a) : old
# regularize_diagonal!, for the instances of the round that regularize
@inline regularized(m::Bool, flag, a, b) = (m && flag != 0) ? a + b : a
@inline regularized_dual(m::Bool, flag, a, b) = (m && flag != 0) ? a - b : a
# build_kkt! of the condensed KKT system: the weights of the inequality and of the equality rows
@inline inequality_weight(m::Bool, s, d, old) = m ? s / (1 - d * s) : old
@inline equality_weight(m::Bool, shift, d, old) = m ? one(d) / (shift - d) : old
# the scaled factorization: the scaling of JacobiScaler, and the scaled matrix
@inline jacobi_scaling(m::Bool, a, old) = m ? ifelse(a == 0, one(a), one(a) / sqrt(abs(a))) : old
@inline scaled_entry(m::Bool, a, dr, dc, old) = m ? a * dr * dc : old
# solve_kkt! of the condensed KKT system
@inline folded_rhs(m::Bool, D, wz, ws, s, old) = m ? D * (wz + ws / s) : old
@inline folded_slack(m::Bool, b, ws, s) = m ? b + ws / s : b
@inline unfolded_dual(m::Bool, b, D, b2, old) = m ? -b + D * b2 : old
@inline condensed_dual(m::Bool, D, b2, b, old) = m ? D * (b2 - b) : old
@inline recovered_slack(m::Bool, ws, wz, s) = m ? (ws + wz) / s : ws
# reduce_rhs! and finish_aug_solve!
@inline masked_quotient(m::Bool, a, b, old) = m ? a / b : old
@inline lower_dual(m::Bool, d, l_lower, x, l_diag) = m ? (-d + l_lower * x) / l_diag : d
@inline upper_dual(m::Bool, d, u_lower, x, u_diag) = m ? (d - u_lower * x) / u_diag : d
# mul! of the condensed KKT system, and kktmul!
@inline slack_product(m::Bool, beta, ws, alpha, xz) = m ? beta * ws - alpha * xz : ws
@inline scaled_difference(m::Bool, w, alpha, x) = m ? w - alpha * x : w
@inline scaled_sum(m::Bool, w, alpha, x) = m ? w + alpha * x : w
@inline diagonal_product(m::Bool, w, alpha, d, x) = m ? w + alpha * d * x : w
@inline lower_product(m::Bool, beta, w, alpha, x, l_lower, z, l_diag) = m ? beta * w + alpha * (x * l_lower - z * l_diag) : w
@inline upper_product(m::Bool, beta, w, alpha, x, u_lower, z, u_diag) = m ? beta * w + alpha * (x * u_lower + z * u_diag) : w

# The workspace -------------------------------------------------------------------

# The member of a batch linear solver behind the linear solver of a KKT system, or `nothing`;
# and its scaled and shifted factorization, or `nothing`.
batch_member(s::MadCore.LinearSolverBarrier) = batch_member(s.wrapped)
batch_member(s::MadCore.ScaledShiftedSolver) = batch_member(s.inner)
batch_member(s::MadCore.BatchMemberSolver) = s
batch_member(s) = nothing
scaled_solver(s::MadCore.LinearSolverBarrier) = scaled_solver(s.wrapped)
scaled_solver(s::MadCore.ScaledShiftedSolver) = s
scaled_solver(s) = nothing

# The linear solver of a KKT system counts its solves in the counters of its instance.
counts_solves(s::MadCore.LinearSolverBarrier) = getfield(s, :counters)[] !== nothing
counts_solves(s) = false

"""
    direction_stage_obstacle(batch::MadNLPBatchSolver)

Why the direction stage of `batch` does not run batched, as a `String`, or `nothing` if it
does. The batched direction stage needs the batched stages (see `batch_stages`), a batch
linear solver with the batched calls (`batch_linear_solver`, such as `LoopBatchSolver` or
`CUDSSBatchSolver`), the inertia-based correction (`InertiaBased`) and Richardson refinement
(`RichardsonIterator`), as under `CondensedPreset`. Otherwise the direction stage loops over
the instances, as the stages without a batched twin do, whatever `batch_stages` is.
"""
function direction_stage_obstacle(batch)
    batch.stages === nothing && return "the stages of the batch are not batched"
    linear_solver = batch.linear_solver
    linear_solver === nothing && return "the batch has no batch linear solver"
    applicable(batch_values, linear_solver) || return "the batch linear solver has no batched calls (batch_values)"
    instance = first(batch.instances)
    kkt = get_kkt(instance)
    kkt isa SparseKKTSystem && kkt.aug_csc_map === nothing &&
        return "the matrix of the KKT system of the instances is not compressed in CSC format"
    corrector = get_inertia_corrector(instance)
    corrector isa InertiaBased ||
        return "the inertia correction of the instances is $(nameof(typeof(corrector))), not InertiaBased"
    iterator = get_iterator(instance)
    iterator isa RichardsonIterator ||
        return "the iterative refinement of the instances is a $(nameof(typeof(iterator))), not a RichardsonIterator"
    for (b, other) in enumerate(batch.instances)
        member = batch_member(get_kkt(other).linear_solver)
        (member !== nothing && member.batch === linear_solver && member.index == b) ||
            return "the linear solver of instance $b is not member $b of the batch linear solver"
    end
    try
        scaled_factorizations(batch.instances, batch.storage)
    catch e
        e isa ArgumentError || rethrow()
        return "the scaled factorization of the instances has no batched twin: " * e.msg
    end
    return nothing
end

# The workspace of the batched direction stage of `batch`, or `nothing` if its direction stage
# loops over the instances. Built at the first direction stage: the instances are built.
direction_work!(batch, stages::BatchStages) = stage_work!(() -> create_direction_work(batch, stages), stages, :direction)

function create_direction_work(batch, stages::BatchStages{T}) where {T}
    direction_stage_obstacle(batch) === nothing || return nothing
    instances, storage, linear_solver = batch.instances, batch.storage, batch.linear_solver
    instance = first(instances)
    kkt = get_kkt(instance)
    nbatch = storage.nbatch
    A(a) = batch_array(storage, a)
    matrix(n, k = nbatch) = fill!(similar(storage.like, n, k), zero(T))
    # the entries of the inequality constraints in the dual part of a KKT vector
    ind_ineq_dual = kkt.ind_ineq .+ length(kkt.pr_diag)
    parts(v) = kkt_vector_parts(A(full(v)), kkt, ind_ineq_dual)
    scaling = scaled_factorizations(instances, storage)
    arrays = (;
        p = A(full(get_p(instance))), w = A(full(get__w4(instance))), d = A(full(get_d(instance))), w3 = A(full(get__w3(instance))),
        reg = A(kkt.reg), pr_diag = A(kkt.pr_diag), du_diag = A(kkt.du_diag),
        l_diag = A(kkt.l_diag), u_diag = A(kkt.u_diag), l_lower = A(kkt.l_lower), u_lower = A(kkt.u_lower),
        aug = A(MadCore.nonzeros(kkt.aug_com)), hess_nz = stages.arrays.hess_nz, jac_nz = stages.arrays.jac_nz,
        # scratch of reduce_rhs! and finish_aug_solve!
        lb_buffer = matrix(length(kkt.l_diag)), ub_buffer = matrix(length(kkt.u_diag)),
        direction_arrays(kkt, A, matrix)...,
    )
    # the values that the batch linear solver factorizes: those of the matrices of its members,
    # which are columns of the storage, or an array of its own
    values = batch_values(linear_solver)
    target = scaling === nothing ? arrays.aug : scaling.arrays.fac
    shared = values isa DenseMatrix && target isa DenseMatrix && size(values) == size(target) &&
        MadCore.memory_offset(vec(target), vec(values)) == 0
    n_solver = size(kkt.aug_com, 1)
    return DirectionWork(
        (; arrays..., values), parts(get__w4(instance)), parts(get_d(instance)), parts(get__w3(instance)),
        direction_pattern(kkt, stages, storage.like), scaling, !shared, has_member_inertia(linear_solver)::Bool,
        matrix(n_solver), zeros(T, N_DIRECTION_SCALARS, nbatch), matrix(N_DIRECTION_SCALARS),
        matrix(nbatch, N_DIRECTION_REDUCTIONS), zeros(T, nbatch, N_DIRECTION_REDUCTIONS),
        InertiaStates{T}(nbatch),
        MadCore.BatchMemberSolver[batch_member(get_kkt(i).linear_solver) for i in instances],
        Int[], Int[], Int[], Int[], Int[], Int[],
        MadNLPCounters(start_time = _now(), timer = create_timer(typeof(storage.like))),
        Ref{Any}(nothing), DirectionCalls(),
    )
end

# The parts of a KKT vector of the instances, as views of the rows of the matrix `F` of its
# values (`full`): those that `solve_kkt!` and `mul!` of the KKT systems work on.
function kkt_vector_parts(F::AbstractMatrix, kkt, ind_ineq_dual)
    n_tot, m, nlb, nub = length(kkt.pr_diag), length(kkt.du_diag), length(kkt.l_diag), length(kkt.u_diag)
    n = n_tot - length(kkt.ind_ineq)
    rows(r) = view(F, r, :)
    return (;
        primal = rows(1:n_tot), dual = rows((n_tot + 1):(n_tot + m)), primal_dual = rows(1:(n_tot + m)),
        variable = rows(1:n), slack = rows((n + 1):n_tot), dual_ineq = MadCore.batch_rows(F, ind_ineq_dual),
        lr = MadCore.batch_rows(F, kkt.ind_lb), ur = MadCore.batch_rows(F, kkt.ind_ub),
        zl = rows((n_tot + m + 1):(n_tot + m + nlb)), zu = rows((n_tot + m + nlb + 1):(n_tot + m + nlb + nub)),
    )
end

# The matrices of the vectors of a KKT system that the stage works on, beyond those that the
# KKT systems share: the COO values of the augmented system; the buffers and the weights of the
# rows of the condensed one.
direction_arrays(kkt::SparseKKTSystem, A, matrix) = (; aug_coo = A(kkt.aug_raw.V))
function direction_arrays(kkt::SparseCondensedKKTSystem, A, matrix)
    n, ns = size(kkt.hess_com, 1), length(kkt.ind_ineq)
    pr_diag, du_diag, diag_buffer, buffer = A(kkt.pr_diag), A(kkt.du_diag), A(kkt.diag_buffer), A(kkt.buffer)
    return (;
        slack_diag = view(pr_diag, (n + 1):(n + ns), :),
        du_ineq = MadCore.batch_rows(du_diag, kkt.ind_ineq), du_eq = MadCore.batch_rows(du_diag, kkt.ind_eq),
        diag_buffer, diag_ineq = MadCore.batch_rows(diag_buffer, kkt.ind_ineq), diag_eq = MadCore.batch_rows(diag_buffer, kkt.ind_eq),
        buffer, buffer_ineq = MadCore.batch_rows(buffer, kkt.ind_ineq), buffer2 = A(kkt.buffer2), buffer3 = A(kkt.buffer3),
        # scratch of solve_kkt!
        slack_buffer = matrix(ns),
    )
end

# The patterns of the matrices of a KKT system: of the products with the Jacobian, with its
# adjoint and with the Hessian, and the terms of the condensed matrix.
direction_pattern(kkt::SparseKKTSystem, stages::BatchStages, like) = (;
    jac = MadCore.sparse_rows(kkt.jac_com, like), jac_adjoint = stages.jt, hess = MadCore.symmetric_rows(kkt.hess_com, like),
)
direction_pattern(kkt::SparseCondensedKKTSystem, stages::BatchStages, like) = (;
    jt = stages.jt, jt_adjoint = MadCore.sparse_rows(kkt.jt_csc', like), hess = MadCore.symmetric_rows(kkt.hess_com, like),
    condensed = MadCore.condensed_map(length(MadCore.nonzeros(kkt.aug_com)), kkt.dptr, kkt.hptr, kkt.jptr, like),
)

# The scaled and shifted factorization of the instances, or `nothing` if their linear solvers
# factorize the KKT matrix itself. Its vectors are vectors of the instances in the storage; an
# `ArgumentError` is thrown if they are not, or if the scaler has no batched twin.
function scaled_factorizations(instances, storage::BatchStorage)
    all_solvers = [scaled_solver(get_kkt(instance).linear_solver) for instance in instances]
    first(all_solvers) === nothing && return nothing
    all(s -> s !== nothing, all_solvers) || throw(ArgumentError("the linear solvers of the instances differ"))
    solvers = identity.(all_solvers)
    M = first(solvers)
    M.scaler isa Union{NoScaler, JacobiScaler, MaxNormScaler, RuizScaler} ||
        throw(ArgumentError("the scaler is a $(nameof(typeof(M.scaler)))"))
    A(a) = batch_array(storage, a)
    n = length(M.d)
    d = (A(M.d), A(M.dnew))
    # the two vectors of the scaling of each instance, in the order of those of the first one
    column(D, v, b) = MadCore.memory_offset(vec(D), v) == (b - 1) * n
    vectors = map(enumerate(solvers)) do (b, s)
        column(d[1], s.d, b) && column(d[2], s.dnew, b) && return (s.d, s.dnew)
        column(d[1], s.dnew, b) && column(d[2], s.d, b) && return (s.dnew, s.d)
        throw(ArgumentError("the scaling of instance $b is not stored in the batch storage"))
    end
    aug, fac = A(MadCore.nonzeros(M.A)), A(MadCore.nonzeros(M.fac))
    np = M.n_primal
    arrays = (;
        aug, fac, absnz = A(M.absnz), d,
        # the scaling at the row and at the column of each nonzero
        d_rows = map(D -> view(D, M.arow, :), d), d_cols = map(D -> view(D, M.acol, :), d),
        # the diagonal entries of the scaled matrices, of the primal and of the dual block
        fac_primal = view(fac, M.adiag[1:np], :), fac_dual = view(fac, M.adiag[(np + 1):length(M.adiag)], :),
        # the diagonal entries of the KKT matrices, and their values on the pattern with both triangles
        aug_diag = view(aug, M.adiag, :), aug_both = view(aug, M.fmap, :),
        colptr = M.fcolptr, rowval = M.frow,
    )
    sweeps = M.scaler isa JacobiScaler ? 0 : MadCore.scaler_sweeps(M.scaler)
    return ScaledFactorizations(solvers, vectors, M.scaler, sweeps, M.primal_shift, M.dual_shift, arrays, Ref(1))
end

# The stage ---------------------------------------------------------------------

# The direction stage runs batched where the batch has the workspace of the batched stages and
# its options are covered; otherwise it loops over the instances.
function regular_stage!(stage!::typeof(direction_stage!), batch::MadNLPBatchSolver)
    stages = batch.stages
    work = stages === nothing ? nothing : direction_work!(batch, stages)
    work === nothing ? invoke(regular_stage!, Tuple{Any, Any}, stage!, batch) : batched_direction_stage!(batch, stages, work)
    return
end

# The twin of `direction_stage!`: the barrier parameters and the setup of the steps of the
# instances (batch_barrier.jl), then their inertia correction.
function batched_direction_stage!(batch, stages::BatchStages, work::DirectionWork)
    instances, st = batch.instances, work.state
    _reset_regions!(work.cnt)
    fill!(st.alive, false)
    empty!(work.entered)
    for (b, instance) in enumerate(instances)
        (get_status(instance) == REGULAR && !get_cnt(instance).ended) || continue
        st.alive[b] = true
        push!(work.entered, b)
    end
    # the instances that an exception stops leave `work.entered`
    batched_direction_setup!(batch, stages, work)
    if !isempty(work.entered)
        @phase_region work.cnt :inertia_time batched_inertia_correction!(batch, stages, work)
        share_direction_times!(work, instances)
    end
    e = work.error[]
    if e !== nothing
        work.error[] = nothing
        throw(e)
    end
    return
end

# Add the times of the batched operations of the stage to the counters of its instances, in
# equal shares.
const DIRECTION_TIMES = (
    :barrier_time, :step_setup_time, :inertia_time, :linear_solver_time, :build_kkt_time, :symbolic_time,
    :factorization_time, :solve_time, :triangular_solve_time, :kkt_mul_time,
)
function share_direction_times!(work::DirectionWork, instances)
    timer_flush!(work.cnt.timer, work.cnt)
    targets = work.entered
    for field in DIRECTION_TIMES
        time = getfield(work.cnt, field)::Float64
        time == 0 && continue
        setfield!(work.cnt, field, 0.0)
        for b in targets
            cnt = get_cnt(instances[b])
            setfield!(cnt, field, getfield(cnt, field)::Float64 + time / length(targets))
        end
    end
    return
end

# The inertia correction -------------------------------------------------------------

# The twin of `inertia_correction!(::InertiaBased, solver)` for the instances `work.entered`.
function batched_inertia_correction!(batch, stages::BatchStages, work::DirectionWork{T}) where {T}
    instances, st = batch.instances, work.state
    round, next = work.round, work.next
    empty!(round)
    for b in work.entered
        guard!(instance -> start_inertia_correction!(instance, st, b), work, instances, b) && push!(round, b)
    end
    while !isempty(round)
        work.calls.rounds += 1
        batched_factorize!(batch, stages, work)
        # the inertias, and the solves of the instances whose inertia is correct
        empty!(work.solving)
        for b in round
            st.alive[b] && guard!(work, instances, b) do instance
                kkt = get_kkt(instance)
                num_pos, num_zero, num_neg = inertia(kkt.linear_solver)
                st.num_pos[b], st.num_zero[b], st.num_neg[b] = num_pos, num_zero, num_neg
                st.inertia_ok[b] = is_inertia_correct(kkt, num_pos, num_zero, num_neg)
                st.solve_status[b] = false
                if st.inertia_ok[b]
                    # a retried factorization of the condensed system gets more refinement steps
                    st.max_iter_factor[b] = st.waits_for[b] == SHIFT_RETRY ? get_opt(instance).equality_shift_retry_refinement : 1
                    push!(work.solving, b)
                end
            end
        end
        isempty(work.solving) || batched_solve_refine_wrapper!(batch, stages, work)
        # the instances that retry with a larger equality shift, and those whose solve with
        # δ_c alone must be accurate
        empty!(next)
        empty!(work.checking)
        for b in round
            st.queued[b] = false
            st.alive[b] && guard!(work, instances, b) do instance
                opt = get_opt(instance)
                if st.waits_for[b] != PERTURBATION && !st.solve_status[b] &&
                        (!st.inertia_ok[b] || opt.equality_shift_retry_on_refinement) &&
                        inertia_retry!(get_kkt(instance), get_cnt(instance).k, get_inf_pr(instance), opt.tol)
                    st.waits_for[b] = SHIFT_RETRY
                    st.queued[b] = true
                elseif st.solve_status[b] && get_del_c(instance) != zero(T) && !st.started_dw[b]
                    push!(work.checking, b)
                end
            end
        end
        isempty(work.checking) || batched_accurate_solve!(batch, stages, work)
        # the end of the inertia correction, or a perturbation and another factorization
        for b in round
            (st.alive[b] && !st.queued[b]) && guard!(work, instances, b) do instance
                if st.solve_status[b]
                    finish_inertia_correction!(instance, st, b)
                    st.alive[b] = false
                elseif perturb!(instance, st, b)
                    st.queued[b] = true
                else
                    leave_regular!(instance, ROBUST)
                    st.alive[b] = false
                end
            end
            st.alive[b] && st.queued[b] && push!(next, b)
        end
        copyto!(resize!(round, length(next)), next)
    end
    return
end

# The start of `inertia_correction!` of one instance, up to its first factorization.
function start_inertia_correction!(instance::AbstractMadNLPSolver{T}, st::InertiaStates{T}, b::Int) where {T}
    opt = get_opt(instance)
    st.del_w_prev[b] = zero(T)
    st.del_c_prev[b] = zero(T)
    set_del_w!(instance, zero(T))
    set_del_c!(instance, zero(T))
    st.dc[b] = opt.jacobian_regularization_value * get_mu(instance)^(opt.jacobian_regularization_exponent)
    st.started_dw[b] = false
    st.waits_for[b] = FIRST_FACTORIZATION
    st.regularize[b] = false
    @trace(get_logger(instance), "Inertia-based regularization started.")
    # Proactive dual regularization once the Jacobian is determined degenerate
    if get_inertia_corrector(instance).jac_degenerate
        set_del_c!(instance, st.dc[b])
        st.regularize[b] = true
    end
    return
end

# The step of the perturbation schedule of one instance whose solve failed, as the loop of
# `inertia_correction!`. Returns whether the instance factorizes again: `false` if the
# perturbation of the Hessian is too large, and the instance enters the restoration phase.
function perturb!(instance::AbstractMadNLPSolver{T}, st::InertiaStates{T}, b::Int) where {T}
    opt, kkt = get_opt(instance), get_kkt(instance)
    num_pos, num_zero, num_neg = st.num_pos[b], st.num_zero[b], st.num_neg[b]
    @debug(get_logger(instance), "Primal-dual perturbed.")
    regularize_dual = should_regularize_dual(kkt, num_pos, num_zero, num_neg)
    n_primal, n_dual = MadCore.block_structure(kkt)
    dual_singular = num_zero != 0 && n_dual > 0 && num_pos == n_primal
    if dual_singular && regularize_dual && get_del_c(instance) == zero(T)
        set_del_c!(instance, st.dc[b])
    else
        regularize_dual && set_del_c!(instance, st.dc[b])
        if !st.started_dw[b]
            set_del_w!(
                instance, get_del_w_last(instance) == zero(T) ? opt.first_hessian_perturbation :
                    max(opt.min_hessian_perturbation, opt.perturb_dec_fact * get_del_w_last(instance))
            )
            st.started_dw[b] = true
        else
            set_del_w!(instance, get_del_w(instance) * (get_del_w_last(instance) == zero(T) ? opt.perturb_inc_fact_first : opt.perturb_inc_fact))
            if get_del_w(instance) > opt.max_hessian_perturbation
                get_cnt(instance).k += 1
                @debug(get_logger(instance), "Primal regularization is too big. Switching to restoration phase.")
                return false
            end
        end
    end
    st.waits_for[b] = PERTURBATION
    st.regularize[b] = true
    return true
end

# The end of `inertia_correction!` of one instance whose solve succeeded.
function finish_inertia_correction!(instance::AbstractMadNLPSolver{T}, st::InertiaStates{T}, b::Int) where {T}
    corrector = get_inertia_corrector(instance)
    # The Jacobian counts as degenerate in this iteration when δ_c alone was enough.
    if get_del_c(instance) != zero(T) && !st.started_dw[b]
        corrector.degen_iters += 1
        corrector.degen_iters >= DEGEN_ITERS_MAX && (corrector.jac_degenerate = true)
    else
        corrector.degen_iters = 0
    end
    get_del_w(instance) != 0 && (set_del_w_last!(instance, get_del_w(instance)))
    return
end

# The factorizations of a round ------------------------------------------------------

# The twin of `factorize_wrapper!` for the instances of the round, after the regularization of
# the diagonal of those that ask for it.
function batched_factorize!(batch, stages::BatchStages, work::DirectionWork{T}) where {T}
    instances, st, round = batch.instances, work.state, work.round
    kkt = get_kkt(first(instances))
    linear_solver = batch.linear_solver
    # the scalars of the instances that the round needs
    S = work.scalars_host
    regularizes = false
    for b in round
        instance = instances[b]
        @trace(get_logger(instance), "Factorization started.")
        S[DIRECTION_REGULARIZE, b] = st.regularize[b]
        if st.regularize[b]
            regularizes = true
            S[DIRECTION_DEL_W, b] = get_del_w(instance) - st.del_w_prev[b]
            S[DIRECTION_DEL_C, b] = get_del_c(instance) - st.del_c_prev[b]
            st.del_w_prev[b] = get_del_w(instance)
            st.del_c_prev[b] = get_del_c(instance)
            st.regularize[b] = false
        end
        S[DIRECTION_SHIFT, b] = next_equality_shift!(get_kkt(instance))
    end
    copyto!(work.scalars, S)
    activate!(stages, round)
    regularizes && batched_regularize_diagonal!(stages, work)
    @timed_region work.cnt :linear_solver_time begin
        @timed_region work.cnt :build_kkt_time batched_build_kkt!(kkt, stages, work)
        @timed_region work.cnt :symbolic_time for b in round
            guard!(work, instances, b) do instance
                get_cnt(instance).symbolic_cnt += MadCore.analyze!(get_kkt(instance).linear_solver)
            end
        end
        keep_alive!(round, work) && activate!(stages, round)
        isempty(round) || @timed_region work.cnt :factorization_time begin
            batched_scale!(work.scaling, stages)
            work.copy_values && (work.arrays.values .= masked.(stages.mask, factorized_values(work), work.arrays.values))
            factorize_round!(linear_solver, instances, work, round)
        end
    end
    keep_alive!(round, work)
    for b in round
        get_cnt(instances[b]).factorization_cnt += 1
    end
    return
end

# The values that the batch linear solver factorizes, in the storage.
factorized_values(work::DirectionWork) = work.scaling === nothing ? work.arrays.aug : work.scaling.arrays.fac

# The equality shift of the next factorization of a condensed KKT system, as `_set_eq_weights!`.
function next_equality_shift!(kkt::SparseCondensedKKTSystem{T}) where {T}
    e = kkt.eq_shift
    isempty(kkt.ind_eq) && return e.current
    shift = e.override > 0 ? e.override : e.base
    e.override = zero(T)
    e.current = shift
    return shift
end
next_equality_shift!(kkt::SparseKKTSystem{T}) where {T} = zero(T)

# One factorization of the batch linear solver for the instances of the round. If it cannot
# tell the inertia of each, or if it reports that not all succeeded, the members are
# factorized so that each has the result of its own matrix.
function factorize_round!(linear_solver, instances, work::DirectionWork, round::Vector{Int})
    exact = false
    try
        if work.member_inertia
            work.calls.factorizations += 1
            exact = factorize_batch!(linear_solver, round)
        end
        if !exact
            work.calls.member_factorizations += 1
            factorize_members!(linear_solver, [work.members[b] for b in round])
        end
    catch e
        return fail!(work, instances, round, e)
    end
    exact && return
    # the exceptions of the members that failed are those of their instances
    for b in round
        e = take_error!(work.members[b])
        e === nothing || fail!(work, instances, b, e)
    end
    return
end

# regularize_diagonal! of the instances of the round that ask for it
function batched_regularize_diagonal!(stages::BatchStages, work::DirectionWork)
    a, mask = work.arrays, stages.mask
    flag, del_w, del_c = scalar_row(work, DIRECTION_REGULARIZE), scalar_row(work, DIRECTION_DEL_W), scalar_row(work, DIRECTION_DEL_C)
    a.reg .= regularized.(mask, flag, a.reg, del_w)
    a.pr_diag .= regularized.(mask, flag, a.pr_diag, del_w)
    isempty(a.du_diag) || (a.du_diag .= regularized_dual.(mask, flag, a.du_diag, del_c))
    return
end

# build_kkt! of the two KKT systems
function batched_build_kkt!(kkt::SparseKKTSystem, stages::BatchStages, work::DirectionWork)
    a = work.arrays
    MadCore.batch_coo_to_csc_values!(a.aug, a.aug_coo, kkt.aug_csc_map, stages.mask)
    return
end
function batched_build_kkt!(kkt::SparseCondensedKKTSystem, stages::BatchStages, work::DirectionWork)
    a, mask = work.arrays, stages.mask
    # the weights of the rows: D = Σs / (1 - Σd Σs) on the inequality rows and 1 / (δ - Σd) on
    # the equality rows, δ the equality shift of the instance
    if isempty(kkt.ind_eq)
        isempty(a.diag_buffer) || (a.diag_buffer .= inequality_weight.(mask, a.slack_diag, a.du_diag, a.diag_buffer))
    else
        isempty(a.diag_ineq) || (a.diag_ineq .= inequality_weight.(mask, a.slack_diag, a.du_ineq, a.diag_ineq))
        a.diag_eq .= equality_weight.(mask, scalar_row(work, DIRECTION_SHIFT), a.du_eq, a.diag_eq)
    end
    MadCore.batch_condense!(a.aug, work.pattern.condensed, a.hess_nz, a.pr_diag, a.jac_nz, a.diag_buffer, mask)
    return
end

# The scaling and the scaled matrices of the instances of the operation, as `factorize!` of
# their scaled and shifted factorization up to the factorization of its linear solver.
batched_scale!(::Nothing, stages::BatchStages) = nothing
function batched_scale!(sc::ScaledFactorizations{T}, stages::BatchStages) where {T}
    a, mask, active = sc.arrays, stages.mask, stages.active
    # The scaling of an instance is in one of its two vectors, and each sweep goes from one to
    # the other. The sweeps start from the vector that holds the scaling of the first instance,
    # as its own factorization does; an instance whose scaling is in the other one exchanges
    # its vectors, which the sweeps overwrite.
    k = first(sc.vectors[first(active)]) === sc.solvers[first(active)].d ? 1 : 2
    if sc.scaler isa JacobiScaler
        a.d[k] .= jacobi_scaling.(mask, a.aug_diag, a.d[k])
    else
        a.d[k] .= masked.(mask, one(T), a.d[k])
        if sc.sweeps > 0
            a.absnz .= masked_abs.(mask, a.aug_both, a.absnz)
            for _ in 1:sc.sweeps
                MadCore.batch_scaling_sweep!(a.d[3 - k], a.d[k], a.colptr, a.rowval, a.absnz, mask)
                k = 3 - k
            end
        end
    end
    for b in active
        M = sc.solvers[b]
        M.d, M.dnew = sc.vectors[b][k], sc.vectors[b][3 - k]
    end
    sc.current[] = k
    a.fac .= scaled_entry.(mask, a.aug, a.d_rows[k], a.d_cols[k], a.fac)
    iszero(sc.primal_shift) || isempty(a.fac_primal) || (a.fac_primal .= masked_sum.(mask, a.fac_primal, sc.primal_shift))
    iszero(sc.dual_shift) || isempty(a.fac_dual) || (a.fac_dual .= masked_difference.(mask, a.fac_dual, sc.dual_shift))
    return
end

# The solves of a round ----------------------------------------------------------------

# The twin of `solve_refine_wrapper!` for the instances `work.solving`: sets their `solve_status`.
function batched_solve_refine_wrapper!(batch, stages::BatchStages, work::DirectionWork)
    instances, st, solving = batch.instances, work.state, work.solving
    @timed_region work.cnt :linear_solver_time @timed_region work.cnt :solve_time begin
        batched_solve_refine!(batch, stages, work, solving)
        # the instances whose refinement failed and whose linear solver can improve its
        # factorization solve again
        filter!(solving) do b
            st.alive[b] || return false
            cnt = get_cnt(instances[b])
            cnt.backsolve_cnt += cnt.ir
            st.solve_status[b] && return false
            improves = Ref(false)
            guard!(instance -> improves[] = MadCore.improve!(get_kkt(instance).linear_solver), work, instances, b)
            return improves[]
        end
        if !isempty(solving)
            batched_solve_refine!(batch, stages, work, solving)
            for b in solving
                st.alive[b] && (get_cnt(instances[b]).backsolve_cnt += get_cnt(instances[b]).ir)
            end
        end
    end
    return
end

# The twin of `solve_refine!` of the Richardson iterator for the instances `set`: the solutions
# of their KKT systems for the right-hand sides `p` in `d`, with `_w4` as the residual. A
# refinement step is one solve and one product for the instances that still iterate; they
# leave as they converge or reach their number of steps.
function batched_solve_refine!(batch, stages::BatchStages, work::DirectionWork{T}, set::Vector{Int}) where {T}
    instances, st, a = batch.instances, work.state, work.arrays
    kkt = get_kkt(first(instances))
    R, H, running = work.reductions, work.reductions_host, work.running
    activate!(stages, set)
    reduce_columns!(R, 1, max, zero(T), abs, a.p)
    a.d .= masked.(stages.mask, zero(T), a.d)
    read_reductions!(work)
    empty!(running)
    for b in set
        instance = instances[b]
        @debug(get_iterator(instance).logger, "Iterative solver initiated")
        st.norm_b[b] = H[b, 1]
        # the residual ratio of a zero right-hand side, which takes no backsolve, is zero
        st.solve_status[b] = zero(T) < get_iterator(instance).opt.richardson_acceptable_tol
        get_cnt(instance).ir = 0
        st.norm_b[b] != zero(T) && push!(running, b)
    end
    if !isempty(running)
        activate!(stages, running)
        a.w .= masked.(stages.mask, a.p, a.w)
    end
    while !isempty(running)
        batched_solve_kkt!(kkt, batch, stages, work, work.w)
        if keep_alive!(running, work)
            isempty(running) && break
            activate!(stages, running)
        end
        a.d .= masked_sum.(stages.mask, a.d, a.w)
        a.w .= masked.(stages.mask, a.p, a.w)
        @timed_region work.cnt :kkt_mul_time batched_kkt_mul!(kkt, stages, work, work.w, work.d, -one(T), one(T))
        reduce_columns!(R, 1, max, zero(T), abs, a.w)
        reduce_columns!(R, 2, max, zero(T), abs, a.d)
        read_reductions!(work)
        # the residual ratio and the tests of each instance
        filter!(running) do b
            instance = instances[b]
            iterator, cnt = get_iterator(instance), get_cnt(instance)
            cnt.kkt_mul_cnt += 1
            norm_w, norm_x, norm_b = H[b, 1], H[b, 2], st.norm_b[b]
            residual_ratio = norm_w / (min(norm_x, 1.0e6 * norm_b) + norm_b)
            @debug(iterator.logger, @sprintf("%4i %6.2e", cnt.ir, residual_ratio))
            cnt.ir += 1
            st.solve_status[b] = residual_ratio < iterator.opt.richardson_acceptable_tol
            return !((cnt.ir >= st.max_iter_factor[b] * iterator.opt.richardson_max_iter) || (residual_ratio < iterator.opt.richardson_tol))
        end
        isempty(running) || activate!(stages, running)
    end
    return
end

# The twin of `accurate_solve` for the instances `work.checking`, whose solve succeeded with
# δ_c alone: their `solve_status` is whether the refinement reached its target accuracy.
function batched_accurate_solve!(batch, stages::BatchStages, work::DirectionWork{T}) where {T}
    instances, st, a = batch.instances, work.state, work.arrays
    R, H = work.reductions, work.reductions_host
    activate!(stages, work.checking)
    a.w3 .= masked.(stages.mask, a.p, a.w3)
    batched_kkt_mul!(get_kkt(first(instances)), stages, work, work.w3, work.d, -one(T), one(T))
    reduce_columns!(R, 1, max, zero(T), abs, a.p)
    reduce_columns!(R, 2, max, zero(T), abs, a.w3)
    reduce_columns!(R, 3, max, zero(T), abs, a.d)
    read_reductions!(work)
    for b in work.checking
        norm_p = H[b, 1]
        if norm_p == zero(T)
            st.solve_status[b] = true
        else
            ratio = H[b, 2] / (min(H[b, 3], T(1.0e6) * norm_p) + norm_p)
            st.solve_status[b] = ratio < get_iterator(instances[b]).opt.richardson_tol
        end
    end
    return
end

# The scaling of the scaled factorization of the instances of a round, which were factorized
# together: one of its two vectors; `nothing` if the linear solvers factorize the KKT matrix
# itself.
round_scaling(work::DirectionWork) = work.scaling === nothing ? nothing : work.scaling.arrays.d[work.scaling.current[]]

# solve_linear_system! of the linear solvers of the instances of the operation, for the
# right-hand sides `x` (some rows of a KKT vector): one solve of the batch linear solver, in its
# right-hand sides, with the scaling `scaling` of the scaled factorization of each instance.
function batched_linear_solve!(batch, stages::BatchStages, work::DirectionWork, x::AbstractMatrix, scaling = round_scaling(work))
    instances, mask = batch.instances, stages.mask
    for b in stages.active
        counts_solves(get_kkt(instances[b]).linear_solver) && (get_cnt(instances[b]).triangular_solve_cnt += 1)
    end
    @timed_region work.cnt :triangular_solve_time begin
        if scaling === nothing
            work.rhs .= masked.(mask, x, work.rhs)
        else
            work.rhs .= masked_product.(mask, x, scaling, work.rhs)
        end
        work.calls.solves += 1
        try
            solve_batch!(batch.linear_solver, work.rhs, stages.active)
        catch e
            fail!(work, instances, stages.active, e)
        end
        if scaling === nothing
            x .= masked.(mask, work.rhs, x)
        else
            x .= masked_product.(mask, work.rhs, scaling, x)
        end
    end
    for b in stages.active
        e = take_error!(work.members[b])
        e === nothing || fail!(work, instances, b, e)
    end
    return
end

# reduce_rhs! and finish_aug_solve!. The entries of the bounded variables and those of the
# bound multipliers are rows of one matrix, at indices and in a range: an operation on both
# would take them for overlapping and copy the matrix. So the operand that is read (the
# quotients of reduce_rhs!, the entries of the variables of finish_aug_solve!) goes through a
# matrix of its own, with the arithmetic of the operation of one instance.
function batched_reduce_rhs!(stages::BatchStages, work::DirectionWork, v)
    a, mask = work.arrays, stages.mask
    if !isempty(v.lr)
        a.lb_buffer .= masked_quotient.(mask, v.zl, a.l_diag, a.lb_buffer)
        v.lr .= masked_difference.(mask, v.lr, a.lb_buffer)
    end
    if !isempty(v.ur)
        a.ub_buffer .= masked_quotient.(mask, v.zu, a.u_diag, a.ub_buffer)
        v.ur .= masked_difference.(mask, v.ur, a.ub_buffer)
    end
    return
end
function batched_finish_aug_solve!(stages::BatchStages, work::DirectionWork, v)
    a, mask = work.arrays, stages.mask
    if !isempty(v.zl)
        a.lb_buffer .= masked.(mask, v.lr, a.lb_buffer)
        v.zl .= lower_dual.(mask, v.zl, a.l_lower, a.lb_buffer, a.l_diag)
    end
    if !isempty(v.zu)
        a.ub_buffer .= masked.(mask, v.ur, a.ub_buffer)
        v.zu .= upper_dual.(mask, v.zu, a.u_lower, a.ub_buffer, a.u_diag)
    end
    return
end

# solve_kkt! of the two KKT systems, for the KKT vector with the parts `v`, with the last
# factorization of each instance of the operation, whose scaling is `scaling` (that of the
# instances of a round, unless the caller knows the scaling of each instance)
function batched_solve_kkt!(
        kkt::SparseKKTSystem, batch, stages::BatchStages, work::DirectionWork, v, scaling = round_scaling(work),
    )
    batched_reduce_rhs!(stages, work, v)
    batched_linear_solve!(batch, stages, work, v.primal_dual, scaling)
    batched_finish_aug_solve!(stages, work, v)
    return
end
function batched_solve_kkt!(
        kkt::SparseCondensedKKTSystem{T}, batch, stages::BatchStages, work::DirectionWork, v, scaling = round_scaling(work),
    ) where {T}
    a, mask, pattern = work.arrays, stages.mask, work.pattern
    m, ns = size(kkt.jt_csc, 2), length(kkt.ind_ineq)
    batched_reduce_rhs!(stages, work, v)
    if ns == m
        isempty(a.buffer) || (a.buffer .= folded_rhs.(mask, a.diag_buffer, v.dual, v.slack, a.slack_diag, a.buffer))
        MadCore.batch_mul!(v.variable, pattern.jt, a.jac_nz, a.buffer, mask, one(T), one(T))
        batched_linear_solve!(batch, stages, work, v.variable, scaling)
        MadCore.batch_adjoint_mul!(a.buffer2, pattern.jt_adjoint, a.jac_nz, v.variable, mask, true, false)
        if !isempty(a.buffer)
            v.dual .= unfolded_dual.(mask, a.buffer, a.diag_buffer, a.buffer2, v.dual)
            v.slack .= recovered_slack.(mask, v.slack, v.dual, a.slack_diag)
        end
    else
        # folded right-hand side r = wz + ws / Σs of an inequality row, wz of an equality row;
        # the condensed rows add Jᵀ D r to the primal block
        a.buffer .= masked.(mask, v.dual, a.buffer)
        isempty(a.buffer_ineq) || (a.buffer_ineq .= folded_slack.(mask, a.buffer_ineq, v.slack, a.slack_diag))
        a.buffer3 .= masked_product.(mask, a.diag_buffer, a.buffer, a.buffer3)
        MadCore.batch_mul!(v.variable, pattern.jt, a.jac_nz, a.buffer3, mask, one(T), one(T))
        batched_linear_solve!(batch, stages, work, v.variable, scaling)
        # the multipliers of the condensed rows, then the slacks
        MadCore.batch_adjoint_mul!(a.buffer2, pattern.jt_adjoint, a.jac_nz, v.variable, mask, true, false)
        v.dual .= condensed_dual.(mask, a.diag_buffer, a.buffer2, a.buffer, v.dual)
        if !isempty(v.slack)
            a.slack_buffer .= masked.(mask, v.dual_ineq, a.slack_buffer)
            v.slack .= recovered_slack.(mask, v.slack, a.slack_buffer, a.slack_diag)
        end
    end
    batched_finish_aug_solve!(stages, work, v)
    return
end

# mul! of the two KKT systems: the KKT vector with the parts `w` becomes `beta * w + alpha * K * x`
function batched_kkt_mul!(kkt::SparseKKTSystem{T}, stages::BatchStages, work::DirectionWork, w, x, alpha, beta) where {T}
    a, mask, pattern = work.arrays, stages.mask, work.pattern
    work.calls.products += 1
    MadCore.batch_symmetric_mul!(w.primal, pattern.hess, a.hess_nz, x.primal, mask, alpha, beta)
    MadCore.batch_adjoint_mul!(w.primal, pattern.jac_adjoint, a.jac_nz, x.dual, mask, alpha, one(T))
    MadCore.batch_mul!(w.dual, pattern.jac, a.jac_nz, x.primal, mask, alpha, beta)
    batched_kktmul!(stages, work, w, x, alpha, beta)
    return
end
function batched_kkt_mul!(kkt::SparseCondensedKKTSystem{T}, stages::BatchStages, work::DirectionWork, w, x, alpha, beta) where {T}
    a, mask, pattern = work.arrays, stages.mask, work.pattern
    work.calls.products += 1
    MadCore.batch_symmetric_mul!(w.variable, pattern.hess, a.hess_nz, x.variable, mask, alpha, beta)
    MadCore.batch_mul!(w.variable, pattern.jt, a.jac_nz, x.dual, mask, alpha, one(T))
    MadCore.batch_adjoint_mul!(w.dual, pattern.jt_adjoint, a.jac_nz, x.variable, mask, alpha, beta)
    if !isempty(w.slack)
        w.slack .= slack_product.(mask, beta, w.slack, alpha, x.dual_ineq)
        w.dual_ineq .= scaled_difference.(mask, w.dual_ineq, alpha, x.slack)
    end
    batched_kktmul!(stages, work, w, x, alpha, beta)
    return
end

# kktmul!: the diagonal blocks of the unreduced KKT matrix
function batched_kktmul!(stages::BatchStages, work::DirectionWork, w, x, alpha, beta)
    a, mask = work.arrays, stages.mask
    w.primal .= diagonal_product.(mask, w.primal, alpha, a.reg, x.primal)
    isempty(w.dual) || (w.dual .= diagonal_product.(mask, w.dual, alpha, a.du_diag, x.dual))
    if !isempty(w.lr)
        w.lr .= scaled_difference.(mask, w.lr, alpha, x.zl)
        w.zl .= lower_product.(mask, beta, w.zl, alpha, x.lr, a.l_lower, x.zl, a.l_diag)
    end
    if !isempty(w.ur)
        w.ur .= scaled_sum.(mask, w.ur, alpha, x.zu)
        w.zu .= upper_product.(mask, beta, w.zu, alpha, x.ur, a.u_lower, x.zu, a.u_diag)
    end
    return
end
