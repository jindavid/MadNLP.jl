# Batched interior-point solver (regular phase): solves a batch of NLPs sharing one
# sparsity pattern in lockstep. The expensive shared work — callback evaluations and the
# KKT factorization/solve — is batched (one cuDSS ubatch / one CPU loop), while the cheap
# per-instance scalar control logic (barrier update, fraction-to-boundary, filter line
# search, termination) reuses MadNLP's own kernels on column views, guaranteeing
# per-instance fidelity to single-instance MadNLP. Converged instances are dropped from
# the active set via the BatchView machinery.
#
# Milestone-2 scope: regular phase, monotone barrier, inertia handled by primal
# regularization bumps (no separate restoration phase yet — non-convergent instances are
# reported with their status).

# Preallocated per-instance line-search scratch (reused every IPM iteration).
struct LSWork{T}
    alpha::Vector{T}; alpha_z::Vector{T}; theta::Vector{T}; varphi::Vector{T}
    varphi_d::Vector{T}; alpha_min::Vector{T}; theta_tr::Vector{T}; varphi_tr::Vector{T}
    switching::Vector{Bool}; accepted::Vector{Bool}; active::Vector{Bool}
    resto::Vector{Bool}; fail::Vector{Bool}; arm::Vector{Bool}
end
LSWork{T}(bs::Int) where T = LSWork{T}(
    zeros(T,bs), zeros(T,bs), zeros(T,bs), zeros(T,bs), zeros(T,bs), zeros(T,bs), zeros(T,bs), zeros(T,bs),
    falses(bs), falses(bs), falses(bs), falses(bs), falses(bs), falses(bs))

# Per-instance feasibility-restoration (robust restorer) state. Same KKT sparsity as the
# regular phase; only the diagonal/rhs differ + the p/n feasibility slacks.
mutable struct BatchRR{T, MT, VT}
    pp::MT; nn::MT; zp::MT; zn::MT                 # (m × bs)
    dpp::MT; dnn::MT; dzp::MT; dzn::MT
    pp_trial::MT; nn_trial::MT
    f_R::MT; x_ref::MT; D_R::MT                    # (n_tot × bs)
    mu_R::VT; tau_R::VT; zeta::VT; theta_ref::VT
    obj_val_R::VT; obj_val_R_trial::VT
    inf_pr_R::VT; inf_du_R::VT; inf_compl_R::VT
    inresto::Vector{Bool}
    filters_R::Vector{Vector{Tuple{T, T}}}
end

mutable struct UniformBatchMadNLPSolver{T, MT, VT, BCB, KKT, BVS}
    bcb::BCB
    kkt::KKT
    batch_views::BVS
    opt::MadNLPOptions{T}
    logger::MadNLPLogger

    bs::Int
    nx::Int; ns::Int; n_tot::Int; m::Int; nlb::Int; nub::Int
    ind_lb::Vector{Int}; ind_ub::Vector{Int}
    ind_llb::Vector{Int}; ind_uub::Vector{Int}; ind_ineq::Vector{Int}

    # primal/dual state, each (n_tot × bs) unless noted
    x::MT; xl::MT; xu::MT; zl::MT; zu::MT; f::MT
    y::MT; c::MT; jacl::MT                 # (m × bs) for y,c ; (n_tot × bs) for jacl
    x_trial::MT; c_trial::MT
    rhs::MT                                # (m × bs) equality rhs (b for eq rows, 0 for ineq)

    d::BatchUnreducedKKTVector{T, MT}
    p::BatchUnreducedKKTVector{T, MT}

    # per-instance scalars (length bs)
    mu::Vector{T}; tau::Vector{T}
    obj_val::Vector{T}; obj_val_trial::Vector{T}
    theta_min::Vector{T}; theta_max::Vector{T}
    inf_pr::Vector{T}; inf_du::Vector{T}; inf_compl::Vector{T}
    status::Vector{Status}; iter::Vector{Int}; acceptable_cnt::Vector{Int}
    filters::Vector{Vector{Tuple{T, T}}}

    # scratch
    bx::MT          # model variable space (nvar_nlp × bs)
    bf::VT          # bs
    bv::MT          # m × bs (hessian eval scratch)
    obj_weight::VT  # bs

    rr::BatchRR{T, MT, VT}   # feasibility-restoration state
    ls::LSWork{T}            # preallocated line-search scratch
    del_w::Vector{T}         # per-instance primal (Hessian) regularization
    del_c::Vector{T}         # per-instance dual (Jacobian) regularization
end

# --- column-view helpers -----------------------------------------------------------
@inline _col(M, j) = view(M, :, j)
@inline _rows(M, idx, j) = view(M, idx, j)

# Accepts any batch model providing the batched eval API + a `meta` with per-instance dims,
# matrix bounds, and `nbatch` — both the forked `NLPModels.AbstractBatchNLPModel` and an
# `AbstractNLPModel`-with-matrix-storage model (lib/BatchNLPModels). `T`/`MT` are derived
# from `get_x0(bnlp)` (a `(nvar × nbatch)` matrix) rather than the model's type parameters.
function UniformBatchMadNLPSolver(
    bnlp;
    uniformbatch_linear_solver = LoopedBatchLinearSolver,
    opt_linear_solver = default_options(uniformbatch_linear_solver),
    kwargs...,
)
    MT = typeof(NLPModels.get_x0(bnlp))
    T = eltype(MT)
    VT = typeof(similar(NLPModels.get_x0(bnlp), T, 0))
    VI = Vector{Int}
    opt = MadNLPOptions{T}(;
        tol = get_tolerance(T, SparseKKTSystem),
        callback = SparseCallback,
        kkt_system = SparseKKTSystem,
        linear_solver = LoopedBatchLinearSolver,
        nlp_scaling = false,
    )
    set_options!(opt, kwargs)
    logger = MadNLPLogger(; print_level=opt.print_level)

    bcb = create_callback(
        UniformBatchCallback{T, VT, MT, VI}, bnlp;
        fixed_variable_treatment = opt.fixed_variable_treatment,
        equality_treatment = opt.equality_treatment,
    )
    bs = bcb.batch_size
    nx = bcb.nvar; ns = length(bcb.ind_ineq); n_tot = nx + ns; m = bcb.ncon
    ind_lb = collect(bcb.ind_lb); ind_ub = collect(bcb.ind_ub)
    nlb = length(ind_lb); nub = length(ind_ub)

    batch_views = BatchViewState(bcb, bs)
    kkt = create_kkt_system(SparseKKTSystem, bcb, uniformbatch_linear_solver;
                            opt_linear_solver = opt_linear_solver,
                            batch_views = batch_views)

    zeros_nt() = fill!(similar(bcb.con_buffer, n_tot, bs), zero(T))
    zeros_m()  = fill!(similar(bcb.con_buffer, m, bs), zero(T))

    x  = zeros_nt(); xl = zeros_nt(); xu = zeros_nt()
    zl = zeros_nt(); zu = zeros_nt(); f  = zeros_nt()
    y  = zeros_m();  c  = zeros_m();  jacl = zeros_nt()
    x_trial = zeros_nt(); c_trial = zeros_m()
    rhs = zeros_m()

    d = BatchUnreducedKKTVector(MT, VT, n_tot, m, nlb, nub, bs, ind_lb, ind_ub)
    p = BatchUnreducedKKTVector(MT, VT, n_tot, m, nlb, nub, bs, ind_lb, ind_ub)

    nvar_nlp = bnlp.meta.nvar
    bx = fill!(similar(bcb.con_buffer, nvar_nlp, bs), zero(T))
    bf = similar(bcb.con_buffer, bs); fill!(bf, zero(T))
    bv = zeros_m()
    obj_weight = similar(bcb.con_buffer, bs); fill!(obj_weight, one(T))

    z(n) = zeros(T, n)
    rr = BatchRR{T, MT, VT}(
        zeros_m(), zeros_m(), zeros_m(), zeros_m(),
        zeros_m(), zeros_m(), zeros_m(), zeros_m(),
        zeros_m(), zeros_m(),
        zeros_nt(), zeros_nt(), zeros_nt(),
        z(bs), z(bs), z(bs), z(bs), z(bs), z(bs), z(bs), z(bs), z(bs),
        fill(false, bs), [Tuple{T,T}[] for _ in 1:bs],
    )
    return UniformBatchMadNLPSolver{T, MT, VT, typeof(bcb), typeof(kkt), typeof(batch_views)}(
        bcb, kkt, batch_views, opt, logger,
        bs, nx, ns, n_tot, m, nlb, nub, ind_lb, ind_ub,
        collect(bcb.ind_llb), collect(bcb.ind_uub), collect(bcb.ind_ineq),
        x, xl, xu, zl, zu, f, y, c, jacl, x_trial, c_trial, rhs,
        d, p,
        z(bs), z(bs), z(bs), z(bs), z(bs), z(bs), z(bs), z(bs), z(bs),
        fill(INITIAL, bs), zeros(Int, bs), zeros(Int, bs),
        [Tuple{T,T}[] for _ in 1:bs],
        bx, bf, bv, obj_weight, rr, LSWork{T}(bs), z(bs), z(bs),
    )
end

# --- batched evaluations -----------------------------------------------------------
function batch_eval_obj!(s::UniformBatchMadNLPSolver)
    _eval_f_wrapper(s.bcb, s.bx, s.bf)        # scaled obj into bf
    @inbounds for j in 1:s.bs
        s.obj_val[j] = s.bf[j] * s.bcb.obj_sign[1, j]
    end
    return
end

function batch_eval_grad!(s::UniformBatchMadNLPSolver)
    bg = view(s.f, 1:s.nx, :)
    _eval_grad_f_wrapper!(s.bcb, s.bx, bg)
    bg .*= s.bcb.obj_sign
    return
end

function batch_eval_cons!(s::UniformBatchMadNLPSolver)
    s.m == 0 && return
    _eval_cons_wrapper!(s.bcb, s.bx, s.c)     # raw scaled cons
    s.c .-= s.rhs                              # subtract equality rhs (b for eq rows, 0 else)
    if s.ns > 0
        view(s.c, s.ind_ineq, :) .-= view(s.x, s.nx+1:s.nx+s.ns, :)   # subtract slacks
    end
    return
end

# Assemble Hessian-of-Lagrangian + Jacobian into the KKT nzVals at the current iterate.
function batch_assemble!(s::UniformBatchMadNLPSolver{T}) where T
    @inbounds for j in 1:s.bs
        # restoration uses obj_weight = 0 (Lagrangian Hessian = yᵀ∇²c only); the ζD²
        # primal term is added in rr_set_diag_col!.
        s.obj_weight[j] = s.rr.inresto[j] ? zero(T) : s.bcb.obj_sign[1, j] * s.bcb.obj_scale[1, j]
    end
    assemble_kkt!(s.kkt, s.bcb, s.bx, s.y, s.obj_weight, s.bv)
    return
end

# jacl = Jᵀ y, per instance, from the COO Jacobian values in the KKT.
function batch_jtprod!(s::UniformBatchMadNLPSolver)
    fill!(s.jacl, zero(eltype(s.jacl)))
    s.m == 0 && return
    bkkt = s.kkt
    nnzj = bkkt.nnzj
    joff = bkkt.n_tot + bkkt.nnzh
    jacvals = view(bkkt.nzVals, joff+1:joff+nnzj, :)
    jI = s.bcb.jac_I; jJ = s.bcb.jac_J
    @inbounds for j in 1:s.bs, k in 1:nnzj
        s.jacl[jJ[k], j] += jacvals[k, j] * s.y[jI[k], j]
    end
    # slack columns contribute -y on the inequality rows
    if s.ns > 0
        @inbounds for j in 1:s.bs, (si, row) in enumerate(s.ind_ineq)
            s.jacl[s.nx + si, j] += -s.y[row, j]
        end
    end
    return
end

# --- initialization ----------------------------------------------------------------
function batch_initialize!(s::UniformBatchMadNLPSolver{T}) where T
    opt = s.opt
    # bounds (variable part) from the model, relaxed; slack bounds from lcon/ucon
    lvar = get_lvar(s.bcb); uvar = get_uvar(s.bcb)     # (nx × bs)
    view(s.xl, 1:s.nx, :) .= lvar
    view(s.xu, 1:s.nx, :) .= uvar
    if s.ns > 0
        lcon = get_lcon(s.bcb); ucon = get_ucon(s.bcb)
        view(s.xl, s.nx+1:s.n_tot, :) .= view(lcon, s.ind_ineq, :)
        view(s.xu, s.nx+1:s.n_tot, :) .= view(ucon, s.ind_ineq, :)
    end
    # relax bounds
    if opt.bound_relax_factor > 0
        @. s.xl -= max(one(T), abs(s.xl)) * opt.bound_relax_factor
        @. s.xu += max(one(T), abs(s.xu)) * opt.bound_relax_factor
    end
    # initial variable values pushed inside bounds
    view(s.x, 1:s.nx, :) .= get_x0(s.bcb)
    Xv = view(s.x, 1:s.nx, :); XLv = view(s.xl, 1:s.nx, :); XUv = view(s.xu, 1:s.nx, :)
    @inbounds for idx in eachindex(Xv)
        Xv[idx] = _initialize_variables!(Xv[idx], XLv[idx], XUv[idx], opt.bound_push, opt.bound_fac)
    end

    # equality rhs: b for equality rows (lcon==ucon), 0 for inequality rows (slack carries it)
    if s.m > 0
        lcon = get_lcon(s.bcb); ucon = get_ucon(s.bcb)
        @inbounds for j in 1:s.bs, k in 1:s.m
            s.rhs[k, j] = (lcon[k, j] == ucon[k, j]) ? lcon[k, j] : zero(T)
        end
    end

    # model variable matrix for callbacks
    unpack_x!(s.bx, s.bcb, _as_primal(s))
    batch_eval_cons!(s)
    # initialize slacks to the (clamped) constraint values
    if s.ns > 0
        sl  = view(s.x,  s.nx+1:s.n_tot, :)
        slL = view(s.xl, s.nx+1:s.n_tot, :)
        slU = view(s.xu, s.nx+1:s.n_tot, :)
        # at this point c holds raw cons minus slack(0) = raw cons; set slack = clamp(c)
        graw = view(s.c, s.ind_ineq, :)
        @inbounds for idx in eachindex(sl)
            sl[idx] = _initialize_variables!(clamp(graw[idx], slL[idx], slU[idx]),
                                             slL[idx], slU[idx], opt.bound_push, opt.bound_fac)
        end
        batch_eval_cons!(s)   # recompute with slacks
    end

    fill!(s.jacl, zero(T))
    fill!(view(s.zl, s.ind_lb, :), one(T))
    fill!(view(s.zu, s.ind_ub, :), one(T))
    fill!(s.y, zero(T))

    initialize!(s.kkt)
    unpack_x!(s.bx, s.bcb, _as_primal(s))
    batch_eval_obj!(s)
    batch_eval_grad!(s)
    batch_assemble!(s)

    @inbounds for j in 1:s.bs
        theta = s.m == 0 ? zero(T) : norm(_col(s.c, j), 1)
        s.theta_max[j] = T(1e4) * max(one(T), theta)
        s.theta_min[j] = T(1e-4) * max(one(T), theta)
        s.mu[j] = opt.barrier.mu_init
        s.tau[j] = max(opt.tau_min, one(T) - opt.barrier.mu_init)
        s.status[j] = REGULAR
        empty!(s.filters[j]); push!(s.filters[j], (s.theta_max[j], -T(Inf)))
    end
    return
end

# a lightweight BatchPrimalVector view over s.x so unpack_x!/variable() work
_as_primal(s::UniformBatchMadNLPSolver) = BatchPrimalVector_view(s.x, s.nx, s.ns, s.ind_lb, s.ind_ub)
function BatchPrimalVector_view(values, nx, ns, ind_lb, ind_ub)
    var = view(values, 1:nx, :); low = view(values, ind_lb, :)
    BatchPrimalVector{eltype(values), typeof(values), typeof(ind_lb), typeof(var), typeof(low)}(
        values, nx, ns, ind_lb, ind_ub, var, view(values, nx+1:nx+ns, :), low, view(values, ind_ub, :))
end

# --- KKT diagonal + rhs (batched) --------------------------------------------------
function batch_set_diag_rhs!(s::UniformBatchMadNLPSolver{T}) where T
    bkkt = s.kkt; opt = s.opt
    x_lr = view(s.x, s.ind_lb, :); xl_r = view(s.xl, s.ind_lb, :)
    x_ur = view(s.x, s.ind_ub, :); xu_r = view(s.xu, s.ind_ub, :)
    zl_r = view(s.zl, s.ind_lb, :); zu_r = view(s.zu, s.ind_ub, :)

    fill!(bkkt.reg, opt.default_primal_regularization)
    bkkt.l_diag .= xl_r .- x_lr          # (Xˡ - X) < 0
    bkkt.u_diag .= x_ur .- xu_r          # (X - Xᵘ) < 0
    copyto!(bkkt.l_lower, zl_r)
    copyto!(bkkt.u_lower, zu_r)
    # pr_diag = reg ; pr_diag[ind_lb] -= l_lower/l_diag ; pr_diag[ind_ub] -= u_lower/u_diag
    prd = pr_diag(bkkt)
    prd .= bkkt.reg
    view(prd, s.ind_lb, :) .-= bkkt.l_lower ./ bkkt.l_diag
    view(prd, s.ind_ub, :) .-= bkkt.u_lower ./ bkkt.u_diag
    du_diag(bkkt) .= -opt.default_dual_regularization

    # rhs p (unreduced)
    px = primal(s.p); py = dual(s.p); pzl = dual_lb(s.p); pzu = dual_ub(s.p)
    px .= .-view(s.f, 1:s.n_tot, :) .+ view(s.zl, 1:s.n_tot, :) .- view(s.zu, 1:s.n_tot, :) .- view(s.jacl, 1:s.n_tot, :)
    if s.m > 0
        py .= .-s.c
    end
    mu_row = reshape(s.mu, 1, s.bs)
    pzl .= (xl_r .- x_lr) .* zl_r .+ mu_row
    pzu .= (xu_r .- x_ur) .* zu_r .- mu_row
    # dual_inf_perturbation on only-lower / only-upper bounded vars
    if !isempty(s.ind_llb)
        view(px, s.ind_llb, :) .-= mu_row .* opt.kappa_d
    end
    if !isempty(s.ind_uub)
        view(px, s.ind_uub, :) .+= mu_row .* opt.kappa_d
    end
    # overwrite restoration instances' diagonal + rhs (reusing l_diag/l_lower set above)
    @inbounds for j in 1:s.bs
        (s.status[j] == REGULAR && s.rr.inresto[j]) || continue
        rr_set_diag_col!(s, j)
        rr_set_rhs_col!(s, j)
    end
    return
end

# --- factorize + solve with primal regularization bumps (InertiaIgnore-style) -------
function batch_factorize_solve!(s::UniformBatchMadNLPSolver{T}) where T
    bkkt = s.kkt; opt = s.opt
    prd = pr_diag(bkkt); dud = du_diag(bkkt)
    ls = bkkt.batch_solver
    av = active_view(s.batch_views); na = local_batch_size(av); roots = av.local_to_root
    # per-(root)-instance accumulated regularization
    dw = s.del_w; dc = s.del_c
    fill!(dw, zero(T)); fill!(dc, zero(T))
    build_kkt!(bkkt); factorize_kkt!(bkkt)
    # inertia correction: bump primal (Hessian) and, when the KKT is singular, dual
    # (Jacobian) regularization per instance until the inertia is correct
    # (n_pos == n_tot, n_zero == 0) — required for indefinite KKTs such as OPF.
    for _trial in 1:40
        nbad = 0
        @inbounds for lj in 1:na
            r = Int(roots[lj])
            ine = batch_inertia(ls, lj)
            ine === nothing && continue                      # backend without per-instance inertia
            np, nz, nn = ine
            (nz == 0 && np == s.n_tot) && continue           # inertia correct
            nbad += 1
            dw_new = dw[r] == zero(T) ? opt.first_hessian_perturbation : dw[r] * opt.perturb_inc_fact
            dw_new = min(dw_new, opt.max_hessian_perturbation)
            dc_new = nz != 0 ? opt.jacobian_regularization_value * s.mu[r]^opt.jacobian_regularization_exponent : dc[r]
            view(prd, :, r) .+= (dw_new - dw[r])             # primal: pr_diag += Δδw
            view(dud, :, r) .-= (dc_new - dc[r])             # dual:   du_diag -= Δδc
            dw[r] = dw_new; dc[r] = dc_new
        end
        nbad == 0 && break
        build_kkt!(bkkt); factorize_kkt!(bkkt)
    end
    copyto!(full(s.d), full(s.p))
    solve_kkt!(bkkt, s.d)
    # recover restoration p/n steps
    @inbounds for j in 1:s.bs
        (s.status[j] == REGULAR && s.rr.inresto[j]) && rr_finish_col!(s, j)
    end
    return true
end

# --- per-instance infeasibility + termination --------------------------------------
function batch_update_termination!(s::UniformBatchMadNLPSolver{T}) where T
    opt = s.opt
    @inbounds for j in 1:s.bs
        s.status[j] == REGULAR || continue
        if s.rr.inresto[j]
            rr_update_termination!(s, j); continue
        end
        y_j   = _col(s.y, j)
        zl_r  = _rows(s.zl, s.ind_lb, j); zu_r = _rows(s.zu, s.ind_ub, j)
        sd = get_sd(y_j, zl_r, zu_r, opt.s_max)
        sc = get_sc(zl_r, zu_r, opt.s_max)
        f_j   = view(s.f, 1:s.n_tot, j); zl_j = view(s.zl, 1:s.n_tot, j)
        zu_j  = view(s.zu, 1:s.n_tot, j); jacl_j = view(s.jacl, 1:s.n_tot, j)
        s.inf_du[j] = get_inf_du(f_j, zl_j, zu_j, jacl_j, sd)
        x_lr = _rows(s.x, s.ind_lb, j); xl_r = _rows(s.xl, s.ind_lb, j)
        x_ur = _rows(s.x, s.ind_ub, j); xu_r = _rows(s.xu, s.ind_ub, j)
        s.inf_compl[j] = get_inf_compl(x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, zero(T), sc)
        s.inf_pr[j] = s.m == 0 ? zero(T) : get_inf_pr(_col(s.c, j))
        inf_tot = max(s.inf_pr[j], s.inf_du[j], s.inf_compl[j])
        if inf_tot <= opt.tol
            s.status[j] = SOLVE_SUCCEEDED
        elseif inf_tot <= opt.acceptable_tol
            s.acceptable_cnt[j] += 1
            s.acceptable_cnt[j] >= opt.acceptable_iter && (s.status[j] = SOLVED_TO_ACCEPTABLE_LEVEL)
        else
            s.acceptable_cnt[j] = 0
        end
        if s.status[j] == REGULAR && inf_tot >= opt.diverging_iterates_tol
            s.status[j] = DIVERGING_ITERATES
        end
        s.iter[j] >= opt.max_iter && s.status[j] == REGULAR && (s.status[j] = MAXIMUM_ITERATIONS_EXCEEDED)
    end
    return
end

function batch_update_barrier!(s::UniformBatchMadNLPSolver{T}) where T
    opt = s.opt; bar = opt.barrier
    @inbounds for j in 1:s.bs
        s.status[j] == REGULAR || continue
        if s.rr.inresto[j]
            rr_update_barrier!(s, j); continue
        end
        zl_r = _rows(s.zl, s.ind_lb, j); zu_r = _rows(s.zu, s.ind_ub, j)
        sc = get_sc(zl_r, zu_r, opt.s_max)
        x_lr = _rows(s.x, s.ind_lb, j); xl_r = _rows(s.xl, s.ind_lb, j)
        x_ur = _rows(s.x, s.ind_ub, j); xu_r = _rows(s.xu, s.ind_ub, j)
        infb = max(s.inf_pr[j], s.inf_du[j],
                   get_inf_compl(x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, s.mu[j], sc))
        while (s.mu[j] > max(bar.mu_min, opt.tol/10)) && (infb <= opt.barrier_tol_factor*s.mu[j])
            s.mu[j] = get_mu(s.mu[j], bar.mu_min, bar.mu_linear_decrease_factor,
                             bar.mu_superlinear_decrease_power, opt.tol)
            s.tau[j] = get_tau(s.mu[j], opt.tau_min)
            empty!(s.filters[j]); push!(s.filters[j], (s.theta_max[j], -T(Inf)))
            infb = max(s.inf_pr[j], s.inf_du[j],
                       get_inf_compl(x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, s.mu[j], sc))
        end
    end
    return
end

# unpack a primal matrix to model space and evaluate obj / cons into the given buffers
function _eval_at!(s::UniformBatchMadNLPSolver, Xmat, objout, cout)
    pv = BatchPrimalVector_view(Xmat, s.nx, s.ns, s.ind_lb, s.ind_ub)
    unpack_x!(s.bx, s.bcb, pv)
    _eval_f_wrapper(s.bcb, s.bx, s.bf)
    @inbounds for j in 1:s.bs
        objout[j] = s.bf[j] * s.bcb.obj_sign[1, j]
    end
    if s.m > 0
        _eval_cons_wrapper!(s.bcb, s.bx, cout)
        cout .-= s.rhs
        s.ns > 0 && (view(cout, s.ind_ineq, :) .-= view(Xmat, s.nx+1:s.nx+s.ns, :))
    end
    return
end

# --- per-instance filter line search with batched trial evaluations ----------------
# Handles both phases: REGULAR instances use the standard filter line search; instances
# in restoration (rr.inresto) use the feasibility-restoration line search. Trial points
# are evaluated in one batched call per backtracking round.
function batch_line_search!(s::UniformBatchMadNLPSolver{T}) where T
    opt = s.opt; has_con = s.m > 0; rr = s.rr; rho = opt.rho
    dx = primal(s.d); dy = has_con ? dual(s.d) : s.d.values
    w = s.ls
    alpha = w.alpha; alpha_z = w.alpha_z; theta = w.theta; varphi = w.varphi
    varphi_d = w.varphi_d; alpha_min = w.alpha_min; switching = w.switching
    accepted = w.accepted; active = w.active; resto = w.resto
    fill!(alpha, zero(T)); fill!(alpha_z, zero(T)); fill!(switching, false)
    fill!(accepted, true); fill!(active, false); fill!(resto, false)
    @inbounds for j in 1:s.bs
        s.status[j] == REGULAR || continue
        active[j] = true; accepted[j] = false; resto[j] = rr.inresto[j]
        x_j = view(s.x, 1:s.n_tot, j); xl_j = view(s.xl, 1:s.n_tot, j); xu_j = view(s.xu, 1:s.n_tot, j)
        dx_j = view(dx, :, j)
        x_lr = _rows(s.x, s.ind_lb, j); xl_r = _rows(s.xl, s.ind_lb, j)
        x_ur = _rows(s.x, s.ind_ub, j); xu_r = _rows(s.xu, s.ind_ub, j)
        zl_r = _rows(s.zl, s.ind_lb, j); zu_r = _rows(s.zu, s.ind_ub, j)
        dzl = _col(dual_lb(s.d), j); dzu = _col(dual_ub(s.d), j)
        if resto[j]
            pp = _col(rr.pp, j); nn = _col(rr.nn, j); dpp = _col(rr.dpp, j); dnn = _col(rr.dnn, j)
            theta[j] = get_theta_R(_col(s.c, j), pp, nn)
            varphi[j] = get_varphi_R(rr.obj_val_R[j], x_lr, xl_r, xu_r, x_ur, pp, nn, rr.mu_R[j])
            varphi_d[j] = get_varphi_d_R(_col(rr.f_R, j), x_j, xl_j, xu_j, dx_j, pp, nn, dpp, dnn, rr.mu_R[j], rho)
            alpha[j] = get_alpha_max_R(x_j, xl_j, xu_j, dx_j, pp, dpp, nn, dnn, rr.tau_R[j])
            alpha_z[j] = get_alpha_z_R(zl_r, zu_r, dzl, dzu, _col(rr.zp,j), _col(rr.dzp,j), _col(rr.zn,j), _col(rr.dzn,j), rr.tau_R[j])
            switching[j] = is_switching(varphi_d[j], alpha[j], opt.s_phi, opt.delta, theta[j], opt.s_theta)
        else
            theta[j] = has_con ? get_theta(_col(s.c, j)) : zero(T)
            varphi[j] = get_varphi(s.obj_val[j], x_lr, xl_r, xu_r, x_ur, s.mu[j])
            varphi_d[j] = get_varphi_d(view(s.f,1:s.n_tot,j), x_j, xl_j, xu_j, dx_j, s.mu[j])
            alpha[j] = get_alpha_max(x_j, xl_j, xu_j, dx_j, s.tau[j])
            alpha_z[j] = get_alpha_z(zl_r, zu_r, dzl, dzu, s.tau[j])
            switching[j] = is_switching(varphi_d[j], alpha[j], opt.s_phi, opt.delta, T(2), opt.s_theta)
        end
        mu_l = resto[j] ? rr.mu_R[j] : s.mu[j]
        alpha_min[j] = get_alpha_min(theta[j], varphi_d[j], s.theta_min[j], opt.gamma_theta, opt.gamma_phi,
                                     opt.alpha_min_frac, opt.delta, opt.s_theta, opt.s_phi)
    end
    fail_restore = w.fail; final_arm = w.arm; theta_tr = w.theta_tr; varphi_tr = w.varphi_tr
    fill!(fail_restore, false); fill!(final_arm, false)
    for _round in 1:60
        all(accepted) && break
        @inbounds for j in 1:s.bs
            accepted[j] && continue
            view(s.x_trial, :, j) .= view(s.x, :, j) .+ alpha[j] .* view(dx, :, j)
            if resto[j]
                view(rr.pp_trial, :, j) .= view(rr.pp, :, j) .+ alpha[j] .* view(rr.dpp, :, j)
                view(rr.nn_trial, :, j) .= view(rr.nn, :, j) .+ alpha[j] .* view(rr.dnn, :, j)
            end
        end
        _eval_at!(s, s.x_trial, s.obj_val_trial, s.c_trial)
        @inbounds for j in 1:s.bs
            accepted[j] && continue
            x_tlr = _rows(s.x_trial, s.ind_lb, j); x_tur = _rows(s.x_trial, s.ind_ub, j)
            xl_r = _rows(s.xl, s.ind_lb, j); xu_r = _rows(s.xu, s.ind_ub, j)
            if resto[j]
                ppt = _col(rr.pp_trial, j); nnt = _col(rr.nn_trial, j)
                ovr = get_obj_val_R(ppt, nnt, _col(rr.D_R,j), view(s.x_trial,1:s.n_tot,j), _col(rr.x_ref,j), rho, rr.zeta[j])
                tht = get_theta_R(_col(s.c_trial, j), ppt, nnt)
                vpt = get_varphi_R(ovr, x_tlr, xl_r, xu_r, x_tur, ppt, nnt, rr.mu_R[j])
                arm = is_armijo(vpt, varphi[j], opt.eta_phi, alpha[j], varphi_d[j])
                ft = get_ftype(rr.filters_R[j], theta[j], tht, varphi[j], vpt, switching[j], arm,
                               s.theta_min[j], opt.obj_max_inc, opt.gamma_theta, opt.gamma_phi, has_con)
                if ft == "f" || ft == "h"
                    accepted[j] = true; theta_tr[j] = tht; varphi_tr[j] = vpt; final_arm[j] = arm
                    rr.obj_val_R_trial[j] = ovr
                else
                    alpha[j] /= 2
                    alpha[j] < alpha_min[j] && (accepted[j] = true; fail_restore[j] = true)
                end
            else
                tht = has_con ? get_theta(_col(s.c_trial, j)) : zero(T)
                vpt = get_varphi(s.obj_val_trial[j], x_tlr, xl_r, xu_r, x_tur, s.mu[j])
                arm = is_armijo(vpt, varphi[j], opt.eta_phi, alpha[j], varphi_d[j])
                ft = get_ftype(s.filters[j], theta[j], tht, varphi[j], vpt, switching[j], arm,
                               s.theta_min[j], opt.obj_max_inc, opt.gamma_theta, opt.gamma_phi, has_con)
                if ft == "f" || ft == "h"
                    accepted[j] = true; theta_tr[j] = tht; varphi_tr[j] = vpt; final_arm[j] = arm
                else
                    alpha[j] /= 2
                    alpha[j] < alpha_min[j] && (accepted[j] = true; fail_restore[j] = true)
                end
            end
        end
    end
    # apply
    @inbounds for j in 1:s.bs
        active[j] || continue
        if fail_restore[j]
            if resto[j]
                s.status[j] = RESTORATION_FAILED                 # restoration itself stalled
            elseif has_con
                enter_restoration!(s, j)                          # regular → restoration (next iter)
            else
                s.status[j] = SEARCH_DIRECTION_BECOMES_TOO_SMALL
            end
            s.iter[j] += 1
            continue
        end
        a = alpha[j]; az = alpha_z[j]
        view(s.x, :, j) .+= a .* view(dx, :, j)
        has_con && (view(s.y, :, j) .+= a .* _col(dy, j))
        zl_r = _rows(s.zl, s.ind_lb, j); zu_r = _rows(s.zu, s.ind_ub, j)
        zl_r .+= az .* _col(dual_lb(s.d), j); zu_r .+= az .* _col(dual_ub(s.d), j)
        x_lr = _rows(s.x, s.ind_lb, j); xl_r = _rows(s.xl, s.ind_lb, j)
        x_ur = _rows(s.x, s.ind_ub, j); xu_r = _rows(s.xu, s.ind_ub, j)
        mu_l = resto[j] ? rr.mu_R[j] : s.mu[j]
        if resto[j]
            view(rr.pp, :, j) .+= a .* view(rr.dpp, :, j)
            view(rr.nn, :, j) .+= a .* view(rr.dnn, :, j)
            view(rr.zp, :, j) .+= az .* view(rr.dzp, :, j)
            view(rr.zn, :, j) .+= az .* view(rr.dzn, :, j)
        end
        reset_bound_dual!(zl_r, x_lr, xl_r, mu_l, opt.kappa_sigma)
        reset_bound_dual!(zu_r, xu_r, x_ur, mu_l, opt.kappa_sigma)
        if resto[j]
            reset_bound_dual!(_col(rr.zp,j), _col(rr.pp,j), mu_l, opt.kappa_sigma)
            reset_bound_dual!(_col(rr.zn,j), _col(rr.nn,j), mu_l, opt.kappa_sigma)
        end
        adjust_boundary!(x_lr, xl_r, x_ur, xu_r, mu_l)
        s.obj_val[j] = s.obj_val_trial[j]
        s.m > 0 && (view(s.c, :, j) .= view(s.c_trial, :, j))
        if resto[j]
            rr.obj_val_R[j] = rr.obj_val_R_trial[j]
            set_f_RR_col!(s, j)
            (!switching[j] || !final_arm[j]) && augment_filter!(rr.filters_R[j], theta_tr[j], varphi_tr[j], opt.gamma_theta)
            # return-to-regular test: regular filter acceptable and infeasibility reduced
            tht_reg = has_con ? get_theta(_col(s.c, j)) : zero(T)
            vph_reg = get_varphi(s.obj_val[j], x_lr, xl_r, xu_r, x_ur, s.mu[j])
            if is_filter_acceptable(s.filters[j], tht_reg, vph_reg) &&
               tht_reg <= opt.required_infeasibility_reduction * rr.theta_ref[j]
                rr.inresto[j] = false
                fill!(_col(s.y, j), zero(T))
            end
        else
            (!switching[j] || !final_arm[j]) && augment_filter!(s.filters[j], theta_tr[j], varphi_tr[j], opt.gamma_theta)
        end
        s.iter[j] += 1
    end
    return
end

# --- main regular-phase loop -------------------------------------------------------
function batch_solve!(s::UniformBatchMadNLPSolver{T}) where T
    batch_initialize!(s)
    while any(==(REGULAR), s.status)
        unpack_x!(s.bx, s.bcb, _as_primal(s))
        batch_eval_grad!(s)
        batch_assemble!(s)
        batch_jtprod!(s)
        batch_update_termination!(s)
        any(==(REGULAR), s.status) || break
        # active-set dropout: converged / failed / infeasible instances leave the
        # factorization; only REGULAR (incl. restoration) instances stay active.
        update_active_set!(s.batch_views, s.status)
        batch_update_barrier!(s)
        batch_set_diag_rhs!(s)
        batch_factorize_solve!(s)
        batch_line_search!(s)
    end
    return
end

# --- entry point + results ---------------------------------------------------------
struct BatchNLPSolution{T, MT, VT}
    status::Vector{Status}
    solution::MT        # (nx × bs) model variables
    objective::VT       # (bs)
    iter::Vector{Int}
    inf_pr::VT
    inf_du::VT
end

"""
    madnlp_batch(bnlp::AbstractBatchNLPModel; kwargs...)

Solve a batch of NLPs (sharing one sparsity pattern) with a single batched
interior-point solver. Returns a `BatchNLPSolution` with per-instance results.
"""
# Single entry point: a model whose storage is a MATRIX is a batch (columns = instances) and
# routes to the batched solver; a vector-storage model is the ordinary single problem handled
# by the unconstrained `madnlp` in IPM/solver.jl. So one `madnlp` call serves both — there is
# no separate batch-mode entry point. (`madnlp_batch` remains as an explicit alias.)
madnlp(model::AbstractNLPModel{T, <:AbstractMatrix}; kwargs...) where {T} = madnlp_batch(model; kwargs...)

function madnlp_batch(bnlp; kwargs...)
    T = eltype(NLPModels.get_x0(bnlp))
    s = UniformBatchMadNLPSolver(bnlp; kwargs...)
    batch_solve!(s)
    # Return the solution in the MODEL variable space (nvar_nlp × bs): unpack_x! scatters
    # the free variables and fills in any fixed variables (MakeParameter), so fixed-variable
    # problems get their full solution, not just the reduced free coordinates.
    unpack_x!(s.bx, s.bcb, _as_primal(s))
    sol = copy(s.bx)
    return BatchNLPSolution{T, typeof(sol), Vector{T}}(
        copy(s.status), sol, copy(s.obj_val), copy(s.iter),
        copy(s.inf_pr), copy(s.inf_du),
    )
end
