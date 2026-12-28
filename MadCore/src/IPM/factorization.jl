"""
    solve_refine_wrapper!(d, solver, p, w, M; max_iter_factor = 1, waiting = 0)

Solve the KKT systems of the instances of the mask `M` with iterative refinement, from the
right-hand side `p` into `d`, with `w` a work vector. Return whether the solve of each instance
succeeded. A failed solve is tried again if the linear solver can improve the factorization. The
limit of refinement steps is multiplied by `max_iter_factor`, a number or a number per instance.
The iterator may stop when at most `waiting` instances need more steps: they are
`is_unfinished(iterator, b)`, and the next call for them goes on from their `d` and `w`.
"""
function solve_refine_wrapper!(d, solver, p, w, M; max_iter_factor = 1, waiting = 0)
    iterator = get_iterator(solver)
    solved, retry = refinement_flags(iterator, nbatch(solver))
    isempty(M) && return solved
    cnt = get_cnt(solver)
    ls = get_kkt(solver).linear_solver
    # solve_refine! resets the refinement counter `ir` of an instance, so its backsolves are
    # added after each attempt
    @timed_region cnt :linear_solver_time @timed_region cnt :solve_time begin
        solved = _solve_refine!(solved, solver, d, p, w, M; max_iter_factor, waiting)
        _count_backsolves!(solver, M)
        empty!(retry)
        for b in M
            !solved[b] && !is_unfinished(iterator, b) && member_error(ls, b) === nothing && improve!(ls, b) && push!(retry, b)
        end
        if any(retry)
            retried = _solve_refine!(solved, solver, d, p, w, retry; max_iter_factor)
            for b in retry
                solved[b] = retried[b]
            end
            _count_backsolves!(solver, retry)
        end
    end
    _check_linear_solver!(solver, M)
    return solved
end
solve_refine_wrapper!(d, solver, p, w; max_iter_factor = 1) =
    only(solve_refine_wrapper!(d, solver, p, w, allcolumns(solver); max_iter_factor))

# The linear solver of several columns keeps its exceptions (_check_linear_solver!), that of one column
# throws them. With a queue this ends the instance in the column only, and the flags are `solved`.
function _solve_refine!(solved, solver, d, p, w, M; kwargs...)
    try
        return solve_refine!(d, get_iterator(solver), p, w, M; kwargs...)
    catch e
        (is_single(solver) || nbatch(solver) > 1 || e isa InterruptException) && rethrow()
        foreach(b -> fail!(solver, b, e), M)
        return solved
    end
end

function _count_backsolves!(solver, M)
    for b in M
        is_unfinished(get_iterator(solver), b) && continue
        cnt = get_cnt(solver, b)
        cnt.backsolve_cnt += cnt.ir
    end
    return
end

# An instance of a batch whose linear solver threw an exception ends with it.
function _check_linear_solver!(solver, M)
    ls = get_kkt(solver).linear_solver
    for b in M
        e = member_error(ls, b)
        e === nothing || fail!(solver, b, e)
    end
    return
end

"""
    factorize_wrapper!(solver, M = allcolumns(solver))

Build and factorize the KKT systems of the instances of the mask `M`.
"""
function factorize_wrapper!(solver::AbstractMadNLPSolver, M = allcolumns(solver))
    isempty(M) && return
    @trace(get_logger(solver),"Factorization started.")
    cnt = get_cnt(solver)
    ls = get_kkt(solver).linear_solver
    @timed_region cnt :linear_solver_time begin
        @timed_region cnt :build_kkt_time build_kkt!(get_kkt(solver), M)
        @timed_region cnt :symbolic_time for b in M
            get_cnt(solver, b).symbolic_cnt += analyze!(column(ls, b))
        end
        @timed_region cnt :factorization_time or_fail!(() -> factorize!(ls, M), solver, M)
    end
    _check_linear_solver!(solver, M)
    for b in M
        get_cnt(solver, b).factorization_cnt += 1
    end
    return
end

function solve_kkt!(kkt::SparseUnreducedKKTSystem, w::AbstractKKTVector)
    wzl = dual_lb(w)
    wzu = dual_ub(w)
    f(x,y) = iszero(y) ? x : x/y
    wzl .= f.(wzl, kkt.l_lower_aug)
    wzu .= f.(wzu, kkt.u_lower_aug)
    solve_linear_system!(kkt.linear_solver, full(w))
    wzl .*= .-kkt.l_lower_aug
    wzu .*= kkt.u_lower_aug
    return w
end

function solve_kkt!(kkt::AbstractReducedKKTSystem, w::AbstractKKTVector)
    reduce_rhs!(kkt, w)
    solve_linear_system!(kkt.linear_solver, primal_dual(w))
    finish_aug_solve!(kkt, w)
    return w
end

function solve_kkt!(kkt::ScaledSparseKKTSystem, w::AbstractKKTVector)
    r3 = kkt.buffer1
    r4 = kkt.buffer2
    fill!(r3, 0.0)
    fill!(r4, 0.0)

    wzl = dual_lb(w)  # size nlb
    wzu = dual_ub(w)  # size nub

    r3[kkt.ind_lb] .= wzl
    r3[kkt.ind_ub] .*= sqrt.(kkt.u_diag)
    r3[kkt.ind_lb] ./= sqrt.(kkt.l_diag)
    r4[kkt.ind_ub] .= wzu
    r4[kkt.ind_lb] .*= sqrt.(kkt.l_diag)
    r4[kkt.ind_ub] ./= sqrt.(kkt.u_diag)
    # Build RHS
    w.xp .*= kkt.scaling_factor
    w.xp .+= (r3 .+ r4)
    # Backsolve
    solve_linear_system!(kkt.linear_solver, primal_dual(w))
    # Unpack solution
    w.xp .*= kkt.scaling_factor

    wzl .= (wzl .- kkt.l_lower .* w.xp_lr) ./ kkt.l_diag
    wzu .= (.-wzu .+ kkt.u_lower .* w.xp_ur) ./ kkt.u_diag
    return w
end

function solve_kkt!(
    kkt::SparseKKTSystem{T, VT, MT, QN},
    w::AbstractKKTVector
    ) where {T, VT, MT, QN<:CompactLBFGS}

    qn = kkt.quasi_newton
    n, p = size(qn)
    # Load buffers
    xr = qn._w2
    Tk = qn.Tk
    w_ = primal_dual(w)
    nn = length(w_)

    fill!(Tk, zero(T))
    reduce_rhs!(kkt, w)

    # Resize arrays with correct dimension
    if size(qn.E) != (nn, 2*p)
        qn.E = zeros(T, nn, 2*p)
        qn.H = zeros(T, nn, 2*p)
    else
        fill!(qn.E, zero(T))
        fill!(qn.H, zero(T))
    end

    # Solve LBFGS system with Sherman-Morrison-Woodbury formula
    # (C + E P Eᵀ)⁻¹ = C⁻¹ - C⁻¹ E (P + Eᵀ C⁻¹ E) Eᵀ C⁻¹
    #
    # P = [ -Iₚ  0  ] (size 2p × 2p) and E = [ U  V ] (size (n+m) × 2p)
    #     [  0   Iₚ ]                        [ 0  0 ]

    # Solve linear system without low-rank part
    solve_linear_system!(kkt.linear_solver, w_)  # w_ stores the solution of Cx = b

    # Add low-rank correction
    if p > 0
        @inbounds for i in 1:n, j in 1:p
            qn.E[i, j] = qn.U[i, j]
            qn.E[i, j+p] = qn.V[i, j]
        end
        copyto!(qn.H, qn.E)

        solve_linear_system!(kkt.linear_solver, qn.H)  # H = C⁻¹ E

        for i = 1:p
            Tk[i,i] = -one(T)                  # Tₖ = P
            Tk[i+p,i+p] = one(T)
        end
        mul!(Tk, qn.E', qn.H, one(T), one(T))  # Tₖ = (P + Eᵀ C⁻¹ E)
        mul!(xr, qn.E', w_)                    # xᵣ = Eᵀ C⁻¹ b

        if T <: BlasReal
            F, ipiv, info = LAPACK.sytrf!('L', Tk)  # Tₖ⁻¹
            LAPACK.sytrs!('L', F, ipiv, xr)         # xᵣ = (P + Eᵀ C⁻¹ E)⁻¹ Eᵀ C⁻¹ b
        else
            F = bunchkaufman!(Symmetric(Tk, :L))    # Tₖ⁻¹
            ldiv!(F, xr)                            # xᵣ = (P + Eᵀ C⁻¹ E)⁻¹ Eᵀ C⁻¹ b
        end

        mul!(w_, qn.H, xr, -one(T), one(T))    # x = x - C⁻¹ E xᵣ
    end

    finish_aug_solve!(kkt, w)
    return w
end


function solve_kkt!(kkt::SparseCondensedKKTSystem, w::AbstractKKTVector)
    condense_rhs!(kkt, w)
    solve_linear_system!(kkt.linear_solver, _madnlp_unsafe_wrap(full(w), size(kkt.hess_com, 1)))
    expand_solution!(kkt, w)
    return w
end

# The products with the Jacobian: wx ← wx + Jᵀr and y ← J wx, wx the primal block of `w`
_add_jtprod!(w, kkt::SparseCondensedKKTSystem{T}, r) where {T} =
    mul!(view(full(w), 1:size(kkt.hess_com, 1)), jac_op(kkt, 'T'), r, one(T), one(T))
_jprod!(y, kkt::SparseCondensedKKTSystem, w) = mul!(y, jac_op(kkt, 'N'), view(full(w), 1:size(kkt.hess_com, 1)))
_add_jtprod!(w, kkt, r, M) = foreach_column(_add_jtprod!, M, w, kkt, r)
_jprod!(y, kkt, w, M) = foreach_column(_jprod!, M, y, kkt, w)

# The right-hand side of the condensed system, in the primal block of `w`: the reduced right-hand
# side, with the condensed rows added.
function condense_rhs!(kkt::SparseCondensedKKTSystem, w::AbstractKKTVector, M = allcolumns(kkt))

    (n, m) = size(kkt.jt_csc)
    ns = length(kkt.ind_ineq)

    # Decompose buffers
    ws = _rows(full(w), (n + 1):(n + ns))
    wz = _rows(full(w), (n + ns + 1):(n + ns + m))
    Σs = _rows(kkt.pr_diag, (n + 1):(n + ns))

    reduce_rhs!(kkt, w, M)

    if ns == m
        @masked M kkt.buffer .= kkt.diag_buffer .* (wz .+ ws ./ Σs)
        _add_jtprod!(w, kkt, kkt.buffer, M)
        return
    end

    # folded right-hand side r = wz + ws / Σs of an inequality row, wz of an equality row; the
    # condensed rows add Jᵀ D r to the primal block
    @masked M begin
        kkt.buffer .= wz
        _rows(kkt.buffer, kkt.ind_ineq) .+= ws ./ Σs
        kkt.buffer3 .= kkt.diag_buffer .* kkt.buffer
    end
    _add_jtprod!(w, kkt, kkt.buffer3, M)
    return
end

# The solution of the KKT system in `w`, from the solution of the condensed system in its primal block
function expand_solution!(kkt::SparseCondensedKKTSystem, w::AbstractKKTVector, M = allcolumns(kkt))

    (n, m) = size(kkt.jt_csc)
    ns = length(kkt.ind_ineq)

    ws = _rows(full(w), (n + 1):(n + ns))
    wz = _rows(full(w), (n + ns + 1):(n + ns + m))
    Σs = _rows(kkt.pr_diag, (n + 1):(n + ns))

    # the multipliers of the condensed rows, then the slacks
    _jprod!(kkt.buffer2, kkt, w, M) # TODO: investigate why directly using wz here is causing an error
    if ns == m
        @masked M begin
            wz .= .- kkt.buffer .+ kkt.diag_buffer .* kkt.buffer2
            ws .= (ws .+ wz) ./ Σs
        end
    else
        @masked M begin
            wz .= kkt.diag_buffer .* (kkt.buffer2 .- kkt.buffer)
            ws .= (ws .+ _rows(wz, kkt.ind_ineq)) ./ Σs
        end
    end

    finish_aug_solve!(kkt, w, M)
    return
end

function solve_kkt!(
    kkt::Union{
        SparseUnreducedKKTSystem{T, VT, MT, QN},
        SparseCondensedKKTSystem{T, VT, MT, QN},
        ScaledSparseKKTSystem{T, VT, MT, QN},
    },
    w::AbstractKKTVector,
    ) where {T, VT, MT, QN<:CompactLBFGS}
    error("Quasi-Newton approximation of the Hessian is not supported by the KKT formulation $(nameof(typeof(kkt))). Please use SparseKKTSystem instead.")
end

function solve_kkt!(
    kkt::DenseCondensedKKTSystem,
    w::AbstractKKTVector{T},
    ) where T

    n = num_variables(kkt)
    n_eq, ns = kkt.n_eq, kkt.n_ineq
    n_condensed = n + n_eq

    # Decompose rhs
    wx = view(full(w), 1:n)
    ws = view(full(w), n+1:n+ns)
    wy = @inbounds(view(full(w), kkt.ind_eq_shifted))
    wz = @inbounds(view(full(w), kkt.ind_ineq_shifted))

    x = kkt.pd_buffer
    xx = view(x, 1:n)
    xy = view(x, n+1:n+n_eq)

    Σs = get_slack_regularization(kkt)

    reduce_rhs!(kkt, w)

    fill!(kkt.buffer, zero(T))
    kkt.buffer[kkt.ind_ineq] .= kkt.diag_buffer .* (wz .+ ws ./ Σs)
    mul!(xx, kkt.jac', kkt.buffer)
    xx .+= wx
    xy .= wy
    solve_linear_system!(kkt.linear_solver, x)

    wx .= xx
    mul!(dual(w), kkt.jac, wx)
    wy .= xy
    wz .*= kkt.diag_buffer
    dual(w) .-= kkt.buffer
    ws .= (ws .+ wz) ./ Σs

    finish_aug_solve!(kkt, w)
    return w
end

function mul!(w::AbstractKKTVector{T}, kkt::Union{SparseKKTSystem{T,VT,MT,QN},SparseUnreducedKKTSystem{T,VT,MT,QN}}, x::AbstractKKTVector, alpha = one(T), beta = zero(T)) where {T, VT, MT, QN<:ExactHessian}
    mul!(primal(w), Symmetric(kkt.hess_com, :L), primal(x), alpha, beta)
    mul!(primal(w), kkt.jac_com', dual(x), alpha, one(T))
    mul!(dual(w), kkt.jac_com,  primal(x), alpha, beta)
    kktmul!(w, x, kkt.reg, kkt.du_diag, kkt.l_lower, kkt.u_lower, kkt.l_diag, kkt.u_diag, alpha, beta)
    return w
end

function mul!(w::AbstractKKTVector{T}, kkt::ScaledSparseKKTSystem{T,VT,MT,QN}, x::AbstractKKTVector, alpha = one(T), beta = zero(T)) where {T, VT, MT, QN<:ExactHessian}
    mul!(primal(w), Symmetric(kkt.hess_com, :L), primal(x), alpha, beta)
    mul!(primal(w), kkt.jac_com', dual(x), alpha, one(T))
    mul!(dual(w), kkt.jac_com,  primal(x), alpha, beta)
    # Custom reduction
    primal(w) .+= alpha .* kkt.reg .* primal(x)
    dual(w) .+= alpha .* kkt.du_diag .* dual(x)
    w.xp_lr .-= alpha .* dual_lb(x)
    w.xp_ur .+= alpha .* dual_ub(x)
    dual_lb(w) .= beta .* dual_lb(w) .+ alpha .* (x.xp_lr .* kkt.l_lower .+ dual_lb(x) .* kkt.l_diag)
    dual_ub(w) .= beta .* dual_ub(w) .+ alpha .* (x.xp_ur .* kkt.u_lower .- dual_ub(x) .* kkt.u_diag)
    return w
end

function mul!(w::AbstractKKTVector{T}, kkt::Union{SparseKKTSystem{T,VT,MT,QN},SparseUnreducedKKTSystem{T,VT,MT,QN}}, x::AbstractKKTVector, alpha = one(T), beta = zero(T)) where {T, VT, MT, QN<:CompactLBFGS}
    qn = kkt.quasi_newton
    n, p = size(qn)
    nn = length(primal_dual(w))
    # Load buffers (size: 2p)
    vx = qn._w2
    # Reset E
    fill!(qn.E, zero(T))
    @inbounds for i in 1:n, j in 1:p
        qn.E[i, j] = qn.U[i, j]
        qn.E[i, j+p] = qn.V[i, j]
    end
    # Upper-left block is B = ξI - UUᵀ + VVᵀ
    mul!(primal(w), Symmetric(kkt.hess_com, :L), primal(x), alpha, beta)
    mul!(primal(w), kkt.jac_com', dual(x), alpha, one(T))
    mul!(dual(w), kkt.jac_com,  primal(x), alpha, beta)
    mul!(vx, qn.E', primal_dual(x))
    @inbounds for k in 1:p
        vx[k] = -vx[k]
    end
    mul!(primal_dual(w), qn.E, vx, alpha, one(T))

    return kktmul!(w, x, kkt.reg, kkt.du_diag, kkt.l_lower, kkt.u_lower, kkt.l_diag, kkt.u_diag, alpha, beta)
end

function mul!(w::AbstractKKTVector{T}, kkt::SparseCondensedKKTSystem, x::AbstractKKTVector, alpha, beta) where T
    n = size(kkt.hess_com, 1)
    m = size(kkt.jt_csc, 2)
    ns = length(kkt.ind_ineq)

    # Decompose results
    xx = view(full(x), 1:n)
    xs = view(full(x), (n + 1):(n + ns))
    xz = view(full(x), (n + ns + 1):(n + ns + m))

    # Decompose buffers
    wx = _madnlp_unsafe_wrap(full(w), n)
    ws = view(full(w), (n + 1):(n + ns))
    wz = view(full(w), (n + ns + 1):(n + ns + m))

    mul!(wx, Symmetric(kkt.hess_com, :L), xx, alpha, beta) # TODO: make this symmetric

    mul!(wx, kkt.jt_csc,  xz, alpha, one(T))
    mul!(wz, kkt.jt_csc', xx, alpha, beta)
    ws .= beta .* ws .- alpha .* @inbounds(view(xz, kkt.ind_ineq))
    @inbounds(view(wz, kkt.ind_ineq)) .-= alpha .* xs

    kktmul!(w, x, kkt.reg, kkt.du_diag, kkt.l_lower, kkt.u_lower, kkt.l_diag, kkt.u_diag, alpha, beta)
    return w
end

function mul!(w::AbstractKKTVector{T}, kkt::AbstractDenseKKTSystem, x::AbstractKKTVector, alpha = one(T), beta = zero(T)) where T
    (m, n) = size(kkt.jac)
    wx = @view(primal(w)[1:n])
    ws = @view(primal(w)[n+1:end])
    wy = dual(w)
    wz = @inbounds(view(dual(w), kkt.ind_ineq))

    xx = @view(primal(x)[1:n])
    xs = @view(primal(x)[n+1:end])
    xy = dual(x)
    xz = @inbounds(view(dual(x), kkt.ind_ineq))

    _symv!('L', alpha, kkt.hess, xx, beta, wx)
    if m > 0  # otherwise, CUDA causes an error
        mul!(wx, kkt.jac', dual(x), alpha, one(T))
        mul!(wy, kkt.jac,  xx, alpha, beta)
    end
    ws .= beta.*ws .- alpha.* xz
    wz .-= alpha.* xs
    kktmul!(w, x, kkt.reg, kkt.du_diag, kkt.l_lower, kkt.u_lower, kkt.l_diag, kkt.u_diag, alpha, beta)
    return w
end

function mul_hess_blk!(wx, kkt::Union{DenseKKTSystem,DenseCondensedKKTSystem}, t)
    n = size(kkt.hess, 1)
    mul!(@view(wx[1:n]), Symmetric(kkt.hess, :L), @view(t[1:n]))
    fill!(@view(wx[n+1:end]), 0)
    wx .+= t .* kkt.pr_diag
end

function mul_hess_blk!(wx, kkt::Union{SparseKKTSystem,SparseCondensedKKTSystem}, t)
    n = size(kkt.hess_com, 1)
    mul!(@view(wx[1:n]), Symmetric(kkt.hess_com, :L), @view(t[1:n]))
    fill!(@view(wx[n+1:end]), 0)
    wx .+= t .* kkt.pr_diag
end

function mul_hess_blk!(wx, kkt::SparseUnreducedKKTSystem, t)
    ind_lb = kkt.ind_lb
    ind_ub = kkt.ind_ub

    n = size(kkt.hess_com, 1)
    mul!(@view(wx[1:n]), Symmetric(kkt.hess_com, :L), @view(t[1:n]))
    fill!(@view(wx[n+1:end]), 0)
    wx .+= t .* kkt.pr_diag
    @inbounds(view(wx, ind_lb)) .-= @inbounds(view(t, ind_lb)) .* (kkt.l_lower ./ kkt.l_diag)
    return @inbounds(view(wx, ind_ub)) .-= @inbounds(view(t, ind_ub)) .* (kkt.u_lower ./ kkt.u_diag)
end
