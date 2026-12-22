# The signed factorization of symmetric indefinite matrices, K = L S Lᵀ with S a diagonal of
# signs, in a fixed pivot order without pivoting, with a bound on the pivots: a pivot d with
# |d| < eps becomes eps with the sign of d (+eps for d = 0), and the signs of the pivots give
# the inertia of the matrix. This is the LDLᵀ factorization of the augmented KKT system under
# `ShiftedPreset` (the bound is its `cudss_pivot_epsilon`, the `dbound` of CHOLMOD on the
# host). The factors are interleaved as those of the Cholesky factorization (interleaved.jl),
# with the diagonal stored as s_j sqrt|d_j|: the division of an entry by the diagonal of its
# column then gives L_ij = v / (s_j l_jj), the sign s_k of a product is the sign of the stored
# diagonal of its column (`w.pdiag`), and the level walks of the solves divide by |F_jj| and
# multiply by s_j between the sweeps. A pivot that is not finite fails its matrix only
# (info > 0). Ported from the prototype BatchMadNLP (`kernel_signed.jl`).

# Σ F[s,left]*s_k*F[s,right] over pairs[k0:ts:k1-1], four independent partial sums. As
# `_interleaved_dot`, the loop is software pipelined (the next four pairs and their diagonals
# load while the current values are in flight) and the remainder loads all its operands before
# its products; the products and the order of the sums do not depend on it.
@inline function _signed_dot(F, s, pairs, pdiag, k0, k1, ts)
    a = 0.0;b = 0.0;c = 0.0;d = 0.0
    k = k0;step = Int32(4) * ts
    @inbounds if k + Int32(3) * ts < k1
        p0 = pairs[k];p1 = pairs[k + ts];p2 = pairs[k + Int32(2) * ts];p3 = pairs[k + Int32(3) * ts]
        g0 = pdiag[k];g1 = pdiag[k + ts];g2 = pdiag[k + Int32(2) * ts];g3 = pdiag[k + Int32(3) * ts]
        while true
            x0 = F[s, _lo(p0)];y0 = F[s, _hi(p0)];f0 = F[s, g0]
            x1 = F[s, _lo(p1)];y1 = F[s, _hi(p1)];f1 = F[s, g1]
            x2 = F[s, _lo(p2)];y2 = F[s, _hi(p2)];f2 = F[s, g2]
            x3 = F[s, _lo(p3)];y3 = F[s, _hi(p3)];f3 = F[s, g3]
            k += step
            more = k + Int32(3) * ts < k1
            if more
                p0 = pairs[k];p1 = pairs[k + ts];p2 = pairs[k + Int32(2) * ts];p3 = pairs[k + Int32(3) * ts]
                g0 = pdiag[k];g1 = pdiag[k + ts];g2 = pdiag[k + Int32(2) * ts];g3 = pdiag[k + Int32(3) * ts]
            end
            a = muladd(x0, ifelse(signbit(f0), -y0, y0), a);b = muladd(x1, ifelse(signbit(f1), -y1, y1), b)
            c = muladd(x2, ifelse(signbit(f2), -y2, y2), c);d = muladd(x3, ifelse(signbit(f3), -y3, y3), d)
            more || break
        end
    end
    # fewer than four products are left from k
    @inbounds if k < k1
        r0, r1, r2 = _first3(pairs, k, k1, ts)
        e0, e1, e2 = _first3(pdiag, k, k1, ts)
        x0 = F[s, _lo(r0)];y0 = F[s, _hi(r0)];f0 = F[s, e0]
        x1 = k + ts < k1 ? F[s, _lo(r1)] : 0.0;y1 = k + ts < k1 ? F[s, _hi(r1)] : 0.0;f1 = k + ts < k1 ? F[s, e1] : 0.0
        x2 = k + Int32(2) * ts < k1 ? F[s, _lo(r2)] : 0.0;y2 = k + Int32(2) * ts < k1 ? F[s, _hi(r2)] : 0.0
        f2 = k + Int32(2) * ts < k1 ? F[s, e2] : 0.0
        a = muladd(x0, ifelse(signbit(f0), -y0, y0), a)
        k + ts < k1 && (a = muladd(x1, ifelse(signbit(f1), -y1, y1), a))
        k + Int32(2) * ts < k1 && (a = muladd(x2, ifelse(signbit(f2), -y2, y2), a))
    end
    return (a + b) + (c + d)
end

function _interleaved_signed_factor!(
        F, info, negative, replaced, A, active, source, diag, dp, pairs, pdiag, ep, team,
        depth, ncolumns, columns, G, eps, atrans::Val
    )
    s, sub, slot, slots = _interleaved_case(columns, ncolumns, G)
    A = CUDA.Const(A);source = CUDA.Const(source);diag = CUDA.Const(diag);dp = CUDA.Const(dp)
    pairs = CUDA.Const(pairs);pdiag = CUDA.Const(pdiag);ep = CUDA.Const(ep);team = CUDA.Const(team)
    flag = CuStaticSharedArray(Int32, MAX_GROUP)
    slot == 1 && (@inbounds flag[sub] = Int32(0))
    sync_threads()
    live = s > 0 && @inbounds(active[s])
    @inbounds if s > 0 && slot == 1
        info[s] = active[s] ? Int32(0) : Int32(-1)
        negative[s] = Int32(0);replaced[s] = Int32(0)
    end
    sync_threads()
    for level in Int32(1):depth
        lo, hi, ts, per, member, tid = _walk_level(ep, team, slots, slot, level)
        for r in Int32(0):(hi - lo + Int32(1) > per ? cld(hi - lo + Int32(1), per) - Int32(1) : Int32(0))
            q = lo + tid + r * per
            here = live && q <= hi
            _warp_busy(here) || continue
            part = here ? _signed_dot(F, s, pairs, pdiag, @inbounds(dp[q]) + member, @inbounds(dp[q + Int32(1)]), ts) : 0.0
            ts > Int32(1) && (part = _team_sum(part, ts, G))
            @inbounds if here && member == 0
                src = source[q]
                v = (src == 0 ? 0.0 : _aval(A, src, s, atrans)) - part
                if diag[q] == q
                    if !isfinite(v)
                        CUDA.atomic_max!(pointer(info, s), Int32(1))
                        flag[sub] = Int32(2)
                        v = 1.0
                    elseif abs(v) < eps
                        v = v < 0 ? -eps : eps
                        CUDA.atomic_add!(pointer(replaced, s), Int32(1))
                    end
                    v < 0 && CUDA.atomic_add!(pointer(negative, s), Int32(1))
                    v = copysign(sqrt(abs(v)), v)
                end
                F[s, q] = v
            end
        end
        sync_threads()
        if live
            @inbounds for q in (lo + slot - Int32(1)):slots:hi
                d = diag[q]
                d == q || (F[s, q] /= F[s, d])
            end
        end
        sync_threads()
        live = live && @inbounds(flag[sub]) == 0
        _block_dead(flag, G, columns, ncolumns, active) && break
    end
    return nothing
end

# Factorize the matrices `columns[1:ncolumns]` of the values `A` (as `factor!`) by the signed
# factorization: for each matrix `w.info`, and the numbers of its negative pivots
# (`w.negative`) and of its pivots replaced by the bound (`w.replaced`), on the device. The
# launch geometry is that of the plain level walk of the Cholesky factorization.
function _factor_signed!(w::KernelCholeskyWorkspace, A, columns, ncolumns)
    is_signed(w) || throw(ArgumentError("the workspace was not built for the signed factorization"))
    G, T = _interleaved_factor_config(ncolumns)
    _factor_split_walk!(w, A, columns, ncolumns, _factor_group(w, ncolumns, G)) && return nothing
    team = _interleaved_teams(w, G, T)[1]
    g = INTERLEAVED_FACTOR_GEOMETRY[]
    g == (0, 0) && w.multiprocessors >= 128 && (g = (_pow2_group(ncolumns, 128), T))
    Gr, Tr = G, T
    G, T = _geometry(w, g, G, T, (1,))
    interleaved = takes_interleaved(w, G)
    args = (
        w.factors, w.info, w.negative, w.replaced, interleaved ? interleaved_values!(w) : A, w.active, w.source, w.diagonal, w.dotptr,
        w.pairs, w.pdiag, w.entryptr, team, Int32(w.depth), Int32(ncolumns), columns, Int32(G), w.eps, Val(interleaved),
    )
    kernel = @cuda launch = false _interleaved_signed_factor!(args...)
    limit = thread_limit(kernel)
    if T > limit
        # as `factor!`: the registers of the compiled kernel do not allow the threads of the reference
        T = 32 * prevpow(2, limit ÷ 32)
        if _max_team(w, Gr, Tr, 1) > T ÷ G
            team = _interleaved_teams(w, G, T)[1]
            args = Base.setindex(args, team, 13)
        end
    end
    if interleaved
        m = size(A, 1)
        launch(
            _interleave_input!, interleaved_values!(w), A, Int32(m), Int32(ncolumns), columns;
            threads = (32, 8), blocks = (cld(m, 32), cld(ncolumns, 32)),
        )
    end
    kernel(args...; threads = T, blocks = cld(ncolumns, G))
    return nothing
end

# The members of a batch that ask for an LDLᵀ factorization take the signed factorization. Of
# their options of cuDSS, the bound of the pivots is kept (`cudss_pivot_epsilon`); the matching
# is not (it does not change the factorization of a uniform batch of cuDSS either, which is one
# without pivoting); a pivoting factorization, or an analysis redone for the values of one
# matrix, is refused: the pivot order of the kernels is that of the symbolic analysis.
function check_signed_options(opt)
    opt.cudss_pivot_type in (' ', 'N') || throw(
        ArgumentError(
            "The kernel Cholesky factorizes LDLᵀ members without pivoting, in the order of its symbolic analysis, with a bound " *
                "on the pivots (the options of ShiftedPreset): its members ask for cudss_pivot_type = '$(opt.cudss_pivot_type)'. Use CUDSSSolver for them.",
        ),
    )
    (opt.cudss_analysis_each_factorization || opt.cudss_reanalyze_on_improve) && throw(
        ArgumentError("The kernel Cholesky does not redo its analysis for the values of a matrix (cudss_analysis_each_factorization, cudss_reanalyze_on_improve): its members share one symbolic analysis"),
    )
    opt.cudss_pivot_epsilon >= 0 ||
        throw(ArgumentError("cudss_pivot_epsilon is the bound of the pivots, or 0 for the default: got $(opt.cudss_pivot_epsilon)"))
    return
end

# The bound of the pivots of the signed factorization: `cudss_pivot_epsilon`, or the default of
# cuDSS in double precision where the option leaves it.
const DEFAULT_PIVOT_BOUND = 1.0e-13
signed_pivot_bound(opt) = opt.cudss_pivot_epsilon > 0 ? Float64(opt.cudss_pivot_epsilon) : DEFAULT_PIVOT_BOUND

# The inertia of a matrix of order `n` from its signed factorization, as `CUDSSSolver` reports
# that of an LDLᵀ factorization: the signs of the pivots, none of which is zero (a pivot below
# the bound is replaced, a zero pivot by the positive bound), or the dummy inertia of a
# factorization that failed (a pivot that is not finite).
signed_inertia(n::Integer, factorized::Bool, negative::Integer) = factorized ? (Int(n - negative), 0, Int(negative)) : (0, 1, Int(n))

# The arguments of the symbolic analysis of a batch whose members ask for LDLᵀ (options `opt`):
# the signed plan, with the pairing of the rows of the dual block where the partition of the
# matrices is declared (`set_block_structure!`, as the KKT systems declare it) and the option
# `kernel_pairing` is kept. Without pivoting, the order decides the accuracy: a row of the dual
# block that is eliminated before its primal neighbors has its own diagonal entry for pivot, the
# dual shift of ShiftedPreset (1e-10), and the factorization goes on with its reciprocal. A
# pivot order of the members (`cudss_user_perm`) is taken as it is.
function signed_plan(opt, n::Integer)
    is_signed(opt) || return (;)
    declared = opt.n_primal >= 0 && opt.n_dual >= 0
    (!declared || opt.n_primal + opt.n_dual == n) || throw(
        ArgumentError("the saddle-point partition declared to the batch (set_block_structure!), ($(opt.n_primal), $(opt.n_dual)), is not one of the matrices of the members, of order $n"),
    )
    (declared && opt.kernel_pairing && opt.cudss_user_perm === nothing) || return (; signed = true)
    return (; signed = true, n_primal = opt.n_primal, pairing = true)
end
