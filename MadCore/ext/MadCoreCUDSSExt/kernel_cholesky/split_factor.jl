# The factorization of a few matrices with large factors in several blocks each: one block
# per matrix leaves most multiprocessors idle, and is bound by the gathers of one of them. Here
# `B` blocks that are resident together share each matrix; a barrier of the whole grid
# (cooperative launch) separates the products of a level from its divisions by the diagonal,
# and the dense trailing chain, where it fits shared memory, stays with the first block of the
# matrix. The positions, the products and the result of each matrix are those of the
# interleaved kernels (interleaved.jl); only the order of the sums of products split over a
# team may differ. Ported from the prototype BatchMadNLP (`kernel_split_factor.jl`).
const SPLIT_FACTOR = Ref(true)
const SPLIT_FACTOR_MIN_NNZ = Ref(40_000)
const SPLIT_FACTOR_THREADS = Ref(512)
const SPLIT_FACTOR_LAUNCHES = Ref(0)   # diagnostic count of cooperative launches

function _split_factor!(
        F, info, A, active, valid, source, diag, dp, pairs, ep, team, depth, ncolumns, columns, B,
        tail::Val{usetail}, K, M, tq, td, tsrc, txptr, txpairs, tts, finished
    ) where {usetail}
    grid = CUDA.this_grid()
    bid = blockIdx().x - Int32(1)
    c = bid ÷ B + Int32(1);part = bid % B
    s = c <= ncolumns ? (columns === nothing ? c : @inbounds(Int32(columns[c]))) : Int32(0)
    slot = threadIdx().x;slots = blockDim().x
    A = CUDA.Const(A);source = CUDA.Const(source);diag = CUDA.Const(diag)
    dp = CUDA.Const(dp);pairs = CUDA.Const(pairs);ep = CUDA.Const(ep);team = CUDA.Const(team)
    flag = CuStaticSharedArray(Int32, 3)
    slot == 1 && (@inbounds flag[1] = Int32(0))
    sync_threads()
    live = s > 0 && @inbounds(active[s])
    if live && valid !== nothing
        @inbounds for j in slot:slots:size(valid, 1)
            valid[j, s] || (flag[1] = Int32(1))
        end
    end
    sync_threads()
    @inbounds if s > 0 && part == 0 && slot == 1
        info[s] = !active[s] ? Int32(-1) : flag[1] != 0 ? typemax(Int32) : Int32(0)
        (active[s] && flag[1] == 0) || CUDA.atomic_add!(pointer(finished), Int32(1))
    end
    live = live && @inbounds(flag[1]) == 0
    # Pivot failures of any block must follow the status initialization.
    CUDA.sync_grid(grid)
    # Even single-column chain levels are faster spread over the case's blocks
    # (each dot is latency-bound) than handed to one block without barriers.
    for level in Int32(1):(depth - K)
        _split_level!(F, info, A, s, live, source, diag, dp, pairs, ep, team, level, slot, slots, B, part, finished)
        CUDA.sync_grid(grid)
        # Failures of this level are complete and none can occur before the
        # next barrier, so every block reads the same values here. Failed
        # cases stop; when every requested case has stopped, all blocks leave.
        if slot == 1
            @inbounds flag[2] = CUDA.atomic_add!(pointer(finished), Int32(0))
            @inbounds flag[3] = s > 0 ? CUDA.atomic_add!(pointer(info, s), Int32(0)) : Int32(0)
        end
        sync_threads()
        done = @inbounds(flag[2]) >= ncolumns
        live = live && @inbounds(flag[3]) == 0
        if live
            lo = @inbounds ep[level];hi = @inbounds(ep[level + 1]) - Int32(1)
            @inbounds for q in (lo + part * slots + slot - Int32(1)):(B * slots):hi
                d = diag[q]
                d == q || (F[s, q] /= F[s, d])
            end
        end
        CUDA.sync_grid(grid)
        done && break
    end
    usetail && part == 0 &&
        _interleaved_factor_tail!(F, info, A, s, Int32(1), slot, slots, live, Int32(1), K, M, tq, td, tsrc, txptr, txpairs, tts, Val(false))
    return nothing
end

# Dot phase of one level, entries distributed over the case's `B` blocks.
@inline function _split_level!(F, info, A, s, live, source, diag, dp, pairs, ep, team, level, slot, slots, B, part, finished)
    lo = @inbounds ep[level];hi = @inbounds(ep[level + 1]) - Int32(1)
    ts = @inbounds team[level];per = slots ÷ ts
    member = (slot - Int32(1)) % ts;tid = (slot - Int32(1)) ÷ ts
    for r in Int32(0):(cld(hi - lo + Int32(1), per * B) - Int32(1))
        q = lo + tid + (part + r * B) * per
        here = live && q <= hi
        v = here ? _interleaved_dot(F, F, s, pairs, @inbounds(dp[q]) + member, @inbounds(dp[q + Int32(1)]), ts) : 0.0
        ts > Int32(1) && (v = _team_sum(v, ts, Int32(1)))
        @inbounds if here && member == 0
            src = source[q]
            v = (src == 0 ? 0.0 : A[src, s]) - v
            if diag[q] == q
                if !(isfinite(v) && v > 0)
                    # The first failure of a case also counts it as finished.
                    CUDA.atomic_cas!(pointer(info, s), Int32(0), Int32(1)) == Int32(0) &&
                        CUDA.atomic_add!(pointer(finished), Int32(1))
                    v = 1.0
                end
                v = sqrt(v)
            end
            F[s, q] = v
        end
    end
    return nothing
end

_split_factor_eligible(w::KernelCholeskyWorkspace, ncolumns) =
    SPLIT_FACTOR[] && size(w.factors, 2) >= SPLIT_FACTOR_MIN_NNZ[] && 1 <= ncolumns

# Returns false (nothing launched) when fewer than two co-resident blocks per
# case are available; the caller then uses the one-block-per-case kernel.
function _factor_split!(w::KernelCholeskyWorkspace, A, columns, ncolumns)
    T = SPLIT_FACTOR_THREADS[];t = w.tail
    usetail = INTERLEAVED_TAIL[] && t !== nothing && 8 * (t.K * (t.K + 1) ÷ 2) <= INTERLEAVED_SHARED_BYTES
    shmem = usetail ? 8 * (t.K * (t.K + 1) ÷ 2) : 0
    tailargs = usetail ? (Val(true), Int32(t.K), Int32(t.M), t.q, t.d, t.src, t.xptr, t.xpairs) :
        (Val(false), Int32(0), Int32(0), nothing, nothing, nothing, nothing, nothing)
    team0 = _interleaved_teams(w, 1, T)[1]
    args0 = (
        w.factors, w.info, A, w.active, nothing, w.source, w.diagonal, w.dotptr, w.pairs,
        w.entryptr, team0, Int32(w.depth), Int32(ncolumns), columns, Int32(1), tailargs..., Int32(1), w.finished,
    )
    kernel = @cuda launch = false _split_factor!(args0...)
    per = CUDA.active_blocks(kernel.fun, T; shmem)
    B = (per * w.multiprocessors) ÷ ncolumns
    B >= 2 || return false
    team = _interleaved_teams(w, 1, B * T)[1]
    tts = usetail ? _interleaved_team(t.M, t.xdot, T, 32) : Int32(1)
    fill!(w.finished, Int32(0))
    kernel(
        w.factors, w.info, A, w.active, nothing, w.source, w.diagonal, w.dotptr, w.pairs,
        w.entryptr, team, Int32(w.depth), Int32(ncolumns), columns, Int32(B), tailargs..., tts, w.finished;
        threads = T, blocks = B * ncolumns, shmem, cooperative = true
    )
    SPLIT_FACTOR_LAUNCHES[] += 1
    return true
end
