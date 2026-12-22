# The factorization (Cholesky and signed) and the triangular solves of large matrices in several
# blocks each, for calls whose matrices leave multiprocessors idle with the one-block kernels:
# 64 matrices of order 264541 give 64 blocks to the 132 multiprocessors of an H100, each block
# walking its ~1100 levels alone. Here the members of a call are in groups of `G`, and the `k`
# blocks of a group share its levels; a cooperative launch keeps all blocks resident.
#
#   - A wide level (many entries or rows, or many products) is spread over the `k` blocks of
#     the group, each block working on the `G` members of the group at once, so that the
#     members of a group read and write adjacent words for one entry of the factor; a barrier
#     of the whole grid follows it (two for a factorization: the products, then the divisions
#     by the diagonal).
#   - A run of consecutive levels that are not wide (the chains of single columns near the root
#     of the elimination tree, whose time is that of their dependencies) is walked by `G`
#     blocks of the group, one member each, as the one-block kernels walk it (teams of up to
#     32 lanes for one entry, the barriers of the block only), and a barrier of the grid at its
#     end; the trailing chain of a solve likewise.
#
# The positions, the products, the pivots and the result of each matrix are those of the
# one-block kernels (interleaved.jl, signed.jl); only the order of the sums of products split
# over a team may differ, as in split_factor.jl. The inertia of a member is that of the signs of
# its pivots, as there.
const SPLIT_WALK = Ref(true)
const SPLIT_WALK_CHOLESKY = Ref(true)     # the Cholesky factorization too (otherwise split_factor.jl)
# the smallest factors whose factorizations, and whose solves, are split (measured on B200, 64
# members: the factorizations of factors of 49000 entries and more are faster split, the solves
# only from about a million entries)
const SPLIT_WALK_MIN_NNZ = Ref(40_000)
const SPLIT_WALK_SOLVE_MIN_NNZ = Ref(1_000_000)
const SPLIT_WALK_THREADS = Ref(512)
const SPLIT_WALK_GROUP = Ref(8)           # the most members of a group, at most the blocks of a group
const SPLIT_WALK_MAX_BLOCKS = Ref(32)     # the most blocks of a group
const SPLIT_WALK_GROUP_BLOCKS = Ref(16)   # the blocks of a group by which the members of a group are chosen
# A level is wide when one block would take more than ROUNDS rounds of its entries (rows) with
# one member, or when its products (entries of its rows, of its columns) exceed WORK times the
# threads of a block.
const SPLIT_WALK_WIDE_ROUNDS = Ref(1.0)
const SPLIT_WALK_WIDE_WORK = Ref(16.0)
# A call is split when the blocks of the one-block kernels would leave this fraction of the
# multiprocessors or more without a block, and its groups get at least 2 blocks each.
const SPLIT_WALK_IDLE = Ref(0.0)
const SPLIT_WALK_LAUNCHES = Ref(0)        # diagnostic count of the launches of the split walks
# The barriers of a split walk: of the blocks of a group only (a counter per group in global
# memory), or of the whole grid (the cooperative groups of CUDA): measured faster for the solves,
# slower for the factorizations, which take two barriers per level. A block that waits at the
# barrier of its group sleeps SPLIT_WALK_SLEEP nanoseconds between its reads of the counter.
const SPLIT_WALK_GROUP_SYNC = Ref(false)
const SPLIT_WALK_GROUP_SYNC_SOLVE = Ref(true)
const SPLIT_WALK_SLEEP = Ref(0)

# The barrier of the `k` blocks of a group, whose counter in global memory is zero at the launch:
# each block adds one, and waits until the blocks of the group have all added one as often.
@inline function _group_sync(counters, k, sleep)
    sync_threads()
    if threadIdx().x == 1
        p = pointer(counters, (blockIdx().x - Int32(1)) ÷ k + Int32(1))
        CUDA.threadfence()
        old = CUDA.atomic_add!(p, UInt32(1))
        target = (old ÷ (k % UInt32) + UInt32(1)) * (k % UInt32)
        while CUDA.atomic_add!(p, UInt32(0)) < target
            sleep > 0 && CUDA.nanosleep(sleep % UInt32)
        end
        CUDA.threadfence()
    end
    sync_threads()
    return nothing
end
@inline _split_sync(grid, counters, k) = counters === nothing ? CUDA.sync_grid(grid) : _group_sync(counters[1], k, counters[2])

# The schedule of the levels of one sweep: `wide[l]` (1 or 0), `run[l]` for a level that is not
# wide: the level after its run (forward) or the first level of its run (backward), and the
# teams of each level, for one member in a block (`team1`) and for the `G` members of a group
# in its `k` blocks (`teamk`).
struct SplitSchedule
    wide::CuVector{Int32}
    run::CuVector{Int32}
    team1::CuVector{Int32}
    teamk::CuVector{Int32}
    nwide::Int
    nruns::Int
end

function split_schedule(width, dot, work, T, G, k, forward::Bool, forward_or_backward::Bool)
    depth = length(width)
    wide = Int32[(width[l] > SPLIT_WALK_WIDE_ROUNDS[] * T || work[l] > SPLIT_WALK_WIDE_WORK[] * T) ? 1 : 0 for l in 1:depth]
    run = zeros(Int32, depth)
    if forward
        at = depth + 1
        for l in depth:-1:1
            wide[l] == 1 ? (at = l) : (run[l] = at)
        end
    else
        at = 0
        for l in 1:depth
            wide[l] == 1 ? (at = l) : (run[l] = at + 1)
        end
    end
    nruns = count(l -> wide[l] == 0 && (l == 1 || wide[l - 1] == 1), 1:depth)
    # one member in a block: the teams of a solve may take several warps (interleaved.jl)
    team1 = Int32[_interleaved_team(width[l], dot[l], T, forward_or_backward ? _solve_maxteam(1, T) : 32) for l in 1:depth]
    teamk = Int32[_interleaved_team(width[l], dot[l], k * (T ÷ G), 32 ÷ G) for l in 1:depth]
    return SplitSchedule(CuArray(wide), CuArray(run), CuArray(team1), CuArray(teamk), Int(sum(wide)), nruns)
end

# The schedules of a workspace by (sweep, G, T, k): sweep 1 the factorization, 2 the forward
# substitution, 3 the backward one.
function split_schedule(w::KernelCholeskyWorkspace, sweep, G, T, k)
    return get!(w.split_schedules, (sweep, G, T, k, INTERLEAVED_BLOCK_TEAMS[])) do
        st, work = w.level_stats, w.level_work
        split_schedule(st[2sweep - 1], st[2sweep], work[sweep], T, G, k, sweep != 3, sweep != 1)
    end
end

# The member of a thread: on wide levels, member `sub` of the `G` of its group, at `slot` of the
# `slots` of each member in the block, which is block `part` of the `k` of the group; on the runs
# of the others, member `part + 1` of its group alone for the blocks `part < G` (`sn`, 0 for none).
@inline function _split_member(columns, ncolumns, G, k)
    bid = blockIdx().x - Int32(1)
    t = threadIdx().x - Int32(1)
    sub = t % G + Int32(1)
    slot = t ÷ G + Int32(1)
    slots = blockDim().x ÷ G
    group = bid ÷ k;part = bid % k
    index = group * G + sub
    s = index <= ncolumns ? (columns === nothing ? index : @inbounds(Int32(columns[index]))) : Int32(0)
    index = group * G + part + Int32(1)
    sn = part < G && index <= ncolumns ? (columns === nothing ? index : @inbounds(Int32(columns[index]))) : Int32(0)
    return s, sub, slot, slots, part, sn
end

# The dots of the entries of one level, spread over the `k` blocks of a group (`part` of them),
# with their pivots: those of the Cholesky factorization, or the signed ones (signed.jl). A
# member that fails sets `flag[f]` of its block.
@inline function _split_factor_dots!(
        F, info, negative, replaced, A, s, live, source, diag, dp, pairs, pdiag, ep, team, level,
        slot, slots, G, part, k, eps, ::Val{signed}, flag, f, atrans
    ) where {signed}
    lo, hi, ts, per, member, tid = _walk_level(ep, team, slots, slot, level)
    for r in Int32(0):(cld(hi - lo + Int32(1), per * k) - Int32(1))
        q = lo + tid + (part + r * k) * per
        here = live && q <= hi
        _warp_busy(here) || continue
        v = if here
            signed ? _signed_dot(F, s, pairs, pdiag, @inbounds(dp[q]) + member, @inbounds(dp[q + Int32(1)]), ts) :
                _interleaved_dot(F, F, s, pairs, @inbounds(dp[q]) + member, @inbounds(dp[q + Int32(1)]), ts)
        else
            0.0
        end
        ts > Int32(1) && (v = _team_sum(v, ts, G))
        @inbounds if here && member == 0
            src = source[q]
            v = (src == 0 ? 0.0 : _aval(A, src, s, atrans)) - v
            if diag[q] == q
                if signed
                    if !isfinite(v)
                        CUDA.atomic_max!(pointer(info, s), Int32(1))
                        flag[f] = Int32(2)
                        v = 1.0
                    elseif abs(v) < eps
                        v = v < 0 ? -eps : eps
                        CUDA.atomic_add!(pointer(replaced, s), Int32(1))
                    end
                    v < 0 && CUDA.atomic_add!(pointer(negative, s), Int32(1))
                    v = copysign(sqrt(abs(v)), v)
                else
                    if !(isfinite(v) && v > 0)
                        CUDA.atomic_max!(pointer(info, s), Int32(1))
                        flag[f] = Int32(2)
                        v = 1.0
                    end
                    v = sqrt(v)
                end
            end
            F[s, q] = v
        end
    end
    return nothing
end

@inline function _split_factor_divide!(F, s, live, diag, ep, level, slot, slots, part, k)
    if live
        lo = @inbounds ep[level];hi = @inbounds(ep[level + Int32(1)]) - Int32(1)
        @inbounds for q in (lo + part * slots + slot - Int32(1)):(k * slots):hi
            d = diag[q]
            d == q || (F[s, q] /= F[s, d])
        end
    end
    return nothing
end

# whether the factorization of member `s` failed, as the blocks of the grid know it after a barrier
@inline _split_failed(info, s) = s > 0 && CUDA.atomic_add!(pointer(info, s), Int32(0)) > 0

function _split_walk_factor!(
        F, info, negative, replaced, A, active, source, diag, dp, pairs, pdiag, ep, team1, teamk, wide, run,
        depth, ncolumns, columns, G, k, eps, sg::Val{signed}, atrans::Val, counters
    ) where {signed}
    grid = counters === nothing ? CUDA.this_grid() : nothing
    s, sub, slot, slots, part, sn = _split_member(columns, ncolumns, G, k)
    A = CUDA.Const(A);source = CUDA.Const(source);diag = CUDA.Const(diag);dp = CUDA.Const(dp)
    pairs = CUDA.Const(pairs);pdiag = CUDA.Const(pdiag);ep = CUDA.Const(ep)
    team1 = CUDA.Const(team1);teamk = CUDA.Const(teamk);wide = CUDA.Const(wide);run = CUDA.Const(run)
    # flag[sub]: member `sub` of the group failed, as this block knows it; flag[MAX_GROUP + 1]:
    # the member of the runs of this block failed
    flag = CuStaticSharedArray(Int32, MAX_GROUP + 1)
    tn = threadIdx().x
    tn <= MAX_GROUP + 1 && (@inbounds flag[tn] = Int32(0))
    live = s > 0 && @inbounds(active[s])
    @inbounds if s > 0 && part == 0 && slot == 1
        info[s] = active[s] ? Int32(0) : Int32(-1)
        if signed
            negative[s] = Int32(0);replaced[s] = Int32(0)
        end
    end
    # the status of each member before any failure
    _split_sync(grid, counters, k)
    level = Int32(1)
    while level <= depth
        if @inbounds(wide[level]) != 0
            _split_factor_dots!(
                F, info, negative, replaced, A, s, live, source, diag, dp, pairs, pdiag, ep, teamk, level,
                slot, slots, G, part, k, eps, sg, flag, sub, atrans
            )
            _split_sync(grid, counters, k)
            # a failure in another block of the group stops the member from the next level on (the
            # read is used after the divisions, which do not wait for it)
            failed = slot == 1 && _split_failed(info, s)
            _split_factor_divide!(F, s, live, diag, ep, level, slot, slots, part, k)
            @inbounds failed && (flag[sub] = Int32(1))
            level += Int32(1)
        else
            stop = @inbounds run[level]
            if sn > 0
                # the member of this block alone, all threads of the block
                @inbounds tn == 1 && _split_failed(info, sn) && (flag[MAX_GROUP + 1] = Int32(1))
                sync_threads()
                liven = @inbounds(active[sn]) && @inbounds(flag[MAX_GROUP + 1]) == 0
                T = blockDim().x
                for l in level:(stop - Int32(1))
                    _split_factor_dots!(
                        F, info, negative, replaced, A, sn, liven, source, diag, dp, pairs, pdiag, ep, team1, l,
                        tn, T, Int32(1), Int32(0), Int32(1), eps, sg, flag, MAX_GROUP + 1, atrans
                    )
                    sync_threads()
                    _split_factor_divide!(F, sn, liven, diag, ep, l, tn, T, Int32(0), Int32(1))
                    sync_threads()
                    liven = liven && @inbounds(flag[MAX_GROUP + 1]) == 0
                end
            end
            level = stop
        end
        _split_sync(grid, counters, k)
        # failures in other blocks (seen after the products of a wide level) stop the member
        live = live && @inbounds(flag[sub]) == 0
    end
    return nothing
end

# The rows of one level of the forward substitution, spread over the `k` blocks of a group.
@inline function _split_forward_level!(W, F, s, live, B, lp, walk, rowpairs, team, slots, slot, G, part, k, d)
    lo, hi, ts, per, member, tid = _walk_level(lp, team, slots, slot, d)
    for r in Int32(0):(cld(hi - lo + Int32(1), per * k) - Int32(1))
        c = lo + tid + (part + r * k) * per
        h = live && c <= hi
        _warp_busy(h) || continue
        jr = h ? @inbounds(walk[1, c]) : Int32(1)
        v = h ? _interleaved_dot(F, W, s, rowpairs, @inbounds(walk[2, c]) + member, @inbounds(walk[3, c]), ts, s) : 0.0
        ts > Int32(1) && (v = _team_sum(v, ts, G))
        @inbounds if h && member == 0
            W[s, jr] = (B[walk[4, c], s] - v) / abs(F[s, walk[5, c]])
        end
    end
    return nothing
end

# The rows of one level of the backward substitution, spread over the `k` blocks of a group.
@inline function _split_backward_level!(W, F, s, live, lp, walk, rows, team, slots, slot, G, part, k, d)
    lo, hi, ts, per, member, tid = _walk_level(lp, team, slots, slot, d)
    for r in Int32(0):(cld(hi - lo + Int32(1), per * k) - Int32(1))
        c = lo + tid + (part + r * k) * per
        h = live && c <= hi
        _warp_busy(h) || continue
        jr = h ? @inbounds(walk[1, c]) : Int32(1)
        qr = h ? @inbounds(walk[5, c]) : Int32(1)
        v = h ? _interleaved_column_dot(F, W, s, rows, qr + Int32(1) + member, qr + @inbounds(walk[6, c]), ts, s) : 0.0
        ts > Int32(1) && (v = _team_sum(v, ts, G))
        @inbounds if h && member == 0
            dr = F[s, qr]
            W[s, jr] = (W[s, jr] * _signof(dr) - v) / abs(dr)
        end
    end
    return nothing
end

function _split_walk_solve!(
        X, W, F, info, B, permutation, lp, walk, rows, rowpairs, colstart, colcount,
        fwide, frun, fteam1, fteamk, bwide, brun, bteam1, bteamk, n, depth, ncolumns, columns, G, k,
        ::Val{usechain}, K, tcols, trptr, trpairs, tts, counters, chainshared
    ) where {usechain}
    grid = counters === nothing ? CUDA.this_grid() : nothing
    s, sub, slot, slots, part, sn = _split_member(columns, ncolumns, G, k)
    B = CUDA.Const(B);permutation = CUDA.Const(permutation);lp = CUDA.Const(lp);walk = CUDA.Const(walk)
    rows = CUDA.Const(rows);rowpairs = CUDA.Const(rowpairs);colstart = CUDA.Const(colstart);colcount = CUDA.Const(colcount)
    fwide = CUDA.Const(fwide);frun = CUDA.Const(frun);bwide = CUDA.Const(bwide);brun = CUDA.Const(brun)
    # a matrix whose last factorization failed has no solution: its column is left as it is
    live = s > 0 && @inbounds(info[s]) == 0
    liven = sn > 0 && @inbounds(info[sn]) == 0
    tn = threadIdx().x;T = blockDim().x
    dend = depth - K
    d = Int32(1)
    while d <= dend
        if @inbounds(fwide[d]) != 0
            _split_forward_level!(W, F, s, live, B, lp, walk, rowpairs, fteamk, slots, slot, G, part, k, d)
            d += Int32(1)
        else
            stop = min(@inbounds(frun[d]), dend + Int32(1))
            sn > 0 && _forward_run!(W, sn, F, sn, sn, liven, B, lp, walk, rowpairs, fteam1, T, tn, Int32(1), d, stop - Int32(1))
            d = stop
        end
        _split_sync(grid, counters, k)
    end
    if usechain
        if chainshared === nothing
            sn > 0 && _interleaved_solve_chain!(
                W, sn, F, sn, sn, liven, B, permutation, tn, T, Int32(1), K, tcols, colstart, colcount, rows, trptr, trpairs, tts
            )
        else
            # the values of the chain in shared memory (interleaved.jl)
            sn > 0 && _interleaved_solve_chain_shared!(W, sn, F, sn, liven, B, permutation, tn, T, K, tcols, trptr, trpairs, tts, chainshared...)
        end
        _split_sync(grid, counters, k)
    end
    d = dend
    while d >= Int32(1)
        if @inbounds(bwide[d]) != 0
            _split_backward_level!(W, F, s, live, lp, walk, rows, bteamk, slots, slot, G, part, k, d)
            d -= Int32(1)
        else
            start = @inbounds brun[d]
            sn > 0 && _backward_run!(W, sn, F, sn, liven, lp, walk, rows, bteam1, T, tn, Int32(1), start, d)
            d = start - Int32(1)
        end
        _split_sync(grid, counters, k)
    end
    if live
        @inbounds for i in (part * slots + slot):(k * slots):n
            X[permutation[i], s] = W[s, i]
        end
    end
    return nothing
end

# The groups of a split call of `ncolumns` members, for a kernel with `per` resident blocks per
# multiprocessor: (G, k), `k` blocks for each group of `G` members, k < 2 if the call is not
# split. `G1` is the group of a block of the one-block kernels.
function _split_walk_geometry(w::KernelCholeskyWorkspace, ncolumns, per, G1)
    # the one-block kernels give cld(ncolumns, G1) blocks: split only if they leave the GPU idle
    idle = 1 - min(1.0, cld(ncolumns, G1) / w.multiprocessors)
    idle >= SPLIT_WALK_IDLE[] || return 1, 1
    resident = per * w.multiprocessors
    blocks(G) = min(SPLIT_WALK_MAX_BLOCKS[], resident ÷ cld(ncolumns, G))
    # The members of a group read their entries together on wide levels, the blocks of a group
    # share their work: the groups are the fewest for about SPLIT_WALK_GROUP_BLOCKS blocks each
    # (measured on B200, 9241 buses: one member per group up to 8 members, 2 for 16, 4 for 32,
    # 8 for 64), with at most SPLIT_WALK_GROUP members each.
    target = max(1, resident ÷ SPLIT_WALK_GROUP_BLOCKS[])
    G = clamp(nextpow(2, cld(ncolumns, target)), 1, max(1, SPLIT_WALK_GROUP[]))
    # a group has a block for each of its members, for the runs of levels that are not wide
    while G > 1 && blocks(G) < max(2, G)
        G ÷= 2
    end
    return G, blocks(G)
end
# The kernel of a split walk, with at most SPLIT_WALK_MAXREGS registers per thread if it is
# positive (more resident threads, which give more lanes to the products of a level).
const SPLIT_WALK_MAXREGS = Ref(0)
_split_compile(f, args) = SPLIT_WALK_MAXREGS[] > 0 ? (@cuda launch = false maxregs = SPLIT_WALK_MAXREGS[] f(args...)) : (@cuda launch = false f(args...))

# the counters of the barriers of the groups, or `nothing` for the barriers of the grid
_split_counters(w::KernelCholeskyWorkspace, on::Bool) = on ? (w.split_counters, Int32(SPLIT_WALK_SLEEP[])) : nothing
_split_walk_eligible(w::KernelCholeskyWorkspace, ncolumns, solve::Bool) =
    SPLIT_WALK[] && w.plan.nnz_factor >= (solve ? SPLIT_WALK_SOLVE_MIN_NNZ[] : SPLIT_WALK_MIN_NNZ[]) && ncolumns >= 1

# The factorization of the call by the split walk, if it is split: false (nothing launched) otherwise.
function _factor_split_walk!(w::KernelCholeskyWorkspace, A, columns, ncolumns, G1)
    _split_walk_eligible(w, ncolumns, false) || return false
    T = SPLIT_WALK_THREADS[]
    signed = is_signed(w)
    args(G, k, sched, atrans) = (
        w.factors, w.info, w.negative, w.replaced, atrans ? interleaved_values!(w) : A, w.active, w.source, w.diagonal, w.dotptr,
        w.pairs, w.pdiag, w.entryptr, sched.team1, sched.teamk, sched.wide, sched.run, Int32(w.depth), Int32(ncolumns), columns,
        Int32(G), Int32(k), w.eps, Val(signed), Val(atrans), _split_counters(w, SPLIT_WALK_GROUP_SYNC[]),
    )
    kernel = _split_compile(_split_walk_factor!, args(1, 1, split_schedule(w, 1, 1, T, 1), false))
    T = min(T, 32 * prevpow(2, thread_limit(kernel) ÷ 32))
    G, k = _split_walk_geometry(w, ncolumns, CUDA.active_blocks(kernel.fun, T), G1)
    k >= 2 || return false
    # the values of a group read together, where the workspace interleaves them
    atrans = takes_interleaved(w, G)
    if atrans
        m = size(A, 1)
        launch(
            _interleave_input!, interleaved_values!(w), A, Int32(m), Int32(ncolumns), columns;
            threads = (32, 8), blocks = (cld(m, 32), cld(ncolumns, 32)),
        )
        kernel = _split_compile(_split_walk_factor!, args(G, k, split_schedule(w, 1, G, T, k), true))
    end
    SPLIT_WALK_GROUP_SYNC[] && fill!(w.split_counters, UInt32(0))
    kernel(args(G, k, split_schedule(w, 1, G, T, k), atrans)...; threads = T, blocks = cld(ncolumns, G) * k, cooperative = true)
    SPLIT_WALK_LAUNCHES[] += 1
    return true
end

# The solves of the call by the split walk, if it is split: false (nothing launched) otherwise.
function _solve_split_walk!(w::KernelCholeskyWorkspace, X, B, columns, ncolumns, G1)
    _split_walk_eligible(w, ncolumns, true) || return false
    n = w.plan.n
    T = SPLIT_WALK_THREADS[]
    t = w.tail
    usechain = INTERLEAVED_CHAIN_SOLVE[] && t !== nothing && (!is_signed(w) || INTERLEAVED_SIGNED_TAIL[])
    chainargs = usechain ? (Val(true), Int32(t.K), t.cols, t.rptr, t.rpairs) : (Val(false), Int32(0), nothing, nothing, nothing)
    args(G, k, T) = (
        X, w.work, w.factors, w.info, B, w.permutation, w.levelptr, w.walk, w.rows, w.rowpairs, w.colstart, w.colcount,
        (s = split_schedule(w, 2, G, T, k); (s.wide, s.run, s.team1, s.teamk))...,
        (s = split_schedule(w, 3, G, T, k); (s.wide, s.run, s.team1, s.teamk))...,
        Int32(n), Int32(w.depth), Int32(ncolumns), columns, Int32(G), Int32(k), chainargs...,
        usechain ? _interleaved_team(t.K, t.rdot, T, 32) : Int32(1), _split_counters(w, SPLIT_WALK_GROUP_SYNC_SOLVE[]),
        usechain && _chain_shared(t) ? (Int32(t.qbase), t.tprow, (t.tc0, t.tc1)) : nothing,
    )
    kernel = _split_compile(_split_walk_solve!, args(1, 1, T))
    T = min(T, 32 * prevpow(2, thread_limit(kernel) ÷ 32))
    G, k = _split_walk_geometry(w, ncolumns, CUDA.active_blocks(kernel.fun, T; shmem = usechain && _chain_shared(t) ? 8 * t.K : 0), G1)
    k >= 2 || return false
    SPLIT_WALK_GROUP_SYNC_SOLVE[] && fill!(w.split_counters, UInt32(0))
    kernel(args(G, k, T)...; threads = T, blocks = cld(ncolumns, G) * k, cooperative = true, shmem = usechain && _chain_shared(t) ? 8 * t.K : 0)
    SPLIT_WALK_LAUNCHES[] += 1
    return true
end
