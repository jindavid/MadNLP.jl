# The kernels of the kernel Cholesky: the factorization and the triangular solves of the
# members of a batch, with the factors of the members interleaved (`F[s, q]`: member `s`, entry
# `q` of the factor in the order of the levels, see layout.jl). The `G` members that share a
# thread block read and write adjacent words for one entry, and every thread of a group runs
# the same sparse schedule with indices uniform over its warp. The products of an entry keep
# four partial sums, so that several gathers are in flight at once.
#
# Ported from the prototype BatchMadNLP (`ext/BatchMadNLPCUDAExt/kernel_interleaved.jl`): the
# kernels, their launch geometry and the order of their floating-point operations are those of
# the prototype, where they were tuned (the measurements named in the comments are its own).

# Launch geometry by the number of members of a call (0: automatic). Measured on GV100 with
# case300: keep about 64 blocks resident; widen the teams of a member for small calls.
const INTERLEAVED_GROUP = Ref(0)
const INTERLEAVED_THREADS = Ref(0)
const INTERLEAVED_SOLVE_GROUP = Ref(0)
const INTERLEAVED_SOLVE_THREADS = Ref(0)
_pow2_group(n, per) = min(32, nextpow(2, max(1, cld(n, per))))
const INTERLEAVED_SHARED_SOLVE = Ref(true)
const INTERLEAVED_SHARED_BYTES = 48 * 1024
# The shared memory that a block of a solve may take for the solution vectors of its members:
# 48 KiB, or, where the blocks of the call fit one wave of the device (one block per
# multiprocessor), as much as the device allows a block (`INTERLEAVED_SHARED_OPTIN`): the
# vectors of matrices of order up to ~28000 then stay in shared memory (227 KiB on H100).
const INTERLEAVED_SHARED_OPTIN = Ref(true)
_shared_solve_limit(w, ncolumns, G) =
    INTERLEAVED_SHARED_OPTIN[] && cld(ncolumns, G) <= w.multiprocessors ? max(INTERLEAVED_SHARED_BYTES, w.shared_optin - 1024) : INTERLEAVED_SHARED_BYTES
function _interleaved_factor_config(n)
    G = INTERLEAVED_GROUP[];T = INTERLEAVED_THREADS[]
    return (G > 0 ? G : _pow2_group(n, 64)), (T > 0 ? T : 1024)
end
# Solves (GV100): 512 threads serving only one or two cases is slow for
# 128-256 cases, so that range groups up to 4 cases per block; large
# factors (reduced size `m`) also use 512 threads while one block per case
# still fits a single wave over the `sms` multiprocessors.
function _interleaved_solve_config(n, m = 0, sms = 0)
    G = INTERLEAVED_SOLVE_GROUP[];T = INTERLEAVED_SOLVE_THREADS[]
    g = n < 128 ? 1 : n <= 256 ? min(4, _pow2_group(n, 64)) : _pow2_group(n, 128)
    return (G > 0 ? G : g), (T > 0 ? T : (n >= 128 || (m >= 4096 && n <= sms)) ? 512 : 256)
end
const MAX_GROUP = 32
# Launch geometry (cases per block G, threads T) for the plain level walks. The
# arithmetic of every row depends only on its team size, which is still taken
# from the reference configuration; another geometry therefore reproduces the
# reference factors and solutions bit for bit. (0,0) keeps the reference.
const INTERLEAVED_FACTOR_GEOMETRY = Ref((0, 0))
const INTERLEAVED_SOLVE_GEOMETRY = Ref((0, 0))

# Trailing chain of single-column dependency levels. Every row of a tail
# column is itself in the tail, so the chain is one small dense block that
# can be factored/solved in shared memory after one parallel external pass.
struct InterleavedTail
    K::Int
    M::Int
    cols::CuVector{Int32}      # tail position → factor column (level order)
    q::CuVector{Int32}         # tail entry → factor position
    d::CuVector{Int32}         # tail entry → packed dense index (lower, column-major)
    src::CuVector{Int32}       # tail entry → reduced-matrix entry (0: fill)
    xptr::CuVector{Int32}      # tail entry → range in xpairs (non-tail columns only)
    xpairs::CuVector{UInt64}
    rptr::CuVector{Int32}      # tail row → range in rpairs (non-tail columns only)
    rpairs::CuVector{UInt64}
    xdot::Int
    rdot::Int
    qbase::Int                 # the position before the first entry of the chain
    tprow::CuVector{Int32}     # entry of the chain (position - qbase) → position in the chain of its row
    tc0::CuVector{Int32}       # tail position → the positions of its column, tc0:tc1-1
    tc1::CuVector{Int32}
end
_tail_bytes(t::InterleavedTail, G) = 8G * (t.K * (t.K + 1) ÷ 2 + t.K)
const INTERLEAVED_TAIL = Ref(true)
const INTERLEAVED_SIGNED_TAIL = Ref(true)
const INTERLEAVED_TAIL_SOLVE_MAX = Ref(256)

"""
    KernelCholeskyWorkspace(plan::KernelCholeskyPlan, N)

The device memory of the kernel Cholesky of `N` matrices with the symbolic factorization
`plan`: their factors, interleaved (`N × nnz(L)`), the vectors of their solves (`N × n`), the
maps of the layout, the result of the last factorization of each matrix (`info`: 0 factorized,
positive not positive definite; `host_info` on the host).
"""
struct KernelCholeskyWorkspace
    plan::KernelCholeskyPlan
    multiprocessors::Int          # of the device
    shared_optin::Int             # its largest shared memory of a block, in bytes
    info::CuVector{Int32}
    host_info::Vector{Int32}
    active::CuVector{Bool}        # every matrix takes part (the prototype skips finished cases)
    permutation::CuVector{Int32}
    levelptr::CuVector{Int32}
    levelcol::CuVector{Int32}
    factors::CuMatrix{Float64}    # N × nnz(L), positions in the order of the levels
    work::CuMatrix{Float64}       # N × n
    entryptr::CuVector{Int32}     # level → range of positions
    source::CuVector{Int32}       # position → nonzero of the matrix (0: fill)
    diagonal::CuVector{Int32}     # position → position of the diagonal entry of its column
    dotptr::CuVector{Int32}       # position → range in `pairs`
    pairs::CuVector{UInt64}       # (left | right << 32), positions of the factor
    colstart::CuVector{Int32}     # column → position of its diagonal entry (a column is contiguous)
    colcount::CuVector{Int32}     # column → number of its entries
    rows::CuVector{Int32}         # position → row of the factor
    rowptr::CuVector{Int32}       # row → range in `rowpairs` (the entries left of the diagonal)
    rowpairs::CuVector{UInt64}    # (position | column << 32)
    # position in the order of the levels → (row j, rowptr[j], rowptr[j + 1], permutation[j],
    # colstart[j], colcount[j]): one load per field in the walks of the solves
    walk::CuMatrix{Int32}
    depth::Int
    level_stats::NTuple{6, Vector{Int32}}   # factorization, forward, backward: (width, longest product)
    level_work::NTuple{3, Vector{Int}}      # factorization, forward, backward: the products of each level
    teams::Dict{Tuple{Int, Int, Bool}, NTuple{3, CuVector{Int32}}}
    split_schedules::Dict{Any, Any}         # the schedules of the split walks (split_walk.jl)
    split_counters::CuVector{UInt32}        # the counters of their barriers, one per group
    tail::Union{Nothing, InterleavedTail}
    # The values of the matrices of a call, interleaved (N × nnz(A)), so that the members of a
    # block read them coalesced: for more than 64 matrices, allocated at the first call that
    # takes it (`interleaved_values!`).
    ainter::Base.RefValue{CuMatrix{Float64}}
    # the number of matrices of a call without factorization work left (split_factor.jl)
    finished::CuVector{Int32}
    # The signed factorization of a signed plan (signed.jl): the bound of its pivots, the
    # position of the diagonal entry of the column of each product, and for each matrix the
    # negative pivots and the pivots replaced by the bound in its last factorization.
    eps::Float64
    pdiag::CuVector{Int32}
    negative::CuVector{Int32}
    host_negative::Vector{Int32}
    replaced::CuVector{Int32}
end
is_signed(w::KernelCholeskyWorkspace) = w.plan.signed

# The result of the last factorization of each matrix, on the host: one read of `info`, which
# waits for the factorization, and for the signed factorization one of the negative pivots.
function read_results!(w::KernelCholeskyWorkspace)
    copyto!(w.host_info, w.info)
    is_signed(w) && copyto!(w.host_negative, w.negative)
    return
end

function KernelCholeskyWorkspace(p::KernelCholeskyPlan, N::Integer; eps::Real = 1.0e-10)
    h = cached_layout(p)
    device = CUDA.device()
    return KernelCholeskyWorkspace(
        p, Int(CUDA.attribute(device, CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)),
        Int(CUDA.attribute(device, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)),
        CUDA.zeros(Int32, N), zeros(Int32, N), CUDA.ones(Bool, N),
        CuArray(p.permutation), CuArray(p.levelptr), CuArray(p.levelcol),
        CUDA.zeros(Float64, N, p.nnz_factor), CUDA.zeros(Float64, N, p.n),
        CuArray(h.entryptr), CuArray(h.source), CuArray(h.diagonal), CuArray(h.dotptr), CuArray(h.pairs),
        CuArray(h.colstart), CuArray(h.colcount), CuArray(h.rows), CuArray(h.rowptr), CuArray(h.rowpairs),
        CuArray(h.walk), h.depth, map(copy, h.stats), map(copy, h.work), Dict{Tuple{Int, Int, Bool}, NTuple{3, CuVector{Int32}}}(), Dict{Any, Any}(), CUDA.zeros(UInt32, N),
        _upload_tail(h.tail),
        Base.RefValue{CuMatrix{Float64}}(CuMatrix{Float64}(undef, 0, 0)), CUDA.zeros(Int32, 1),
        Float64(eps), CuArray(h.pdiag), CUDA.zeros(Int32, p.signed ? N : 0), zeros(Int32, p.signed ? N : 0),
        CUDA.zeros(Int32, p.signed ? N : 0),
    )
end

# The device memory of the workspace of `N` matrices, in bytes: the maps, the factors, the
# vectors of the solves and, above 64 matrices, the interleaved values.
workspace_bytes(p::KernelCholeskyPlan, N::Integer) =
    p.map_bytes + sizeof(Float64) * N * (p.nnz_factor + p.n + (N > 64 && p.nnz_input <= INTERLEAVED_INPUT_MAX_NNZ[] ? p.nnz_input : 0))

# Whether a call whose blocks take `G` members each reads the values interleaved, and the
# interleaved values of the matrices, allocated at the first call that takes them. A large
# matrix reads each of its values once per factorization, among many products for each: its
# values are read where they are (the copy of 256 augmented KKT matrices of 9241 buses would
# take 1.8 GB for less than 1% of the time of a factorization).
const INTERLEAVED_INPUT_MAX_NNZ = Ref(300_000)
takes_interleaved(w::KernelCholeskyWorkspace, G) = INTERLEAVED_INPUT[] && G > 1 && length(w.info) > 64 && w.plan.nnz_input <= INTERLEAVED_INPUT_MAX_NNZ[]
function interleaved_values!(w::KernelCholeskyWorkspace)
    size(w.ainter[], 1) > 0 || (w.ainter[] = CuMatrix{Float64}(undef, length(w.info), w.plan.nnz_input))
    return w.ainter[]
end

_upload_tail(::Nothing) = nothing
_upload_tail(t) = InterleavedTail(
    t.K, t.M, CuArray(t.cols), CuArray(t.q), CuArray(t.d), CuArray(t.src),
    CuArray(t.xptr), CuArray(t.xpairs), CuArray(t.rptr), CuArray(t.rpairs), t.xdot, t.rdot,
    Int(t.qbase), CuArray(t.tprow), CuArray(t.tc0), CuArray(t.tc1),
)

# Lanes per dot product for each level: split long products across up to
# 32/G lanes of one warp, but only when the level leaves slots idle.
function _interleaved_team(width, dot, slots, maxteam)
    ts = 1
    while 2ts <= maxteam && 2ts * width <= slots && dot >= 8ts
        ts *= 2
    end
    return Int32(ts)
end
# The solves of one member per block (G = 1) may give a row of a level of few rows several warps
# of the block (`INTERLEAVED_BLOCK_TEAMS`), whose sums meet in shared memory
# (`_block_team_sum`): a level of the chains of single columns near the root, whose row of
# hundreds of entries one warp takes in rounds of dependent loads, then takes one or two.
const INTERLEAVED_BLOCK_TEAMS = Ref(true)
_solve_maxteam(G, slots) = G == 1 && INTERLEAVED_BLOCK_TEAMS[] ? slots : 32 ÷ G
function _interleaved_teams(w::KernelCholeskyWorkspace, G, threads)
    block = G == 1 && INTERLEAVED_BLOCK_TEAMS[]
    return get!(w.teams, (G, threads, block)) do
        slots = threads ÷ G;st = w.level_stats
        Tuple(CuArray(Int32[_interleaved_team(st[2i - 1][l], st[2i][l], slots, i == 1 ? 32 ÷ G : _solve_maxteam(G, slots)) for l in 1:w.depth]) for i in 1:3)
    end
end

# Largest team of a reference configuration (kind 1 factor, 2 forward, 3 backward).
function _max_team(w::KernelCholeskyWorkspace, G, T, kind)
    slots = T ÷ G;maxteam = kind == 1 ? 32 ÷ G : _solve_maxteam(G, slots);st = w.level_stats
    return maximum(l -> _interleaved_team(st[2kind - 1][l], st[2kind][l], slots, maxteam), 1:w.depth; init = Int32(1))
end

# The sum of a team of more than 32 lanes (G = 1, consecutive slots): the sum of each warp,
# then those of the warps of the team, by its first lane. Every thread of the block calls it.
@inline function _block_team_sum(v, ts, slot, red)
    v = _team_sum(v, Int32(32), Int32(1))
    warp = (slot - Int32(1)) >> Int32(5)
    ((slot - Int32(1)) & Int32(31)) == 0 && (@inbounds red[warp + Int32(1)] = v)
    sync_threads()
    if ((slot - Int32(1)) & (ts - Int32(1))) == 0
        @inbounds for i in Int32(1):((ts >> Int32(5)) - Int32(1))
            v += red[warp + i + Int32(1)]
        end
    end
    return v
end

# Launch with geometry g when every reference team still fits in one warp's
# lanes of a case and in the block's slots.
function _geometry(w, g, Gr, Tr, kinds)
    g == (0, 0) && return Gr, Tr
    G, T = g
    ok = 1 <= G <= MAX_GROUP && 32 % G == 0 && T % 32 == 0 && T <= 1024 &&
        all(k -> (m = _max_team(w, Gr, Tr, k); m * G <= 32 && T ÷ G >= m), kinds)
    return ok ? (G, T) : (Gr, Tr)
end

@inline function _interleaved_case(columns, ncolumns, G)
    t = threadIdx().x - Int32(1)
    sub = t % G + Int32(1)
    slot = t ÷ G + Int32(1)
    slots = blockDim().x ÷ G
    index = (blockIdx().x - Int32(1)) * G + sub
    s = index <= ncolumns ? (columns === nothing ? index : @inbounds(Int32(columns[index]))) : Int32(0)
    return s, sub, slot, slots
end

@inline _lo(x::UInt64) = (x % UInt32) % Int32
@inline _hi(x::UInt64) = ((x >> 32) % UInt32) % Int32

# Σ X[s,left]*Y[s,right] over pairs[k0:ts:k1-1], four independent partial sums.
# The loop is software pipelined: the next four pairs load while the current
# values are in flight, and the remainder loads all its operands before its
# products. Products and summation order do not depend on the pipelining; P,
# when given, holds the first four pairs (_first4) loaded by the caller.
@inline function _interleaved_dot(X, Y, s, pairs, k0, k1, ts, sy = s, P = nothing)
    a = 0.0;b = 0.0;c = 0.0;d = 0.0
    k = k0;step = Int32(4) * ts
    @inbounds if k + Int32(3) * ts < k1
        p0, p1, p2, p3 = P === nothing ? (pairs[k], pairs[k + ts], pairs[k + Int32(2) * ts], pairs[k + Int32(3) * ts]) : P
        while true
            x0 = X[s, _lo(p0)];y0 = Y[sy, _hi(p0)];x1 = X[s, _lo(p1)];y1 = Y[sy, _hi(p1)]
            x2 = X[s, _lo(p2)];y2 = Y[sy, _hi(p2)];x3 = X[s, _lo(p3)];y3 = Y[sy, _hi(p3)]
            k += step
            more = k + Int32(3) * ts < k1
            if more
                p0 = pairs[k];p1 = pairs[k + ts];p2 = pairs[k + Int32(2) * ts];p3 = pairs[k + Int32(3) * ts]
            end
            a = muladd(x0, y0, a);b = muladd(x1, y1, b);c = muladd(x2, y2, c);d = muladd(x3, y3, d)
            more || break
        end
        r0, r1, r2 = _first3(pairs, k, k1, ts)
    else
        r0, r1, r2 = P === nothing ? _first3(pairs, k, k1, ts) : (P[1], P[2], P[3])
    end
    @inbounds if k < k1
        x0 = X[s, _lo(r0)];y0 = Y[sy, _hi(r0)]
        x1 = k + ts < k1 ? X[s, _lo(r1)] : 0.0;y1 = k + ts < k1 ? Y[sy, _hi(r1)] : 0.0
        x2 = k + Int32(2) * ts < k1 ? X[s, _lo(r2)] : 0.0;y2 = k + Int32(2) * ts < k1 ? Y[sy, _hi(r2)] : 0.0
        a = muladd(x0, y0, a)
        k + ts < k1 && (a = muladd(x1, y1, a))
        k + Int32(2) * ts < k1 && (a = muladd(x2, y2, a))
    end
    return (a + b) + (c + d)
end
# As `_interleaved_dot` with the first four pairs `P` and the values of X of these pairs `XV`
# loaded by the caller (the forward substitution loads them one level ahead): the same products
# in the same order.
@inline function _interleaved_dot_xv(X, Y, s, pairs, k0, k1, ts, sy, P, XV)
    a = 0.0;b = 0.0;c = 0.0;d = 0.0
    k = k0;step = Int32(4) * ts
    @inbounds if k + Int32(3) * ts < k1
        p0, p1, p2, p3 = P
        x0, x1, x2, x3 = XV
        first = true
        while true
            if !first
                x0 = X[s, _lo(p0)];x1 = X[s, _lo(p1)];x2 = X[s, _lo(p2)];x3 = X[s, _lo(p3)]
            end
            y0 = Y[sy, _hi(p0)];y1 = Y[sy, _hi(p1)];y2 = Y[sy, _hi(p2)];y3 = Y[sy, _hi(p3)]
            k += step
            more = k + Int32(3) * ts < k1
            if more
                p0 = pairs[k];p1 = pairs[k + ts];p2 = pairs[k + Int32(2) * ts];p3 = pairs[k + Int32(3) * ts]
            end
            a = muladd(x0, y0, a);b = muladd(x1, y1, b);c = muladd(x2, y2, c);d = muladd(x3, y3, d)
            first = false
            more || break
        end
        r0, r1, r2 = _first3(pairs, k, k1, ts)
        if k < k1
            x0 = X[s, _lo(r0)];y0 = Y[sy, _hi(r0)]
            x1 = k + ts < k1 ? X[s, _lo(r1)] : 0.0;y1 = k + ts < k1 ? Y[sy, _hi(r1)] : 0.0
            x2 = k + Int32(2) * ts < k1 ? X[s, _lo(r2)] : 0.0;y2 = k + Int32(2) * ts < k1 ? Y[sy, _hi(r2)] : 0.0
            a = muladd(x0, y0, a)
            k + ts < k1 && (a = muladd(x1, y1, a))
            k + Int32(2) * ts < k1 && (a = muladd(x2, y2, a))
        end
    elseif k < k1
        r0, r1, r2 = P[1], P[2], P[3]
        x0, x1, x2 = XV[1], XV[2], XV[3]
        y0 = Y[sy, _hi(r0)]
        y1 = k + ts < k1 ? Y[sy, _hi(r1)] : 0.0
        y2 = k + Int32(2) * ts < k1 ? Y[sy, _hi(r2)] : 0.0
        a = muladd(x0, y0, a)
        k + ts < k1 && (a = muladd(x1, y1, a))
        k + Int32(2) * ts < k1 && (a = muladd(x2, y2, a))
    end
    return (a + b) + (c + d)
end
# The values of X of the first four pairs `P` that a lane reads from k0 (zero past the end).
@inline _first4_x(X, s, P, k0, k1, ts) = @inbounds (
    k0 < k1 ? X[s, _lo(P[1])] : 0.0, k0 + ts < k1 ? X[s, _lo(P[2])] : 0.0,
    k0 + Int32(2) * ts < k1 ? X[s, _lo(P[3])] : 0.0, k0 + Int32(3) * ts < k1 ? X[s, _lo(P[4])] : 0.0,
)

# Remainder of a strided read: fewer than four entries are left from k.
@inline function _first3(v, k, k1, ts)
    z = zero(eltype(v))
    return @inbounds (k < k1 ? v[k] : z, k + ts < k1 ? v[k + ts] : z, k + Int32(2) * ts < k1 ? v[k + Int32(2) * ts] : z)
end
# The first four entries a lane reads from v[k0:ts:k1-1] (zero past the end).
@inline function _first4(v, k0, k1, ts)
    z = zero(eltype(v))
    return @inbounds (
        k0 < k1 ? v[k0] : z, k0 + ts < k1 ? v[k0 + ts] : z,
        k0 + Int32(2) * ts < k1 ? v[k0 + Int32(2) * ts] : z, k0 + Int32(3) * ts < k1 ? v[k0 + Int32(3) * ts] : z,
    )
end
@inline function _first4_factor(F, s, q0, q1, ts)
    return @inbounds (
        q0 < q1 ? F[s, q0] : 0.0, q0 + ts < q1 ? F[s, q0 + ts] : 0.0,
        q0 + Int32(2) * ts < q1 ? F[s, q0 + Int32(2) * ts] : 0.0, q0 + Int32(3) * ts < q1 ? F[s, q0 + Int32(3) * ts] : 0.0,
    )
end

# Σ F[s,q]*W[s,rows[q]] over q in q0:ts:q1-1, pipelined like _interleaved_dot;
# R and V, when given, hold the first four rows and factor values.
@inline function _interleaved_column_dot(F, W, s, rows, q0, q1, ts, sw = s, R = nothing, V = nothing)
    a = 0.0;b = 0.0;c = 0.0;d = 0.0
    q = q0;step = Int32(4) * ts
    @inbounds if q + Int32(3) * ts < q1
        r0, r1, r2, r3 = R === nothing ? (rows[q], rows[q + ts], rows[q + Int32(2) * ts], rows[q + Int32(3) * ts]) : R
        f0, f1, f2, f3 = V === nothing ? (F[s, q], F[s, q + ts], F[s, q + Int32(2) * ts], F[s, q + Int32(3) * ts]) : V
        while true
            w0 = W[sw, r0];w1 = W[sw, r1];w2 = W[sw, r2];w3 = W[sw, r3]
            q += step
            more = q + Int32(3) * ts < q1
            g0 = f0;g1 = f1;g2 = f2;g3 = f3
            if more
                r0 = rows[q];r1 = rows[q + ts];r2 = rows[q + Int32(2) * ts];r3 = rows[q + Int32(3) * ts]
                f0 = F[s, q];f1 = F[s, q + ts];f2 = F[s, q + Int32(2) * ts];f3 = F[s, q + Int32(3) * ts]
            end
            a = muladd(g0, w0, a);b = muladd(g1, w1, b);c = muladd(g2, w2, c);d = muladd(g3, w3, d)
            more || break
        end
        t0, t1, t2 = _first3(rows, q, q1, ts)
        e0 = q < q1 ? F[s, q] : 0.0;e1 = q + ts < q1 ? F[s, q + ts] : 0.0;e2 = q + Int32(2) * ts < q1 ? F[s, q + Int32(2) * ts] : 0.0
    else
        t0, t1, t2 = R === nothing ? _first3(rows, q, q1, ts) : (R[1], R[2], R[3])
        e0, e1, e2 = V === nothing ? (
                q < q1 ? F[s, q] : 0.0, q + ts < q1 ? F[s, q + ts] : 0.0,
                q + Int32(2) * ts < q1 ? F[s, q + Int32(2) * ts] : 0.0,
            ) : (V[1], V[2], V[3])
    end
    @inbounds if q < q1
        w0 = W[sw, t0];w1 = q + ts < q1 ? W[sw, t1] : 0.0;w2 = q + Int32(2) * ts < q1 ? W[sw, t2] : 0.0
        a = muladd(e0, w0, a)
        q + ts < q1 && (a = muladd(e1, w1, a))
        q + Int32(2) * ts < q1 && (a = muladd(e2, w2, a))
    end
    return (a + b) + (c + d)
end

# Team members are lanes sub, sub+G, ... of one warp; the leader gets the sum.
@inline function _team_sum(v, ts, G)
    off = ts >> Int32(1)
    while off > Int32(0)
        v += shfl_down_sync(0xffffffff, v, off * G)
        off >>= Int32(1)
    end
    return v
end

# info: 0 factored, -1 inactive (identity), typemax invalid slack pair,
# other positive values a failed pivot. Failed cases keep computing on their
# own columns only, so healthy cases in the same block are unaffected.
# True when no case of this block still needs factor levels (flags are
# shared and read after a barrier, so every thread takes the same branch).
@inline function _block_dead(flag, G, columns, ncolumns, active)
    base = (blockIdx().x - Int32(1)) * G
    @inbounds for g in Int32(1):G
        index = base + g
        index <= ncolumns || continue
        s = columns === nothing ? index : Int32(columns[index])
        active[s] && flag[g] == 0 && return false
    end
    return true
end
@inline _aval(A, src, s, ::Val{false}) = @inbounds A[src, s]
@inline _aval(A, src, s, ::Val{true}) = @inbounds A[s, src]

function _interleaved_factor!(
        F, info, A, active, valid, source, diag, dp, pairs, ep, team, depth, ncolumns, columns, G,
        tail::Val{usetail}, K, M, tq, td, tsrc, txptr, txpairs, tts, atrans::Val
    ) where {usetail}
    s, sub, slot, slots = _interleaved_case(columns, ncolumns, G)
    A = CUDA.Const(A);source = CUDA.Const(source);diag = CUDA.Const(diag)
    dp = CUDA.Const(dp);pairs = CUDA.Const(pairs);ep = CUDA.Const(ep);team = CUDA.Const(team)
    flag = CuStaticSharedArray(Int32, MAX_GROUP)
    slot == 1 && (@inbounds flag[sub] = Int32(0))
    sync_threads()
    live = s > 0 && @inbounds(active[s])
    if live && valid !== nothing
        @inbounds for j in slot:slots:size(valid, 1)
            valid[j, s] || (flag[sub] = Int32(1))
        end
    end
    sync_threads()
    @inbounds if s > 0 && slot == 1
        info[s] = !active[s] ? Int32(-1) : flag[sub] != 0 ? typemax(Int32) : Int32(0)
    end
    live = live && @inbounds(flag[sub]) == 0
    for level in Int32(1):(depth - K)
        lo, hi, ts, per, member, tid = _walk_level(ep, team, slots, slot, level)
        for r in Int32(0):(hi - lo + Int32(1) > per ? cld(hi - lo + Int32(1), per) - Int32(1) : Int32(0))
            q = lo + tid + r * per
            here = live && q <= hi
            _warp_busy(here) || continue
            part = here ? _interleaved_dot(F, F, s, pairs, @inbounds(dp[q]) + member, @inbounds(dp[q + Int32(1)]), ts) : 0.0
            ts > Int32(1) && (part = _team_sum(part, ts, G))
            @inbounds if here && member == 0
                src = source[q]
                v = (src == 0 ? 0.0 : _aval(A, src, s, atrans)) - part
                if diag[q] == q
                    if !(isfinite(v) && v > 0)
                        CUDA.atomic_max!(pointer(info, s), Int32(1))
                        flag[sub] = Int32(2)
                        v = 1.0
                    end
                    v = sqrt(v)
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
        # A rejected factor is never used: stop its remaining levels, and the
        # whole block once every case in it is rejected or inactive.
        live = live && @inbounds(flag[sub]) == 0
        _block_dead(flag, G, columns, ncolumns, active) && break
    end
    usetail && _interleaved_factor_tail!(F, info, A, s, sub, slot, slots, live, G, K, M, tq, td, tsrc, txptr, txpairs, tts, atrans)
    return nothing
end

# Tiled transpose of the requested columns: D[s,e] = S[e,s].
function _interleave_input!(D, S, m, ncolumns, columns)
    tile = CuStaticSharedArray(Float64, (32, 33))
    tx = threadIdx().x;ty = threadIdx().y
    e0 = (blockIdx().x - Int32(1)) * Int32(32);c0 = (blockIdx().y - Int32(1)) * Int32(32)
    @inbounds for j in ty:Int32(8):Int32(32)
        e = e0 + tx;c = c0 + j
        if e <= m && c <= ncolumns
            tile[tx, j] = S[e, columns === nothing ? c : columns[c]]
        end
    end
    sync_threads()
    @inbounds for j in ty:Int32(8):Int32(32)
        c = c0 + tx;e = e0 + j
        if e <= m && c <= ncolumns
            D[columns === nothing ? c : columns[c], e] = tile[j, tx]
        end
    end
    return nothing
end

# Dense Cholesky of the trailing block in shared memory (G × K(K+1)/2).
@inline function _interleaved_factor_tail!(
        F, info, A, s, sub, slot, slots, live, G, K, M, tq, td, tsrc, txptr, txpairs, ts,
        atrans::Val
    )
    tri = (K * (K + Int32(1))) ÷ Int32(2)
    D = CuDynamicSharedArray(Float64, (tri, G))
    @inbounds for x in slot:slots:tri
        D[x, sub] = 0.0
    end
    sync_threads()
    per = slots ÷ ts;member = (slot - Int32(1)) % ts;tid = (slot - Int32(1)) ÷ ts
    for r in Int32(0):(cld(M, per) - Int32(1))
        m = Int32(1) + tid + r * per
        here = live && m <= M
        part = here ? _interleaved_dot(F, F, s, txpairs, @inbounds(txptr[m]) + member, @inbounds(txptr[m + Int32(1)]), ts) : 0.0
        ts > Int32(1) && (part = _team_sum(part, ts, G))
        @inbounds if here && member == 0
            src = tsrc[m]
            D[td[m], sub] = (src == 0 ? 0.0 : _aval(A, src, s, atrans)) - part
        end
    end
    sync_threads()
    for c in Int32(1):K
        cc = packed_index(c, c, K)
        @inbounds if live && slot == 1
            v = D[cc, sub]
            if !(isfinite(v) && v > 0)
                CUDA.atomic_max!(pointer(info, s), Int32(1));v = 1.0
            end
            D[cc, sub] = sqrt(v)
        end
        sync_threads()
        if live
            @inbounds inv_d = 1 / D[cc, sub]
            @inbounds for r in (c + slot):slots:K
                D[packed_index(r, c, K), sub] *= inv_d
            end
        end
        sync_threads()
        if live
            # Balanced over the (row, column) square of the trailing block.
            w = K - c
            @inbounds for t in (slot - Int32(1)):slots:(w * w - Int32(1))
                r = c + Int32(1) + t ÷ w;c2 = c + Int32(1) + t % w
                if c2 <= r
                    x = packed_index(r, c2, K);D[x, sub] = muladd(-D[packed_index(r, c, K), sub], D[packed_index(c2, c, K), sub], D[x, sub])
                end
            end
        end
        sync_threads()
    end
    if live
        @inbounds for m in slot:slots:M
            F[s, tq[m]] = D[td[m], sub]
        end
    end
    return nothing
end

# With `shared`, each block keeps its cases' solution vectors in shared memory
# (G × n doubles); otherwise they live in the global interleaved workspace.
function _interleaved_solve!(
        X, W, F, info, B, permutation, lp, lc, colstart, colcount, rows, rowptr, rowpairs, walk,
        fteam, bteam, n, depth, ncolumns, columns, G, ::Val{shared}, tail::Val{usetail}, K, M, tcols, tq, td,
        trptr, trpairs, tts
    ) where {shared, usetail}
    s, sub, slot, slots = _interleaved_case(columns, ncolumns, G)
    B = CUDA.Const(B);permutation = CUDA.Const(permutation);lp = CUDA.Const(lp);lc = CUDA.Const(lc)
    colstart = CUDA.Const(colstart);colcount = CUDA.Const(colcount);rows = CUDA.Const(rows)
    rowptr = CUDA.Const(rowptr);rowpairs = CUDA.Const(rowpairs);walk = CUDA.Const(walk)
    # a matrix whose last factorization failed has no solution: its column is left as it is
    live = s > 0 && @inbounds(info[s]) == 0
    tailargs = (tail, K, M, tcols, tq, td, trptr, trpairs, tts, sub)
    if shared
        _interleaved_solve_body!(
            X, CuDynamicSharedArray(Float64, (G, n)), sub, F, s, live, B, permutation, lp, lc,
            colstart, colcount, rows, rowptr, rowpairs, walk, fteam, bteam, n, depth, slot, slots, G, tailargs
        )
    else
        _interleaved_solve_body!(
            X, W, s, F, s, live, B, permutation, lp, lc,
            colstart, colcount, rows, rowptr, rowpairs, walk, fteam, bteam, n, depth, slot, slots, G, tailargs
        )
    end
    return nothing
end

# Level geometry of level d: position range, team size, row slots per round,
# this thread's lane in its team and its team index. Team sizes are powers of
# two, so shifts replace the integer divisions (which cost tens of instructions
# per level on every warp, busy or not).
@inline function _walk_level(lp, team, slots, slot, d)
    lo = @inbounds lp[d];hi = @inbounds(lp[d + Int32(1)]) - Int32(1)
    ts = @inbounds team[d];e = trailing_zeros(ts) % Int32
    return lo, hi, ts, slots >> e, (slot - Int32(1)) & (ts - Int32(1)), (slot - Int32(1)) >> e
end
# True when some lane of this warp has a row; a warp without one skips the
# level's products and team sums (team members never span warps).
@inline _warp_busy(here) = CUDA.vote_any_sync(0xffffffff, here)
# The level walks are latency bound: every level waits for the previous one.
# Each thread therefore loads the structure of its first row in the next level
# (and that row's first pairs) while it works on the current level, so after a
# barrier only the loads that depend on the previous level remain. The products
# and their order are those of _interleaved_dot / _interleaved_column_dot.
# A signed factor stores s_j*l_jj on its diagonal (signed.jl): the forward sweep
# divides by l_jj, the backward sweep starts from s_j*y_j. For a Cholesky factor (s_j = 1)
# both forms are the plain divisions, with the same results bit for bit.
@inline _signof(d) = ifelse(signbit(d), -1.0, 1.0)
@inline function _interleaved_solve_body!(
        X, W, w, F, s, live, B, permutation, lp, lc, colstart, colcount, rows,
        rowptr, rowpairs, walk, fteam, bteam, n, depth, slot, slots, G,
        (tail, K, M, tcols, tq, td, trptr, trpairs, tts, sub)::Tuple{Val{usetail}, Vararg}, sf = s
    ) where {usetail}
    # usetail :forward / :backward run one sweep over the sparse levels only; the
    # dense trailing block in global memory is solved in between (kernel_dense_tail.jl).
    dend = usetail === :backward ? Int32(0) : depth - K
    _forward_run!(W, w, F, sf, s, live, B, lp, walk, rowpairs, fteam, slots, slot, G, Int32(1), dend)
    usetail === :forward && return nothing
    if usetail === true
        _interleaved_solve_tail!(W, w, F, s, sub, live, B, permutation, slot, slots, G, K, M, tcols, tq, td, trptr, trpairs, tts)
    elseif usetail === :chain
        _interleaved_solve_chain!(
            W, w, F, sf, s, live, B, permutation, slot, slots, G, K, tcols, colstart, colcount, rows,
            trptr, trpairs, tts
        )
    elseif usetail === :chainshared
        # (M, tq, td: the position before the chain, the rows of its entries, its columns)
        _interleaved_solve_chain_shared!(W, w, F, s, live, B, permutation, slot, slots, K, tcols, trptr, trpairs, tts, M, tq, td)
    end
    _backward_run!(W, w, F, sf, live, lp, walk, rows, bteam, slots, slot, G, Int32(1), depth - K)
    if live
        @inbounds for i in slot:slots:n
            X[permutation[i], s] = W[w, i]
        end
    end
    return nothing
end

# The forward substitution of the levels d0:d1 by the threads of one block, a barrier of the
# block after each level: row j of a level is W[w, j] = (B[p_j, s] - Σ F W) / |F_jj|, over the
# entries of row j left of the diagonal.
@inline function _forward_run!(W, w, F, sf, s, live, B, lp, walk, rowpairs, fteam, slots, slot, G, d0, d1)
    lo = Int32(1);hi = Int32(0);ts = Int32(1);per = slots;member = Int32(0);tid = Int32(0)
    here = false;j = Int32(1);k0 = Int32(1);k1 = Int32(1);pm = Int32(1);q = Int32(1)
    P = (UInt64(0), UInt64(0), UInt64(0), UInt64(0))
    XV = (0.0, 0.0, 0.0, 0.0);bv = 0.0;dv = 1.0
    red = CuStaticSharedArray(Float64, 32)
    if d1 >= d0
        lo, hi, ts, per, member, tid = _walk_level(lp, fteam, slots, slot, d0)
        c = lo + tid;here = live && c <= hi
        @inbounds if here
            j = walk[1, c];k0 = walk[2, c] + member;k1 = walk[3, c];pm = walk[4, c];q = walk[5, c]
        end
        P = _first4(rowpairs, k0, k1, ts)
        XV = _first4_x(F, sf, P, k0, k1, ts)
        bv = here ? @inbounds(B[pm, s]) : 0.0
        dv = here ? @inbounds(F[sf, q]) : 1.0
    end
    for d in d0:d1
        # the next level's first row: its structure, its pairs, its right-hand side and
        # pivot, which no level writes (and below, the factor values of its first pairs)
        lo2 = Int32(1);hi2 = Int32(0);ts2 = Int32(1);per2 = slots;member2 = Int32(0);tid2 = Int32(0)
        here2 = false;j2 = Int32(1);k02 = Int32(1);k12 = Int32(1);pm2 = Int32(1);q2 = Int32(1)
        if d < d1
            lo2, hi2, ts2, per2, member2, tid2 = _walk_level(lp, fteam, slots, slot, d + Int32(1))
            c2 = lo2 + tid2;here2 = live && c2 <= hi2
            @inbounds if here2
                j2 = walk[1, c2];k02 = walk[2, c2] + member2;k12 = walk[3, c2];pm2 = walk[4, c2];q2 = walk[5, c2]
            end
        end
        P2 = _first4(rowpairs, k02, k12, ts2)
        bv2 = here2 ? @inbounds(B[pm2, s]) : 0.0
        dv2 = here2 ? @inbounds(F[sf, q2]) : 1.0
        if ts > Int32(32)
            # a team of several warps: the level has at most one round of rows
            part = here ? _interleaved_dot_xv(F, W, sf, rowpairs, k0, k1, ts, w, P, XV) : 0.0
            part = _block_team_sum(part, ts, slot, red)
            @inbounds if here && member == 0
                W[w, j] = (bv - part) / abs(dv)
            end
        elseif _warp_busy(here)
            part = here ? _interleaved_dot_xv(F, W, sf, rowpairs, k0, k1, ts, w, P, XV) : 0.0
            ts > Int32(1) && (part = _team_sum(part, ts, G))
            @inbounds if here && member == 0
                W[w, j] = (bv - part) / abs(dv)
            end
        end
        XV2 = _first4_x(F, sf, P2, k02, k12, ts2)
        nr = hi - lo + Int32(1)
        nr > per && for r in Int32(1):(cld(nr, per) - Int32(1))
            c = lo + tid + r * per
            h = live && c <= hi
            _warp_busy(h) || continue
            jr = h ? @inbounds(walk[1, c]) : Int32(1)
            part = h ? _interleaved_dot(F, W, sf, rowpairs, @inbounds(walk[2, c]) + member, @inbounds(walk[3, c]), ts, w) : 0.0
            ts > Int32(1) && (part = _team_sum(part, ts, G))
            @inbounds if h && member == 0
                W[w, jr] = (B[walk[4, c], s] - part) / abs(F[sf, walk[5, c]])
            end
        end
        P, XV, bv, dv = P2, XV2, bv2, dv2
        lo, hi, ts, per, member, tid = lo2, hi2, ts2, per2, member2, tid2
        here, j, k0, k1, pm, q = here2, j2, k02, k12, pm2, q2
        sync_threads()
    end
    return nothing
end

# The backward substitution of the levels d1:-1:d0 by the threads of one block, a barrier of
# the block after each level: a row reads its own forward value, its factor column and the
# solution entries of later rows; only the last depend on the previous level.
@inline function _backward_run!(W, w, F, sf, live, lp, walk, rows, bteam, slots, slot, G, d0, d1)
    lo = Int32(1);hi = Int32(0);ts = Int32(1);per = slots;member = Int32(0);tid = Int32(0)
    here = false;j = Int32(1);q = Int32(1);q0 = Int32(1);q1 = Int32(1);wj = 0.0;dv = 1.0
    R = (Int32(1), Int32(1), Int32(1), Int32(1));V = (0.0, 0.0, 0.0, 0.0)
    red = CuStaticSharedArray(Float64, 32)
    if d1 >= d0
        lo, hi, ts, per, member, tid = _walk_level(lp, bteam, slots, slot, d1)
        c = lo + tid;here = live && c <= hi
        @inbounds if here
            j = walk[1, c];q = walk[5, c];q0 = q + Int32(1) + member;q1 = q + walk[6, c]
            wj = W[w, j];dv = F[sf, q]
        end
        R = _first4(rows, q0, q1, ts);V = _first4_factor(F, sf, q0, q1, ts)
    end
    for d in d1:Int32(-1):d0
        lo2 = Int32(1);hi2 = Int32(0);ts2 = Int32(1);per2 = slots;member2 = Int32(0);tid2 = Int32(0)
        here2 = false;j2 = Int32(1);q2 = Int32(1);q02 = Int32(1);q12 = Int32(1)
        if d > d0
            lo2, hi2, ts2, per2, member2, tid2 = _walk_level(lp, bteam, slots, slot, d - Int32(1))
            c2 = lo2 + tid2;here2 = live && c2 <= hi2
            @inbounds if here2
                j2 = walk[1, c2];q2 = walk[5, c2];q02 = q2 + Int32(1) + member2;q12 = q2 + walk[6, c2]
            end
        end
        if ts > Int32(32)
            part = here ? _interleaved_column_dot(F, W, sf, rows, q0, q1, ts, w, R, V) : 0.0
            part = _block_team_sum(part, ts, slot, red)
            @inbounds if here && member == 0
                W[w, j] = (wj * _signof(dv) - part) / abs(dv)
            end
        elseif _warp_busy(here)
            part = here ? _interleaved_column_dot(F, W, sf, rows, q0, q1, ts, w, R, V) : 0.0
            ts > Int32(1) && (part = _team_sum(part, ts, G))
            @inbounds if here && member == 0
                W[w, j] = (wj * _signof(dv) - part) / abs(dv)
            end
        end
        nr = hi - lo + Int32(1)
        nr > per && for r in Int32(1):(cld(nr, per) - Int32(1))
            c = lo + tid + r * per
            h = live && c <= hi
            _warp_busy(h) || continue
            jr = h ? @inbounds(walk[1, c]) : Int32(1)
            qr = h ? @inbounds(walk[5, c]) : Int32(1)
            part = h ? _interleaved_column_dot(F, W, sf, rows, qr + Int32(1) + member, qr + @inbounds(walk[6, c]), ts, w) : 0.0
            ts > Int32(1) && (part = _team_sum(part, ts, G))
            @inbounds if h && member == 0
                dr = F[sf, qr]
                W[w, jr] = (W[w, jr] * _signof(dr) - part) / abs(dr)
            end
        end
        # rows of the next level are not written by this one
        wj2 = here2 ? @inbounds(W[w, j2]) : 0.0
        dv2 = here2 ? @inbounds(F[sf, q2]) : 1.0
        R = _first4(rows, q02, q12, ts2);V = _first4_factor(F, sf, q02, q12, ts2)
        lo, hi, ts, per, member, tid = lo2, hi2, ts2, per2, member2, tid2
        here, j, q, q0, q1, wj, dv = here2, j2, q2, q02, q12, wj2, dv2
        sync_threads()
    end
    return nothing
end

# Forward and backward substitution with the dense trailing block in shared
# memory; the tail rows' updates from earlier columns form one parallel pass.
@inline function _interleaved_solve_tail!(
        W, w, F, s, sub, live, B, permutation, slot, slots, G, K, M, tcols, tq, td,
        trptr, trpairs, ts
    )
    tri = (K * (K + Int32(1))) ÷ Int32(2)
    D = CuDynamicSharedArray(Float64, (tri, G))
    y = CuDynamicSharedArray(Float64, (K, G), 8 * tri * G)
    @inbounds for x in slot:slots:tri
        D[x, sub] = 0.0
    end
    sync_threads()
    if live
        @inbounds for m in slot:slots:M
            D[td[m], sub] = F[s, tq[m]]
        end
    end
    per = slots ÷ ts;member = (slot - Int32(1)) % ts;tid = (slot - Int32(1)) ÷ ts
    for r in Int32(0):(cld(K, per) - Int32(1))
        a = Int32(1) + tid + r * per
        here = live && a <= K
        j = here ? @inbounds(tcols[a]) : Int32(1)
        part = here ? _interleaved_dot(F, W, s, trpairs, @inbounds(trptr[a]) + member, @inbounds(trptr[a + Int32(1)]), ts, w) : 0.0
        ts > Int32(1) && (part = _team_sum(part, ts, G))
        @inbounds if here && member == 0
            y[a, sub] = B[permutation[j], s] - part
        end
    end
    sync_threads()
    for c in Int32(1):K
        @inbounds if live && slot == 1
            y[c, sub] /= abs(D[packed_index(c, c, K), sub])
        end
        sync_threads()
        if live
            @inbounds x = y[c, sub]
            @inbounds for r in (c + slot):slots:K
                y[r, sub] = muladd(-D[packed_index(r, c, K), sub], x, y[r, sub])
            end
        end
        sync_threads()
    end
    # the signs of the pivots of a signed factor (1 for a Cholesky factor) between the sweeps
    if live
        @inbounds for c in slot:slots:K
            y[c, sub] *= _signof(D[packed_index(c, c, K), sub])
        end
    end
    sync_threads()
    for c in K:Int32(-1):Int32(1)
        @inbounds if live && slot == 1
            y[c, sub] /= abs(D[packed_index(c, c, K), sub])
        end
        sync_threads()
        if live
            @inbounds x = y[c, sub]
            @inbounds for r in slot:slots:(c - Int32(1))
                y[r, sub] = muladd(-D[packed_index(c, r, K), sub], x, y[r, sub])
            end
        end
        sync_threads()
    end
    if live
        @inbounds for a in slot:slots:K
            W[w, tcols[a]] = y[a, sub]
        end
    end
    sync_threads()
    return nothing
end

# Trailing chain whose dense block does not fit shared memory: after one
# parallel pass of the chain rows' updates from earlier columns, warp 0 walks
# the chain column by column (scatter forward, lane-split dot backward) with
# warp-level synchronization only; each case uses its 32/G lanes of warp 0.
@inline function _interleaved_solve_chain!(
        W, w, F, sf, s, live, B, permutation, slot, slots, G, K, tcols, colstart,
        colcount, rows, trptr, trpairs, ts
    )
    per = slots ÷ ts;member = (slot - Int32(1)) % ts;tid = (slot - Int32(1)) ÷ ts
    for r in Int32(0):(cld(K, per) - Int32(1))
        a = Int32(1) + tid + r * per
        here = live && a <= K
        j = here ? @inbounds(tcols[a]) : Int32(1)
        part = here ? _interleaved_dot(F, W, sf, trpairs, @inbounds(trptr[a]) + member, @inbounds(trptr[a + Int32(1)]), ts, w) : 0.0
        ts > Int32(1) && (part = _team_sum(part, ts, G))
        @inbounds if here && member == 0
            W[w, j] = B[permutation[j], s] - part
        end
    end
    sync_threads()
    L = Int32(32) ÷ G
    if slot <= L
        lane = slot - Int32(1)
        # Every update of one column touches a different row, and each lane's
        # backward sum keeps its order, so the loads are issued four entries
        # at a time without changing any result.
        for a in Int32(1):K
            j = @inbounds tcols[a];q0 = @inbounds colstart[j];q1 = q0 + @inbounds(colcount[j])
            @inbounds if live && lane == 0
                W[w, j] /= abs(F[sf, q0])
            end
            sync_warp()
            if live
                @inbounds x = W[w, j]
                q = q0 + Int32(1) + lane
                @inbounds while q + Int32(3) * L < q1
                    r0 = rows[q];r1 = rows[q + L];r2 = rows[q + Int32(2) * L];r3 = rows[q + Int32(3) * L]
                    f0 = F[sf, q];f1 = F[sf, q + L];f2 = F[sf, q + Int32(2) * L];f3 = F[sf, q + Int32(3) * L]
                    w0 = W[w, r0];w1 = W[w, r1];w2 = W[w, r2];w3 = W[w, r3]
                    W[w, r0] = muladd(-f0, x, w0);W[w, r1] = muladd(-f1, x, w1)
                    W[w, r2] = muladd(-f2, x, w2);W[w, r3] = muladd(-f3, x, w3)
                    q += Int32(4) * L
                end
                @inbounds while q < q1
                    W[w, rows[q]] = muladd(-F[sf, q], x, W[w, rows[q]]);q += L
                end
            end
            sync_warp()
        end
        for a in K:Int32(-1):Int32(1)
            j = @inbounds tcols[a];q0 = @inbounds colstart[j];q1 = q0 + @inbounds(colcount[j])
            part = 0.0
            if live
                q = q0 + Int32(1) + lane
                @inbounds while q + Int32(3) * L < q1
                    r0 = rows[q];r1 = rows[q + L];r2 = rows[q + Int32(2) * L];r3 = rows[q + Int32(3) * L]
                    f0 = F[sf, q];f1 = F[sf, q + L];f2 = F[sf, q + Int32(2) * L];f3 = F[sf, q + Int32(3) * L]
                    w0 = W[w, r0];w1 = W[w, r1];w2 = W[w, r2];w3 = W[w, r3]
                    part = muladd(f0, w0, part);part = muladd(f1, w1, part)
                    part = muladd(f2, w2, part);part = muladd(f3, w3, part)
                    q += Int32(4) * L
                end
                @inbounds while q < q1
                    part = muladd(F[sf, q], W[w, rows[q]], part);q += L
                end
            end
            part = _team_sum(part, L, G)
            @inbounds if live && lane == 0
                d = F[sf, q0]
                W[w, j] = (W[w, j] * _signof(d) - part) / abs(d)
            end
            sync_warp()
        end
    end
    sync_threads()
    return nothing
end
const INTERLEAVED_CHAIN_SOLVE = Ref(true)

# The walk of the trailing chain of one member per block (G = 1) with the values of the chain in
# shared memory (`ys`, by position in the chain), as `_interleaved_solve_chain!` walks it: the
# same operations in the same order, so the same results, bit for bit. The loads of the entries
# of a column do not depend on the walk: those of the next column (its diagonal and the first
# four entries of each lane) are issued before the current column is walked, those of the
# column after it (its positions) one column earlier, so that a column waits on shared memory.
const INTERLEAVED_CHAIN_SHARED = Ref(true)
_chain_shared(t::InterleavedTail) = INTERLEAVED_CHAIN_SHARED[] && 8 * t.K <= INTERLEAVED_SHARED_BYTES
@inline function _chain_first4(F, s, tprow, qbase, q, q1)
    L = Int32(32)
    return @inbounds (
        (
            q < q1 ? tprow[q - qbase] : Int32(1), q + L < q1 ? tprow[q + L - qbase] : Int32(1),
            q + Int32(2) * L < q1 ? tprow[q + Int32(2) * L - qbase] : Int32(1), q + Int32(3) * L < q1 ? tprow[q + Int32(3) * L - qbase] : Int32(1),
        ),
        (q < q1 ? F[s, q] : 0.0, q + L < q1 ? F[s, q + L] : 0.0, q + Int32(2) * L < q1 ? F[s, q + Int32(2) * L] : 0.0, q + Int32(3) * L < q1 ? F[s, q + Int32(3) * L] : 0.0),
    )
end
@inline function _interleaved_solve_chain_shared!(
        W, w, F, s, live, B, permutation, slot, slots, K, tcols, trptr, trpairs, ts, qbase, tprow, (tc0, tc1)
    )
    ys = CuDynamicSharedArray(Float64, K)
    L = Int32(32)
    per = slots ÷ ts;member = (slot - Int32(1)) % ts;tid = (slot - Int32(1)) ÷ ts
    for r in Int32(0):(cld(K, per) - Int32(1))
        a = Int32(1) + tid + r * per
        here = live && a <= K
        j = here ? @inbounds(tcols[a]) : Int32(1)
        part = here ? _interleaved_dot(F, W, s, trpairs, @inbounds(trptr[a]) + member, @inbounds(trptr[a + Int32(1)]), ts, w) : 0.0
        ts > Int32(1) && (part = _team_sum(part, ts, Int32(1)))
        @inbounds if here && member == 0
            ys[a] = B[permutation[j], s] - part
        end
    end
    sync_threads()
    if slot <= L
        lane = slot - Int32(1)
        # forward: column a divides its value by its pivot and scatters it to the rows below it
        q0 = @inbounds tc0[1];q1 = @inbounds tc1[1]
        d = live ? @inbounds(F[s, q0]) : 1.0
        P, V = _chain_first4(F, s, tprow, qbase, q0 + Int32(1) + lane, q1)
        q0n = K > 1 ? @inbounds(tc0[2]) : Int32(1);q1n = K > 1 ? @inbounds(tc1[2]) : Int32(1)
        for a in Int32(1):K
            more = a < K
            dn = more && live ? @inbounds(F[s, q0n]) : 1.0
            Pn, Vn = _chain_first4(F, s, tprow, qbase, more ? q0n + Int32(1) + lane : Int32(1), more ? q1n : Int32(1))
            q0nn = a + Int32(1) < K ? @inbounds(tc0[a + Int32(2)]) : Int32(1);q1nn = a + Int32(1) < K ? @inbounds(tc1[a + Int32(2)]) : Int32(1)
            if live
                @inbounds x = ys[a] / abs(d)
                sync_warp()
                lane == 0 && (@inbounds ys[a] = x)
                q = q0 + Int32(1) + lane
                @inbounds begin
                    q < q1 && (ys[P[1]] = muladd(-V[1], x, ys[P[1]]))
                    q + L < q1 && (ys[P[2]] = muladd(-V[2], x, ys[P[2]]))
                    q + Int32(2) * L < q1 && (ys[P[3]] = muladd(-V[3], x, ys[P[3]]))
                    q + Int32(3) * L < q1 && (ys[P[4]] = muladd(-V[4], x, ys[P[4]]))
                end
                q += Int32(4) * L
                @inbounds while q < q1
                    p = tprow[q - qbase]
                    ys[p] = muladd(-F[s, q], x, ys[p]);q += L
                end
            end
            sync_warp()
            q0, q1, d, P, V = q0n, q1n, dn, Pn, Vn
            q0n, q1n = q0nn, q1nn
        end
        # backward: column a, from its value, its pivot and the values of the rows below it
        q0 = @inbounds tc0[K];q1 = @inbounds tc1[K]
        d = live ? @inbounds(F[s, q0]) : 1.0
        P, V = _chain_first4(F, s, tprow, qbase, q0 + Int32(1) + lane, q1)
        q0n = K > 1 ? @inbounds(tc0[K - Int32(1)]) : Int32(1);q1n = K > 1 ? @inbounds(tc1[K - Int32(1)]) : Int32(1)
        for a in K:Int32(-1):Int32(1)
            more = a > 1
            dn = more && live ? @inbounds(F[s, q0n]) : 1.0
            Pn, Vn = _chain_first4(F, s, tprow, qbase, more ? q0n + Int32(1) + lane : Int32(1), more ? q1n : Int32(1))
            q0nn = a > 2 ? @inbounds(tc0[a - Int32(2)]) : Int32(1);q1nn = a > 2 ? @inbounds(tc1[a - Int32(2)]) : Int32(1)
            part = 0.0
            if live
                q = q0 + Int32(1) + lane
                @inbounds begin
                    q < q1 && (part = muladd(V[1], ys[P[1]], part))
                    q + L < q1 && (part = muladd(V[2], ys[P[2]], part))
                    q + Int32(2) * L < q1 && (part = muladd(V[3], ys[P[3]], part))
                    q + Int32(3) * L < q1 && (part = muladd(V[4], ys[P[4]], part))
                end
                q += Int32(4) * L
                @inbounds while q < q1
                    part = muladd(F[s, q], ys[tprow[q - qbase]], part);q += L
                end
            end
            part = _team_sum(part, L, Int32(1))
            @inbounds if live && lane == 0
                ys[a] = (ys[a] * _signof(d) - part) / abs(d)
            end
            sync_warp()
            q0, q1, d, P, V = q0n, q1n, dn, Pn, Vn
            q0n, q1n = q0nn, q1nn
        end
    end
    sync_threads()
    if live
        @inbounds for a in slot:slots:K
            W[w, tcols[a]] = ys[a]
        end
    end
    sync_threads()
    return nothing
end
# Measured on GV100: faster up to 256 cases (1.1-1.7x on chains of 57-312
# columns), slower from ~500 cases, where 4-8 cases share warp 0 and the other
# warps of each block idle during the walk.
const INTERLEAVED_CHAIN_SOLVE_MAX = Ref(256)

# Launch the kernel `f`. Its registers bound the threads of a block: `thread_limit` is what
# the compiled kernel takes.
@inline launch(f::F, args::Vararg{Any, N}; threads, blocks, shmem = 0) where {F, N} =
    @cuda threads = threads blocks = blocks shmem = shmem f(args...)
thread_limit(kernel) = Int(CUDA.attributes(kernel.fun)[CUDA.FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK])

"""
    factor!(w::KernelCholeskyWorkspace, A::CuMatrix{Float64}, columns, ncolumns)

Factorize the matrices `columns[1:ncolumns]` (every matrix, in order, if `columns` is
`nothing`) whose values are the columns of `A` (the nonzeros of the pattern of the plan), each
in thread blocks of its own group of matrices: `w.info` of a matrix is 0 if it is factorized
and positive if it is not positive definite, which leaves the factors of the other matrices as
they are computed. The factors of the matrices that are not in the call are not touched. With a
signed plan the factorization is the signed one (`_factor_signed!`, signed.jl): `w.info` of a
matrix is positive only if a pivot is not finite, and `w.negative` counts its negative pivots.
"""
function factor!(w::KernelCholeskyWorkspace, A::CuMatrix{Float64}, columns, ncolumns)
    is_signed(w) && return _factor_signed!(w, A, columns, ncolumns)
    _shared_factor_eligible(w, ncolumns) && return _factor_shared!(w, A, columns, ncolumns)
    G, T = _interleaved_factor_config(ncolumns)
    SPLIT_WALK_CHOLESKY[] && _factor_split_walk!(w, A, columns, ncolumns, _factor_group(w, ncolumns, G)) && return nothing
    _split_factor_eligible(w, ncolumns) && _factor_split!(w, A, columns, ncolumns) && return nothing
    team = _interleaved_teams(w, G, T)[1]
    t = w.tail
    if INTERLEAVED_TAIL[] && t !== nothing && ncolumns <= 64 && 8G * (t.K * (t.K + 1) ÷ 2) <= INTERLEAVED_SHARED_BYTES
        # The tail phase raises register use above the 1024-thread limit.
        T = min(T, 512)
        team = _interleaved_teams(w, G, T)[1]
        tts = _interleaved_team(t.M, t.xdot, T ÷ G, 32 ÷ G)
        launch(
            _interleaved_factor!, w.factors, w.info, A, w.active, nothing, w.source, w.diagonal, w.dotptr, w.pairs,
            w.entryptr, team, Int32(w.depth), Int32(ncolumns), columns, Int32(G),
            Val(true), Int32(t.K), Int32(t.M), t.q, t.d, t.src, t.xptr, t.xpairs, tts, Val(false);
            threads = T, blocks = cld(ncolumns, G), shmem = 8G * (t.K * (t.K + 1) ÷ 2),
        )
        return nothing
    end
    g = INTERLEAVED_FACTOR_GEOMETRY[]
    if g == (0, 0) && w.multiprocessors >= 128
        # Large GPUs (H100/H200: 132 SMs) keep ~128 blocks resident instead of the
        # ~64 the reference configuration targets; teams stay the reference ones.
        g = (_pow2_group(ncolumns, 128), T)
    end
    Gr, Tr = G, T
    G, T = _geometry(w, g, G, T, (1,))
    interleaved = takes_interleaved(w, G)
    args = (
        w.factors, w.info, interleaved ? interleaved_values!(w) : A, w.active, nothing, w.source, w.diagonal, w.dotptr, w.pairs,
        w.entryptr, team, Int32(w.depth), Int32(ncolumns), columns, Int32(G),
        Val(false), Int32(0), Int32(0), nothing, nothing, nothing, nothing, nothing, Int32(1), Val(interleaved),
    )
    kernel = @cuda launch = false _interleaved_factor!(args...)
    limit = thread_limit(kernel)
    if T > limit
        # the registers of the compiled kernel do not allow the threads of the reference: the
        # teams of the reference where they fit the smaller blocks, those of the blocks otherwise
        T = 32 * prevpow(2, limit ÷ 32)
        if _max_team(w, Gr, Tr, 1) > T ÷ G
            team = _interleaved_teams(w, G, T)[1]
            args = Base.setindex(args, team, 11)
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
# Measured on GV100 (G>1 only): 16-24% faster factor kernels at 256-500 cases.
const INTERLEAVED_INPUT = Ref(true)

# The members of a block of the one-block factorization of `ncolumns` members, whose reference
# group is `G` (that of `_interleaved_factor_config`).
function _factor_group(w::KernelCholeskyWorkspace, ncolumns, G)
    g = INTERLEAVED_FACTOR_GEOMETRY[]
    g == (0, 0) && w.multiprocessors >= 128 && return _pow2_group(ncolumns, 128)
    return g == (0, 0) ? G : g[1]
end

"""
    solve!(w::KernelCholeskyWorkspace, X::CuMatrix{Float64}, B::CuMatrix{Float64}, columns, ncolumns)

Solve the systems of the matrices `columns[1:ncolumns]` (every matrix, in order, if `columns`
is `nothing`) with their factors: column `s` of `B` is the right-hand side of matrix `s`, and
column `s` of `X` its solution. `X` may be `B`: a block reads the right-hand sides of its
matrices before it writes their solutions. The columns of the matrices that are not in the
call, and of those whose last factorization failed, are not touched.
"""
function solve!(w::KernelCholeskyWorkspace, X::CuMatrix{Float64}, B::CuMatrix{Float64}, columns, ncolumns)
    n = w.plan.n
    G, T = _interleaved_solve_config(ncolumns, n, w.multiprocessors)
    _solve_split_walk!(w, X, B, columns, ncolumns, G) && return X
    teams = _interleaved_teams(w, G, T)
    # Signed factors (signed.jl) take the trailing chain as Cholesky factors do, with the signs
    # of their pivots, where INTERLEAVED_SIGNED_TAIL allows it.
    t = is_signed(w) && !INTERLEAVED_SIGNED_TAIL[] ? nothing : w.tail
    usetail = INTERLEAVED_TAIL[] && t !== nothing && ncolumns <= INTERLEAVED_TAIL_SOLVE_MAX[] && _tail_bytes(t, G) <= INTERLEAVED_SHARED_BYTES
    bytes = 8 * G * n
    shared = !usetail && INTERLEAVED_SHARED_SOLVE[] && ncolumns >= 16 && bytes <= _shared_solve_limit(w, ncolumns, G)
    if usetail
        tts = _interleaved_team(t.K, t.rdot, T ÷ G, 32 ÷ G)
        launch(
            _interleaved_solve!, X, w.work, w.factors, w.info, B, w.permutation, w.levelptr, w.levelcol, w.colstart, w.colcount,
            w.rows, w.rowptr, w.rowpairs, w.walk, teams[2], teams[3], Int32(n), Int32(w.depth), Int32(ncolumns), columns,
            Int32(G), Val(false), Val(true), Int32(t.K), Int32(t.M), t.cols, t.q, t.d, t.rptr, t.rpairs, tts;
            threads = T, blocks = cld(ncolumns, G), shmem = _tail_bytes(t, G),
        )
    elseif INTERLEAVED_CHAIN_SOLVE[] && t !== nothing && ncolumns <= INTERLEAVED_CHAIN_SOLVE_MAX[]
        tts = _interleaved_team(t.K, t.rdot, T ÷ G, 32 ÷ G)
        if G == 1 && !shared && _chain_shared(t)
            # the values of the chain in shared memory, the vectors in global memory
            _launch_shared(
                _interleaved_solve!, X, w.work, w.factors, w.info, B, w.permutation, w.levelptr, w.levelcol, w.colstart, w.colcount,
                w.rows, w.rowptr, w.rowpairs, w.walk, teams[2], teams[3], Int32(n), Int32(w.depth), Int32(ncolumns), columns,
                Int32(G), Val(false), Val(:chainshared), Int32(t.K), Int32(t.qbase), t.cols, t.tprow, (t.tc0, t.tc1), t.rptr, t.rpairs, tts;
                threads = T, blocks = cld(ncolumns, G), shmem = 8 * t.K,
            )
        else
            _launch_shared(
                _interleaved_solve!, X, w.work, w.factors, w.info, B, w.permutation, w.levelptr, w.levelcol, w.colstart, w.colcount,
                w.rows, w.rowptr, w.rowpairs, w.walk, teams[2], teams[3], Int32(n), Int32(w.depth), Int32(ncolumns), columns,
                Int32(G), Val(shared), Val(:chain), Int32(t.K), Int32(t.M), t.cols, nothing, nothing, t.rptr, t.rpairs, tts;
                threads = T, blocks = cld(ncolumns, G), shmem = (shared ? bytes : 0),
            )
        end
    else
        G, T = _geometry(w, INTERLEAVED_SOLVE_GEOMETRY[], G, T, (2, 3))
        bytes = 8 * G * n
        shared = INTERLEAVED_SHARED_SOLVE[] && ncolumns >= 16 && bytes <= _shared_solve_limit(w, ncolumns, G)
        _launch_shared(
            _interleaved_solve!, X, w.work, w.factors, w.info, B, w.permutation, w.levelptr, w.levelcol, w.colstart, w.colcount,
            w.rows, w.rowptr, w.rowpairs, w.walk, teams[2], teams[3], Int32(n), Int32(w.depth), Int32(ncolumns), columns,
            Int32(G), Val(shared), Val(false), Int32(0), Int32(0), nothing, nothing, nothing, nothing, nothing, Int32(1);
            threads = T, blocks = cld(ncolumns, G), shmem = (shared ? bytes : 0),
        )
    end
    return X
end
