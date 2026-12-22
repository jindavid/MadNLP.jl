# The factorization of a few matrices with the whole factor of each in shared memory: where
# the nnz(L) doubles of a factor fit the shared memory a block of the device may take, one
# block factorizes one matrix, and every read of an entry of the factor in the schedule of the
# levels is a read of shared memory. The positions, the products and the result of each matrix
# are those of the interleaved kernels (interleaved.jl); the factor is copied to `F[s, :]`,
# which the solves read. Ported from the prototype BatchMadNLP (`kernel_shared_factor.jl`),
# where a solve that staged the factor in shared memory at every call measured slower.
const SHARED_FACTOR = Ref(true)
const SHARED_FACTOR_MAX_CASES = Ref(80)
const SHARED_FACTOR_THREADS = Ref(512)

_shared_factor_bytes(w::KernelCholeskyWorkspace) = 8 * size(w.factors, 2)
function _shared_factor_eligible(w, ncolumns)
    return SHARED_FACTOR[] && 1 <= ncolumns <= SHARED_FACTOR_MAX_CASES[] && _shared_factor_bytes(w) <= w.shared_optin
end

# A kernel takes more than 48 KiB of shared memory once it is allowed to.
function _launch_shared(f, args...; threads, blocks, shmem)
    kernel = @cuda launch = false f(args...)
    if shmem > 48 * 1024
        attributes = CUDA.attributes(kernel.fun)
        attributes[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] < shmem &&
            (attributes[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = shmem)
    end
    return kernel(args...; threads, blocks, shmem)
end

function _shared_factor!(F, info, A, active, valid, source, diag, dp, pairs, ep, team, depth, ncolumns, columns, nnz)
    b = blockIdx().x
    s = b <= ncolumns ? (columns === nothing ? Int32(b) : @inbounds(Int32(columns[b]))) : Int32(0)
    slot = threadIdx().x;slots = blockDim().x
    A = CUDA.Const(A);source = CUDA.Const(source);diag = CUDA.Const(diag)
    dp = CUDA.Const(dp);pairs = CUDA.Const(pairs);ep = CUDA.Const(ep);team = CUDA.Const(team)
    L = CuDynamicSharedArray(Float64, (1, nnz))
    flag = CuStaticSharedArray(Int32, 1)
    slot == 1 && (@inbounds flag[1] = Int32(0))
    sync_threads()
    live = s > 0 && @inbounds(active[s])
    if live && valid !== nothing
        @inbounds for j in slot:slots:size(valid, 1)
            valid[j, s] || (flag[1] = Int32(1))
        end
    end
    sync_threads()
    @inbounds if s > 0 && slot == 1
        info[s] = !active[s] ? Int32(-1) : flag[1] != 0 ? typemax(Int32) : Int32(0)
    end
    live = live && @inbounds(flag[1]) == 0
    for level in Int32(1):depth
        lo = @inbounds ep[level];hi = @inbounds(ep[level + 1]) - Int32(1)
        ts = @inbounds team[level];per = slots ÷ ts
        member = (slot - Int32(1)) % ts;tid = (slot - Int32(1)) ÷ ts
        for r in Int32(0):(cld(hi - lo + Int32(1), per) - Int32(1))
            q = lo + tid + r * per
            here = live && q <= hi
            part = here ? _interleaved_dot(L, L, Int32(1), pairs, @inbounds(dp[q]) + member, @inbounds(dp[q + Int32(1)]), ts) : 0.0
            ts > Int32(1) && (part = _team_sum(part, ts, Int32(1)))
            @inbounds if here && member == 0
                src = source[q]
                v = (src == 0 ? 0.0 : A[src, s]) - part
                if diag[q] == q
                    if !(isfinite(v) && v > 0)
                        CUDA.atomic_max!(pointer(info, s), Int32(1))
                        flag[1] = Int32(2)
                        v = 1.0
                    end
                    v = sqrt(v)
                end
                L[1, q] = v
            end
        end
        sync_threads()
        if live
            @inbounds for q in (lo + slot - Int32(1)):slots:hi
                d = diag[q]
                d == q || (L[1, q] /= L[1, d])
            end
        end
        sync_threads()
        # A rejected factor is never used: skip its remaining levels.
        @inbounds(flag[1]) == 0 || break
    end
    if live
        @inbounds for q in slot:slots:nnz
            F[s, q] = L[1, q]
        end
    end
    return nothing
end

function _factor_shared!(w::KernelCholeskyWorkspace, A, columns, ncolumns)
    T = SHARED_FACTOR_THREADS[]
    team = _interleaved_teams(w, 1, T)[1]
    nnz = size(w.factors, 2)
    _launch_shared(
        _shared_factor!, w.factors, w.info, A, w.active, nothing, w.source, w.diagonal, w.dotptr,
        w.pairs, w.entryptr, team, Int32(w.depth), Int32(ncolumns), columns, Int32(nnz);
        threads = T, blocks = ncolumns, shmem = _shared_factor_bytes(w)
    )
    return nothing
end
