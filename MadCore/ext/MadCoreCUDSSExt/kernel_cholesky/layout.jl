# The layout of the factors of the kernel Cholesky, on the host, once for a plan: the entries
# of the factor in the order of the levels of their columns, so that the factor of member `s` is
# `F[s, q]`, `q` the position of an entry in that order. The members that share a thread block
# then read and write adjacent words for one entry, and every thread of a block runs the same
# sparse schedule. Ported from the prototype BatchMadNLP (`kernel_interleaved.jl`).

# The trailing chain of levels of one column: every row of a column of the chain is in the
# chain, so that the chain is one dense block of order `K`.
const TAIL_MIN = 8

# Entry (r, c), r >= c, of the lower triangle of order K, packed by columns.
@inline packed_index(r, c, K) = (c - Int32(1)) * K - ((c - Int32(1)) * (c - Int32(2))) ÷ Int32(2) + (r - c + Int32(1))

function tail_layout(p::KernelCholeskyPlan, position, column_of, depth)
    lp = p.levelptr
    K = 0
    for l in depth:-1:1
        lp[l + 1] - lp[l] == 1 || break
        K += 1
    end
    K >= TAIL_MIN || return nothing
    cols = Int32[p.levelcol[lp[l]] for l in (depth - K + 1):depth]
    tp = zeros(Int32, p.n)
    for (a, j) in enumerate(cols)
        tp[j] = a
    end
    q = Int32[]
    d = Int32[]
    src = Int32[]
    xptr = Int32[1]
    xpairs = UInt64[]
    for (a, j) in enumerate(cols), e in p.colptr[j]:(p.colptr[j + 1] - 1)
        r = tp[p.rowval[e]]
        r >= a || error("a row of the trailing chain of the kernel Cholesky is outside of the chain")
        push!(q, position[e])
        push!(d, packed_index(Int32(r), Int32(a), Int32(K)))
        push!(src, p.source[e])
        for k in p.dotptr[e]:(p.dotptr[e + 1] - 1)
            tp[column_of[p.left[k]]] == 0 &&
                push!(xpairs, UInt64(position[p.left[k]]) | (UInt64(position[p.right[k]]) << 32))
        end
        push!(xptr, length(xpairs) + 1)
    end
    rptr = Int32[1]
    rpairs = UInt64[]
    for j in cols
        for t in p.forwardptr[j]:(p.forwardptr[j + 1] - 1)
            k = p.forwardcol[t]
            tp[k] == 0 && push!(rpairs, UInt64(position[p.forwardpos[t]]) | (UInt64(k) << 32))
        end
        push!(rptr, length(rpairs) + 1)
    end
    xdot = maximum(diff(xptr))
    rdot = maximum(diff(rptr))
    # for the walk of the chain with its values in shared memory: the positions of each column
    # of the chain (contiguous, the last of the order of the levels) and the position in the
    # chain of the row of each of their entries
    tc0 = Int32[position[p.colptr[j]] for j in cols]
    tc1 = Int32[tc0[a] + (p.colptr[cols[a] + 1] - p.colptr[cols[a]]) for a in 1:K]
    all(a -> tc0[a + 1] == tc1[a], 1:(K - 1)) || error("the columns of the trailing chain of the kernel Cholesky are not contiguous")
    qbase = tc0[1] - Int32(1)
    tprow = zeros(Int32, tc1[K] - 1 - qbase)
    for j in cols, e in p.colptr[j]:(p.colptr[j + 1] - 1)
        tprow[position[e] - qbase] = tp[p.rowval[e]]
    end
    return (;
        K, M = length(q), cols, q, d, src, xptr, xpairs = isempty(xpairs) ? UInt64[0] : xpairs, rptr,
        rpairs = isempty(rpairs) ? UInt64[0] : rpairs, xdot, rdot, qbase, tprow, tc0, tc1,
    )
end

function interleaved_layout(p::KernelCholeskyPlan)
    n = p.n
    cp = p.colptr
    depth = length(p.levelptr) - 1
    nnz = p.nnz_factor
    entryptr = Vector{Int32}(undef, depth + 1)
    entryptr[1] = 1
    order = Vector{Int32}(undef, nnz)
    position = similar(order)
    colstart = Vector{Int32}(undef, n)
    colcount = similar(colstart)
    at = 1
    for level in 1:depth
        for c in p.levelptr[level]:(p.levelptr[level + 1] - 1)
            j = p.levelcol[c]
            colstart[j] = at
            colcount[j] = cp[j + 1] - cp[j]
            for e in cp[j]:(cp[j + 1] - 1)
                order[at] = e
                position[e] = at
                at += 1
            end
        end
        entryptr[level + 1] = at
    end
    @assert at == nnz + 1
    column_of = Vector{Int32}(undef, nnz)
    for j in 1:n, e in cp[j]:(cp[j + 1] - 1)
        column_of[e] = j
    end
    source = [p.source[e] for e in order]
    diagonal = [position[cp[column_of[e]]] for e in order]
    rows = [p.rowval[e] for e in order]
    dotptr = Vector{Int32}(undef, nnz + 1)
    dotptr[1] = 1
    pairs = Vector{UInt64}(undef, length(p.left))
    # for the signed factorization: the position of the diagonal entry of the column of each
    # product, whose sign the product takes
    pdiag = Vector{Int32}(undef, p.signed ? length(p.left) : 0)
    at = 1
    for (q, e) in enumerate(order)
        for k in p.dotptr[e]:(p.dotptr[e + 1] - 1)
            pairs[at] = UInt64(position[p.left[k]]) | (UInt64(position[p.right[k]]) << 32)
            p.signed && (pdiag[at] = position[cp[column_of[p.left[k]]]])
            at += 1
        end
        dotptr[q + 1] = at
    end
    rowptr = Vector{Int32}(undef, n + 1)
    rowptr[1] = 1
    rowpairs = Vector{UInt64}(undef, length(p.forwardpos))
    at = 1
    for i in 1:n
        for t in p.forwardptr[i]:(p.forwardptr[i + 1] - 1)
            rowpairs[at] = UInt64(position[p.forwardpos[t]]) | (UInt64(p.forwardcol[t]) << 32)
            at += 1
        end
        rowptr[i + 1] = at
    end
    # the width of each level and its longest product, for the factorization, the forward and
    # the backward substitution
    fw = Int32[entryptr[l + 1] - entryptr[l] for l in 1:depth]
    fd = Int32[maximum(dotptr[q + 1] - dotptr[q] for q in entryptr[l]:(entryptr[l + 1] - 1)) for l in 1:depth]
    lv = [p.levelcol[p.levelptr[l]:(p.levelptr[l + 1] - 1)] for l in 1:depth]
    sw = Int32[length(c) for c in lv]
    rd = Int32[maximum(rowptr[j + 1] - rowptr[j] for j in c) for c in lv]
    cd = Int32[maximum(colcount[j] - 1 for j in c) for c in lv]
    # the work of each level: the products of its entries, the entries of its rows left of the
    # diagonal and of its columns below it (the split walks spread wide levels, split_walk.jl)
    work = (
        Int[dotptr[entryptr[l + 1]] - dotptr[entryptr[l]] for l in 1:depth],
        Int[sum(j -> rowptr[j + 1] - rowptr[j], c) for c in lv],
        Int[sum(j -> colcount[j] - 1, c) for c in lv],
    )
    tail = tail_layout(p, position, column_of, depth)
    # position c in the order of the levels -> (row j, rowptr[j], rowptr[j + 1], permutation[j],
    # colstart[j], colcount[j]): one load per field in the walks of the solves
    walk = zeros(Int32, 8, n)
    for c in 1:n
        j = p.levelcol[c]
        walk[1, c] = j
        walk[2, c] = rowptr[j]
        walk[3, c] = rowptr[j + 1]
        walk[4, c] = p.permutation[j]
        walk[5, c] = colstart[j]
        walk[6, c] = colcount[j]
    end
    return (;
        entryptr, source, diagonal, dotptr, pairs, pdiag, colstart, colcount, rows, rowptr, rowpairs, walk, depth,
        stats = (fw, fd, sw, rd, sw, cd), work, tail,
    )
end

# The layout depends only on the plan: that of the most recent plan is kept, as the plan is, so
# that a batch linear solver built again for one pattern only uploads it. Read only.
const LAYOUT_CACHE = Ref{Any}(nothing)
const LAYOUT_CACHE_LOCK = ReentrantLock()
function cached_layout(p::KernelCholeskyPlan)
    return lock(LAYOUT_CACHE_LOCK) do
        c = LAYOUT_CACHE[]
        c !== nothing && c.plan === p && return c.layout
        layout = interleaved_layout(p)
        LAYOUT_CACHE[] = (; plan = p, layout)
        return layout
    end
end
