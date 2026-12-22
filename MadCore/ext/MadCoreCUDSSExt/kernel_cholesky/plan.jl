# The symbolic analysis of the kernel Cholesky, on the host, once for one sparsity pattern: a
# fill-reducing order and the pattern of the factor (CHOLMOD), the levels of the columns of the
# factor (a column depends on the columns of the entries of its row), and, for each entry of
# the factor, the products that its value subtracts. Nothing of the origin of the matrix is
# assumed. Ported from the prototype BatchMadNLP (`src/kernel_cholesky.jl`).

"""
    KernelCholeskyPlan

The symbolic Cholesky factorization `P A Pᵀ = L Lᵀ` of the matrices of one sparsity pattern:
`permutation` (row `i` of the factorized matrix is row `permutation[i]` of `A`), the pattern of
`L` by columns (`colptr`, `rowval`, the diagonal entry first), for each entry of `L` the nonzero
of `A` that it starts from (`source`, 0 for fill) and the pairs of entries of `L` whose products
it subtracts (`dotptr`, `left`, `right`), the columns by level (`levelptr`, `levelcol`), and
the entries of each row of `L` left of the diagonal (`forwardptr`, `forwardpos`, `forwardcol`).
A `signed` plan is that of the signed factorization `P A Pᵀ = L S Lᵀ`, `S` a diagonal of signs,
of symmetric indefinite matrices (signed.jl): the same maps, for a layout whose products also
carry the diagonal entry of their column.
"""
struct KernelCholeskyPlan
    signed::Bool
    n::Int
    nnz_input::Int
    nnz_factor::Int
    permutation::Vector{Int32}
    colptr::Vector{Int32}
    rowval::Vector{Int32}
    source::Vector{Int32}
    dotptr::Vector{Int32}
    left::Vector{Int32}
    right::Vector{Int32}
    levelptr::Vector{Int32}
    levelcol::Vector{Int32}
    forwardptr::Vector{Int32}
    forwardpos::Vector{Int32}
    forwardcol::Vector{Int32}
    map_bytes::Int
end

# The product lists of the entries of the factor: entry (i, j) subtracts L[i, c] L[j, c] over the
# columns c < j of both rows, in increasing c; the diagonal entry of row i the squares of the
# entries of its row. The lists are counted, then allocated, then filled; row markers replace the
# merge of two sorted lists. `fp`, `fi`, `fc` are the rows of the factor left of the diagonal.
function kernel_cholesky_products(n, cp, fp, fi, fc, max_products)
    dotptr = zeros(Int32, Int(cp[end]))
    stamp = zeros(Int32, n)
    position = similar(stamp)
    @inbounds for i in 1:n
        tag = Int32(i)
        for t in fp[i]:(fp[i + 1] - 1)
            stamp[fc[t]] = tag
        end
        dotptr[cp[i] + 1] = fp[i + 1] - fp[i]
        for t in fp[i]:(fp[i + 1] - 1)
            j = fc[t]
            entry = fi[t]
            count = Int32(0)
            for r in fp[j]:(fp[j + 1] - 1)
                count += stamp[fc[r]] == tag
            end
            dotptr[entry + 1] = count
        end
    end
    # the counts become the offsets of the lists, if they fit the limit of the maps
    total = sum(Int, dotptr)
    total <= max_products || return total
    dotptr[1] = 1
    @inbounds for entry in 1:(length(dotptr) - 1)
        dotptr[entry + 1] += dotptr[entry]
    end
    left = Vector{Int32}(undef, total)
    right = similar(left)
    # filled row by row, each entry in its own list
    fill!(stamp, 0)
    @inbounds for i in 1:n
        tag = Int32(i)
        for t in fp[i]:(fp[i + 1] - 1)
            column = fc[t]
            stamp[column] = tag
            position[column] = fi[t]
        end
        at = Int(dotptr[cp[i]])
        for r in fp[i]:(fp[i + 1] - 1)
            left[at] = fi[r]
            right[at] = fi[r]
            at += 1
        end
        @assert at == dotptr[cp[i] + 1]
        for t in fp[i]:(fp[i + 1] - 1)
            j = fc[t]
            entry = fi[t]
            at = Int(dotptr[entry])
            for r in fp[j]:(fp[j + 1] - 1)
                column = fc[r]
                if stamp[column] == tag
                    left[at] = position[column]
                    right[at] = fi[r]
                    at += 1
                end
            end
            @assert at == dotptr[entry + 1]
        end
    end
    return dotptr, left, right
end

# The plan depends only on the sparsity pattern, the order and the limit of its maps, and its
# product lists take time to build (about 1 s for the condensed matrix of a network of 4661
# buses). The most recent plan is kept: the batch linear solvers built again for one pattern
# (solve after solve of a batch of one model) share it. A plan is never modified.
const PLAN_CACHE = Ref{Any}(nothing)
const PLAN_CACHE_LOCK = ReentrantLock()

"""
    kernel_cholesky_plan(n, rowptr, colval; max_map_bytes, ordering = :cholmod, signed = false, n_primal = n, pairing = false, pair_priority = nothing)

The [`KernelCholeskyPlan`](@ref) of the symmetric matrices of order `n` whose upper triangle
by rows (the same arrays as the lower triangle by columns) has the pattern `rowptr`, `colval`,
with every diagonal entry. `ordering` is `:cholmod`, the fill-reducing order CHOLMOD chooses
(AMD, or nested dissection where it gives less fill), or a permutation: the pivot order, row
`i` of the factorized matrix being row `ordering[i]` of the matrix. An `ArgumentError` is
thrown if the maps of the plan take more than `max_map_bytes`.

`signed` plans the signed factorization of indefinite matrices (its maps take 4 bytes more per
product). For the matrices of a saddle-point system whose first `n_primal` rows are the primal
block, `pairing` orders each row of the dual block right after a row of the primal block that
it is matched with, so that its pivot is not zero by structure (see `paired_ordering`);
`pair_priority`, one number per primal row, says which partners are tried first (lower first,
`typemax(Int32)` never).
"""
function kernel_cholesky_plan(
        n::Integer, rowptr::AbstractVector{<:Integer}, colval::AbstractVector{<:Integer};
        max_map_bytes::Integer, ordering = :cholmod, signed::Bool = false, n_primal::Integer = n, pairing::Bool = false, pair_priority = nothing,
    )
    return lock(PLAN_CACHE_LOCK) do
        c = PLAN_CACHE[]
        if c !== nothing && c.n == n && c.max_map_bytes == max_map_bytes && c.ordering == ordering && c.signed == signed &&
                c.pairing == pairing && (!pairing || (c.n_primal == n_primal && c.pair_priority == pair_priority)) &&
                c.rowptr == rowptr && c.colval == colval
            return c.plan
        end
        plan = build_kernel_cholesky_plan(Int(n), rowptr, colval, Int(max_map_bytes), ordering, signed, Int(n_primal), pairing, pair_priority)
        PLAN_CACHE[] = (;
            n = Int(n), max_map_bytes = Int(max_map_bytes), ordering = ordering isa Symbol ? ordering : copy(ordering),
            signed, n_primal = Int(n_primal), pairing, pair_priority = pair_priority === nothing ? nothing : copy(pair_priority),
            rowptr = copy(rowptr), colval = copy(colval), plan,
        )
        return plan
    end
end

"Empty the cache of the last symbolic analysis of the kernel Cholesky, and of its layout."
function clear_plan_cache!()
    lock(() -> (PLAN_CACHE[] = nothing), PLAN_CACHE_LOCK)
    lock(() -> (LAYOUT_CACHE[] = nothing), LAYOUT_CACHE_LOCK)
    return
end

"""
    KernelsDoNotFit(msg)

The kernels cannot take a batch: the maps of the symbolic analysis of its sparsity pattern take
more than `kernel_map_limit`, or the factors of its members do not fit the memory of the device.
"""
struct KernelsDoNotFit <: Exception
    msg::String
end
Base.showerror(io::IO, e::KernelsDoNotFit) = print(io, "KernelsDoNotFit: ", e.msg)

map_limit_error(needed, limit) = KernelsDoNotFit(
    "the maps of the kernel Cholesky of this sparsity pattern take $(Base.format_bytes(needed)), more than " *
        "kernel_map_limit = $(Base.format_bytes(limit))",
)

# The pairing of the rows of the dual block of a saddle-point pattern (rows 1:np the primal
# block, the others the dual block): a maximum matching of the dual rows to distinct primal
# neighbors, by augmenting paths, the partners of lower priority and of lower degree tried
# first (`priority[p]`, `typemax(Int32)` for a primal row that is no partner). A matched dual
# row that is eliminated right after its partner has a pivot that is not zero by structure
# (the compressed graph of MA57). `mate[p]` is the dual row matched to the primal row `p`,
# `mate[d]` the partner of the dual row `d`, 0 for none.
function kkt_matching(rows, ci, n, np, priority = nothing)
    adj = [Int[] for _ in 1:n]
    for k in eachindex(ci)
        i, j = Int(rows[k]), Int(ci[k])
        i == j && continue
        push!(adj[i], j)
        push!(adj[j], i)
    end
    deg = length.(adj)
    # a partner without bounds keeps its pivot free of barrier terms, which grow without limit
    # at active bounds: the caller gives it the lowest priority number
    pri(p) = priority === nothing ? 0 : Int(priority[p])
    cand = [sort!(Int[p for p in adj[d] if p <= np && pri(p) < typemax(Int32)]; by = p -> (pri(p), deg[p])) for d in 1:n]
    mate = zeros(Int, n)
    stamp = zeros(Int, n)
    duals = sort!(collect((np + 1):n); by = d -> length(cand[d]))
    for (t, d0) in enumerate(duals)
        # an augmenting path from the dual row d0, depth first
        stack = [(d0, 1)]
        parent = Dict{Int, Int}()  # primal row -> the dual row that reached it
        found = 0
        while !isempty(stack) && found == 0
            d, at = stack[end]
            if at > length(cand[d])
                pop!(stack)
                continue
            end
            stack[end] = (d, at + 1)
            p = cand[d][at]
            stamp[p] == t && continue
            stamp[p] = t
            parent[p] = d
            if mate[p] == 0
                found = p
            else
                push!(stack, (mate[p], 1))
            end
        end
        found == 0 && continue
        p = found
        while true  # the path is flipped
            d = parent[p]
            prev = mate[d]
            mate[p] = d
            mate[d] = p
            prev == 0 && break
            p = prev
        end
    end
    return mate
end

# The pivot order of a saddle-point pattern with pairing: the order of CHOLMOD for the
# compressed graph, in which each matched pair is one node, expanded to the rows of the
# matrix, the partner of a pair first.
function paired_ordering(rows, ci, n, np, priority = nothing)
    mate = kkt_matching(rows, ci, n, np, priority)
    group = zeros(Int, n)
    members = Vector{Vector{Int}}()
    for i in 1:n
        group[i] == 0 || continue
        if i <= np && mate[i] != 0
            push!(members, [i, mate[i]])
            group[i] = group[mate[i]] = length(members)
        elseif i > np && mate[i] != 0
            continue  # placed with its partner
        else
            push!(members, [i])
            group[i] = length(members)
        end
    end
    for i in 1:n
        group[i] == 0 && (push!(members, [i]); group[i] = length(members))
    end
    m = length(members)
    I = Int[]
    J = Int[]
    for k in eachindex(ci)
        a, b = group[Int(rows[k])], group[Int(ci[k])]
        a == b && continue
        push!(I, a)
        push!(J, b)
        push!(I, b)
        push!(J, a)
    end
    G = sparse(I, J, ones(length(I)), m, m)
    fill!(nonzeros(G), 1.0)
    seed = G + sparse(1:m, 1:m, vec(sum(G; dims = 2)) .+ 1.0, m, m)
    pc = Vector{Int}(cholesky(Symmetric(seed, :U)).p)
    perm = Int[]
    for g in pc
        append!(perm, members[g])
    end
    return perm
end

function build_kernel_cholesky_plan(n::Int, rp, ci, max_map_bytes::Int, ordering, signed::Bool = false, np::Int = n, pairing::Bool = false, pair_priority = nothing)
    Base.USE_GPL_LIBS || throw(ArgumentError("the symbolic analysis of the kernel Cholesky needs CHOLMOD (a Julia built with the GPL libraries)"))
    max_map_bytes >= 1 || throw(ArgumentError("kernel_map_limit is a positive number of bytes: got $max_map_bytes"))
    (1 <= n < typemax(Int32) && length(ci) < typemax(Int32)) || throw(ArgumentError("the kernel Cholesky needs a matrix of positive order whose indices fit Int32"))
    (length(rp) == n + 1 && rp[1] == 1 && rp[end] == length(ci) + 1) || throw(ArgumentError("the pattern of the matrix is not a compressed pattern of order $n"))
    rows = Vector{Int32}(undef, length(ci))
    dmap = zeros(Int, n)
    stamp = zeros(Int, n)
    for i in 1:n
        (1 <= rp[i] <= rp[i + 1] <= length(ci) + 1) || throw(ArgumentError("the pattern of the matrix is not a compressed pattern of order $n"))
        for k in rp[i]:(rp[i + 1] - 1)
            j = Int(ci[k])
            (i <= j <= n) || throw(ArgumentError("the kernel Cholesky needs one triangle of the matrix: the lower triangle by columns"))
            stamp[j] == i && throw(ArgumentError("the pattern of the matrix has the entry ($j, $i) twice"))
            stamp[j] = i
            rows[k] = i
            j == i && (dmap[i] = k)
        end
        dmap[i] != 0 || throw(ArgumentError("the kernel Cholesky needs every diagonal entry of the matrix in its pattern: that of row $i is missing"))
    end
    # the nonzero of the entry (a, b), a <= b, of the matrix, by a search in the sorted keys
    rawkeys = Int64[(Int64(rows[k]) - 1) * n + Int64(ci[k]) for k in eachindex(ci)]
    posorder = sortperm(rawkeys)
    poskeys = rawkeys[posorder]
    function position(a, b)
        key = (Int64(a) - 1) * n + Int64(b)
        at = searchsortedfirst(poskeys, key)
        return at <= length(poskeys) && poskeys[at] == key ? Int32(posorder[at]) : Int32(0)
    end
    # a positive definite matrix on the pattern, for the analysis of CHOLMOD
    values = ones(Float64, length(ci))
    values[dmap] .= 2.0 * n
    seed = Symmetric(sparse(Vector{Int}(rows), Vector{Int}(ci), values, n, n), :U)
    (!pairing || signed) || throw(ArgumentError("the pairing of the rows of a saddle-point pattern applies to the signed factorization"))
    symbolic = if pairing
        (0 <= np <= n) || throw(ArgumentError("the pairing needs the primal block of the matrix, its first n_primal rows: got n_primal = $np for the order $n"))
        ordering === :cholmod || throw(ArgumentError("the pairing orders the pairs itself: it takes no pivot order"))
        (pair_priority === nothing || length(pair_priority) == np) || throw(ArgumentError("pair_priority has one number per primal row: got $(length(pair_priority)) for $np rows"))
        cholesky(seed; perm = paired_ordering(rows, ci, n, np, pair_priority))
    elseif ordering === :cholmod
        cholesky(seed)
    else
        (ordering isa AbstractVector{<:Integer} && length(ordering) == n && isperm(ordering)) ||
            throw(ArgumentError("the ordering of the kernel Cholesky is :cholmod or a permutation of 1:$n"))
        cholesky(seed; perm = Vector{Int}(ordering))
    end
    L = sparse(symbolic.L)
    permutation = Int32.(symbolic.p)

    # The columns in order give each row of the factor in increasing column: the rows left of
    # the diagonal.
    row_counts = zeros(Int32, n)
    for j in 1:n, k in nzrange(L, j)
        i = Int(L.rowval[k])
        i > j && (row_counts[i] += 1)
    end
    forwardptr = Vector{Int32}(undef, n + 1)
    forwardptr[1] = 1
    for i in 1:n
        forwardptr[i + 1] = forwardptr[i] + row_counts[i]
    end
    forwardpos = Vector{Int32}(undef, Int(forwardptr[end]) - 1)
    forwardcol = similar(forwardpos)
    next_row = copy(forwardptr[1:(end - 1)])
    for j in 1:n, k in nzrange(L, j)
        i = Int(L.rowval[k])
        i > j || continue
        target = next_row[i]
        next_row[i] += 1
        forwardpos[target] = k
        forwardcol[target] = j
    end
    level = ones(Int, n)
    for j in 1:n, t in forwardptr[j]:(forwardptr[j + 1] - 1)
        level[j] = max(level[j], level[forwardcol[t]] + 1)
    end
    depth = maximum(level)
    fixed_bytes = sizeof(Int32) * (2n + depth + 4 + 5 * nnz(L))
    fixed_bytes <= max_map_bytes || throw(map_limit_error(fixed_bytes, max_map_bytes))
    # the products of a signed plan also carry the diagonal entry of their column
    per_product = (signed ? 3 : 2) * sizeof(Int32)
    max_products = min((max_map_bytes - fixed_bytes) ÷ per_product, typemax(Int32) - 1)
    counts = zeros(Int32, depth)
    for d in level
        counts[d] += 1
    end
    levelptr = Vector{Int32}(undef, depth + 1)
    levelptr[1] = 1
    for d in 1:depth
        levelptr[d + 1] = levelptr[d] + counts[d]
    end
    levelcol = Vector{Int32}(undef, n)
    next = copy(levelptr[1:(end - 1)])
    for j in 1:n
        d = level[j]
        levelcol[next[d]] = j
        next[d] += 1
    end
    source = zeros(Int32, nnz(L))
    for j in 1:n, k in nzrange(L, j)
        i = Int(L.rowval[k])
        a, b = minmax(Int(permutation[i]), Int(permutation[j]))
        source[k] = position(a, b)
    end
    all(j -> L.rowval[L.colptr[j]] == j && source[L.colptr[j]] != 0, 1:n) || error("the symbolic factor of the kernel Cholesky has no diagonal entry first in a column")
    products = kernel_cholesky_products(n, L.colptr, forwardptr, forwardpos, forwardcol, max_products)
    products isa Integer && throw(map_limit_error(fixed_bytes + per_product * products, max_map_bytes))
    dotptr, left, right = products
    # The pattern of the factor is closed under the elimination: two entries of a column give
    # an entry at their rows, which holds their product. The products of the entries left of the
    # diagonal are then as many as the pairs of entries below the diagonal of the columns.
    pairs = sum(j -> (c = Int(L.colptr[j + 1] - L.colptr[j]) - 1; (c * (c - 1)) ÷ 2), 1:n)
    length(left) - (nnz(L) - n) == pairs || error("the pattern of the symbolic factor of the kernel Cholesky is not closed under the elimination")
    return KernelCholeskyPlan(
        signed, n, length(ci), nnz(L), permutation, Int32.(L.colptr), Int32.(L.rowval), source, dotptr, left, right,
        levelptr, levelcol, forwardptr, forwardpos, forwardcol, fixed_bytes + per_product * length(left),
    )
end
