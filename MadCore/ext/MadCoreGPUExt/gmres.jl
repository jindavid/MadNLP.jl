#=
    GMRES (LinearSolvers/gmres.jl)

The modified Gram–Schmidt process of a step runs on the device. An inner product hᵢₖ = vᵢᵀq is
reduced in at most `MGS_CHUNKS` chunks of rows per column (`_column_partials_kernel!`), whose
results the update q ← q - hᵢₖvᵢ adds in order (`_mgs_update_kernel!`). The host reads those of all
inner products and of ‖q‖² of the step in one copy, and adds them in the same order.
=#
column_reductions(::typeof(MadCore._kdot), x::GPUColumns, y) = column_reductions(dot, x, y)
column_reductions(::typeof(MadCore._knorm), x::GPUColumns) = column_reductions(norm, x, 2)

MadCore._flexible_by_default(::GPUBatch) = true

const MGS_GROUP = 256
const MGS_CHUNKS = 8

# partials[c, b, slot] = Σ u[i, b] v[i, b] over the rows i of chunk c of column b (`len` rows)
@kernel function _column_partials_kernel!(partials, slot, @Const(u), @Const(v), @Const(columns), nc, len)
    g = @index(Group, Linear)
    t = @index(Local, Linear)
    c = (g - 1) % nc + 1
    b = @inbounds columns[(g - 1) ÷ nc + 1]
    shared = @localmem eltype(partials) (MGS_GROUP,)
    acc = zero(eltype(partials))
    i = (c - 1) * len + t
    last_row = min(c * len, size(u, 1))
    @inbounds while i <= last_row
        acc += u[i, b] * v[i, b]
        i += MGS_GROUP
    end
    @inbounds shared[t] = acc
    @synchronize
    s = MGS_GROUP ÷ 2
    while s > 0
        @inbounds t <= s && (shared[t] += shared[t + s])
        @synchronize
        s ÷= 2
    end
    @inbounds t == 1 && (partials[c, b, slot] = shared[1])
end

# q ← q - hv for the active columns, h the sum of the partial results of the column, in order
@kernel function _mgs_update_kernel!(q, @Const(v), @Const(partials), slot, @Const(columns))
    i, c = @index(Global, NTuple)
    @inbounds let b = columns[c]
        h = partials[1, b, slot]
        for chunk in 2:size(partials, 1)
            h += partials[chunk, b, slot]
        end
        q[i, b] = muladd(-h, v[i, b], q[i, b])
    end
end

function MadCore._orthogonalize!(h, runs, running, V, q::GPUColumns{T}, k) where {T}
    Q = q.data
    n, B = size(q)
    nc = clamp(cld(n, 4 * MGS_GROUP), 1, MGS_CHUNKS)
    len = cld(n, nc)
    # the partial results of the k + 1 reductions of the step, on the device and on the host
    D = work_array(running, :gram_schmidt, similar(Q, T, 0, 0, 0), nc, B, k + 1)
    H = work_array(running, :host_gram_schmidt, Array{T, 3}(undef, 0, 0, 0), nc, B, k + 1)
    columns = device_columns(running, Q)
    backend = get_backend(Q)
    for i in 1:k
        Vi = V[i].data
        _column_partials_kernel!(backend, MGS_GROUP)(D, i, Vi, Q, columns, nc, len; ndrange = MGS_GROUP * nc * length(running))
        _mgs_update_kernel!(backend)(Q, Vi, D, i, columns; ndrange = (n, length(running)))
    end
    _column_partials_kernel!(backend, MGS_GROUP)(D, k + 1, Q, Q, columns, nc, len; ndrange = MGS_GROUP * nc * length(running))
    copyto!(H, 1, D, 1, nc * B * (k + 1))
    for b in running
        for i in 1:k
            r = H[1, b, i]
            for c in 2:nc
                r += H[c, b, i]
            end
            runs[b].R[MadCore._packed(i, k)] = r
        end
        s = H[1, b, k + 1]
        for c in 2:nc
            s += H[c, b, k + 1]
        end
        h[b] = sqrt(s)
    end
    return h
end

# p ← p + Σᵢ yᵢuᵢ: the coefficients of all terms copied to the device at once, with the number of
# terms of each run in the last row (a column of a run without the term i is left as it is)
@kernel function _combination_kernel!(p, @Const(u), @Const(Y), i, @Const(columns))
    r, c = @index(Global, NTuple)
    @inbounds let b = columns[c]
        i <= Y[end, b] && (p[r, b] = muladd(Y[i, b], u[r, b], p[r, b]))
    end
end
function MadCore._add_combination!(p::GPUBatch{T}, U, runs, started, k, h, terms) where {T}
    P = p.data
    n, B = size(P)
    Y, Yh = similar(P, T, k + 1, B), Matrix{T}(undef, k + 1, B)
    for b in 1:B
        steps = b in started ? runs[b].steps : 0
        for i in 1:k
            Yh[i, b] = i <= steps ? runs[b].z[i] : zero(T)
        end
        Yh[k + 1, b] = steps
    end
    copyto!(Y, Yh)
    columns = device_columns(started, P)
    for i in 1:k
        _combination_kernel!(get_backend(P))(P, MadCore._values(U[i]).data, Y, i, columns; ndrange = (n, length(started)))
    end
    return p
end
