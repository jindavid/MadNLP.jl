# Scaling and diagonal shifts of the matrix a sparse KKT system hands to its linear solver.

"""
    create_kkt_linear_solver(linear_solver, A, n_primal; opt, logger, kkt_scaler, primal_shift, dual_shift, kkt_ordering)

Create the linear solver of a sparse KKT system for its matrix `A` (lower triangle, CSC), whose
first `n_primal` rows and columns are the primal block. With a scaler or a nonzero shift, the
solver factorizes

```math
W A W + \\begin{bmatrix} σ_p I & 0 \\\\ 0 & -σ_d I \\end{bmatrix}
```

(`σ_p = primal_shift`, `σ_d = dual_shift`) instead of `A`; without, it factorizes `A` itself.
The default shift, [`NoShift()`](@ref), means no shift and is recognized from its type. With no
scaler and no shift, the returned solver is then the plain solver, and its type is known at compile
time. A shift of zero gives the same solver, but only decided at run time.
With an ordering other than [`DefaultOrdering`](@ref), the solver factorizes the matrix in the
pivot order of `kkt_ordering`, handed to it with [`set_permutation!`](@ref).
"""
function create_kkt_linear_solver(
        linear_solver::Type{LS}, A, n_primal;
        opt = default_options(linear_solver), logger = MadNLPLogger(),
        kkt_scaler::AbstractScaler = NoScaler(), primal_shift = NoShift(), dual_shift = NoShift(),
        kkt_ordering::AbstractOrdering = DefaultOrdering(),
    ) where {LS}
    set_block_structure!(opt, n_primal, size(A, 1) - n_primal)
    if kkt_scaler isa NoScaler && _no_shift(primal_shift) && _no_shift(dual_shift)
        return _create_ordered_solver(linear_solver, A, kkt_ordering; opt, logger)
    end
    return ScaledShiftedSolver(
        linear_solver, A, n_primal;
        opt, logger, kkt_scaler, primal_shift = _shift_value(primal_shift), dual_shift = _shift_value(dual_shift), kkt_ordering,
    )
end

"""
    ScaledShiftedSolver

The linear solver `create_kkt_linear_solver` returns for a scaled or shifted
factorization: it keeps the scaled and shifted copy of the KKT matrix, factorizes it with the
selected solver, and reads the inertia from that factorization.
"""
mutable struct ScaledShiftedSolver{T, MT, VT, VI, LS, SC <: AbstractScaler} <: AbstractLinearSolver{T}
    A::MT                    # the KKT matrix, read only
    fac::MT                  # its scaled and shifted copy, factorized by `inner`
    inner::LS
    scaler::SC
    primal_shift::T
    dual_shift::T
    n_primal::Int
    d::VT                    # the scaling W
    dnew::VT
    absnz::VT                # |A| on the pattern with both triangles
    fmap::VI                 # nonzero of that pattern -> nonzero of A
    fcolptr::VI
    frow::VI
    long_cols::VI            # columns of that pattern with more than SCALING_LONG_COLUMN nonzeros
    arow::VI                 # row and column of each nonzero of A
    acol::VI
    adiag::VI                # nonzero of each diagonal entry of A
    logger::MadNLPLogger
end

"""
    NoShift()

The default diagonal shift of a sparse KKT system's matrix: no shift. Unlike a shift of zero,
it is recognized from its type, so the type of the linear solver does not depend on a run-time
value (see [`create_kkt_linear_solver`](@ref)).
"""
struct NoShift end

_no_shift(::NoShift) = true
_no_shift(shift) = iszero(shift)
_shift_value(::NoShift) = 0.0
_shift_value(shift) = shift

function ScaledShiftedSolver(
        linear_solver::Type{LS}, A, n_primal;
        opt, logger, kkt_scaler, primal_shift, dual_shift, kkt_ordering = DefaultOrdering(),
    ) where {LS}
    T = eltype(nonzeros(A))
    n = size(A, 1)
    colptr = Vector{Int}(host_array(getcolptr(A)))
    rows = Vector{Int}(host_array(rowvals(A)))
    cols = similar(rows)
    adiag = zeros(Int, n)
    for j in 1:n, k in colptr[j]:(colptr[j + 1] - 1)
        cols[k] = j
        rows[k] == j && (adiag[j] = k)
    end
    any(iszero, adiag) && error("a scaled or shifted factorization needs every diagonal entry of the KKT matrix in its pattern")
    # the pattern with both triangles, each nonzero mapped to its nonzero of A
    off = rows .!= cols
    S = sparse(vcat(rows, cols[off]), vcat(cols, rows[off]), vcat(1:length(rows), findall(off)), n, n)
    Ti = eltype(rowvals(A))
    dv(v) = device_array(A, v)
    # for the matrices of a batch, a column per instance
    di(v) = _per_instance(A, dv(v))
    fac = copy(A)
    inner = _create_ordered_solver(linear_solver, fac, kkt_ordering; opt, logger)
    return ScaledShiftedSolver(
        A, fac, inner, kkt_scaler, T(primal_shift), T(dual_shift), n_primal,
        di(ones(T, n)), di(ones(T, n)), di(zeros(T, nnz(S))), dv(Ti.(nonzeros(S))), dv(Ti.(S.colptr)),
        dv(Ti.(S.rowval)), dv(Ti.(findall(>(SCALING_LONG_COLUMN), diff(S.colptr)))), dv(Ti.(rows)), dv(Ti.(cols)), dv(Ti.(adiag)), logger,
    )
end

# A GPU sweep gives each column with more nonzeros than this a work group of its own.
const SCALING_LONG_COLUMN = 1024

# One sweep of symmetric infinity-norm scaling over the pattern with both triangles, stored by
# columns: dnew_j = d_j / sqrt(max_i |A_ij| d_i d_j). On the host every column is handled
# alike and `long_cols` is not used.
function scaling_sweep!(dnew::Vector, d, colptr, rowval, absnz, long_cols)
    for j in eachindex(dnew)
        r = zero(eltype(d))
        for k in colptr[j]:(colptr[j + 1] - 1)
            r = max(r, absnz[k] * d[rowval[k]])
        end
        r *= d[j]
        dnew[j] = r > 0 ? d[j] / sqrt(r) : d[j]
    end
    return dnew
end
scaling_sweep!(dnew::AbstractVector, d, colptr, rowval, absnz, long_cols, mask) = scaling_sweep!(dnew, d, colptr, rowval, absnz, long_cols)
# The sweep of the matrices of the instances `mask` of a batch, a column per instance
function scaling_sweep!(dnew::Matrix, d, colptr, rowval, absnz, long_cols, mask)
    for b in mask
        scaling_sweep!(_column_object(dnew, b), _column_object(d, b), colptr, rowval, _column_object(absnz, b), long_cols)
    end
    return dnew
end

# The scaling of the matrices of the instances `mask`
function update_scaling!(M::ScaledShiftedSolver{T}, ::JacobiScaler, mask) where {T}
    a = _rows(nonzeros(M.A), M.adiag)
    @masked mask M.d .= ifelse.(a .== 0, one(T), one(T) ./ sqrt.(abs.(a)))
    return
end

function update_scaling!(M::ScaledShiftedSolver{T}, scaler::AbstractScaler, mask) where {T}
    @masked mask M.d .= one(T)
    sweeps = scaler_sweeps(scaler)
    sweeps > 0 || return
    @masked mask M.absnz .= abs.(_rows(nonzeros(M.A), M.fmap))
    d, dnew = M.d, M.dnew
    for _ in 1:sweeps
        scaling_sweep!(dnew, d, M.fcolptr, M.frow, M.absnz, M.long_cols, mask)
        d, dnew = dnew, d
    end
    isodd(sweeps) && @masked mask M.d .= M.dnew
    return
end

# The scaled and shifted matrices `fac` of the instances `mask`, from `A` and the new scaling.
function scale_and_shift!(M::ScaledShiftedSolver, mask = allcolumns(M))
    update_scaling!(M, M.scaler, mask)
    @masked mask nonzeros(M.fac) .= nonzeros(M.A) .* _rows(M.d, M.arow) .* _rows(M.d, M.acol)
    np = M.n_primal
    iszero(M.primal_shift) || @masked mask _rows(nonzeros(M.fac), view(M.adiag, 1:np)) .+= M.primal_shift
    iszero(M.dual_shift) || @masked mask _rows(nonzeros(M.fac), view(M.adiag, (np + 1):length(M.adiag))) .-= M.dual_shift
    return
end

function factorize!(M::ScaledShiftedSolver)
    scale_and_shift!(M)
    factorize!(M.inner)
    return M
end

# x = W (W A W + shifts)⁻¹ W b
function solve_linear_system!(M::ScaledShiftedSolver, b::AbstractVector)
    b .*= M.d
    solve_linear_system!(M.inner, b)
    b .*= M.d
    return b
end

#=
    The matrices of a batch (`A` a `BatchCSC`), with the scaling of each instance in a column of
    `d`; the batch solver `inner` factorizes the scaled and shifted matrices `fac`.
=#
_per_instance(A, v) = v
_per_instance(A::BatchCSC, v) = repeat(v, 1, nbatch(A))

nbatch(M::ScaledShiftedSolver) = nbatch(M.A)
function factorize!(M::ScaledShiftedSolver{T, <:BatchCSC}, mask) where {T}
    scale_and_shift!(M, mask)
    factorize!(M.inner, mask)
    return M
end
solve!(M::ScaledShiftedSolver{T, <:BatchCSC}, X::AbstractMatrix, mask) where {T} = solve_scaled!(M.inner, X, mask, M.d)

"""
    solve_scaled!(ls, X, M, d)

The solve of a batch linear solver between two scalings: for `b` in `M`, column `b` of `X` becomes
`d[:, b] .* (A_b \\ (d[:, b] .* X[:, b]))`. By default, `solve!(ls, X, M)` between two broadcasts. A
linear solver may have a method that scales the columns as it copies them.
"""
function solve_scaled!(ls, X, M, d)
    @masked M X .*= d
    solve!(ls, X, M)
    @masked M X .*= d
    return X
end
inertia(M::ScaledShiftedSolver{T, <:BatchCSC}, b) where {T} = inertia(M.inner, b)
is_factorized(M::ScaledShiftedSolver{T, <:BatchCSC}, b) where {T} = is_factorized(M.inner, b)
improve!(M::ScaledShiftedSolver{T, <:BatchCSC}, b) where {T} = improve!(M.inner, b)
reset!(M::ScaledShiftedSolver{T, <:BatchCSC}, b) where {T} = reset!(M.inner, b)

is_inertia(M::ScaledShiftedSolver) = is_inertia(M.inner)
inertia(M::ScaledShiftedSolver) = inertia(M.inner)
improve!(M::ScaledShiftedSolver) = improve!(M.inner)
reset!(M::ScaledShiftedSolver) = reset!(M.inner)
is_factorized(M::ScaledShiftedSolver) = is_factorized(M.inner)
is_async(M::ScaledShiftedSolver) = is_async(M.inner)
introduce(M::ScaledShiftedSolver) = "$(introduce(M.inner)) (scaled and shifted)"
