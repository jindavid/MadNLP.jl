# The tolerances have the type `T` of the solver, which can be any `Real`
# (e.g. a `ForwardDiff.Dual`), not only a type that converts to `Float64`.
@kwdef mutable struct RichardsonOptions{T <: Real} <: AbstractOptions
    richardson_max_iter::Int = 10
    richardson_tol::T
    richardson_acceptable_tol::T
end

Base.convert(::Type{RichardsonOptions{T}}, opt::RichardsonOptions) where {T} =
    RichardsonOptions{T}(opt.richardson_max_iter, opt.richardson_tol, opt.richardson_acceptable_tol)

struct RichardsonIterator{T, KKT <: AbstractKKTSystem{T}, CNT <: MadNLPCounters, ICNT <: MadNLPCounters, MK <: Mask} <: AbstractIterator{T}
    kkt::KKT
    opt::RichardsonOptions{T}
    cnt::CNT
    icnt::BatchVector{ICNT} # the counters of each instance
    logger::MadNLPLogger
    # the residual ratios, the norms of the right-hand sides, the residuals and the solutions, and
    # whether the solves succeeded
    residual_ratio::BatchVector{T}
    norm_b::BatchVector{T}
    norm_w::BatchVector{T}
    norm_x::BatchVector{T}
    solved::BatchVector{Bool}
    refining::MK # the instances whose refinement goes on
    retry::MK # the instances whose solve is tried again (solve_refine_wrapper!)
end

function RichardsonIterator(
        kkt::AbstractKKTSystem{T};
        opt = default_options(RichardsonIterator, sqrt(eps(T))),
        logger = MadNLPLogger(),
        cnt = MadNLPCounters(),
        icnt = BatchVector([cnt]),
    ) where {T}
    B = nbatch(kkt)
    refining, retry = Mask(B), Mask(B)
    return RichardsonIterator{T, typeof(kkt), typeof(cnt), eltype(icnt), typeof(refining)}(
        kkt, opt, cnt, icnt, logger, BatchVector{T}(B), BatchVector{T}(B), BatchVector{T}(B), BatchVector{T}(B),
        BatchVector{Bool}(B), refining, retry,
    )
end

default_options(::Type{RichardsonIterator}, tol) = RichardsonOptions(richardson_tol=tol^(5/4), richardson_acceptable_tol=tol^(5/8))

# (‖w‖∞, ‖x‖∞). On a GPU, one reduction computes both, so a refinement waits for the device once.
_norms_inf(w, x) = (; norm_w = norm(w, Inf), norm_x = norm(x, Inf))

# The refinements of the instances of the mask `M`, in rounds over those that go on. Returns whether
# the solve of each instance succeeded. (The rounds are short: none is left for a later call.)
function solve_refine!(
        x::VT,
        iterator::R,
        b::VT,
        w::VT,
        M;
        max_iter_factor = 1,   # times richardson_max_iter (a retried factorization of the condensed system)
        waiting = 0,
    ) where {T, VT, R <: RichardsonIterator{T}}
    @debug(iterator.logger, "Iterative solver initiated")

    residual_ratio, norm_b, norm_w, norm_x = iterator.residual_ratio, iterator.norm_b, iterator.norm_w, iterator.norm_x
    colmap!(norm_b, norm, M, full(b), Inf)
    foreach_column(fill!, M, full(x), zero(T))
    # a zero right-hand side takes no backsolve
    refining = empty!(iterator.refining)
    for i in M
        residual_ratio[i] = zero(T)
        iterator.icnt[i].ir = 0
        iszero(norm_b[i]) || push!(refining, i)
    end
    foreach_column(copyto!, refining, full(w), full(b))

    while any(refining)
        solve_kkt!(iterator.kkt, w, refining)
        foreach_column(axpy!, refining, one(T), full(w), full(x))
        foreach_column(copyto!, refining, full(w), full(b))

        @timed_region iterator.cnt :kkt_mul_time mul!(w, iterator.kkt, x, -one(T), one(T), refining)

        colmap!((; norm_w, norm_x), _norms_inf, refining, full(w), full(x))
        for i in refining
            cnt = iterator.icnt[i]
            cnt.kkt_mul_cnt += 1
            residual_ratio[i] = norm_w[i] / (min(norm_x[i], 1.0e6 * norm_b[i]) + norm_b[i])
            if mod(cnt.ir, 10) == 0
                @debug(iterator.logger,"iterator.cnt.ir ||res||")
            end
            @debug(iterator.logger, @sprintf("%4i %6.2e", cnt.ir, residual_ratio[i]))
            cnt.ir += 1
            if (cnt.ir >= column(max_iter_factor, i) * iterator.opt.richardson_max_iter) || residual_ratio[i] < iterator.opt.richardson_tol
                drop!(refining, i)
            end
        end
    end

    for i in M
        @debug(
            iterator.logger,
            @sprintf(
                "Iterative solver terminated with %4i refinement steps and residual = %6.2e",
                iterator.icnt[i].ir, residual_ratio[i]
            ),
        )
        iterator.solved[i] = residual_ratio[i] < iterator.opt.richardson_acceptable_tol
    end
    return iterator.solved
end
