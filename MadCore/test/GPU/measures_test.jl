# The measures of a GPU solve have one definition, for one instance and for the columns of a batch:
# against the loops of the CPU in `Float64`, on vectors around the length of the chunks of the reduction
# kernel, and bit for bit between a column of a batch and the vectors of one instance.
using LinearAlgebra: dot, norm

function test_measures(AT, T = Float64)
    return @testset "Measures on $(nameof(AT)), $T" begin
        B = 3
        rtol = T == Float64 ? 1.0e-10 : 1.0e-5
        @testset "$n rows" for n in (0, 1, 7, 1023, 1024, 1025, 40_000)
            # points between their bounds, positive multipliers and steps of both signs, as `n` rows of
            # each instance; numbers of each instance; numbers of all instances
            row(k, lo, hi) = T[lo + (hi - lo) * abs(sin(k + 3.7 * i + 11 * b)) for i in 1:n, b in 1:B]
            number(k) = MadCore.BatchVector(T[0.1 * k + 0.01 * b for b in 1:B])
            x, xl, xu = row(1, 0.1, 1), row(2, -1, 0), row(3, 1.1, 2)
            d, e = row(4, -1, 1), row(5, -1, 1)
            zl, zu, f, j = row(8, 0.1, 1), row(9, 0.1, 1), row(12, -1, 1), row(13, -1, 1)
            mu, sd, tau = number(1), number(12), number(8)
            measures = (
                (norm, x, 1), (norm, x, 2), (norm, x, Inf), (dot, x, d), (MadCore.get_inf_pr, d), (MadCore.is_valid, x),
                (MadCore.get_inf_du, f, zl, zu, j, sd), (MadCore.get_inf_compl, x, xl, zl, xu, x, zu, mu, sd),
                (MadCore.get_min_complementarity, x, xl, zl, x, xu, zu), (MadCore.get_average_complementarity, x, xl, zl, x, xu, zu),
                (MadCore.get_alpha_max, x, xl, xu, d, tau), (MadCore.get_alpha_z, zl, zu, d, e, tau),
                (MadCore.get_sd, f, zl, zu, T(0.3)), (MadCore.get_sc, zl, zu, T(0.3)),
            )
            M, one_ = MadCore.Mask([true, false, true]), MadCore.Mask([true])
            for (measure, args...) in measures
                R = measure === MadCore.is_valid ? Bool : T
                out = MadCore.colmap!(MadCore.BatchVector(zeros(R, B)), measure, M, map(a -> a isa Matrix ? MadCore.BatchMatrix(AT(a)) : a, args)...)
                @test iszero(out[2])
                for b in (1, 3)
                    # (on the CPU, the first vector of some measures is a view)
                    host = map(a -> a isa Matrix ? view(Float64.(a[:, b]), collect(1:n)) : a isa AbstractArray{T} ? Float64(a[b]) : a isa T ? Float64(a) : a, args)
                    @test out[b] ≈ measure(host...) rtol = rtol
                    single = map(a -> a isa Matrix ? MadCore.batch(AT(a[:, b])) : a isa MadCore.BatchVector ? MadCore.BatchVector([a[b]]) : a, args)
                    @test only(MadCore.colmap!(MadCore.BatchVector(zeros(R, 1)), measure, one_, single...)) === out[b]
                end
            end
            # on the vectors of one instance, without a batch
            for (measure, args...) in measures
                measure in (
                    MadCore.get_inf_du, MadCore.get_inf_compl, MadCore.get_min_complementarity, MadCore.get_average_complementarity,
                    MadCore.get_alpha_max, MadCore.get_alpha_z, MadCore.get_sd, MadCore.get_sc,
                ) || continue
                device = map(a -> a isa Matrix ? AT(a[:, 1]) : MadCore.column(a, 1), args)
                host = map(a -> a isa AT ? Float64.(Array(a)) : a isa T ? Float64(a) : a, device)
                @test measure(device...) ≈ measure(host...) rtol = rtol
            end
        end
    end
end
