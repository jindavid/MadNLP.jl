# The measures of a GPU solve have one definition, for one instance and for the columns of a batch:
# against the loops of the CPU in `Float64`, on vectors around the length of the chunks of the reduction
# kernel, and bit for bit between a column of a batch and the vectors of one instance.
using LinearAlgebra: dot, norm

function test_measures(AT, T = Float64)
    return @testset "Measures on $(nameof(AT)), $T" begin
        MNC = MadNLP.MadNLPCore
        B = 3
        rtol = T == Float64 ? 1.0e-10 : 1.0e-5
        @testset "$n rows" for n in (0, 1, 7, 1023, 1024, 1025, 40_000)
            # points between their bounds, positive multipliers and steps of both signs, as `n` rows of
            # each instance; numbers of each instance; numbers of all instances
            row(k, lo, hi) = T[lo + (hi - lo) * abs(sin(k + 3.7 * i + 11 * b)) for i in 1:n, b in 1:B]
            number(k) = MadCore.BatchVector(T[0.1 * k + 0.01 * b for b in 1:B])
            x, xl, xu = row(1, 0.1, 1), row(2, -1, 0), row(3, 1.1, 2)
            d, e, p, q = row(4, -1, 1), row(5, -1, 1), row(6, 0.1, 1), row(7, 0.1, 1)
            zl, zu, zp, zn, f, j = row(8, 0.1, 1), row(9, 0.1, 1), row(10, 0.1, 1), row(11, 0.1, 1), row(12, -1, 1), row(13, -1, 1)
            mu, sd, tau, obj, s_max = number(1), number(12), number(8), number(3), T(0.3)
            # equality rows, inequality rows with their slacks at the end of `x`, and the scaling of the rows
            nvar = n - n ÷ 3
            ind_ineq = collect(n:-2:1)[1:(n - nvar)]
            ind_eq, w = setdiff(1:n, ind_ineq), row(14, 0.1, 1)
            measures = (
                (norm, x, 1), (norm, x, 2), (norm, x, Inf), (dot, x, d), (MadCore.get_inf_pr, d), (MadCore.is_valid, x),
                (MadCore.get_inf_du, f, zl, zu, j, sd), (MadCore.get_inf_compl, x, xl, zl, xu, x, zu, mu, sd),
                (MadCore.get_min_complementarity, x, xl, zl, x, xu, zu), (MadCore.get_average_complementarity, x, xl, zl, x, xu, zu),
                (MadCore.get_alpha_max, x, xl, xu, d, tau), (MadCore.get_alpha_z, zl, zu, d, e, tau),
                (MadCore.get_sd, f, zl, zu, s_max), (MadCore.get_sc, zl, zu, s_max),
                (MadCore.get_theta, d), (MadCore.get_varphi, obj, x, xl, xu, x, mu), (MadCore.get_varphi_d, f, x, xl, xu, d, mu),
                (MadCore.get_rel_search_norm, x, d), (MadCore._norms_inf, d, x),
                (MadCore.get_convergence_values, j, d, x, xl, zl, xu, x, zu, f, zl, zu, j, s_max),
                (MadCore.get_line_search_values, obj, f, x, xl, zl, d, xu, x, zu, e, j, x, xl, xu, d, mu, tau),
                (MadCore.get_trial_values, obj, f, x, xl, xu, x, mu), (MadCore.get_quality_steps, x, xl, xu, d, zl, zu, d, e, tau),
                (MadCore.get_quality_compl, x, xl, d, zl, e, x, xu, e, zu, d, mu, tau),
                (MadCore.get_unscaled_values, f, zl, zu, j, d, e, xl, xu, ind_eq, ind_ineq, w, nvar),
                (MNC.get_F, d, f, zl, zu, j, x, xl, zl, xu, x, zu, mu),
            )
            # those of the robust restoration phase
            measures_R = (
                (MNC.get_obj_val_R, p, q, f, x, xl, T(2), mu), (MNC.get_theta_R, d, p, q), (MNC.get_inf_pr_R, d, p, q),
                (MNC.get_inf_du_R, f, e, zl, zu, j, zp, zn, T(2), sd), (MNC.get_inf_compl_R, x, xl, zl, xu, x, zu, p, zp, q, zn, mu, sd),
                (MNC.get_alpha_max_R, x, xl, xu, d, p, e, q, f, tau), (MNC.get_alpha_z_R, zl, zu, d, e, zp, f, zn, j, tau),
                (MNC.get_varphi_R, obj, x, xl, xu, x, p, q, mu), (MNC.get_varphi_d_R, f, x, xl, xu, d, p, q, e, j, mu, T(2)),
            )
            M, one_ = MadCore.Mask([true, false, true]), MadCore.Mask([true])
            for (measure, args...) in (measures..., measures_R...)
                # (on the CPU, the first vector of some measures is a view)
                host(b, args) = measure(map(a -> a isa Matrix ? view(Float64.(a[:, b]), collect(1:n)) : a isa AbstractArray{T} ? Float64(a[b]) : a isa T ? Float64(a) : a, args)...)
                device(a) = a isa Vector{Int} ? AT(a) : a
                results(B) = _results(host(1, args), T, B)
                of_batch(args) = MadCore.colmap!(results(B), measure, M, map(a -> a isa Matrix ? MadCore.BatchMatrix(AT(a)) : device(a), args)...)
                out = of_batch(args)
                @test all(iszero, _result(out, 2))
                for b in (1, 3)
                    @test all(isapprox.(_result(out, b), values(host(b, args)); rtol))
                    single = map(a -> a isa Matrix ? MadCore.batch(AT(a[:, b])) : a isa MadCore.BatchVector ? MadCore.BatchVector([a[b]]) : device(a), args)
                    @test _result(MadCore.colmap!(results(1), measure, one_, single...), 1) === _result(out, b)
                end
                # A number that is not finite in one vector of instance 3: its measure is that of the CPU, and that of
                # instance 1 stays. (The CPU takes the average complementarity as a difference of inner products, which
                # is not a number where one of them is infinite.)
                for k in eachindex(args), value in T[NaN, Inf, -Inf]
                    n == 1025 && args[k] isa Matrix && measure != MadCore.get_average_complementarity || continue
                    bad = copy(args[k])
                    bad[n, 3] = value
                    bad_args = Base.setindex(args, bad, k)
                    bad_out = of_batch(bad_args)
                    @test _result(bad_out, 1) === _result(out, 1)
                    @test all(isapprox.(_result(bad_out, 3), values(host(3, bad_args)); rtol, nans = true))
                end
                # on the vectors of one instance, without a batch
                measure in (norm, dot, MadCore.get_inf_pr, MadCore.is_valid, MadCore.get_theta, first.(measures_R)...) && continue
                @test Tuple(measure(map(a -> a isa Matrix ? AT(a[:, 1]) : device(MadCore.column(a, 1)), args)...)) === _result(out, 1)
            end
        end
    end
end
# the vectors for the values of a measure, whose value is a number or a `NamedTuple`, and the values of instance `b`
_results(value::NamedTuple, T, B) = map(v -> _results(v, T, B), value)
_results(value, T, B) = MadCore.BatchVector(zeros(value isa Bool ? Bool : T, B))
_result(out::NamedTuple, b) = Tuple(map(o -> o[b], out))
_result(out, b) = (out[b],)
