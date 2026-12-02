testset = [
    [
        "SparseKKTSystem + Mumps",
        ()->MadNLP.Optimizer(
            linear_solver=MadNLP.MumpsSolver,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "SparseKKTSystem + Umfpack",
        ()->MadNLP.Optimizer(
            linear_solver=MadNLP.UmfpackSolver,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "SparseKKTSystem + InertiaFree",
        ()->MadNLP.Optimizer(
            inertia_correction_method=MadNLP.InertiaFree,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "SparseKKTSystem + RelaxBound",
        ()->MadNLP.Optimizer(
            fixed_variable_treatment=MadNLP.RelaxBound,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "ScaledSparseKKTSystem + LapackCPU",
        ()->MadNLP.Optimizer(
            linear_solver=MadNLP.LapackCPUSolver,
            kkt_system=MadNLP.ScaledSparseKKTSystem,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "DenseKKTSystem + LapackCPU-BUNCHKAUFMAN",
        ()->MadNLP.Optimizer(
            kkt_system=MadNLP.DenseKKTSystem,
            linear_solver=MadNLP.LapackCPUSolver,
            lapack_algorithm=MadNLP.BUNCHKAUFMAN,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "DenseKKTSystem + LapackCPU-LU",
        ()->MadNLP.Optimizer(
            kkt_system=MadNLP.DenseKKTSystem,
            linear_solver=MadNLP.LapackCPUSolver,
            lapack_algorithm=MadNLP.LU,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "DenseKKTSystem + LapackCPU-QR",
        ()->MadNLP.Optimizer(
            kkt_system=MadNLP.DenseKKTSystem,
            linear_solver=MadNLP.LapackCPUSolver,
            lapack_algorithm=MadNLP.QR,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "DenseKKTSystem + LapackCPU-EVD",
        ()->MadNLP.Optimizer(
            kkt_system=MadNLP.DenseKKTSystem,
            linear_solver=MadNLP.LapackCPUSolver,
            lapack_algorithm=MadNLP.EVD,
            print_level=MadNLP.ERROR),
        [
            "eigmina" # fails; regularization does not correct the inertia; inertia calculation based on EVD does not seem reliable
         ]
    ],
    [
        "DenseKKTSystem + LapackCPU-CHOLESKY",
        ()->MadNLP.Optimizer(
            kkt_system=MadNLP.DenseKKTSystem,
            linear_solver=MadNLP.LapackCPUSolver,
            lapack_algorithm=MadNLP.CHOLESKY,
            print_level=MadNLP.ERROR),
        ["infeasible", "lootsma", "eigmina", "lp_examodels_issue75"]
    ],
    [
        "SparseUnreducedKKTSystem",
        ()->MadNLP.Optimizer(
            kkt_system=MadNLP.SparseUnreducedKKTSystem,
            linear_solver=UmfpackSolver,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "SparseUnreducedKKTSystem + InertiaFree",
        ()->MadNLP.Optimizer(
            inertia_correction_method=MadNLP.InertiaFree,
            linear_solver=UmfpackSolver,
            kkt_system=MadNLP.SparseUnreducedKKTSystem,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "SparseCondensedKKTSystem + CHOLMOD-CHOLESKY",
        ()->MadNLP.Optimizer(
            kkt_system=MadNLP.SparseCondensedKKTSystem,
            equality_treatment = MadNLP.RelaxEquality,
            fixed_variable_treatment = MadNLP.RelaxBound,
            linear_solver=MadNLP.CHOLMODSolver,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "SparseCondensedKKTSystem + InertiaFree",
        ()->MadNLP.Optimizer(
            inertia_correction_method=MadNLP.InertiaFree,
            kkt_system=MadNLP.SparseCondensedKKTSystem,
            equality_treatment = MadNLP.RelaxEquality,
            fixed_variable_treatment = MadNLP.RelaxBound,
            print_level=MadNLP.ERROR),
        []
    ],
]

# N.B. Current CHOLMOD interface is supported only starting from Julia v1.10.
if VERSION >= v"1.10"
    push!(
        testset,
        [
            "SparseCondensedKKTSystem + CHOLMOD-LDL",
            ()->MadNLP.Optimizer(
                kkt_system=MadNLP.SparseCondensedKKTSystem,
                equality_treatment = MadNLP.RelaxEquality,
                fixed_variable_treatment = MadNLP.RelaxBound,
                linear_solver=MadNLP.CHOLMODSolver,
                cholmod_algorithm=MadNLP.LDL,
                print_level=MadNLP.ERROR),
            []
        ]
    )
end

for (name,optimizer_constructor,exclude) in testset
    test_madnlp(name,optimizer_constructor,exclude)
end

# min x1 + x2  s.t.  x1 + 2 x2 = 3,  0 <= x <= 10.
# The equality multiplier is nonzero, so a relaxed equality ends at its relaxed bound.
struct ActiveEqualityLP <: NLPModels.AbstractNLPModel{Float64, Vector{Float64}}
    meta::NLPModels.NLPModelMeta{Float64, Vector{Float64}}
    counters::NLPModels.Counters
end
ActiveEqualityLP() = ActiveEqualityLP(
    NLPModels.NLPModelMeta(
        2; ncon = 1, nnzj = 2, nnzh = 0,
        x0 = [1.0, 1.0], lvar = [0.0, 0.0], uvar = [10.0, 10.0],
        lcon = [3.0], ucon = [3.0],
    ),
    NLPModels.Counters(),
)
NLPModels.obj(::ActiveEqualityLP, x::AbstractVector) = x[1] + x[2]
NLPModels.grad!(::ActiveEqualityLP, x::AbstractVector, g::AbstractVector) = (g .= 1.0; g)
NLPModels.cons!(::ActiveEqualityLP, x::AbstractVector, c::AbstractVector) = (c[1] = x[1] + 2x[2]; c)
NLPModels.jac_structure!(::ActiveEqualityLP, I::AbstractVector, J::AbstractVector) = (I .= 1; J .= [1, 2]; (I, J))
NLPModels.jac_coord!(::ActiveEqualityLP, x::AbstractVector, J::AbstractVector) = (J .= [1.0, 2.0]; J)
NLPModels.hess_structure!(::ActiveEqualityLP, I::AbstractVector, J::AbstractVector) = (I, J)
NLPModels.hess_coord!(::ActiveEqualityLP, x::AbstractVector, y::AbstractVector, H::AbstractVector; obj_weight = 1.0) = H

@testset "RelaxEquality relaxes equalities once" begin
    brf = 1e-4
    width = brf * 3.0   # bound_relax_factor * max(1, |b|)
    for kkt in (MadNLP.SparseKKTSystem, MadNLP.SparseCondensedKKTSystem)
        res = madnlp(
            ActiveEqualityLP();
            kkt_system = kkt,
            equality_treatment = MadNLP.RelaxEquality,
            fixed_variable_treatment = MadNLP.RelaxBound,
            bound_relax_factor = brf,
            tol = 1e-10,
            print_level = MadNLP.ERROR,
        )
        @test res.status == MadNLP.SOLVE_SUCCEEDED
        viol = abs(res.constraints[1] - 3.0)
        @test viol > 0.5 * width
        @test viol <= width * (1 + 1e-4)
    end
end

@testset "HS15 problem" begin
    nlp = MadNLPTests.HS15Model()
    n, m = NLPModels.get_nvar(nlp), NLPModels.get_ncon(nlp)
    solver = MadNLP.MadNLPSolver(nlp; print_level=MadNLP.ERROR)
    MadNLP.solve!(solver)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
end

@testset "ModelBarrier" begin
    nlp = MadNLPTests.HS15Model()
    r1 = madnlp(nlp; print_level = MadNLP.ERROR)
    r2 = madnlp(nlp; print_level = MadNLP.ERROR, specialize_model = true)
    @test r1.status == r2.status == MadNLP.SOLVE_SUCCEEDED
    @test r1.iter == r2.iter
    @test r1.objective ≈ r2.objective
    @test r1.solution ≈ r2.solution
    @test r1.multipliers ≈ r2.multipliers
    # the solver type does not depend on the model type (two sparse models of different types)
    a = MadNLP.SparseWrapperModel(Array, nlp)
    b = MadNLP.SparseWrapperModel(Array, a)
    @test typeof(a) != typeof(b)
    @test typeof(MadNLPSolver(MadNLP.ModelBarrier(a))) ==
          typeof(MadNLPSolver(MadNLP.ModelBarrier(b)))
    @test MadNLP.ModelBarrier(MadNLP.ModelBarrier(nlp)) isa MadNLP.ModelBarrier{Float64, Vector{Float64}}
end

@testset "LinearSolverBarrier" begin
    nlp = MadNLP.SparseWrapperModel(Array, MadNLPTests.HS15Model())
    a = MadNLPSolver(nlp; print_level = MadNLP.ERROR, linear_solver = MumpsSolver)
    b = MadNLPSolver(nlp; print_level = MadNLP.ERROR, linear_solver = LDLSolver)
    # the KKT system type does not depend on the linear solver
    @test typeof(a.kkt) == typeof(b.kkt)
    @test a.kkt.linear_solver isa MadNLP.LinearSolverBarrier{Float64}
    @test startswith(MadNLP.introduce(a.kkt.linear_solver.wrapped), "MUMPS")
    # fields of the wrapped solver are forwarded, including one named `inner`
    @test a.kkt.linear_solver.csc === a.kkt.linear_solver.wrapped.csc
    @test b.kkt.linear_solver.inner === getfield(b.kkt.linear_solver.wrapped, :inner)
    @test hasproperty(a.kkt.linear_solver, :csc) && !hasproperty(a.kkt.linear_solver, :tril)
    @test MadNLP.LinearSolverBarrier(a.kkt.linear_solver) === a.kkt.linear_solver
    @test MadNLP.solve!(a).status == MadNLP.solve!(b).status == MadNLP.SOLVE_SUCCEEDED
    @test a.obj_val ≈ b.obj_val
end

@testset "bound_mult_init_val" begin
    nlp = MadNLPTests.HS15Model()
    solver = MadNLP.MadNLPSolver(nlp; print_level=MadNLP.ERROR, bound_mult_init_val=1e-4)
    MadNLP.initialize!(solver)
    @test all(==(1e-4), MadNLP.get_zl_r(solver))
    @test all(==(1e-4), MadNLP.get_zu_r(solver))
    solver = MadNLP.MadNLPSolver(nlp; print_level=MadNLP.ERROR, bound_mult_init_val=1e-4)
    MadNLP.solve!(solver)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
end

@testset "MadNLP scaling" begin
    MadNLPTests.test_scaling()
end

@testset "Max optimization problem" begin
    MadNLPTests.test_max_problem()
end

@testset "Fixed variables" begin
    nlp = MadNLPTests.HS15Model()
    solver = MadNLPSolver(nlp; print_level=MadNLP.ERROR)
    MadNLP.solve!(solver)
    @test isa(solver.cb.fixed_handler, MadNLP.NoFixedVariables)

    # Fix first variable:
    nlp.meta.lvar[1] = 0.5
    solver_sparse = MadNLP.MadNLPSolver(nlp; callback=MadNLP.SparseCallback, print_level=MadNLP.ERROR)
    sol_sparse = MadNLP.solve!(solver_sparse)
    @test length(solver_sparse.ind_fixed) == 1
    @test isa(solver_sparse.cb.fixed_handler, MadNLP.MakeParameter)
    @test solver_sparse.n == 3 # fixed variables are removed

    solver_dense = MadNLP.MadNLPSolver(nlp; callback=MadNLP.DenseCallback, print_level=MadNLP.ERROR)
    sol_dense = MadNLP.solve!(solver_dense)
    @test length(solver_dense.ind_fixed) == 1
    @test isa(solver_dense.cb.fixed_handler, MadNLP.MakeParameter)
    @test solver_dense.n == 4 # fixed variables are frozen

    @test sol_dense.iter == sol_sparse.iter
    @test sol_dense.objective == sol_sparse.objective
    @test sol_dense.solution == sol_sparse.solution
    @test sol_dense.multipliers == sol_sparse.multipliers
    @test sol_dense.multipliers_L == sol_sparse.multipliers_L
    @test sol_dense.multipliers_U == sol_sparse.multipliers_U
end

@testset "MadNLP warmstart" begin
    nlp = MadNLPTests.HS15Model()
    x0 = NLPModels.get_x0(nlp)
    y0 = NLPModels.get_y0(nlp)

    solver = MadNLP.MadNLPSolver(nlp; print_level=MadNLP.ERROR)
    @test solver.status == MadNLP.INITIAL
    MadNLP.solve!(solver; x=x0, y=y0)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
    # Update barrier term and solve again
    MadNLP.solve!(solver; x=x0, y=y0, mu_init=1e-5)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
end


@testset "NLS problem" begin
    nlp = MadNLPTests.NLSModel()
    solver = MadNLPSolver(nlp; print_level=MadNLP.ERROR)
    MadNLP.solve!(solver)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
end

@testset "MadNLP callback allocations" begin
    nlp = MadNLPTests.HS15Model()
    solver = MadNLPSolver(nlp)
    MadNLP.initialize!(solver)
    kkt = solver.kkt
    x, f, c = solver.x, solver.f, solver.c
    # Precompile
    MadNLP.eval_f_wrapper(solver, x)
    MadNLP.eval_grad_f_wrapper!(solver, f, x)
    MadNLP.eval_cons_wrapper!(solver, c, x)
    MadNLP.eval_jac_wrapper!(solver, kkt, x)
    MadNLP.eval_lag_hess_wrapper!(solver, kkt, x, solver.y)

    n_allocs = @allocated MadNLP.eval_f_wrapper(solver, x)
    @test n_allocs == 0
    n_allocs = @allocated MadNLP.eval_grad_f_wrapper!(solver, f, x)
    @test n_allocs == 0
    n_allocs = @allocated MadNLP.eval_cons_wrapper!(solver, c, x)
    @test n_allocs == 0
    n_allocs = @allocated MadNLP.eval_jac_wrapper!(solver, kkt, x)
    @test n_allocs == 0
    n_allocs = @allocated MadNLP.eval_lag_hess_wrapper!(solver, kkt, x, solver.y)
    @test n_allocs == 0
end

@testset "MadNLP timings" begin
    nlp = MadNLPTests.HS15Model()
    solver = MadNLPSolver(nlp)
    MadNLP.initialize!(solver)
    time_callbacks = MadNLP.timing_callbacks(solver)
    @test isa(time_callbacks, NamedTuple)
    time_linear_solver = MadNLP.timing_linear_solver(solver)
    @test isa(time_linear_solver, NamedTuple)
    time_madnlp = MadNLP.timing_madnlp(solver)
    @test isa(time_madnlp.time_linear_solver, NamedTuple)
    @test isa(time_madnlp.time_callbacks, NamedTuple)
end

@testset "MadNLP profiling counters" begin
    nlp = MadNLPTests.HS15Model()
    solver = MadNLPSolver(nlp; print_level = MadNLP.ERROR)
    stats = MadNLP.solve!(solver)
    cnt = solver.cnt
    @test stats.status == MadNLP.SOLVE_SUCCEEDED
    @test isempty(cnt.timer.starts)
    eval_times = (cnt.eval_obj_time, cnt.eval_grad_time, cnt.eval_cons_time, cnt.eval_jac_time, cnt.eval_hess_time)
    @test all(>(0), eval_times)
    @test cnt.build_kkt_time > 0 && cnt.factorization_time > 0 && cnt.solve_time > 0
    @test cnt.triangular_solve_time > 0 && cnt.kkt_mul_time > 0
    # the regions are nested, so the parts add up to at most the totals
    tol = 1.0e-9
    @test sum(eval_times) <= cnt.eval_function_time + tol
    @test cnt.build_kkt_time + cnt.symbolic_time + cnt.factorization_time + cnt.solve_time <= cnt.linear_solver_time + tol
    @test cnt.symbolic_cnt == 0 && cnt.symbolic_time >= 0   # the default linear solver analyzes on its own
    @test cnt.triangular_solve_time + cnt.kkt_mul_time <= cnt.solve_time + tol
    @test cnt.kkt_mul_cnt == cnt.backsolve_cnt
    @test cnt.triangular_solve_cnt >= cnt.backsolve_cnt >= cnt.k
    @test cnt.factorization_cnt >= cnt.k
    # each phase is timed without the evaluations and linear algebra inside it, so the parts
    # add up to at most the solve time
    phases = (
        cnt.initialize_time, cnt.convergence_time, cnt.barrier_time, cnt.step_setup_time,
        cnt.inertia_time, cnt.line_search_time, cnt.update_time, cnt.restoration_time,
    )
    @test all(>=(-tol), phases)
    @test cnt.convergence_time > 0 && cnt.line_search_time > 0 && cnt.update_time > 0
    @test cnt.init_time + cnt.eval_function_time + cnt.linear_solver_time + sum(phases) <= cnt.total_time + tol
    @test cnt.region_depth == 0 && isempty(cnt.phases)
end

@testset "Adaptive barrier" begin
    nlp = MadNLPTests.HS15Model(; x0=[1.0, 1.0])
    ref = madnlp(nlp; print_level = MadNLP.ERROR)
    for barrier in [
        MadNLP.LOQOUpdate(),
        MadNLP.QualityFunctionUpdate(),
        MadNLP.QualityFunctionUpdate(; globalization=false),
    ]
        results = madnlp(nlp; print_level = MadNLP.ERROR, barrier=barrier)
        @test results.status == MadNLP.SOLVE_SUCCEEDED
        @test results.objective ≈ ref.objective
        @test results.solution ≈ ref.solution
        @test results.multipliers ≈ ref.multipliers
    end
end

@testset "Adaptive barrier ($T)" for T in (Float32, Float128)
    nlp = MadNLPTests.HS15Model(; T=T, x0=T[1, 1])
    tol = T == Float32 ? T(1e-4) : T(1e-8)
    for barrier in [
        MadNLP.MonotoneUpdate(),
        MadNLP.LOQOUpdate{T}(),
        MadNLP.QualityFunctionUpdate{T}(),
    ]
        solver = MadNLPSolver(
            nlp;
            tol=tol,
            callback=MadNLP.SparseCallback,
            kkt_system=MadNLP.SparseKKTSystem,
            linear_solver=LDLSolver,
            print_level=MadNLP.ERROR,
            barrier=barrier,
        )
        @test solver.opt.barrier isa MadNLP.AbstractBarrierUpdate{T}
        @test solver.opt.barrier.mu_min == T(barrier.mu_min)

        results = MadNLP.solve!(solver)
        @test results.status == MadNLP.SOLVE_SUCCEEDED
        @test eltype(results.solution) == T
    end
end

@testset "SparseUnreducedKKTSystem ($T)" for T in (Float32, Float128)
    nlp = MadNLPTests.HS15Model(; T=T, x0=T[1, 1])
    solver = MadNLPSolver(
        nlp;
        tol=T == Float32 ? T(1e-4) : T(1e-8),
        callback=MadNLP.SparseCallback,
        kkt_system=MadNLP.SparseUnreducedKKTSystem,
        linear_solver=LDLSolver,
        print_level=MadNLP.ERROR,
    )
    @test eltype(solver.kkt.pr_diag) == T
    @test eltype(solver.kkt.hess) == T
    results = MadNLP.solve!(solver)
    @test results.status == MadNLP.SOLVE_SUCCEEDED
    @test eltype(results.solution) == T
end

# Maximize -f(x), where f is the objective of the wrapped minimization problem.
struct NegatedModel{T, VT, M <: NLPModels.AbstractNLPModel{T, VT}} <: NLPModels.AbstractNLPModel{T, VT}
    inner::M
    meta::NLPModels.NLPModelMeta{T, VT}
    counters::NLPModels.Counters
end
NegatedModel(inner; kwargs...) = NegatedModel(
    inner,
    NLPModels.NLPModelMeta(inner.meta; minimize = false, kwargs...),
    NLPModels.Counters(),
)
NLPModels.obj(nlp::NegatedModel, x::AbstractVector) = -NLPModels.obj(nlp.inner, x)
NLPModels.grad!(nlp::NegatedModel, x::AbstractVector, g::AbstractVector) = (NLPModels.grad!(nlp.inner, x, g); g .*= -1)
NLPModels.cons!(nlp::NegatedModel, x::AbstractVector, c::AbstractVector) = NLPModels.cons!(nlp.inner, x, c)
NLPModels.jac_structure!(nlp::NegatedModel, I::AbstractVector, J::AbstractVector) = NLPModels.jac_structure!(nlp.inner, I, J)
NLPModels.jac_coord!(nlp::NegatedModel, x::AbstractVector, J::AbstractVector) = NLPModels.jac_coord!(nlp.inner, x, J)
NLPModels.jtprod!(nlp::NegatedModel, x::AbstractVector, v::AbstractVector, Jtv::AbstractVector) = NLPModels.jtprod!(nlp.inner, x, v, Jtv)
NLPModels.hess_structure!(nlp::NegatedModel, I::AbstractVector, J::AbstractVector) = NLPModels.hess_structure!(nlp.inner, I, J)
function NLPModels.hess_coord!(nlp::NegatedModel, x::AbstractVector, y::AbstractVector, H::AbstractVector; obj_weight = 1.0)
    return NLPModels.hess_coord!(nlp.inner, x, y, H; obj_weight = -obj_weight)
end
NLPModels.jac_dense!(nlp::NegatedModel, x, J) = NLPModels.jac_dense!(nlp.inner, x, J)
NLPModels.hess_dense!(nlp::NegatedModel, x, y, H; obj_weight = 1.0) = NLPModels.hess_dense!(nlp.inner, x, y, H; obj_weight = -obj_weight)

@testset "Issue #660: sign of the multipliers for a maximization problem" begin
    # x1 <= 0.5 is active at the solution of HS15: fixing x1 = 0.5 does not change it.
    for (lvar, uvar) in (([-Inf, -Inf], [0.5, Inf]), ([0.5, -Inf], [0.5, Inf]))
        nlp_min = MadNLPTests.HS15Model()
        nlp_min.meta.lvar .= lvar
        nlp_min.meta.uvar .= uvar
        nlp_max = NegatedModel(nlp_min)
        sol_min = madnlp(nlp_min; print_level=MadNLP.ERROR)
        sol_max = madnlp(nlp_max; print_level=MadNLP.ERROR)
        @test sol_min.status == sol_max.status == MadNLP.SOLVE_SUCCEEDED
        @test sol_max.objective ≈ -sol_min.objective
        @test sol_max.solution ≈ sol_min.solution
        @test sol_max.multipliers ≈ -sol_min.multipliers
        @test sol_max.multipliers_L ≈ -sol_min.multipliers_L
        @test sol_max.multipliers_U ≈ -sol_min.multipliers_U
        # Stationarity of the problem as written: ∇f + Jᵀy - zl + zu = 0
        for (nlp, sol) in ((nlp_min, sol_min), (nlp_max, sol_max))
            x = sol.solution
            res = NLPModels.grad(nlp, x) + NLPModels.jac(nlp, x)' * sol.multipliers -
                sol.multipliers_L + sol.multipliers_U
            @test maximum(abs, res) <= 1e-6
        end
    end
end

@testset "Issue #430" begin
    # Test MadNLP is working with bound_relax_factor=0
    nlp = MadNLPTests.HS15Model()
    solver = MadNLPSolver(nlp; bound_relax_factor=0.0, print_level=MadNLP.ERROR)
    stats = MadNLP.solve!(solver)
    @test stats.status == MadNLP.SOLVE_SUCCEEDED
end

@kwdef struct UserCallback <: MadNLP.AbstractUserCallback
    counter::Base.RefValue{Int} = Ref(0)
end

function (cb::UserCallback)(solver::MadNLP.AbstractMadNLPSolver, mode)
    cb.counter[] += 1
    return solver.cnt.k <= 3
end

@testset "User-defined callback termination" begin
    nlp = MadNLPTests.HS15Model()
    cb = UserCallback()
    solver = MadNLPSolver(nlp; print_level = MadNLP.ERROR, intermediate_callback=cb)
    stats = MadNLP.solve!(solver)
    @test stats.status == MadNLP.USER_REQUESTED_STOP
    @test solver.cnt.k == 4
    @test cb.counter[] == 5
end

@testset "Warn on option ignore" begin
    pipe = Pipe()
    redirect_stdout(pipe) do
        MadNLPSolver(MadNLPTests.HS15Model(); fake_option = true)
    end
    @test readline(pipe) == "The following options are ignored: "
    @test readline(pipe) == " - fake_option"
end

@testset "Restoration converged at a feasible point" begin
    # robust! entered at the solution of a feasible problem converges at a feasible point.
    function solved()
        solver = MadNLPSolver(MadNLPTests.HS15Model(; x0 = [1.0, 1.0]); print_level = MadNLP.ERROR)
        @test MadNLP.solve!(solver).status == MadNLP.SOLVE_SUCCEEDED
        solver.opt.max_iter = 2000
        return solver
    end

    solver = solved()
    @test MadNLP.robust!(solver) == MadNLP.REGULAR
    @test solver.RR.n_feasible_returns == 1

    # the limit applies to one solve
    MadNLP.reinitialize!(solver)
    @test solver.RR.n_feasible_returns == 0

    # past the limit, such a phase ends the solve
    solver = solved()
    MadNLP.initialize_robust_restorer!(solver)
    solver.RR.n_feasible_returns = MadNLP.MAX_FEASIBLE_RETURNS
    @test MadNLP.robust!(solver) == MadNLP.INFEASIBLE_PROBLEM_DETECTED
end

@testset "Slack reset" begin
    nlp = MadNLPTests.HS15Model(; x0 = [1.0, 1.0])
    results = madnlp(nlp; print_level = MadNLP.ERROR, slack_reset = true)
    @test results.status == MadNLP.SOLVE_SUCCEEDED
    @test results.objective ≈ madnlp(nlp; print_level = MadNLP.ERROR).objective

    solver = MadNLPSolver(nlp; print_level = MadNLP.ERROR, slack_reset = true)
    MadNLP.solve!(solver)
    xs = MadNLP.slack(MadNLP.get_x_trial(solver))
    c = MadNLP.get_c_trial(solver)
    cs = view(c, MadNLP.get_ind_ineq(solver))
    s0 = copy(xs)

    # a slack below g(x) moves up to it, when the rows hold
    cs[1] = 1.0e-3
    MadNLP.reset_slacks!(solver)
    @test xs[1] ≈ s0[1] + 1.0e-3
    @test cs[1] == 0

    # nothing moves when a row is violated
    copyto!(xs, s0)
    cs .= 0
    cs[1] = -1.0 - s0[1] - 1.0e-3
    MadNLP.reset_slacks!(solver)
    @test xs == s0
end

@testset "Barrier decrease after a tiny step" begin
    function mu_after(tiny)
        solver = MadNLPSolver(MadNLPTests.HS15Model(; x0 = [1.0, 1.0]); print_level = MadNLP.ERROR)
        MadNLP.initialize!(solver)
        mu = MadNLP.get_mu(solver)
        # a barrier sub-problem far from solved
        MadNLP.set_inf_pr!(solver, 1.0e3)
        solver.cnt.tiny_step = tiny
        MadNLP._update_monotone!(solver.opt.barrier, solver, 1.0)
        return MadNLP.get_mu(solver) / mu, solver.cnt.tiny_step
    end
    @test mu_after(false) == (1.0, false)
    ratio, flag = mu_after(true)
    @test ratio < 1
    @test !flag

    # the flag does not outlive the iteration under an adaptive barrier, nor a resolve
    nlp = MadNLPTests.HS15Model(; x0 = [1.0, 1.0])
    solver = MadNLPSolver(nlp; print_level = MadNLP.ERROR, barrier = MadNLP.QualityFunctionUpdate(1.0e-8, 10.0))
    @test MadNLP.solve!(solver).status == MadNLP.SOLVE_SUCCEEDED
    @test !solver.cnt.tiny_step
    solver.cnt.tiny_step = true
    MadNLP.reinitialize!(solver)
    @test !solver.cnt.tiny_step
end      
      
# min (x1 - 3)^4 + x2^2 subject to x1 + x2 = 1 written twice: the Jacobian is rank deficient
struct RedundantEqualityModel <: NLPModels.AbstractNLPModel{Float64, Vector{Float64}}
    meta::NLPModels.NLPModelMeta{Float64, Vector{Float64}}
    counters::NLPModels.Counters
end
RedundantEqualityModel() = RedundantEqualityModel(
    NLPModels.NLPModelMeta(2; ncon = 2, nnzj = 4, nnzh = 2, x0 = [-5.0, 9.0], lcon = [1.0, 1.0], ucon = [1.0, 1.0]),
    NLPModels.Counters(),
)
NLPModels.obj(::RedundantEqualityModel, x::AbstractVector) = (x[1] - 3)^4 + x[2]^2
function NLPModels.grad!(::RedundantEqualityModel, x::AbstractVector, g::AbstractVector)
    g[1] = 4 * (x[1] - 3)^3
    g[2] = 2 * x[2]
    return g
end
NLPModels.cons!(::RedundantEqualityModel, x::AbstractVector, c::AbstractVector) = (c .= x[1] + x[2]; c)
function NLPModels.jac_structure!(::RedundantEqualityModel, I::AbstractVector, J::AbstractVector)
    I .= [1, 1, 2, 2]
    J .= [1, 2, 1, 2]
    return I, J
end
NLPModels.jac_coord!(::RedundantEqualityModel, x::AbstractVector, vals::AbstractVector) = (vals .= 1.0; vals)
function NLPModels.hess_structure!(::RedundantEqualityModel, I::AbstractVector, J::AbstractVector)
    I .= [1, 2]
    J .= [1, 2]
    return I, J
end
function NLPModels.hess_coord!(::RedundantEqualityModel, x, y, vals::AbstractVector; obj_weight = 1.0)
    vals[1] = 12 * (x[1] - 3)^2 * obj_weight
    vals[2] = 2 * obj_weight
    return vals
end

@testset "Dual regularization without Hessian perturbation" begin
    solver = MadNLPSolver(RedundantEqualityModel(); print_level = MadNLP.ERROR)
    results = MadNLP.solve!(solver)
    @test results.status == MadNLP.SOLVE_SUCCEEDED
    @test sum(results.solution) ≈ 1 atol = 1.0e-6
    # the dual block needed regularization at every iteration, so the Jacobian is taken as degenerate
    @test solver.inertia_corrector.jac_degenerate
    # and the Hessian was never perturbed
    @test solver.del_w_last == 0

    # a full-rank Jacobian is not taken as degenerate, on the augmented and the condensed system
    for kkt_system in (MadNLP.SparseKKTSystem, MadNLP.SparseCondensedKKTSystem)
        nlp = MadNLP.SparseWrapperModel(Array, MadNLPTests.HS15Model(; x0 = [1.0, 1.0]))
        solver = MadNLPSolver(nlp; print_level = MadNLP.ERROR, kkt_system)
        @test MadNLP.solve!(solver).status == MadNLP.SOLVE_SUCCEEDED
        @test !solver.inertia_corrector.jac_degenerate
    end

    # a failed Cholesky factorization of the condensed system is not a singular dual block
    if Base.USE_GPL_LIBS
        nlp = MadNLP.SparseWrapperModel(Array, MadNLPTests.HS15Model(; x0 = [1.0, 1.0]))
        reference = madnlp(nlp; print_level = MadNLP.ERROR)
        solver = MadNLPSolver(
            nlp; print_level = MadNLP.ERROR,
            kkt_system = MadNLP.SparseCondensedKKTSystem, linear_solver = MadNLP.CHOLMODSolver,
        )
        results = MadNLP.solve!(solver)
        @test results.status == MadNLP.SOLVE_SUCCEEDED
        @test !solver.inertia_corrector.jac_degenerate
        @test results.solution ≈ reference.solution atol = 1.0e-6
    end
end


# counts the tentative watchdog steps of a solve
struct WatchdogSteps <: MadNLP.AbstractUserCallback
    count::Base.RefValue{Int}
end
(cb::WatchdogSteps)(solver, mode) = (MadNLP.get_ftype(solver) == "w" && (cb.count[] += 1); true)

@testset "Watchdog line search" begin
    nlp = MadNLPTests.HS15Model(; x0 = [1.0, 1.0])
    on = madnlp(nlp; print_level = MadNLP.ERROR)
    off = madnlp(nlp; print_level = MadNLP.ERROR, watchdog = false)
    @test on.status == off.status == MadNLP.SOLVE_SUCCEEDED
    @test on.objective ≈ off.objective

    # a watchdog started at every iteration still reaches the same solution
    for trigger in (0, 1)
        r = madnlp(nlp; print_level = MadNLP.ERROR, watchdog_shortened_iter_trigger = trigger)
        @test r.status == MadNLP.SOLVE_SUCCEEDED
        @test r.objective ≈ off.objective atol = 1.0e-6
    end

    # tentative watchdog steps are taken and the solve still reaches the solution
    steps = WatchdogSteps(Ref(0))
    nlp_far = MadNLPTests.HS15Model(; x0 = [-2.0, 1.0])
    r = madnlp(nlp_far; print_level = MadNLP.ERROR, watchdog_shortened_iter_trigger = 0, intermediate_callback = steps)
    @test r.status == MadNLP.SOLVE_SUCCEEDED
    @test steps.count[] > 0
    @test r.objective ≈ madnlp(nlp_far; print_level = MadNLP.ERROR, watchdog = false).objective atol = 1.0e-6

    # the reference is restored exactly
    solver = MadNLPSolver(nlp; print_level = MadNLP.ERROR, watchdog = true, watchdog_shortened_iter_trigger = 0)
    @test MadNLP.solve!(solver).status == MadNLP.SOLVE_SUCCEEDED
    wd = MadNLP.WatchdogState(solver)
    MadNLP.save_watchdog_iterate!(solver, wd)
    # the reference values follow μ: at the saved μ they are unchanged
    varphi_ref, varphi_d_ref = wd.varphi_ref, wd.varphi_d_ref
    MadNLP.update_watchdog_reference!(wd, MadNLP.get_mu(solver))
    @test wd.varphi_ref ≈ varphi_ref
    @test wd.varphi_d_ref ≈ varphi_d_ref
    x = copy(MadNLP.full(MadNLP.get_x(solver)))
    y = copy(MadNLP.get_y(solver))
    MadNLP.full(MadNLP.get_x(solver)) .+= 1.0
    MadNLP.get_y(solver) .+= 1.0
    MadNLP.restore_watchdog_iterate!(solver, wd)
    @test MadNLP.full(MadNLP.get_x(solver)) == x
    @test MadNLP.get_y(solver) == y

    # a filter reset after the save (as by a change of μ) survives the rollback
    MadNLP.save_watchdog_iterate!(solver, wd)
    push!(MadNLP.get_filter(solver), (1.0, 1.0))
    empty!(MadNLP.get_filter(solver))
    push!(MadNLP.get_filter(solver), (MadNLP.get_theta_max(solver), -Inf))
    MadNLP.restore_watchdog_iterate!(solver, wd)
    @test MadNLP.get_filter(solver) == [(MadNLP.get_theta_max(solver), -Inf)]
end


@testset "Barrier parameter floor" begin
    # μ stops at tol / (barrier_tol_factor + 1) when mu_min is smaller
    @test MadNLP.get_mu(1.0e-9, 1.0e-11, 0.2, 1.5, 1.0e-8, 10.0) ≈ 1.0e-8 / 11
    @test MadNLP.get_mu(1.0e-9, 1.0e-6, 0.2, 1.5, 1.0e-8, 10.0) == 1.0e-6
    @test MadNLP.get_mu(1.0, 1.0e-11, 0.2, 1.5, 1.0e-8, 10.0) == 0.2
    # with a loose tol, the floor stays at the default mu_min
    @test MadNLP.get_mu(1.0e-6, 1.0e-11, 0.2, 1.5, 1.0e-3, 10.0) ≈ 1.0e-4 / 11
end
      
@testset "Divergence test on the primal variables" begin
    # From x0 = 0, the termination measure of HS15 reaches about 3e4 while |x| stays below 1.3:
    # the divergence test looks at the variables only, as Ipopt does.
    solver = MadNLPSolver(MadNLPTests.HS15Model(); print_level = MadNLP.ERROR, diverging_iterates_tol = 1e3)
    @test MadNLP.solve!(solver).status == MadNLP.SOLVE_SUCCEEDED
    solver = MadNLPSolver(MadNLPTests.HS15Model(); print_level = MadNLP.ERROR, diverging_iterates_tol = 1.0)
    @test MadNLP.solve!(solver).status == MadNLP.DIVERGING_ITERATES
end

@testset "Original constraint violation" begin
    solver = MadNLPSolver(MadNLPTests.HS15Model(; x0 = [1.0, 1.0]); print_level = MadNLP.ERROR)
    @test MadNLP.solve!(solver).status == MadNLP.SOLVE_SUCCEEDED
    c = MadNLP.get_c(solver)
    cs = view(c, MadNLP.get_ind_ineq(solver))
    s = MadNLP.slack(MadNLP.get_x(solver))

    # a slack moved away from g(x) inside the bounds on a row with no multiplier: a slack
    # residual, no violation
    y = view(MadNLP.get_y(solver), MadNLP.get_ind_ineq(solver))
    y .= 0
    s .+= 1.0e-3
    cs .-= 1.0e-3
    @test MadNLP.get_inf_pr(c) >= 1.0e-3
    @test MadNLP.get_inf_pr_orig(solver) < 1.0e-6

    # with a multiplier the residual counts, weighted by it
    y .= 2.0
    @test MadNLP.get_inf_pr_orig(solver) ≈ 2.0e-3
    y .= 0

    # g(x) below its lower bound: a violation
    cs .-= 2.0
    @test MadNLP.get_inf_pr_orig(solver) > 1.0
end
      
@testset "Filter margins" begin
    filter = Tuple{Float64, Float64}[]
    MadNLP.augment_filter!(filter, 2.0, 3.0, 0.1, 0.25)
    @test filter[1] == (1.8, 2.5)
end

@testset "Instances of a solver" begin
    solver = MadNLPSolver(MadNLPTests.HS15Model(); print_level = MadNLP.ERROR)
    # a solver of one problem is its own instance
    @test MadNLP.instances(solver) === (solver,)
    @test MadNLP.batch_size(solver) == 1
    # the solve loop sweeps over the instances until none is running; a sweep of a solver in
    # the regular phase is one iteration
    MadNLP.set_status!(solver, MadNLP.initialize!(solver))
    @test MadNLP.is_running(solver)
    MadNLP.sweep!(solver)
    @test solver.cnt.k == 1
    while MadNLP.is_running(solver)
        MadNLP.sweep!(solver)
    end
    stats = MadNLP.MadNLPExecutionStats(solver)
    MadNLP.update!(stats, solver)
    reference = madnlp(MadNLPTests.HS15Model(); print_level = MadNLP.ERROR)
    @test stats.status == reference.status
    @test stats.iter == reference.iter
    @test stats.solution == reference.solution
    @test stats.objective == reference.objective
    # checking the instances of a single solver does not allocate
    running(s) = any(MadNLP.is_running, MadNLP.instances(s))
    running(solver)
    @test (@allocated running(solver)) == 0
end

# x / y at (0, 0): the objective is NaN at the starting point
function nan_objective_model()
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, x, start = 0.0)
    MadNLPTests.@variable(m, y, start = 0.0)
    MadNLPTests.@objective(m, Min, x / y)
    return MadNLP.SparseWrapperModel(Array, MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m))
end

@testset "Batch of instances" begin
    models = [MadNLPTests.HS15Model(; x0 = x0) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0])]
    same(a, b) = a.status == b.status && a.iter == b.iter && a.objective == b.objective &&
        a.solution == b.solution && a.multipliers == b.multipliers
    # options are built anew for every solve: a barrier rule passed as an option keeps the
    # state of the solve that used it
    for options in (
            () -> (;), () -> (; preset = MadNLP.ShiftedPreset), () -> (; preset = MadNLP.CondensedPreset),
            () -> (; barrier = MadNLP.LOQOUpdate()), () -> (; barrier = MadNLP.QualityFunctionUpdate()),
        )
        batch = MadNLPBatchSolver(models; print_level = MadNLP.ERROR, options()...)
        @test MadNLP.batch_size(batch) == 3
        @test MadNLP.instances(batch) === batch.instances
        # each instance has its own state, that of a barrier rule passed as an option included
        @test batch.instances[1].opt.barrier !== batch.instances[2].opt.barrier
        # each instance follows its own solve, bit for bit
        results = solve!(batch)
        @test all(same(result, madnlp(model; print_level = MadNLP.ERROR, options()...)) for (model, result) in zip(models, results))
    end
    @test all(splat(same), zip(madnlp(models; print_level = MadNLP.ERROR), [madnlp(m; print_level = MadNLP.ERROR) for m in models]))
    # an exception stops the instance that raised it only, with the status of its own solve
    mixed = [models[1], nan_objective_model(), models[2]]
    results = madnlp(mixed; print_level = MadNLP.ERROR)
    @test results[2].status == madnlp(mixed[2]; print_level = MadNLP.ERROR).status
    @test results[2].status in (MadNLP.INVALID_NUMBER_OBJECTIVE, MadNLP.INVALID_NUMBER_GRADIENT)
    @test same(results[1], madnlp(models[1]; print_level = MadNLP.ERROR))
    @test same(results[3], madnlp(models[2]; print_level = MadNLP.ERROR))
    @test_throws ArgumentError MadNLPBatchSolver(similar(models, 0))
end

@testset "Batch model" begin
    models = [MadNLPTests.HS15Model(; x0 = x0) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0])]
    bm = MadNLP.BatchedModels(models)
    B = length(models)
    @test NLPModels.get_nbatch(bm) == B && bm.meta.nvar == 2 && bm.meta.ncon == 2
    @test bm.meta.x0 == reduce(hcat, NLPModels.get_x0.(models))
    @test all(MadNLP.instance_model(bm, b) === models[b] for b in 1:B)
    # the batch evaluations evaluate each model, column by column
    X = [1.0 -0.5 2.0; 0.5 1.5 -1.0]
    Y = [0.3 -1.0 2.0; 1.5 0.2 -0.7]
    w = [1.0, 0.5, 2.0]
    @test NLPModels.obj!(bm, X, zeros(B)) == [NLPModels.obj(m, X[:, b]) for (b, m) in enumerate(models)]
    @test NLPModels.grad!(bm, X, zeros(2, B)) == reduce(hcat, [NLPModels.grad(m, X[:, b]) for (b, m) in enumerate(models)])
    @test NLPModels.cons!(bm, X, zeros(2, B)) == reduce(hcat, [NLPModels.cons(m, X[:, b]) for (b, m) in enumerate(models)])
    nnzj, nnzh = bm.meta.nnzj, bm.meta.nnzh
    @test NLPModels.jac_coord!(bm, X, zeros(nnzj, B)) == reduce(hcat, [NLPModels.jac_coord(m, X[:, b]) for (b, m) in enumerate(models)])
    @test NLPModels.hess_coord!(bm, X, Y, w, zeros(nnzh, B)) ==
        reduce(hcat, [NLPModels.hess_coord(m, X[:, b], Y[:, b]; obj_weight = w[b]) for (b, m) in enumerate(models)])
    @test NLPModels.jac_structure!(bm, zeros(Int, nnzj), zeros(Int, nnzj)) == NLPModels.jac_structure(models[1])
    # a batch model solves as the vector of its instances
    same(a, b) = a.status == b.status && a.iter == b.iter && a.objective == b.objective && a.solution == b.solution
    @test all(splat(same), zip(madnlp(bm; print_level = MadNLP.ERROR), madnlp(models; print_level = MadNLP.ERROR)))
    # the models of a batch have one structure
    @test_throws ArgumentError MadNLP.BatchedModels([models[1], nan_objective_model()])
end

function infeasible_jump_model()
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, x[1:2], start = 1.0)
    MadNLPTests.@constraint(m, x[1]^2 + x[2]^2 <= 1.0)
    MadNLPTests.@constraint(m, x[1] + x[2] >= 3.0)
    MadNLPTests.@objective(m, Min, x[1]^2 - x[2]^2)
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end

function nonconvex_jump_model()
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, x[1:2], start = 0.1)
    MadNLPTests.@constraint(m, x[1]^2 + x[2]^2 <= 2.0)
    MadNLPTests.@objective(m, Min, -x[1]^2 - 2 * x[2]^2 + x[1])
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end

@testset "Batch linear solver" begin
    # the scheduler runs the requests of its tasks together, once every task waits or has finished
    scheduler = MadNLP.BatchScheduler()
    record!(log, items) = push!(log, collect(items))
    rounds = Vector{Int}[]
    MadNLP.run_tasks!(scheduler, 1:3) do i
        foreach(_ -> MadNLP.request!(record!, scheduler, rounds, i), 1:i)
    end
    @test sort.(rounds) == [[1, 2, 3], [2, 3], [3]]
    # one call per kind of request in each round
    calls = Any[]
    first!(log, items) = push!(log, (:first, collect(items)))
    second!(log, items) = push!(log, (:second, collect(items)))
    MadNLP.run_tasks!(scheduler, 1:2) do i
        MadNLP.request!(i == 1 ? first! : second!, scheduler, calls, i)
        MadNLP.request!(i == 1 ? second! : first!, scheduler, calls, i)
    end
    @test length(calls) == 4 && Set(calls) == Set([(:first, [1]), (:second, [2]), (:second, [1]), (:first, [2])])
    # an exception stops the task that raised it; the others finish, then it is rethrown
    failing!(log, items) = error("failed")
    finished = Int[]
    @test_throws ErrorException MadNLP.run_tasks!(scheduler, 1:2) do i
        i == 1 && MadNLP.request!(failing!, scheduler, nothing, i)
        push!(finished, i)
    end
    @test finished == [2]
    # outside of run_tasks!, a request runs at once
    once = Vector{Int}[]
    MadNLP.request!(record!, scheduler, once, 7)
    @test once == [[7]]

    # with a batch linear solver, each instance follows its own solve, bit for bit: here with
    # inertia corrections (nonconvex) and the restoration phase (infeasible)
    models = [
        MadNLPTests.HS15Model(; x0 = [1.0, 1.0]), MadNLPTests.HS15Model(; x0 = [-2.0, 1.0]),
        nonconvex_jump_model(), infeasible_jump_model(),
    ]
    # isequal: NaN equals NaN, for the instance whose objective is not finite
    same(a, b) = a.status == b.status && a.iter == b.iter && isequal(a.objective, b.objective) &&
        isequal(a.solution, b.solution) && isequal(a.multipliers, b.multipliers)
    for options in (
            () -> (;), () -> (; preset = MadNLP.ShiftedPreset), () -> (; preset = MadNLP.CondensedPreset),
            () -> (; barrier = MadNLP.QualityFunctionUpdate()),
        )
        batch = MadNLPBatchSolver(models; batch_linear_solver = MadNLP.LoopBatchSolver, print_level = MadNLP.ERROR, options()...)
        @test batch.linear_solver isa MadNLP.LoopBatchSolver{Float64}
        @test length(batch.linear_solver.solvers) >= length(models)
        results = solve!(batch)
        @test all(same(result, madnlp(model; print_level = MadNLP.ERROR, options()...)) for (model, result) in zip(models, results))
    end
    @test madnlp(models[4]; print_level = MadNLP.ERROR).status == MadNLP.INFEASIBLE_PROBLEM_DETECTED
    # a member solves a vector or a matrix of right-hand sides as its own solver does
    A = [4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0]
    loop = MadNLP.LoopBatchSolver{Float64}(MadNLP.BatchScheduler())
    member = MadNLP.add_member!(loop, MadNLP.LapackCPUSolver, A; opt = MadNLP.default_options(MadNLP.LapackCPUSolver))
    MadNLP.factorize!(member)
    b = [1.0, 2.0, 3.0]
    B = [1.0 0.0; 2.0 1.0; 3.0 -1.0]
    @test MadNLP.solve_linear_system!(member, copy(b)) ≈ A \ b
    @test MadNLP.solve_linear_system!(member, copy(B)) ≈ A \ B
    # an exception stops the instance that raised it only
    mixed = [models[1], nan_objective_model(), models[3]]
    results = madnlp(mixed; batch_linear_solver = MadNLP.LoopBatchSolver, print_level = MadNLP.ERROR)
    @test all(same(result, madnlp(model; print_level = MadNLP.ERROR)) for (model, result) in zip(mixed, results))
end

# A batch model that is not a BatchedModels: it forwards the batch API to one, so its instances
# are evaluated through the batch API.
struct ForwardingBatchModel{T, MT, M <: NLPModels.AbstractBatchNLPModel{T, MT}} <: NLPModels.AbstractBatchNLPModel{T, MT}
    inner::M
    meta::NLPModels.BatchNLPModelMeta{T, MT}
end
ForwardingBatchModel(inner::NLPModels.AbstractBatchNLPModel) = ForwardingBatchModel(inner, inner.meta)
NLPModels.obj!(m::ForwardingBatchModel, bx::AbstractMatrix, bf::AbstractVector) = NLPModels.obj!(m.inner, bx, bf)
NLPModels.grad!(m::ForwardingBatchModel, bx::AbstractMatrix, bg::AbstractMatrix) = NLPModels.grad!(m.inner, bx, bg)
NLPModels.cons!(m::ForwardingBatchModel, bx::AbstractMatrix, bc::AbstractMatrix) = NLPModels.cons!(m.inner, bx, bc)
NLPModels.jac_coord!(m::ForwardingBatchModel, bx::AbstractMatrix, bj::AbstractMatrix) = NLPModels.jac_coord!(m.inner, bx, bj)
NLPModels.hess_coord!(m::ForwardingBatchModel, bx::AbstractMatrix, by::AbstractMatrix, w::AbstractVector, bh::AbstractMatrix) =
    NLPModels.hess_coord!(m.inner, bx, by, w, bh)
NLPModels.jac_structure!(m::ForwardingBatchModel, rows::AbstractVector, cols::AbstractVector) =
    NLPModels.jac_structure!(m.inner, rows, cols)
NLPModels.hess_structure!(m::ForwardingBatchModel, rows::AbstractVector, cols::AbstractVector) =
    NLPModels.hess_structure!(m.inner, rows, cols)

# a maximization problem with a fixed variable (`fixed`) and bounds
function fixed_max_jump_model(fixed, start)
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, -3 <= x[1:2] <= 4, start = start)
    MadNLPTests.@variable(m, z == fixed)
    MadNLPTests.@constraint(m, x[1] + x[2] + z <= 3.0)
    MadNLPTests.@constraint(m, x[1] * x[2] == z)
    MadNLPTests.@objective(m, Max, -(x[1] - 1)^2 - (x[2] - z)^2 + z * x[1])
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end

@testset "Batch storage" begin
    # isequal: NaN equals NaN, for an instance whose objective is not finite
    same(a, b) = a.status == b.status && a.iter == b.iter && isequal(a.objective, b.objective) &&
        isequal(a.solution, b.solution) && isequal(a.multipliers, b.multipliers)
    started(model, x0) = (model.meta.x0 .= x0; model)
    starts = ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0])
    B = length(starts)
    # MadNLPTests.HS15Model declares a dense Jacobian and Hessian
    dense = [MadNLPTests.HS15Model(; x0 = x0) for x0 in starts]
    hs15 = [MadNLP.MadNLPCore.HS15Model(; x0 = x0) for x0 in starts]
    # instances with inertia corrections (nonconvex) and with the restoration phase (infeasible)
    nonconvex = [started(nonconvex_jump_model(), x0) for x0 in ([0.1, 0.1], [0.5, -0.3], [-0.2, 0.4])]
    infeasible = [started(infeasible_jump_model(), x0) for x0 in ([1.0, 1.0], [0.5, 2.0], [2.0, 0.5])]

    # each instance of a batch model follows its own solve, bit for bit
    for models in (hs15, dense, nonconvex, infeasible), batch_linear_solver in (nothing, MadNLP.LoopBatchSolver),
            options in ((;), (; preset = MadNLP.ShiftedPreset), (; preset = MadNLP.CondensedPreset))
        batch = MadNLPBatchSolver(MadNLP.BatchedModels(models); batch_linear_solver, print_level = MadNLP.ERROR, options...)
        @test batch.model isa MadNLP.BatchedModels && batch.storage isa MadNLP.BatchStorage
        @test all(instance.nlp isa MadNLP.BatchInstanceModel{Float64, Vector{Float64}} for instance in batch.instances)
        @test isconcretetype(eltype(batch.instances))
        @test (batch.linear_solver === nothing) == (batch_linear_solver === nothing)
        @test (batch.instances[1].kkt isa MadNLP.DenseCondensedKKTSystem) == (models === dense)
        results = solve!(batch)
        @test all(same(result, madnlp(model; print_level = MadNLP.ERROR, options...)) for (model, result) in zip(models, results))
    end
    @test any(r -> r.status == MadNLP.INFEASIBLE_PROBLEM_DETECTED, madnlp(MadNLP.BatchedModels(infeasible); print_level = MadNLP.ERROR))
    # with the vectors of the inertia-free regularization
    options = (; inertia_correction_method = MadNLP.InertiaFree, print_level = MadNLP.ERROR)
    @test all(splat(same), zip(madnlp(MadNLP.BatchedModels(nonconvex); options...), [madnlp(model; options...) for model in nonconvex]))
    # a batch of models has no batch model and no storage
    batch = MadNLPBatchSolver(hs15; print_level = MadNLP.ERROR)
    @test batch.model === nothing && batch.storage === nothing

    # the vectors of the instances are the columns of the arrays of the storage
    vectors = (
        s -> MadNLP.full(s.x), s -> MadNLP.primal(s.x), s -> MadNLP.variable(s.x), s -> MadNLP.slack(s.x),
        s -> s.y, s -> s.c, s -> s.kkt.pr_diag, s -> s.kkt.du_diag, s -> s.kkt.l_diag, s -> MadNLP.full(s.d),
        s -> MadNLP.dual(s.d), s -> MadNLP.dual_lb(s.d), s -> s.cb.con_scale,
    )
    # with the values of the compressed matrices of the sparse KKT systems
    sparse = (vectors..., s -> s.kkt.hess, s -> s.kkt.jac, s -> s.kkt.hess_com.nzval, s -> s.kkt.aug_com.nzval)
    coo = (sparse..., s -> s.kkt.aug_raw.V, s -> s.kkt.jac_com.nzval)
    condensed = (sparse..., s -> s.kkt.jt_csc.nzval)
    for (models, vectors, options) in (
            (dense, vectors, (;)), (hs15, coo, (;)), (hs15, condensed, (; preset = MadNLP.CondensedPreset)),
            (hs15, coo, (; preset = MadNLP.ShiftedPreset)),
            (hs15, coo, (; inertia_correction_method = MadNLP.InertiaFree)),
            (hs15, coo, (; kkt_system = MadNLP.SparseUnreducedKKTSystem, linear_solver = MadNLP.LDLSolver)),
        )
        batch = MadNLPBatchSolver(MadNLP.BatchedModels(models); print_level = MadNLP.ERROR, options...)
        storage = batch.storage
        for vector in vectors
            a1 = vector(batch.instances[1])
            A = MadNLP.batch_array(storage, a1)
            @test A isa AbstractMatrix{Float64} && size(A) == (length(a1), B)
            for (b, instance) in enumerate(batch.instances)
                a = vector(instance)
                @test a isa Vector{Float64}
                @test pointer(a) == pointer(view(A, :, b))
                A[end, b] = 100.0 + b
                @test a[end] == 100.0 + b
                a[1] = -100.0 - b
                @test A[1, b] == -100.0 - b
            end
        end
        # a whole vector is a slot of the storage reshaped, a part of one is a view of its rows
        @test MadNLP.batch_array(storage, batch.instances[1].y) isa Matrix{Float64}
        @test MadNLP.batch_array(storage, MadNLP.dual(batch.instances[1].d)) isa SubArray
        in_coo = hasproperty(batch.instances[1].kkt, :aug_raw) # the diagonals are parts of the values of the KKT matrix
        @test MadNLP.batch_array(storage, batch.instances[1].kkt.du_diag) isa (in_coo ? SubArray : Matrix{Float64})
        models === dense || @test MadNLP.batch_array(storage, batch.instances[1].kkt.aug_com.nzval) isa Matrix{Float64}
        # only the vectors of the first instance that are in the storage have a matrix
        @test_throws ArgumentError MadNLP.batch_array(storage, batch.instances[2].y)
        @test_throws ArgumentError MadNLP.batch_array(storage, zeros(2))
        @test size(MadNLP.batch_array(storage, Float64[])) == (0, B)
        # once the instances are built, their models allocate ordinary arrays
        @test_throws ArgumentError MadNLP.batch_array(storage, MadNLP.create_array(batch.instances[1].nlp, 2))
        @test_throws ArgumentError MadNLP.build_instance!(() -> nothing, storage, 1)
    end
    # after the solve too: the columns of the matrix of the primal variables are the solutions
    for models in (hs15, dense)
        batch = MadNLPBatchSolver(MadNLP.BatchedModels(models); print_level = MadNLP.ERROR)
        X = MadNLP.batch_array(batch.storage, MadNLP.variable(batch.instances[1].x))
        Y = MadNLP.batch_array(batch.storage, batch.instances[1].y)
        results = solve!(batch)
        @test all(X[:, b] == results[b].solution for b in 1:B)
        @test all(pointer(view(X, :, b)) == pointer(MadNLP.variable(batch.instances[b].x)) for b in 1:B)
        @test all(Y[:, b] == batch.instances[b].y for b in 1:B)
        @test all(same(result, madnlp(model; print_level = MadNLP.ERROR)) for (model, result) in zip(models, results))
    end

    # the instances of a batch have one structure: the same bounds are infinite, the same
    # variables fixed, the same constraints equalities
    bounded(f!) = (m = MadNLP.MadNLPCore.HS15Model(); f!(m.meta); m)
    @test_throws ArgumentError MadNLPBatchSolver(MadNLP.BatchedModels([hs15[1], bounded(meta -> meta.uvar[2] = 1.0)]))
    @test_throws ArgumentError MadNLPBatchSolver(MadNLP.BatchedModels([hs15[1], bounded(meta -> meta.lcon[1] = -Inf)]))
    @test_throws ArgumentError madnlp(MadNLP.BatchedModels([bounded(meta -> meta.lvar[1] = 0.5), hs15[1]]))
    ranged = [bounded(meta -> meta.ucon[1] = ucon) for ucon in (2.0, 1.0)] # the second one is an equality
    @test_throws ArgumentError MadNLPBatchSolver(MadNLP.BatchedModels(ranged))
    @test MadNLPBatchSolver(MadNLP.BatchedModels([ranged[1], bounded(meta -> meta.ucon[1] = 3.0)]); print_level = MadNLP.ERROR) isa MadNLPBatchSolver
    # the instances allocate vectors of the same lengths in the same order
    bm = MadNLP.BatchedModels(hs15)
    for lengths in ((3, 5), (3,), (3, 4, 1))
        storage = MadNLP.BatchStorage(bm)
        i1, i2 = MadNLP.batch_instances(bm, storage)
        @test_throws ArgumentError MadNLP.build_instance!(() -> nothing, storage, 2)
        v = MadNLP.build_instance!(() -> map(n -> MadNLP.create_array(i1, n), (3, 4)), storage, 1)
        @test length.(v) == (3, 4) && size(MadNLP.batch_array(storage, v[2])) == (4, B)
        @test_throws ArgumentError MadNLP.build_instance!(() -> map(n -> MadNLP.create_array(i2, n), lengths), storage, 2)
    end

    # a batch model that is not a BatchedModels is evaluated through the batch API, in
    # coordinates (so with a sparse KKT system, whatever its models declare)
    for models in (hs15, nonconvex, infeasible)
        fm = ForwardingBatchModel(MadNLP.BatchedModels(models))
        batch = MadNLPBatchSolver(fm; print_level = MadNLP.ERROR)
        @test batch.model === fm && all(instance.nlp.inner isa MadNLP.BatchColumnModel for instance in batch.instances)
        @test all(same(result, madnlp(model; print_level = MadNLP.ERROR)) for (model, result) in zip(models, solve!(batch)))
        # between two evaluations, the points of the batch are the starting points
        @test batch.instances[1].nlp.inner.scratch.x == fm.meta.x0
        @test all(splat(same), zip(madnlp(fm; print_level = MadNLP.ERROR), madnlp(models; print_level = MadNLP.ERROR)))
    end
    batch = MadNLPBatchSolver(ForwardingBatchModel(MadNLP.BatchedModels(dense)); print_level = MadNLP.ERROR)
    @test batch.instances[1].kkt isa MadNLP.SparseKKTSystem
    @test all(r -> r.status == MadNLP.SOLVE_SUCCEEDED, solve!(batch))
    # fixed variables and a maximization: each instance equals its single solve, through the
    # models of the batch and through the batch API, whose model has no product with the
    # transposed Jacobian (the multipliers of the fixed variables need one)
    same_nan(a, b) = a.status == b.status && a.iter == b.iter && isequal(a.objective, b.objective) &&
        isequal(a.solution, b.solution) && isequal(a.multipliers, b.multipliers) &&
        isequal(a.multipliers_L, b.multipliers_L) && isequal(a.multipliers_U, b.multipliers_U)
    fixed_models() = [fixed_max_jump_model(fixed, start) for (fixed, start) in ((0.5, 0.2), (1.0, -0.4), (0.25, 1.5))]
    singles = [madnlp(m; print_level = MadNLP.ERROR) for m in fixed_models()]
    @test all(r.status == MadNLP.SOLVE_SUCCEEDED for r in singles)
    @test all(splat(same_nan), zip(madnlp(MadNLP.BatchedModels(fixed_models()); print_level = MadNLP.ERROR), singles))
    no_products = let inner = MadNLP.BatchedModels(fixed_models())
        meta = NLPModels.BatchNLPModelMeta{Float64, Matrix{Float64}}(
            inner.meta.nbatch, inner.meta.nvar; x0 = inner.meta.x0, lvar = inner.meta.lvar, uvar = inner.meta.uvar,
            ncon = inner.meta.ncon, y0 = inner.meta.y0, lcon = inner.meta.lcon, ucon = inner.meta.ucon,
            nnzj = inner.meta.nnzj, nnzh = inner.meta.nnzh, minimize = inner.meta.minimize,
            jprod_available = false, jtprod_available = false, hprod_available = false,
        )
        ForwardingBatchModel(inner, meta)
    end
    @test all(splat(same_nan), zip(madnlp(no_products; print_level = MadNLP.ERROR), singles))
    # the batch API with the instances running as tasks (a batch linear solver)
    @test all(splat(same_nan), zip(madnlp(no_products; batch_linear_solver = MadNLP.LoopBatchSolver, print_level = MadNLP.ERROR), singles))
    # batch_array needs a vector of the storage or a contiguous part that is an array itself
    stored = MadNLPBatchSolver(MadNLP.BatchedModels(fixed_models()); print_level = MadNLP.ERROR)
    y1 = MadNLP.get_y(stored.instances[1])
    @test size(MadNLP.batch_array(stored.storage, y1)) == (length(y1), 3)
    @test_throws ArgumentError MadNLP.batch_array(stored.storage, view(y1, 1:1:2))
    @test_throws ArgumentError MadNLP.batch_array(stored.storage, view(y1, [1, 2]))
end
