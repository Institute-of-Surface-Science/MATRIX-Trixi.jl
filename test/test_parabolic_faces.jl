@testitem "Normal parabolic flux: TreeMesh and DGMulti" tags=[:parabolic_part1] begin
    # A non-unit face length detects missing or duplicated surface Jacobians.
    function check_flux(mesh, dg, boundaries, expected)
        equations = LinearDiffusionEquation2D(0.5)
        affine(x, t, equations) = SVector(x[1] + 2 * x[2])
        dirichlet = BoundaryConditionDirichlet(affine)
        conditions = NamedTuple{boundaries}(ntuple(_ -> dirichlet, 4))
        for scheme in (ParabolicFormulationLocalDG(1.0),
                       ParabolicFormulationBassiRebay1())
            semi = SemidiscretizationParabolic(mesh, equations, affine, dg;
                                               solver_parabolic = scheme,
                                               boundary_conditions = conditions)
            u = semidiscretize(semi, (0.0, 0.1)).u0
            du = similar(u)
            Trixi.rhs_parabolic!(du, u, semi, 0.0)
            function integral(names, variable = NormalParabolicFlux())
                quantity = AnalysisSurfaceIntegral(names, variable)
                return Trixi.analyze(quantity, du, u, 0.0, semi)
            end
            for (name, value) in zip(boundaries, expected)
                @test integral((name,)) ≈ value atol=1.0e-12
            end
            @test integral(boundaries) ≈ 0.0 atol=1.0e-12
            @test integral((boundaries[2],), NormalParabolicFlux(1; factor = -1)) ≈
                  -expected[2]
            @test_throws ArgumentError integral((:unknown,))
            @test_throws ArgumentError integral(boundaries, NormalParabolicFlux(2))
        end
    end

    tree = TreeMesh((0.0, 0.0), (3.0, 3.0); initial_refinement_level = 1,
                    n_cells_max = 32, periodicity = false)
    check_flux(tree, DGSEM(polydeg = 2), (:x_neg, :x_pos, :y_neg, :y_pos),
               (-1.5, 1.5, -3.0, 3.0))

    tags = (; left = x -> abs(x[1]) < 1.0e-12, right = x -> x[1] ≈ 2,
            bottom = x -> abs(x[2]) < 1.0e-12, top = x -> x[2] ≈ 3)
    for element_type in (Quad(), Tri())
        dg = DGMulti(; polydeg = 2, element_type)
        mesh = DGMultiMesh(dg, (2, 2); coordinates_min = (0.0, 0.0),
                           coordinates_max = (2.0, 3.0), is_on_boundary = tags)
        check_flux(mesh, dg, keys(tags), (-1.5, 1.5, -2.0, 2.0))
    end
end

@testitem "DGMulti LDG: element coefficients and interior transfer" tags=[:parabolic_part1] begin
    # Two equal cells with distinct coefficients at a shared coordinate. A
    # coordinate-only lookup cannot distinguish the two traces at x = 1.
    struct TwoCells{F} <: Trixi.AbstractDiffusivityCoefficient
        condition::F
        scale::Tuple{Float64, Float64}
    end
    Trixi.have_constant_diffusivity(::TwoCells) = Trixi.False()
    Trixi.have_space_time_dependent_flux(::TwoCells) = Trixi.True()
    Trixi.diffusivity_upper_bound(::TwoCells) = 4.0
    const Equation = LinearDiffusionEquation1D{<:TwoCells}
    Trixi.dgmulti_gradient_variable(u, e, eq::Equation) = u / eq.diffusivity.scale[e]
    Trixi.dgmulti_element_diffusivity(::Equation, e, t) = e * (1 + t)
    Trixi.dgmulti_interface_condition(eq::Equation, idM, idP) = eq.diffusivity.condition

    dg = DGMulti(polydeg = 2, element_type = Line())
    tags = (; left = x -> abs(x[1]) < 1.0e-12, right = x -> x[1] ≈ 2)
    mesh = DGMultiMesh(dg, (2,); coordinates_min = (0.0,), coordinates_max = (2.0,),
                       is_on_boundary = tags)
    function evaluate(coefficient, initial, boundary, t; penalty = 2.0)
        equations = LinearDiffusionEquation1D(coefficient)
        semi = SemidiscretizationParabolic(mesh, equations, initial, dg;
                                           boundary_conditions = (; left = boundary,
                                                                  right = boundary),
                                           solver_parabolic = ParabolicFormulationLocalDG(penalty))
        u = semidiscretize(semi, (0.0, 1.0)).u0
        du = similar(u)
        Trixi.rhs_parabolic!(du, u, semi, t)
        return semi, du
    end

    # A slope jump of 2:1 makes the flux continuous for every stage time.
    kink(x, t, eq) = SVector(min(x[1], 1.0) + max(x[1] - 1, 0.0) / 2)
    for t in (0.0, 0.25)
        semi, du = evaluate(TwoCells(nothing, (1.0, 1.0)), kink,
                            BoundaryConditionDirichlet(kink), t)
        @test maximum(abs, du) < 1.0e-11
        @test Trixi.dgmulti_parabolic_face_integrals(semi, 2).normal_flux ≈ 1 + t
        @test_throws ArgumentError Trixi.dgmulti_parabolic_face_integrals(semi, 0)
        @test_throws ArgumentError Trixi.dgmulti_parabolic_face_integrals(semi, 5)
        @test_throws ArgumentError Trixi.dgmulti_parabolic_face_integrals(semi, 1, 2)
    end

    # A jump in the transformed state must not create a gradient or penalty
    # across a prescribed-flux interface, even when the prescribed flux is zero.
    insulated = BoundaryConditionNeumann((x, t, eq) -> SVector(0.0))
    uniform(x, t, eq) = SVector(2.0)
    # Subtract two otherwise identical runs. At the interior face the jump is
    # -1, Jf/J = 2, and the larger coefficient is 2.5 at this stage time.
    jump_flux = map((1.0, 2.0)) do penalty
        semi, _ = evaluate(TwoCells(nothing, (1.0, 2.0)), uniform, insulated, 0.25;
                           penalty)
        Trixi.dgmulti_parabolic_face_integrals(semi, 2).normal_flux
    end
    @test jump_flux[2] - jump_flux[1] ≈ -5.0

    for k in (0.0, 0.5)
        transfer = (a, b, i, j, t, eq) -> k * (1 + t) * (b - a)
        semi, du = evaluate(TwoCells(transfer, (1.0, 2.0)), uniform, insulated, 0.25)
        left = Trixi.dgmulti_parabolic_face_integrals(semi, 2)
        right = Trixi.dgmulti_parabolic_face_integrals(semi, 3)
        @test left.measure ≈ right.measure ≈ 1.0
        @test left.trace ≈ 2.0
        @test right.trace ≈ 1.0
        @test left.normal_flux ≈ -1.25 * k atol=1.0e-13
        @test right.normal_flux ≈ 1.25 * k atol=1.0e-13
        @test only(Trixi.integrate((u, eq) -> u, du, semi; normalize = false)) ≈
              0.0 atol=1.0e-12
        if iszero(k)
            @test maximum(abs, du) < 1.0e-11
        end
    end
end
