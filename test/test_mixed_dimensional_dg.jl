@testitem "Bernstein SIPG: affine triangle transmission" tags=[:parabolic_part1] begin
    using LinearAlgebra: Diagonal, Symmetric, isposdef, norm
    const DG = Trixi.MixedDimensionalDG
    x = [0.0 0.5 1.0 0.0 0.5 1.0; 0.0 0.0 0.0 1.0 1.0 1.0]
    # Reverse the orientation of every second triangle.
    cells = [1 2 5; 1 4 5; 2 3 6; 2 5 6]
    for p in 1:5
        ref = DG.reference(p)
        rule = DG.volume_rule(p)
        @test rule.V' * Diagonal(rule.weights) * rule.V ≈ ref.mass
        @test all(>(0), rule.weights)
        @test sum(rule.weights) ≈ 1
        @test all(v -> isapprox(v, 1), sum(rule.V; dims = 2))
        edges = [1 4; 3 6]
        d = 0.01
        op = DG.assemble(x, cells, [1.0, 1.0, d, d], edges, p)
        @test sum(op.z) ≈ 1
        @test sum(op.trace.measures) ≈ 2
        @test norm(op.K * ones(op.n), Inf) < 1.0e-12
        @test isposdef(Symmetric(op.M + op.K))

        # A continuous piecewise linear state of constant current. The
        # boundary load must be the entire residual for every tested order.
        flux = inv(0.5 + 0.5 / d)
        exact(t) = 1 - flux * (min(t, 0.5) + max(0.0, t - 0.5) / d)
        V = DGMulti(polydeg = p, element_type = Tri()).basis.V1
        u = vec(ref.B \ exact.(V * permutedims(x[1, cells])))
        boundary = op.trace.values * u
        load = op.trace.values' *
               (op.trace.measures .* ifelse.(boundary .> 0.5, flux, -flux))
        @test norm(op.K * u - load, Inf) < 1.0e-11
    end
    @test_throws ArgumentError DG.assemble(x, cells, ones(4), [1 4; 4 1], 2)
    @test_throws ArgumentError DG.assemble(x, cells, ones(4), [1 4], 0)
    @test_throws ArgumentError DG.assemble(x, cells, ones(4), [1 4], 2; penalty = Inf)
    @test_throws ArgumentError DG.assemble(x, [1 2 3], [1.0], [1 2], 2)
end

@testitem "Mixed-dimensional DG: physical capacity and exact normal resistance" tags=[:parabolic_part1] begin
    using LinearAlgebra: dot, norm, Symmetric, isposdef
    const DG = Trixi.MixedDimensionalDG
    x = [0.0 0.5 1.0 0.0 0.5 1.0; 0.0 0.0 0.0 1.0 1.0 1.0]
    cells = [1 2 5; 1 4 5; 2 3 6; 2 5 6]
    w, d, partition = 0.04, 0.02, 1.5
    minus = Bool[true, true, false, false]
    physical = [x[:, row] for row in eachrow(cells)]
    for (i, X) in enumerate(physical)
        X[1, :] .= (1 - w) .* X[1, :] .+ (minus[i] ? 0.0 : w)
    end
    for edges in ([2 5], [5 2])
        g = (; x, cells, edges, physical, D = ones(4), scale = ones(4),
             regions = [1, 1, 2, 2], patches = [3], width = [w], tangent = [w * d],
             beta = [2 * d / w])
        for layers in (1, 4)
            film = DG.film_space(g, [true], minus, 2; layers, partition, grading = 1.2)
            op = DG.assemble(g, [1, 2, 3, 2], [2]; film)
            @test sum(op.z) ≈ 1 - w + partition * w
            @test sum(op.capacity) ≈ sum(op.z)
            @test norm(op.K * ones(op.n), Inf) < 1.0e-10
            @test isposdef(Symmetric(op.M + op.K))
            trace = DG.boundary_trace(g, op, [1 4; 3 6])
            @test sum(trace.measures) ≈ 2
            lhs = DG.boundary_trace(g, op, [1 4])
            rhs = DG.boundary_trace(g, op, [3 6])
            left = findall(>(0), lhs.values' * lhs.measures)
            right = findall(>(0), rhs.values' * rhs.measures)
            free = setdiff(1:op.n, left, right)
            u = zeros(op.n)
            u[left] .= 1
            u[free] = op.K[free, free] \ -(op.K[free, :] * u)
            current = op.K * u
            @test sum(current[left]) ≈ inv(1 - w + w / (partition * d)) rtol=1.0e-9
            @test sum(current[right]) ≈ -sum(current[left]) rtol=1.0e-9
            # Two finite resistances in series and a direct parallel path.
            t, weights = DG.quadrature(3)
            function transmit(entries, blocks, refs, gradients, j, sides, penalty)
                DG.add_transmission!(entries, g, film, [1, 2, 3, 2], 2, blocks, refs,
                                     gradients, j, sides, penalty, t, weights;
                                     conductance = (2.0, 4.0), bypass = 0.1)
            end
            contact = DG.assemble(g, [1, 2, 3, 2], [2]; film, transmission = transmit)
            u[free] .= 0
            u[free] = contact.K[free, free] \ -(contact.K[free, :] * u)
            admittance = inv(0.5 + w / (partition * d) + 0.25) + 0.1
            @test sum((contact.K * u)[left]) ≈ inv(1 - w + inv(admittance)) rtol=1.0e-9
            # Limiting cannot transfer mass across a region or line boundary.
            v = fill(0.5, op.n)
            v[op.blocks[1]] .= -0.05
            v[first(op.blocks[end])] = 1.1
            before = copy(v)
            check = DG.Bounds(2)
            DG.limit!(v, op, check)
            @test check.repaired == 1 && check.failed == 0
            @test check.excess < 1.0e-12
            for group in unique(op.group)
                ids = reduce(vcat, op.blocks[op.group .== group])
                @test dot(v[ids], op.z[ids]) ≈ dot(before[ids], op.z[ids])
            end
        end
        @test_throws ArgumentError DG.film_space(g, [true], trues(4), 2)
        @test_throws ArgumentError DG.assemble(g, ones(Int, 4), [1]; film_penalty = NaN)
    end
end

@testitem "Mixed-dimensional DG: junction transfer is conservative" tags=[:parabolic_part1] begin
    using SparseArrays: sparse
    const DG = Trixi.MixedDimensionalDG
    ends = [DG.line_end(1:3, 1, 2, 0.4, 4.0), DG.line_end(4:5, 2, 1, 1.0, 4.0),
        DG.line_end(6:9, 2, 3, 0.1, 4.0)]
    entries = (Int[], Int[], Float64[])
    DG.vertex!(entries, ends)
    K = sparse(entries..., 9, 9)
    u = sin.(1:9)
    f = DG.vertex_fluxes(ends, u)
    @test sum(f) ≈ 0.0 atol=1.0e-12
    @test [sum((K * u)[ids]) for ids in (1:3, 4:5, 6:9)] ≈ f
    @test all(iszero, DG.vertex_fluxes(ends, ones(9)))
end
