"""Evaluate the degree `p` triangular Bernstein basis at rows of barycentric coordinates."""
function bernstein(p, lambda)
    # Each row sums to unity at its evaluation point. Every basis function
    # has the same integral on an affine triangle, including at p > 1.
    powers = [(i, j, p-i-j) for i in 0:p for j in 0:(p - i)]
    return [binomial(p, i)*binomial(p-i, j)*a^i*b^j*c^k
            for (a, b, c) in eachrow(lambda), (i, j, k) in powers]
end

"""Convert DGMulti reference mass, derivatives and oriented traces to Bernstein coordinates."""
function reference(p)
    1 <= p <= 5 || throw(ArgumentError("Use a tested polynomial degree 1–5."))
    basis = DGMulti(; polydeg = p, element_type = Tri()).basis
    B = bernstein(p, basis.V1)
    # The reference triangle (-1,-1),(1,-1),(-1,1) has area 2.
    mass = B'*basis.M*B/2
    dr = basis.Dr*B
    ds = basis.Ds*B
    # Surface residual is cubic in basis functions (test times squared trace).
    xi, weights = gauss_nodes_weights(cld(3p+1, 2))
    trace = map(basis.fv) do (a, b)
        lambda=zeros(length(xi), 3)
        lambda[:, a] .= (1 .- xi) ./ 2
        lambda[:, b] .= (1 .+ xi) ./ 2
        V=bernstein(p, lambda)
        return (; a, b, V, interp = V/B)
    end
    return (; p, mass, trace, weights = weights/2, dr, ds, volume = basis.M/2,
            np = basis.Np, B)
end

struct BoundaryTrace
    values::SparseMatrixCSC{Float64, Int}
    measures::Vector{Float64}
end

function add_block!(entries, idx, A)
    I, J, V=entries
    for (j, b) in enumerate(idx), (i, a) in enumerate(idx)
        iszero(A[i, j]) && continue
        push!(I, a)
        push!(J, b)
        push!(V, A[i, j])
    end
end

function trace_coordinates(tri, a, b, points)
    values=zeros(length(points), 3)
    values[:, only(findall(==(a), tri))].=1 .- points
    values[:, only(findall(==(b), tri))].=points
    return values
end

function line_values(p, t)
    return [binomial(p, j)*a^j*(1-a)^(p-j) for a in t, j in 0:p]
end

function line_gradient(p, t)
    low=line_values(p-1, t)
    pad=zeros(length(t))
    return p*(hcat(pad, low)-hcat(low, pad))
end

function quadrature(p)
    x, w=gauss_nodes_weights(cld(3p+1, 2))
    return (x .+ 1) ./ 2, w ./ 2
end

function partition_ranges(sizes)
    last=cumsum(sizes)
    return [(v - n + 1):v for (v, n) in zip(last, sizes)]
end

function basis_gradient(X, ref)
    area, grad=triangle_geometry(X, 1:3)
    dx=2*(grad[1, 2]*ref.dr+grad[1, 3]*ref.ds)
    dy=2*(grad[2, 2]*ref.dr+grad[2, 3]*ref.ds)
    return area, dx, dy
end

"""Positive collapsed-triangle quadrature for integrating local sources on degree `pg` cells."""
function volume_rule(pg)
    t, w = gauss_nodes_weights(pg+1)
    t = (t .+ 1)/2
    lambda = [(1-x, x*(1-y), x*y) for x in t for y in t]
    weights = [t[i]*w[i]*w[j]/2 for i in eachindex(t) for j in eachindex(t)]
    linear = permutedims(reduce(hcat, collect.(lambda)))
    V = bernstein(pg, linear)
    isapprox(V'*Diagonal(weights)*V, reference(pg).mass; rtol = 1e-12) ||
        error("Volume quadrature")
    return (; linear, V, weights)
end

"""Build a quadrature trace on a subset of exterior edges of a mixed operator."""
function boundary_trace(g, core, edges)
    I, J, A, weights = Int[], Int[], Float64[], Float64[]
    allunique(minmax(a, b) for (a, b) in eachrow(edges)) ||
        throw(ArgumentError("Duplicate boundary segment"))
    for (a, b) in eachrow(edges)
        i = only(core.owners[minmax(a, b)])
        p = core.pg[i]
        t, w = quadrature(p)
        length_edge = norm(g.x[:, a] - g.x[:, b])
        V = bernstein(p, trace_coordinates(g.cells[i, :], a, b, t))
        for k in eachindex(t)
            push!(weights, length_edge * w[k])
            for (j, id) in enumerate(core.blocks[i])
                iszero(V[k, j]) && continue
                push!(I, length(weights))
                push!(J, id)
                push!(A, V[k, j])
            end
        end
    end
    return BoundaryTrace(sparse(I, J, A, length(weights), core.n), weights)
end
