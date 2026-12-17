# Copyright (c) 2026 Institute of Surface Science. MIT license; see LICENSE.md.
"""
    Trixi.MixedDimensionalDG

Experimental scalar symmetric interior penalty operators using the `DGMulti`
reference triangle. The coefficient vector concatenates discontinuous triangle
blocks followed by line blocks in Bernstein coordinates. The semidiscrete
equation is `M * du/dt + K * u = load`. All lengths, coefficients and times
must use a consistent unit system. Use `limit!` on normalized coefficients,
never a nodal DGSEM limiter. The assembled CPU operators use `Float64`.
"""
module MixedDimensionalDG

using ..Trixi: DGMulti, Tri, gauss_nodes_weights
using LinearAlgebra: Diagonal, dot, norm
using SparseArrays: SparseMatrixCSC, sparse, spdiagm

# Map the reference derivatives with the signed Jacobian. Opposite local
# orientations are legal; measures are always positive.
function triangle_geometry(x, nodes)
    a, b, c = (x[:, node] for node in nodes)
    determinant = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1])
    isfinite(determinant) && !iszero(determinant) ||
        throw(ArgumentError("A triangle has a singular or nonfinite mapping"))
    gradient = [b[2]-c[2] c[2]-a[2] a[2]-b[2]; c[1]-b[1] a[1]-c[1] b[1]-a[1]] / determinant
    return abs(determinant) / 2, gradient
end

function edge_owners(cells)
    owners = Dict{Tuple{Int, Int}, Vector{Int}}()
    for (i, (a, b, c)) in enumerate(eachrow(cells))
        for pair in ((a, b), (b, c), (c, a))
            adjacent = get!(owners, minmax(pair...), Int[])
            push!(adjacent, i)
            length(adjacent) <= 2 || throw(ArgumentError("Non-manifold edge $pair"))
        end
    end
    return owners
end

function check_mesh(x, cells, edges)
    size(x, 1) == 2 && size(cells, 2) == 3 && size(edges, 2) == 2 ||
        throw(DimensionMismatch("Expected 2×N points, three-node cells and two-node edges"))
    !isempty(cells) && all(isfinite, x) || throw(ArgumentError("Invalid mesh"))
    all(i -> i in axes(x, 2), cells) && all(i -> i in axes(x, 2), edges) ||
        throw(ArgumentError("Invalid vertex index"))
    allunique(minmax(a, b) for (a, b) in eachrow(edges)) ||
        throw(ArgumentError("Duplicate segment"))
    return nothing
end

include("basis.jl")
include("triangles.jl")
include("film.jl")
include("coupling.jl")
include("bounds.jl")
include("refinement.jl")

end # module MixedDimensionalDG
