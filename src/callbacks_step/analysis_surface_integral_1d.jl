# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# TreeMesh stores coordinate-oriented fluxes, unlike DGMulti's outward normal fluxes.
@inline function tree_boundary_flux(::TreeMesh{1}, dg, elements, element, direction,
                                    component)
    return elements.surface_flux_values[component, direction, element]
end

@inline function tree_boundary_flux(::TreeMesh{2}, dg, elements, element, direction,
                                    component)
    (; surface_flux_values, inverse_jacobian) = elements
    result = zero(eltype(surface_flux_values))
    for node in eachnode(dg)
        result += dg.basis.weights[node] *
                  surface_flux_values[component, node, direction, element]
    end
    return result / inverse_jacobian[element]
end

function analyze(surface_variable::AnalysisSurfaceIntegral{Variable}, du, u, t,
                 mesh::Union{TreeMesh{1}, TreeMesh{2}}, equations::AbstractEquationsParabolic,
                 dg::DGSEM, cache,
                 semi::SemidiscretizationParabolic) where {
                                                           Component,
                                                           Variable <:
                                                           NormalParabolicFlux{Component}
                                                           }
    @unpack variable, boundary_symbols = surface_variable
    @unpack neighbor_ids, n_boundaries_per_direction = cache.boundaries

    if !(1 <= Component <= nvariables(equations))
        throw(ArgumentError("Requested parabolic flux component $Component, but " *
                            "$(typeof(equations)) has $(nvariables(equations)) variable(s)"))
    end

    boundary_conditions = semi.boundary_conditions
    boundary_conditions isa NamedTuple ||
        throw(ArgumentError("NormalParabolicFlux requires named nonperiodic boundary conditions"))

    boundary_names = keys(boundary_conditions)
    counts = n_boundaries_per_direction
    lasts = accumulate(+, counts)
    firsts = lasts - counts .+ 1

    result = zero(eltype(u))
    for boundary_symbol in boundary_symbols
        direction = findfirst(isequal(boundary_symbol), boundary_names)
        if isnothing(direction)
            throw(ArgumentError("Unknown boundary symbol `$boundary_symbol`. Available " *
                                "boundaries are $(Tuple(boundary_names))"))
        end

        count = counts[direction]
        count == 0 && continue

        normal = isodd(direction) ? -one(eltype(u)) : one(eltype(u))
        for boundary in firsts[direction]:lasts[direction]
            element = neighbor_ids[boundary]
            # This boundary-condition-adjusted flux is the value used by the DG divergence.
            flux_component = tree_boundary_flux(mesh, dg, cache.elements, element,
                                                direction, Component)
            result += variable.factor * normal * flux_component
        end
    end

    if mpi_isparallel()
        result = MPI.Allreduce!(Ref(result), +, mpi_comm())[]
    end

    return result
end
end # muladd
