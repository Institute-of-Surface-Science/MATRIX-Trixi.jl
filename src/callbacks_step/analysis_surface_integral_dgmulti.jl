# DGMulti stores Jf * (f ⋅ n) in the final, boundary-adjusted flux cache.
# Only the trace integral and face measure need the physical Jacobian here.
@muladd begin
#! format: noindent

"""
    Trixi.dgmulti_parabolic_face_integrals(semi, face, component = 1)

Integrate one oriented DGMulti face after calling `Trixi.rhs_parabolic!`.
`face` is the global face number used by `mesh.md.FToF`. Return a named tuple
with the outward numerical `normal_flux`, the integral of the interior gradient
variable `trace` and the physical `measure`. An interior face has two orientations;
integrate each separately to check flux continuity. No MPI reduction is performed.
"""
function dgmulti_parabolic_face_integrals(semi::SemidiscretizationParabolic{<:DGMultiMesh},
                                         face::Integer, component::Integer = 1)
    (; mesh, solver, cache_parabolic) = semi
    1 <= component <= nvariables(semi) ||
        throw(ArgumentError("Invalid parabolic flux component $component"))
    (; num_faces, Nfq, wf) = solver.basis
    1 <= face <= num_faces * mesh.md.num_elements ||
        throw(ArgumentError("Invalid DGMulti face $face"))
    nodes_per_face = Nfq ÷ num_faces
    element, local_face = divrem(face - 1, num_faces)
    element += 1
    (; scalar_flux_face_values, u_face_values) = cache_parabolic
    T = eltype(eltype(scalar_flux_face_values))
    normal_flux = trace = measure = zero(T)
    for i in Base.OneTo(nodes_per_face)
        node = local_face * nodes_per_face + i
        weight = T(wf[node])
        physical_weight = weight * T(mesh.md.Jf[node, element])
        normal_flux += weight * scalar_flux_face_values[node, element][component]
        trace += physical_weight * u_face_values[node, element][component]
        measure += physical_weight
    end
    return (; normal_flux, trace, measure)
end

function analyze(surface_variable::AnalysisSurfaceIntegral{Variable}, du, u, t,
                 mesh::DGMultiMesh, equations::AbstractEquationsParabolic,
                 dg::DGMulti, cache, semi::SemidiscretizationParabolic) where {
                                                                           Component,
                                                                           Variable <:
                                                                           NormalParabolicFlux{Component}
                                                                           }
    1 <= Component <= nvariables(equations) ||
        throw(ArgumentError("Invalid parabolic flux component $Component"))
    result = zero(eltype(eltype(semi.cache_parabolic.scalar_flux_face_values)))
    for boundary in surface_variable.boundary_symbols
        haskey(mesh.boundary_faces, boundary) ||
            throw(ArgumentError("Unknown DGMulti boundary `$boundary`"))
        for face in mesh.boundary_faces[boundary]
            result += dgmulti_parabolic_face_integrals(semi, face, Component).normal_flux
        end
    end
    # Each rank owns a complete DGMulti mesh.
    return surface_variable.variable.factor * result
end
end # @muladd
