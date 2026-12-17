# version for standard (e.g., non-entropy stable or flux differencing) schemes
@inline function has_dgmulti_boundaries(mesh::DGMultiMesh)
    return any(boundary_faces -> !isempty(boundary_faces), values(mesh.boundary_faces))
end

function check_parabolic_solver(mesh::DGMultiMesh, ::DGMulti,
                                ::ParabolicFormulationLocalDG{Nothing})
    has_dgmulti_boundaries(mesh) || return nothing
    throw(ArgumentError("DGMulti meshes with physical boundaries require a positive " *
                        "LDG penalty parameter; " *
                        "use `ParabolicFormulationLocalDG(penalty_parameter)`"))
end

function check_parabolic_solver(mesh::DGMultiMesh, ::DGMulti,
                                parabolic_scheme::ParabolicFormulationLocalDG)
    penalty_parameter = parabolic_scheme.penalty_parameter
    penalty_parameter >= zero(penalty_parameter) ||
        throw(ArgumentError("DGMulti requires a non-negative LDG penalty parameter, " *
                            "got $penalty_parameter"))
    if iszero(penalty_parameter) && has_dgmulti_boundaries(mesh)
        throw(ArgumentError("DGMulti meshes with physical boundaries require a positive " *
                            "LDG penalty parameter, got $penalty_parameter"))
    end
    return nothing
end

function create_cache_parabolic(mesh::DGMultiMesh,
                                equations_hyperbolic::AbstractEquations,
                                dg::DGMulti, n_elements, uEltype)

    # default to taking derivatives of all hyperbolic variables
    # TODO: parabolic; utilize the parabolic variables in `equations_parabolic` to reduce memory usage in the parabolic cache
    nvars = nvariables(equations_hyperbolic)

    (; M, Vq, Pq, Drst) = dg.basis

    # gradient operators: map from nodes to quadrature
    strong_differentiation_matrices = map(A -> Vq * A, Drst)
    gradient_lift_matrix = Vq * dg.basis.LIFT

    # divergence operators: map from quadrature to nodes
    weak_differentiation_matrices = map(A -> (M \ (-A' * M * Pq)), Drst)
    divergence_lift_matrix = dg.basis.LIFT
    projection_face_interpolation_matrix = dg.basis.Vf * dg.basis.Pq

    # evaluate geometric terms at quadrature points in case the mesh is curved
    (; md) = mesh
    J = dg.basis.Vq * md.J
    invJ = inv.(J)
    dxidxhatj = map(x -> dg.basis.Vq * x, md.rstxyzJ)

    # The LDG penalty is a physical normal flux proportional to 1 / h.
    # Precompute the local normal inverse length Jf / J at face nodes.
    J_face = dg.basis.Vf * md.J
    inverse_normal_lengths = md.Jf ./ J_face

    # u_transformed stores "transformed" variables for computing the gradient
    u_transformed = allocate_nested_array(uEltype, nvars, size(md.x), dg)
    gradients = SVector{ndims(mesh)}(ntuple(_ -> similar(u_transformed,
                                                         (dg.basis.Nq,
                                                          mesh.md.num_elements)),
                                            ndims(mesh)))
    flux_parabolic = similar.(gradients)

    u_face_values = allocate_nested_array(uEltype, nvars, size(md.xf), dg)
    scalar_flux_face_values = similar(u_face_values)
    gradients_face_values = ntuple(_ -> similar(u_face_values), ndims(mesh))

    local_u_values_threaded = [similar(u_transformed, dg.basis.Nq)
                               for _ in 1:Threads.maxthreadid()]
    local_flux_parabolic_threaded = [SVector{ndims(mesh)}(ntuple(_ -> similar(u_transformed,
                                                                              dg.basis.Nq),
                                                                 ndims(mesh)))
                                     for _ in 1:Threads.maxthreadid()]
    local_flux_face_values_threaded = [similar(scalar_flux_face_values[:, 1])
                                       for _ in 1:Threads.maxthreadid()]

    return (; u_transformed, gradients, flux_parabolic,
            weak_differentiation_matrices, strong_differentiation_matrices,
            gradient_lift_matrix, projection_face_interpolation_matrix,
            divergence_lift_matrix,
            dxidxhatj, J, invJ, # geometric terms
            inverse_normal_lengths,
            u_face_values, gradients_face_values, scalar_flux_face_values,
            local_u_values_threaded, local_flux_parabolic_threaded,
            local_flux_face_values_threaded)
end

"""
    Trixi.dgmulti_gradient_variable(u, element, equations)

Return the variable differentiated on `element`. This allows discontinuous
element data to enter the transformation even when two nodes coincide in space.
By default use the equation's ordinary gradient-variable transformation.
"""
@inline function dgmulti_gradient_variable(u, element, equations)
    return gradient_variable_transformation(equations)(u, equations)
end

"""
    Trixi.dgmulti_element_diffusivity(equations, element, t)

Opt into isotropic, elementwise constant DGMulti diffusion by returning the
coefficient multiplying the gradient at stage time `t`. Use the space/time
dependent flux trait and provide a global diffusivity bound for timestep and
boundary penalties. The interior LDG penalty uses the larger adjacent value.
Return `nothing` (the default) to use the standard quadrature-point flux and
penalty. The choice of path must be consistent across the mesh.
"""
@inline dgmulti_element_diffusivity(equations, element, t) = nothing

"""
    Trixi.dgmulti_interface_condition(equations, idM, idP)

Return `nothing` for the usual LDG coupling, or a callable prescribing the
outward numerical parabolic flux at an interior face node. `idM` and `idP` are
the paired global face-node indices in `mesh.md.mapM` and `mesh.md.mapP`.
The callable receives `(uM, uP, elementM, elementP, t, equations)` with the two
gradient-variable traces. It must return opposite fluxes on the two sides,
without a surface Jacobian. Such a face uses the local trace for the gradient
and no additional LDG penalty. Physical boundary conditions are independent.
"""
@inline dgmulti_interface_condition(equations, idM, idP) = nothing

@inline dgmulti_face_element(id, dg) = (id - 1) ÷ dg.basis.Nfq + 1

# Transform solution variables prior to taking the gradient
# (e.g., conservative to primitive variables). Defaults to doing nothing.
# TODO: can we avoid copying data?
function transform_variables!(u_transformed, u, mesh,
                              equations_parabolic::AbstractEquationsParabolic,
                              dg::DGMulti, cache)
    @threaded for e in eachelement(mesh, dg)
        for i in axes(u, 1)
            u_transformed[i, e] = dgmulti_gradient_variable(u[i, e], e,
                                                           equations_parabolic)
        end
    end

    return nothing
end

# TODO: reuse entropy projection computations for DGMultiFluxDiff{<:Polynomial} (including `GaussSBP` solvers)
function calc_surface_integral_gradient!(gradients, u, scalar_flux_face_values,
                                         mesh, equations::AbstractEquationsParabolic,
                                         dg::DGMulti, cache, cache_parabolic)
    (; gradient_lift_matrix, local_flux_face_values_threaded) = cache_parabolic
    @threaded for e in eachelement(mesh, dg)
        local_flux_values = local_flux_face_values_threaded[Threads.threadid()]
        for dim in eachdim(mesh)
            for i in eachindex(local_flux_values)
                # compute flux * (nx, ny, nz)
                local_flux_values[i] = scalar_flux_face_values[i, e] *
                                       mesh.md.nxyzJ[dim][i, e]
            end
            apply_to_each_field(mul_by_accum!(gradient_lift_matrix),
                                view(gradients[dim], :, e), local_flux_values)
        end
    end

    return nothing
end

function calc_volume_integral_gradient!(gradients, u, mesh::DGMultiMesh,
                                        equations::AbstractEquationsParabolic,
                                        dg::DGMulti, cache, cache_parabolic)
    (; strong_differentiation_matrices) = cache_parabolic

    # compute volume contributions to gradients
    @threaded for e in eachelement(mesh, dg)
        for i in eachdim(mesh), j in eachdim(mesh)

            # We assume each element is affine (e.g., constant geometric terms) here.
            dxidxhatj = mesh.md.rstxyzJ[i, j][1, e]

            apply_to_each_field(mul_by_accum!(strong_differentiation_matrices[j],
                                              dxidxhatj),
                                view(gradients[i], :, e), view(u, :, e))
        end
    end

    return nothing
end

function calc_volume_integral_gradient!(gradients, u, mesh::DGMultiMesh{NDIMS, <:NonAffine},
                                        equations::AbstractEquationsParabolic,
                                        dg::DGMulti, cache, cache_parabolic) where {NDIMS}
    (; strong_differentiation_matrices, dxidxhatj, local_flux_parabolic_threaded) = cache_parabolic

    # compute volume contributions to gradients
    @threaded for e in eachelement(mesh, dg)

        # compute gradients with respect to reference coordinates
        local_reference_gradients = local_flux_parabolic_threaded[Threads.threadid()]
        for i in eachdim(mesh)
            apply_to_each_field(mul_by!(strong_differentiation_matrices[i]),
                                local_reference_gradients[i], view(u, :, e))
        end

        # rotate to physical frame on each element
        for i in eachdim(mesh), j in eachdim(mesh)
            for node in eachindex(local_reference_gradients[j])
                gradients[i][node, e] = gradients[i][node, e] +
                                        dxidxhatj[i, j][node, e] *
                                        local_reference_gradients[j][node]
            end
        end
    end

    return nothing
end

function calc_interface_flux_gradient!(scalar_flux_face_values,
                                       mesh::DGMultiMesh, equations,
                                       dg::DGMulti,
                                       parabolic_scheme::ParabolicFormulationBassiRebay1,
                                       cache, cache_parabolic)
    (; u_face_values) = cache_parabolic
    (; mapM, mapP) = mesh.md
    @threaded for face_node_index in each_face_node_global(mesh, dg)
        idM, idP = mapM[face_node_index], mapP[face_node_index]
        uM = u_face_values[idM]
        uP = u_face_values[idP]
        # Here, we use the "strong" formulation to compute the gradient.
        # This guarantees that the parabolic formulation is symmetric and
        # stable on curved meshes with variable geometric terms.
        scalar_flux_face_values[idM] = 0.5f0 * (uP - uM)
    end

    return nothing
end

@inline function dgmulti_ldg_normal(nxyz, idM, idP)
    normal_M = SVector(getindex.(nxyz, idM))
    idM == idP && return normal_M

    # Face normals interpolated independently from both elements may not be exact
    # opposites. Antisymmetrization guarantees that both sides choose opposite LDG
    # switches, including when dominant normal components have equal magnitude.
    normal_P = SVector(getindex.(nxyz, idP))
    return normal_M - normal_P
end

@inline function calc_interface_flux_gradient!(scalar_flux_face_values,
                                               mesh::DGMultiMesh, equations,
                                               dg::DGMulti,
                                               parabolic_scheme::ParabolicFormulationLocalDG,
                                               cache, cache_parabolic)
    (; u_face_values) = cache_parabolic
    (; mapM, mapP, nxyz) = mesh.md
    @threaded for face_node_index in each_face_node_global(mesh, dg)
        idM, idP = mapM[face_node_index], mapP[face_node_index]
        uM, uP = u_face_values[idM], u_face_values[idP]
        if idM != idP && !isnothing(dgmulti_interface_condition(equations, idM, idP))
            # The strong gradient lifts the difference from the local trace.
            scalar_flux_face_values[idM] = zero(uM)
            continue
        end
        normal = dgmulti_ldg_normal(nxyz, idM, idP)
        numerical_trace = flux_parabolic(uM, uP, normal, Gradient(), equations,
                                         parabolic_scheme)
        scalar_flux_face_values[idM] = numerical_trace - uM
    end

    return nothing
end

function calc_gradient!(gradients, u::StructArray, t, mesh::DGMultiMesh,
                        equations::AbstractEquationsParabolic,
                        boundary_conditions, dg::DGMulti, parabolic_scheme,
                        cache, cache_parabolic)
    for dim in eachindex(gradients)
        set_zero!(gradients[dim], dg)
    end

    calc_volume_integral_gradient!(gradients, u, mesh, equations, dg, cache,
                                   cache_parabolic)

    # prolong to interfaces
    (; u_face_values) = cache_parabolic
    apply_to_each_field(mul_by!(dg.basis.Vf), u_face_values, u)

    # compute fluxes at interfaces
    (; scalar_flux_face_values) = cache_parabolic
    calc_interface_flux_gradient!(scalar_flux_face_values,
                                  mesh, equations, dg, parabolic_scheme, cache,
                                  cache_parabolic)

    calc_boundary_flux!(scalar_flux_face_values, u_face_values, t, Gradient(),
                        boundary_conditions,
                        mesh, equations, dg, cache, cache_parabolic)

    # compute surface contributions
    calc_surface_integral_gradient!(gradients, u, scalar_flux_face_values,
                                    mesh, equations, dg, cache, cache_parabolic)

    invert_jacobian_gradient!(gradients, mesh, equations, dg, cache, cache_parabolic)

    return nothing
end

# affine mesh - constant Jacobian version
function invert_jacobian_gradient!(gradients, mesh::DGMultiMesh, equations, dg::DGMulti,
                                   cache, cache_parabolic)
    @threaded for e in eachelement(mesh, dg)

        # Here, we exploit the fact that J is constant on affine elements,
        # so we only have to access invJ once per element.
        invJ = cache_parabolic.invJ[1, e]

        for dim in eachdim(mesh)
            for i in axes(gradients[dim], 1)
                gradients[dim][i, e] = gradients[dim][i, e] * invJ
            end
        end
    end

    return nothing
end

# non-affine mesh - variable Jacobian version
function invert_jacobian_gradient!(gradients, mesh::DGMultiMesh{NDIMS, <:NonAffine},
                                   equations,
                                   dg::DGMulti, cache, cache_parabolic) where {NDIMS}
    (; invJ) = cache_parabolic
    @threaded for e in eachelement(mesh, dg)
        for dim in eachdim(mesh)
            for i in axes(gradients[dim], 1)
                gradients[dim][i, e] = gradients[dim][i, e] * invJ[i, e]
            end
        end
    end

    return nothing
end

# do nothing for periodic domains
function calc_boundary_flux!(flux, u, t, operator_type, ::BoundaryConditionPeriodic,
                             mesh, equations::AbstractEquationsParabolic, dg::DGMulti,
                             cache, cache_parabolic)
    return nothing
end

# Match hyperbolic DGMulti `calc_boundary_flux!` in dg.jl: iterate with `zip(keys, values)`
# instead of `first`/`Base.tail` recursion (avoids allocations on the recursive path).
function calc_boundary_flux!(flux, u, t, operator_type, boundary_conditions,
                             mesh, equations, dg::DGMulti, cache, cache_parabolic)
    for (boundary_key, boundary_condition) in zip(keys(boundary_conditions),
                                                  boundary_conditions)
        calc_single_boundary_flux!(flux, u, t, operator_type, boundary_condition,
                                   boundary_key,
                                   mesh, equations, dg, cache, cache_parabolic)
    end

    return nothing
end

function calc_single_boundary_flux!(flux_face_values, u_face_values, t,
                                    operator_type, boundary_condition, boundary_key,
                                    mesh, equations, dg::DGMulti{NDIMS}, cache,
                                    cache_parabolic) where {NDIMS}
    rd = dg.basis
    md = mesh.md

    num_faces = StartUpDG.num_faces(rd.element_type)
    num_pts_per_face = rd.Nfq ÷ num_faces
    (; xyzf, nxyz, Jf) = md
    for f in mesh.boundary_faces[boundary_key]
        for i in Base.OneTo(num_pts_per_face)

            # reverse engineer element + face node indices (avoids reshaping arrays)
            e = ((f - 1) ÷ num_faces) + 1
            fid = i + ((f - 1) % num_faces) * num_pts_per_face

            face_normal = SVector{NDIMS}(getindex.(nxyz, fid, e))
            face_coordinates = SVector{NDIMS}(getindex.(xyzf, fid, e))

            # for both the gradient and the divergence, the boundary flux is scalar valued.
            # for the gradient, it is the solution; for divergence, it is the normal flux.
            # The gradient boundary condition expects the interior solution trace,
            # while the divergence boundary condition expects the interior normal flux.
            flux_inner = operator_type isa Gradient ? u_face_values[fid, e] :
                         flux_face_values[fid, e]
            boundary_flux = boundary_condition(flux_inner,
                                               u_face_values[fid, e],
                                               face_normal, face_coordinates, t,
                                               operator_type, equations)
            flux_face_values[fid, e] = scale_boundary_flux(boundary_flux, Jf[fid, e],
                                                           operator_type,
                                                           boundary_condition, equations)

            # Here, we use the "strong form" for the Gradient (and the "weak form" for Divergence).
            # `flux_face_values` should contain the boundary values for `u`, and we
            # subtract off `u_face_values[fid, e]` because we are using the strong formulation to
            # compute the gradient.
            if operator_type isa Gradient
                flux_face_values[fid, e] = flux_face_values[fid, e] - u_face_values[fid, e]
            end
        end
    end
    return nothing
end

@inline function calc_parabolic_fluxes!(flux_parabolic, u, gradients, t,
                                        mesh::DGMultiMesh,
                                        have_space_time_dependent_flux::False,
                                        equations::AbstractEquationsParabolic,
                                        dg::DGMulti, cache, cache_parabolic)
    return calc_parabolic_fluxes!(flux_parabolic, u, gradients, mesh, equations,
                                  dg, cache, cache_parabolic)
end

function calc_parabolic_fluxes!(flux_parabolic, u, gradients, mesh::DGMultiMesh,
                                equations::AbstractEquationsParabolic,
                                dg::DGMulti, cache, cache_parabolic)
    for dim in eachdim(mesh)
        set_zero!(flux_parabolic[dim], dg)
    end

    (; local_u_values_threaded) = cache_parabolic

    @threaded for e in eachelement(mesh, dg)

        # reset local storage for each element, interpolate u to quadrature points
        # TODO: DGMulti. Specialize for nodal collocation methods (SBP, GaussSBP)?
        local_u_values = local_u_values_threaded[Threads.threadid()]
        fill!(local_u_values, zero(eltype(local_u_values)))
        apply_to_each_field(mul_by!(dg.basis.Vq), local_u_values, view(u, :, e))

        # compute parabolic flux at quad points
        for i in eachindex(local_u_values)
            u_i = local_u_values[i]
            gradients_i = getindex.(gradients, i, e)
            for dim in eachdim(mesh)
                flux_parabolic_i = flux(u_i, gradients_i, dim, equations)
                setindex!(flux_parabolic[dim], flux_parabolic_i, i, e)
            end
        end
    end

    return nothing
end

function calc_parabolic_fluxes!(flux_parabolic, u, gradients, t,
                                mesh::DGMultiMesh,
                                have_space_time_dependent_flux::True,
                                equations::AbstractEquationsParabolic,
                                dg::DGMulti, cache, cache_parabolic)
    for dim in eachdim(mesh)
        set_zero!(flux_parabolic[dim], dg)
    end

    (; local_u_values_threaded) = cache_parabolic

    @threaded for e in eachelement(mesh, dg)
        # A coefficient selected by element is single-valued even at shared nodes.
        diffusivity = dgmulti_element_diffusivity(equations, e, t)
        if !isnothing(diffusivity)
            for i in axes(gradients[1], 1), dim in eachdim(mesh)
                flux_parabolic[dim][i, e] = diffusivity * gradients[dim][i, e]
            end
            continue
        end
        local_u_values = local_u_values_threaded[Threads.threadid()]
        fill!(local_u_values, zero(eltype(local_u_values)))
        apply_to_each_field(mul_by!(dg.basis.Vq), local_u_values, view(u, :, e))

        for i in eachindex(local_u_values)
            u_i = local_u_values[i]
            gradients_i = getindex.(gradients, i, e)
            x_i = SVector(getindex.(mesh.md.xyzq, i, e))
            for dim in eachdim(mesh)
                flux_parabolic_i = flux(u_i, gradients_i, dim, x_i, t, equations)
                setindex!(flux_parabolic[dim], flux_parabolic_i, i, e)
            end
        end
    end

    return nothing
end

# no penalization for a BR1 parabolic solver
function calc_parabolic_penalty!(scalar_flux_face_values, u_face_values, t,
                                 boundary_conditions,
                                 mesh, equations::AbstractEquationsParabolic,
                                 dg::DGMulti,
                                 parabolic_scheme::ParabolicFormulationBassiRebay1,
                                 cache, cache_parabolic)
    return nothing
end

function calc_parabolic_penalty!(scalar_flux_face_values, u_face_values, t,
                                 boundary_conditions, mesh,
                                 equations::AbstractEquationsParabolic,
                                 dg::DGMulti, parabolic_scheme, cache, cache_parabolic)
    # compute fluxes at interfaces
    (; inverse_normal_lengths) = cache_parabolic
    (; mapM, mapP, Jf, xyzf) = mesh.md
    @threaded for face_node_index in each_face_node_global(mesh, dg)
        idM, idP = mapM[face_node_index], mapP[face_node_index]
        idM == idP && continue
        if parabolic_scheme isa ParabolicFormulationLocalDG &&
           !isnothing(dgmulti_interface_condition(equations, idM, idP))
            continue
        end
        uM, uP = u_face_values[idM], u_face_values[idP]
        inverse_normal_length = max(inverse_normal_lengths[idM],
                                    inverse_normal_lengths[idP])
        dM = dgmulti_element_diffusivity(equations, dgmulti_face_element(idM, dg), t)
        if isnothing(dM) || !(parabolic_scheme isa ParabolicFormulationLocalDG)
            xM = SVector(getindex.(xyzf, idM))
            xP = SVector(getindex.(xyzf, idP))
            x = 0.5f0 * (xM + xP)
            penalty_flux = penalty(uP, uM, inverse_normal_length, x, t, equations,
                                   parabolic_scheme)
        elseif isnothing(parabolic_scheme.penalty_parameter)
            continue
        else
            dP = dgmulti_element_diffusivity(equations, dgmulti_face_element(idP, dg), t)
            penalty_flux = inverse_normal_length * parabolic_scheme.penalty_parameter *
                           (uP - uM) * max(dM, dP)
        end
        scalar_flux_face_values[idM] += Jf[idM] * penalty_flux
    end

    calc_boundary_penalty!(scalar_flux_face_values, u_face_values, t,
                           boundary_conditions, mesh, equations, dg,
                           parabolic_scheme, inverse_normal_lengths)
    return nothing
end

function calc_boundary_penalty!(scalar_flux_face_values, u_face_values, t,
                                ::BoundaryConditionPeriodic, mesh, equations,
                                dg::DGMulti, parabolic_scheme,
                                inverse_normal_lengths)
    return nothing
end

function calc_boundary_penalty!(scalar_flux_face_values, u_face_values, t,
                                boundary_conditions, mesh, equations,
                                dg::DGMulti, parabolic_scheme,
                                inverse_normal_lengths)
    for (boundary_key, boundary_condition) in zip(keys(boundary_conditions),
                                                  boundary_conditions)
        calc_single_boundary_penalty!(scalar_flux_face_values, u_face_values, t,
                                      boundary_condition, boundary_key, mesh, equations,
                                      dg, parabolic_scheme, inverse_normal_lengths)
    end

    return nothing
end

function calc_single_boundary_penalty!(scalar_flux_face_values, u_face_values, t,
                                       boundary_condition, boundary_key, mesh,
                                       equations, dg::DGMulti{NDIMS},
                                       parabolic_scheme,
                                       inverse_normal_lengths) where {NDIMS}
    (; xyzf, nxyz, Jf) = mesh.md
    num_faces = StartUpDG.num_faces(dg.basis.element_type)
    num_pts_per_face = dg.basis.Nfq ÷ num_faces

    for face in mesh.boundary_faces[boundary_key]
        element = (face - 1) ÷ num_faces + 1
        local_face = (face - 1) % num_faces
        for i in Base.OneTo(num_pts_per_face)
            face_node = i + local_face * num_pts_per_face
            u_inner = u_face_values[face_node, element]
            normal = SVector{NDIMS}(getindex.(nxyz, face_node, element))
            x = SVector{NDIMS}(getindex.(xyzf, face_node, element))

            # Recover the boundary trace used by the gradient operator. Passing the
            # interior state as `flux_inner` makes Neumann conditions return a zero jump.
            u_outer = boundary_condition(u_inner, u_inner, normal, x, t, Gradient(),
                                         equations)
            penalty_flux = penalty(u_outer, u_inner,
                                   inverse_normal_lengths[face_node, element], x, t,
                                   equations, parabolic_scheme)
            scalar_flux_face_values[face_node, element] += Jf[face_node, element] *
                                                           penalty_flux
        end
    end

    return nothing
end

function calc_volume_integral_divergence!(du, u, flux_parabolic, mesh::DGMultiMesh,
                                          equations::AbstractEquationsParabolic,
                                          dg::DGMulti, cache, cache_parabolic)
    (; weak_differentiation_matrices) = cache_parabolic

    # compute volume contributions to divergence
    @threaded for e in eachelement(mesh, dg)
        for i in eachdim(mesh), j in eachdim(mesh)
            dxidxhatj = mesh.md.rstxyzJ[i, j][1, e] # assumes mesh is affine
            apply_to_each_field(mul_by_accum!(weak_differentiation_matrices[j], dxidxhatj),
                                view(du, :, e), view(flux_parabolic[i], :, e))
        end
    end

    return nothing
end

function calc_volume_integral_divergence!(du, u, flux_parabolic,
                                          mesh::DGMultiMesh{NDIMS, <:NonAffine},
                                          equations::AbstractEquationsParabolic,
                                          dg::DGMulti, cache, cache_parabolic) where {NDIMS}
    (; weak_differentiation_matrices, dxidxhatj, local_flux_parabolic_threaded) = cache_parabolic

    # compute volume contributions to divergence
    @threaded for e in eachelement(mesh, dg)
        local_parabolic_flux = local_flux_parabolic_threaded[Threads.threadid()][1]
        for i in eachdim(mesh)
            # rotate flux to reference coordinates
            fill!(local_parabolic_flux, zero(eltype(local_parabolic_flux)))
            for j in eachdim(mesh)
                for node in eachindex(local_parabolic_flux)
                    local_parabolic_flux[node] = local_parabolic_flux[node] +
                                                 dxidxhatj[j, i][node, e] *
                                                 flux_parabolic[j][node, e]
                end
            end

            # differentiate with respect to reference coordinates
            apply_to_each_field(mul_by_accum!(weak_differentiation_matrices[i]),
                                view(du, :, e), local_parabolic_flux)
        end
    end

    return nothing
end

function calc_interface_flux_divergence!(scalar_flux_face_values,
                                         mesh, equations, dg,
                                         parabolic_scheme::ParabolicFormulationBassiRebay1,
                                         cache, cache_parabolic, t)
    flux_parabolic_face_values = cache_parabolic.gradients_face_values # reuse storage
    (; mapM, mapP, nxyzJ) = mesh.md

    @threaded for face_node_index in each_face_node_global(mesh, dg, cache, cache_parabolic)
        idM, idP = mapM[face_node_index], mapP[face_node_index]

        # compute f(u, ∇u) ⋅ n
        flux_face_value = zero(eltype(scalar_flux_face_values))
        for dim in eachdim(mesh)
            fM = flux_parabolic_face_values[dim][idM]
            fP = flux_parabolic_face_values[dim][idP]
            # Here, we use the "weak" formulation to compute the divergence (to ensure stability on curved meshes).
            flux_face_value = flux_face_value +
                              0.5f0 * (fP + fM) * nxyzJ[dim][face_node_index]
        end
        scalar_flux_face_values[idM] = flux_face_value
    end

    return nothing
end

@inline function calc_interface_flux_divergence!(scalar_flux_face_values,
                                                 mesh::DGMultiMesh, equations,
                                                 dg::DGMulti,
                                                 parabolic_scheme::ParabolicFormulationLocalDG,
                                                 cache, cache_parabolic, t)
    flux_parabolic_face_values = cache_parabolic.gradients_face_values
    u_face_values = cache_parabolic.u_face_values
    (; mapM, mapP, nxyz, nxyzJ) = mesh.md

    @threaded for face_node_index in each_face_node_global(mesh, dg, cache,
                                                           cache_parabolic)
        idM, idP = mapM[face_node_index], mapP[face_node_index]
        condition = idM == idP ? nothing : dgmulti_interface_condition(equations, idM, idP)
        if !isnothing(condition)
            flux = condition(u_face_values[idM], u_face_values[idP],
                             dgmulti_face_element(idM, dg), dgmulti_face_element(idP, dg),
                             t, equations)
            scalar_flux_face_values[idM] = mesh.md.Jf[idM] * flux
            continue
        end
        normal = dgmulti_ldg_normal(nxyz, idM, idP)

        flux_face_value = zero(eltype(scalar_flux_face_values))
        for dim in eachdim(mesh)
            fM = flux_parabolic_face_values[dim][idM]
            fP = flux_parabolic_face_values[dim][idP]
            numerical_flux = flux_parabolic(fM, fP, normal, Divergence(), equations,
                                            parabolic_scheme)
            flux_face_value += numerical_flux * nxyzJ[dim][idM]
        end
        scalar_flux_face_values[idM] = flux_face_value
    end

    return nothing
end

function calc_divergence!(du, u::StructArray, t, flux_parabolic, mesh::DGMultiMesh,
                          equations::AbstractEquationsParabolic,
                          boundary_conditions, dg::DGMulti, parabolic_scheme, cache,
                          cache_parabolic)
    set_zero!(du, dg)

    calc_volume_integral_divergence!(du, u, flux_parabolic, mesh, equations, dg, cache,
                                     cache_parabolic)

    # interpolates from solution coefficients to face quadrature points
    (; projection_face_interpolation_matrix) = cache_parabolic
    flux_parabolic_face_values = cache_parabolic.gradients_face_values # reuse storage
    for dim in eachdim(mesh)
        apply_to_each_field(mul_by!(projection_face_interpolation_matrix),
                            flux_parabolic_face_values[dim], flux_parabolic[dim])
    end

    # compute fluxes at interfaces
    (; scalar_flux_face_values) = cache_parabolic
    calc_interface_flux_divergence!(scalar_flux_face_values,
                                     mesh, equations, dg, parabolic_scheme, cache,
                                     cache_parabolic, t)

    calc_boundary_flux!(scalar_flux_face_values, cache_parabolic.u_face_values, t,
                        Divergence(),
                        boundary_conditions, mesh, equations, dg, cache, cache_parabolic)

    calc_parabolic_penalty!(scalar_flux_face_values, cache_parabolic.u_face_values, t,
                            boundary_conditions, mesh, equations, dg, parabolic_scheme,
                            cache, cache_parabolic)

    # surface contributions
    apply_to_each_field(mul_by_accum!(cache_parabolic.divergence_lift_matrix), du,
                        scalar_flux_face_values)

    return nothing
end

# assumptions: parabolic terms are of the form div(f(u, grad(u))) and
# will be discretized first order form as follows:
#               1. compute grad(u)
#               2. compute f(u, grad(u))
#               3. compute div(u)
# boundary conditions will be applied to both grad(u) and div(u).
function rhs_parabolic!(du, u, t, mesh::DGMultiMesh,
                        equations_parabolic::AbstractEquationsParabolic,
                        boundary_conditions, source_terms_parabolic,
                        dg::DGMulti, parabolic_scheme, cache, cache_parabolic)
    set_zero!(du, dg)

    @trixi_timeit timer() "transform variables" begin
        (; u_transformed, gradients, flux_parabolic) = cache_parabolic
        transform_variables!(u_transformed, u, mesh, equations_parabolic,
                             dg, cache)
    end

    @trixi_timeit timer() "calc gradient" begin
        calc_gradient!(gradients, u_transformed, t, mesh, equations_parabolic,
                       boundary_conditions, dg, parabolic_scheme, cache, cache_parabolic)
    end

    @trixi_timeit timer() "calc parabolic fluxes" begin
        calc_parabolic_fluxes!(flux_parabolic, u_transformed, gradients, t,
                               mesh,
                               have_space_time_dependent_flux(equations_parabolic),
                               equations_parabolic, dg, cache, cache_parabolic)
    end

    @trixi_timeit timer() "calc divergence" begin
        calc_divergence!(du, u_transformed, t, flux_parabolic, mesh, equations_parabolic,
                         boundary_conditions, dg, parabolic_scheme, cache, cache_parabolic)
    end

    @trixi_timeit timer() "jacobian" begin
        # Note: we do not flip the sign of the geometric Jacobian here.
        # This is because the parabolic fluxes are assumed to be of the form
        #   `du/dt + df/dx = dg/dx + source(x,t)`,
        # where f(u) is the inviscid flux and g(u) is the parabolic flux.
        invert_jacobian!(du, mesh, equations_parabolic, dg, cache; scaling = 1)
    end

    @trixi_timeit timer() "source terms parabolic" begin
        calc_sources_parabolic!(du, u, gradients, t, source_terms_parabolic, mesh,
                                equations_parabolic, dg, cache)
    end

    return nothing
end

# Multiple calc_sources_parabolic! to resolve method ambiguities
function calc_sources_parabolic!(du, u, gradients, t, source_terms_parabolic::Nothing,
                                 mesh, equations_parabolic,
                                 dg::Union{<:DGMulti, <:DGMultiFluxDiffSBP}, cache)
    return nothing
end

# uses quadrature + projection to compute source terms.
function calc_sources_parabolic!(du, u, gradients, t, source_terms_parabolic,
                                 mesh, equations_parabolic, dg::DGMulti, cache)
    md = mesh.md
    @threaded for e in eachelement(mesh, dg, cache)
        for i in eachnode(dg)
            du[i, e] = du[i, e] +
                       source_terms_parabolic(u[i, e], SVector(getindex.(gradients, i, e)),
                                              SVector(getindex.(md.xyzq, i, e)),
                                              t, equations_parabolic)
        end
    end

    return nothing
end
