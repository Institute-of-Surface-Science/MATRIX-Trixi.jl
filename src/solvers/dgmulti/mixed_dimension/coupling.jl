function edge_flux!(K, g, blocks, p, refs, gradients, a, b, i, j, penalty)
    t, w=quadrature(max(p[i], p[j]))
    X=g.physical[i]
    tri=g.cells[i, :]
    first, second=findfirst(==(a), tri), findfirst(==(b), tri)
    v=X[:, second]-X[:, first]
    L=norm(v)
    normal=[v[2], -v[1]]/L
    dot(normal, X[:, 6-first-second]-X[:, first])>0 && (normal .*= -1)
    function side(k)
        V=bernstein(p[k], trace_coordinates(g.cells[k, :], a, b, t))
        ref=refs[p[k]]
        area, dx, dy=gradients[k]
        d=g.D[k]*g.scale[k]
        dn=d*(V/ref.B)*(normal[1]*dx+normal[2]*dy)
        return V, dn, d*L/(2area)*(p[k]+1)^2
    end
    vl, nl, l=side(i)
    vr, nr, r=side(j)
    J=hcat(vl, -vr)
    weighted=Diagonal(w*L)*J
    A=hcat(r*nl, l*nr)/(l+r)
    S=A'*weighted
    add_block!(K, vcat(blocks[i], blocks[j]), (2penalty*l*r/(l+r))*J'*weighted-S-S')
end

function line_end(idx, side, q, k_over_h, penalty, weights = [1.0])
    # f = K_t ∂ₙu at this endpoint. The hybrid trace is
    # λ = Σ(τ u - f)/Στ. Eliminating it leaves a weighted variance of
    # v = u - f/τ and a local term -f²/τ. Numerical outflux is τ(v-λ).
    start = first(idx) + (side == 1 ? 0 : q)
    step = side == 1 ? 1 : -1
    pairs = [(a, a + step) for a in range(start; step = q+1, length = length(weights))]
    tau=penalty*(q+1)^2*k_over_h
    alpha=q/(penalty*(q+1)^2)
    return (; ids = first(pairs), tau, alpha, pairs, weights)
end

function vertex!(K, ends)
    length(ends)>=2 || return
    total=sum(e.tau for e in ends)
    total==0 && return
    for (j, e) in enumerate(ends)
        add_block!(K, e.ids, -e.tau*e.alpha^2*[1.0 -1.0; -1.0 1.0])
        for i in 1:(j - 1)
            other=ends[i]
            jump=[1-e.alpha, e.alpha, other.alpha-1, -other.alpha]
            add_block!(K, (e.ids..., other.ids...), e.tau*other.tau/total*(jump*jump'))
        end
    end
end

function vertex_fluxes(ends, u)
    length(ends)>=2 || return zeros(length(ends))
    z=u[ends[1].ids[1]]
    traces = [sum(w * ((u[a]-z) - e.alpha * (u[a]-u[b]))
                  for ((a, b), w) in zip(e.pairs, e.weights))
              for e in ends]
    tau=[e.tau for e in ends]
    sum(tau)>0 || return zeros(length(ends))
    return tau .* (traces .- dot(tau, traces)/sum(tau))
end

"""
    assemble(g, pg, pl; film=nothing, penalty=4.0, transmission=nothing, ...)

Assemble a discontinuous triangle/line pair. `pg` and `pl` give polynomial
degrees per cell and segment. The geometry stores `x` (2×N), `cells` (E×3),
`edges` (S×2), mapped `physical` triangle coordinates, measure corrections
`scale`, `regions`, `D`, and per-line `patches`, `width`, `tangent`, `beta`.
Adjacent triangles in different regions exchange only through their line.
`transmission(entries, blocks, refs, gradients, segment, sides, penalty)` can
replace the two standard face integrals of a resolved film. Junction traces
are eliminated locally and contribute no additional mass.
"""
function assemble(g, pg, pl; penalty = 4.0, film = nothing, transmission = nothing,
                  host_penalty = penalty, film_penalty = penalty,
                  junction_penalty = penalty)
    nt=length(pg)
    ns=length(pl)
    check_mesh(g.x, g.cells, g.edges)
    length(g.physical) == length(g.scale) == length(g.D) == length(g.regions) == nt ||
        throw(DimensionMismatch("Expected one mapping and coefficient per triangle"))
    length(g.patches) == length(g.width) == length(g.tangent) == length(g.beta) == ns ||
        throw(DimensionMismatch("Expected one patch and coefficient set per segment"))
    all(v -> isfinite(v) && v > 0, g.scale) && all(v -> isfinite(v) && v > 0, g.D) ||
        throw(ArgumentError("Invalid measure scale or bulk diffusivity"))
    for coefficients in (g.width, g.tangent, g.beta)
        all(v -> isfinite(v) && v >= 0, coefficients) ||
            throw(ArgumentError("Invalid line coefficient"))
    end
    length(pg)==size(g.cells, 1) && length(pl)==size(g.edges, 1) ||
        throw(DimensionMismatch())
    all(p->1<=p<=5, vcat(pg, pl)) && isfinite(penalty) && penalty>0 ||
        throw(ArgumentError("Invalid polynomial degree or penalty"))
    all(x->isfinite(x) && x>0, (host_penalty, film_penalty, junction_penalty)) ||
        throw(ArgumentError("All coupling penalties must be finite and positive"))
    refs=Dict(p=>reference(p) for p in unique(pg))
    sizes = [isfilm(film, i) ? (pl[i]+1)*length(film.weights) : pl[i]+1 for i in 1:ns]
    blocks=partition_ranges(vcat([(p+1)*(p+2)÷2 for p in pg], sizes))
    n=last(last(blocks))
    mc=(Int[], Int[], Float64[])
    kc=(Int[], Int[], Float64[])
    capacity=zeros(nt+ns)
    adj=[Int[] for _ in capacity]
    gradients=Vector{Tuple{Float64, Matrix{Float64}, Matrix{Float64}}}(undef, nt)
    for i in 1:nt
        ref=refs[pg[i]]
        area, dx, dy=gradients[i]=basis_gradient(g.physical[i], ref)
        capacity[i]=area*g.scale[i]
        add_block!(mc, blocks[i], capacity[i]*ref.mass)
        add_block!(kc, blocks[i], capacity[i]*g.D[i]*(dx'*ref.volume*dx+dy'*ref.volume*dy))
    end
    owners=edge_owners(g.cells)
    arcs=Dict(minmax(a, b)=>j for (j, (a, b)) in enumerate(eachrow(g.edges)))
    all(edge -> haskey(owners, edge), keys(arcs)) ||
        throw(ArgumentError("Segment not on mesh"))
    for ((a, b), ids) in owners
        length(ids)==2 || continue
        i, j=ids
        if g.regions[i]!=g.regions[j]
            haskey(arcs, (a, b)) || error("Unassigned inter-region contact")
            continue
        end
        # Two contacts to the same host on an embedded crack do not turn
        # it into an insulating slit. Only same-region faces use interior DG.
        push!(adj[i], j)
        push!(adj[j], i)
        edge_flux!(kc, g, blocks, pg, refs, gradients, a, b, i, j, host_penalty)
    end
    incidence=Dict{Int, Vector{Tuple{Int, Int}}}()
    for (i, (a, b)) in enumerate(eachrow(g.edges))
        q=pl[i]
        idx=blocks[nt+i]
        L=norm(g.x[:, a]-g.x[:, b])
        t, w=quadrature(q)
        V=line_values(q, t)
        D=line_gradient(q, t)
        capacity[nt+i]=g.width[i]*L
        if isfilm(film, i)
            capacity[nt+i] *= film.partition
            mass = V' * Diagonal(w) * V
            along = D' * Diagonal(w) * D
            add_block!(mc, idx, capacity[nt+i] * kron(film.mass, mass))
            add_block!(kc, idx,
                       film.partition * (g.tangent[i]/L * kron(film.mass, along) +
                        film.normal[i] * L * kron(film.stiffness, mass)))
        else
            add_block!(mc, idx, capacity[nt+i]*V'*Diagonal(w)*V)
            add_block!(kc, idx, g.tangent[i]/L*D'*Diagonal(w)*D)
        end
        for (k, node) in enumerate((a, b))
            push!(get!(incidence, node, Tuple{Int, Int}[]), (i, k))
        end
        sides=owners[minmax(a, b)]
        if !isnothing(transmission)
            # A resolved two-sided film may have additional physical contacts
            # and a direct parallel path. Assemble these once per segment.
            isfilm(film, i) || error("Custom transmission requires a resolved film")
            transmission(kc, blocks, refs, gradients, i, sides, penalty)
            continue
        end
        for j in sides
            # One exchange integral for each actual material face. Integrate
            # the product of the different orders at a common quadrature.
            z, weights=quadrature(max(q, pg[j]))
            if isfilm(film, i)
                contact = film_contact(g, film, pg[j], q, refs[pg[j]], gradients[j], blocks,
                                       i, j, penalty, z)
                add_block!(kc, contact.ids, L * contact_form(contact, weights))
                continue
            end
            bulk=bernstein(pg[j], trace_coordinates(g.cells[j, :], a, b, z))
            B=hcat(bulk, -line_values(q, z))
            add_block!(kc, vcat(blocks[j], idx), g.beta[i]*L*B'*Diagonal(weights)*B)
        end
    end
    stars=map(sort(collect(keys(incidence)))) do node
        incident=incidence[node]
        # A two-sided continuation of a bonded film is distinct from a
        # mixed or branching junction. The contact penalty remains `penalty`.
        η = length(incident)==2 && all(t->isfilm(film, t[1]), incident) ? film_penalty :
            junction_penalty
        ends=map(incident) do (i, side)
            a, b=g.edges[i, :]
            L=norm(g.x[:, a]-g.x[:, b])
            for (j, _) in incident
                i!=j && g.patches[i]==g.patches[j] && push!(adj[nt+i], nt+j)
            end
            if isfilm(film, i)
                line_end(blocks[nt+i], side, pl[i], film.partition*g.tangent[i]/L, η,
                         film.weights)
            else
                line_end(blocks[nt+i], side, pl[i], g.tangent[i]/L, η)
            end
        end
        if any(e -> length(e.pairs) > 1, ends)
            film_vertex!(kc, ends, film)
        else
            vertex!(kc, ends)
        end
        return (; node, ends)
    end
    M=sparse(mc..., n, n)
    K=sparse(kc..., n, n)
    K=(K+K')/2
    K-=spdiagm(0=>vec(sum(K; dims = 2)))
    z=vec(sum(M; dims = 1))
    all(>(0), z) || error("Invalid capacity")
    foreach(sort!, adj)
    groups = vcat(g.regions, g.patches)
    codes = Dict(key => i for (i, key) in enumerate(unique(groups)))
    group = [codes[key] for key in groups]
    return (; M, K, z, n, blocks, capacity, adj, stars, nt, ns, pg, pl, owners, arcs, film,
            penalty, group)
end
