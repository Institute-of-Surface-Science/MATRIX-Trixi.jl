"""
    assemble(x, cells, d, boundary_edges, p; penalty=4.0)

Assemble a scalar triangular SIPG diffusion operator with one diffusivity per
triangle, harmonic face weights and an observation trace on `boundary_edges`.
Other exterior edges have homogeneous natural boundary conditions.
"""
function assemble(x, cells, d, boundary_edges, p; penalty = 4.0)
    check_mesh(x, cells, boundary_edges)
    all(v->isfinite(v) && v>0, d) ||
        throw(ArgumentError("Nonpositive material diffusivity"))
    isfinite(penalty) && penalty>0 || throw(ArgumentError("Penalty must be positive"))
    ref=reference(p)
    np=ref.np
    ne=size(cells, 1)
    n=np*ne
    idx(i)=((i - 1) * np + 1):(i * np)
    length(d)==ne || throw(DimensionMismatch())
    mc=(Int[], Int[], Float64[])
    kc=(Int[], Int[], Float64[])
    areas=zeros(ne)
    dx=Vector{Matrix{Float64}}(undef, ne)
    dy=similar(dx)
    for (i, t) in enumerate(eachrow(cells))
        area, grad=triangle_geometry(x, t)
        areas[i]=area
        dx[i]=2*(grad[1, 2]*ref.dr+grad[1, 3]*ref.ds)
        dy[i]=2*(grad[2, 2]*ref.dr+grad[2, 3]*ref.ds)
        add_block!(mc, idx(i), area*ref.mass)
        add_block!(kc, idx(i), d[i]*area*(dx[i]'*ref.volume*dx[i]+dy[i]'*ref.volume*dy[i]))
    end
    boundary=Set(minmax(a, b) for (a, b) in eachrow(boundary_edges))
    ri=Int[]
    rj=Int[]
    rv=Float64[]
    rw=Float64[]
    function face(i, a, b)
        t=cells[i, :]
        side=only(f for f in ref.trace if minmax(t[f.a], t[f.b])==(a, b))
        order=t[side.a]==a ? (1:length(ref.weights)) : (length(ref.weights):-1:1)
        return side.V[order, :], side.interp[order, :]
    end
    for ((a, b), owners) in edge_owners(cells)
        left=owners[1]
        edge=x[:, b]-x[:, a]
        L=norm(edge)
        if length(owners)==1
            (a, b) in boundary || continue # natural insulation
            delete!(boundary, (a, b))
            V, _=face(left, a, b)
            for q in axes(V, 1)
                push!(rw, L*ref.weights[q])
                for j in axes(V, 2)
                    iszero(V[q, j]) && continue
                    push!(ri, length(rw))
                    push!(rj, idx(left)[j])
                    push!(rv, V[q, j])
                end
            end
            continue
        end
        right=owners[2]
        normal=[edge[2], -edge[1]]/L
        third=only(setdiff(cells[left, :], (a, b)))
        dot(normal, x[:, third]-x[:, a])>0 && (normal .*= -1)
        vl, il=face(left, a, b)
        vr, ir=face(right, a, b)
        # Harmonic weights use each element's *normal* height, not its diameter.
        l=d[left]*L/(2areas[left])
        r=d[right]*L/(2areas[right])
        dn(i, V)=V*(normal[1]*dx[i]+normal[2]*dy[i])
        average=hcat((r/(l+r)*d[left])*dn(left, il), (l/(l+r)*d[right])*dn(right, ir))
        jump=hcat(vl, -vr)
        Wj=Diagonal(L*ref.weights)*jump
        consistency=average'*Wj
        tau=penalty*(p+1)^2*2l*r/(l+r)
        add_block!(kc, vcat(idx(left), idx(right)), tau*jump'*Wj-consistency-consistency')
    end
    isempty(boundary) || error("Unmatched or internal boundary edge")
    M=sparse(mc..., n, n)
    K=sparse(kc..., n, n)
    # Symmetrize assembly roundoff; use conservative flux differences in the
    # residual. The implicit factor and the residual must share the null mode.
    K=(K+K')/2
    K-=spdiagm(0=>vec(sum(K; dims = 2)))
    trace=BoundaryTrace(sparse(ri, rj, rv, length(rw), n), rw)
    return (; M, K, z = vec(sum(M; dims = 1)), trace, n, np, areas)
end
