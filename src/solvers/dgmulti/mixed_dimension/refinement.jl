const Edge=Tuple{Int, Int}
const Triangle=NTuple{3, Int}
const FACE=((1, 2), (2, 3), (3, 1))

# Conforming red/green bisections. Subdivide the already mapped triangles by
# the same barycentric maps so the displaced boundary and capacity stay fixed.
function refine(g, marked)
    mid=Dict{Edge, Int}()
    xcols=collect.(eachcol(g.x))
    for (a, b) in sort(collect(marked))
        mid[(a, b)]=length(xcols)+1
        push!(xcols, (g.x[:, a]+g.x[:, b])/2)
    end
    triangles=Triangle[]
    parent=Int[]
    transform=Matrix{Float64}[]
    for (i, t) in enumerate(eachrow(g.cells))
        local_x=Dict(t[j]=>Float64.(1:3 .== j) for j in 1:3)
        parts=Triangle[Tuple(t)]
        for (ia, ib) in FACE
            a, b=t[ia], t[ib]
            key=minmax(a, b)
            haskey(mid, key) || continue
            k=mid[key]
            local_x[k]=(local_x[a]+local_x[b])/2
            j=only(findall(v->a in v && b in v, parts))
            c=only(setdiff(parts[j], (a, b)))
            parts[j]=(a, k, c)
            push!(parts, (k, b, c))
        end
        for part in parts
            push!(parent, i)
            push!(triangles, part)
            push!(transform, hcat((local_x[v] for v in part)...))
        end
    end
    segments=Edge[]
    source=Int[]
    for (j, (a, b)) in enumerate(eachrow(g.edges))
        k=get(mid, minmax(a, b), 0)
        if k==0
            push!(segments, (a, b))
            push!(source, j)
        else
            append!(segments, [(a, k), (k, b)])
            append!(source, (j, j))
        end
    end
    cells=permutedims(reduce(hcat, collect.(triangles)))
    edges=permutedims(reduce(hcat, collect.(segments)))
    physical=[g.physical[i]*B for (i, B) in zip(parent, transform)]
    return (; x = reduce(hcat, xcols), cells, edges, physical, parent, source, transform,
            mid,
            regions = g.regions[parent], D = g.D[parent], scale = g.scale[parent],
            patches = g.patches[source],
            width = g.width[source], beta = g.beta[source], tangent = g.tangent[source])
end

function indicator(g, core, u)
    variation=[maximum(view(u, ids))-minimum(view(u, ids)) for ids in core.blocks]
    jump=zeros(length(variation))
    for ((a, b), ids) in core.owners
        length(ids)==2 || continue
        i, j=ids
        g.regions[i]==g.regions[j] || continue
        trace(l)=bernstein(core.pg[l],
                           trace_coordinates(g.cells[l, :], a, b, [0.0, 1.0]))*u[core.blocks[l]]
        value=norm(trace(i)-trace(j), Inf)
        jump[i]=max(jump[i], value)
        jump[j]=max(jump[j], value)
    end
    # Deliberate host/branch jumps are physical. Only differences along the
    # connected line graph count as unresolved endpoint jumps here.
    ends=last.(core.blocks)
    for star in core.stars
        ids=[e.ids[1] for e in star.ends]
        spread=maximum(u[ids])-minimum(u[ids])
        for id in ids
            i=searchsortedfirst(ends, id)
            jump[i]=max(jump[i], spread)
        end
    end
    score=sqrt.(core.capacity) .* (variation+jump)
    return (; score, variation, jump)
end
