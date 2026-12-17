mutable struct TriangleBounds
    np::Int
    enabled::Bool
    corrections::Int
    mean_failures::Int
    mean_change::Float64
    worst_before::Float64
    worst_after::Float64
    min_mean::Float64
    max_mean::Float64
    largest_bad_fraction::Float64
    areas::Vector{Float64}
end
function TriangleBounds(np, enabled, areas)
    TriangleBounds(np, enabled, 0, 0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, areas/sum(areas))
end

function (check::TriangleBounds)(u)
    bad_area=0.0
    for (element, c) in enumerate(eachcol(reshape(u, check.np, :)))
        lo, hi=extrema(c)
        avg=sum(c)/check.np
        check.min_mean=min(check.min_mean, avg)
        check.max_mean=max(check.max_mean, avg)
        lo>=0 && hi<=1 && continue
        check.worst_before=max(check.worst_before, -lo, hi-1)
        if avg < -1e-10 || avg>1+1e-10
            check.mean_failures+=1
            bad_area+=check.areas[element]
        end
        if check.enabled
            # Convex hull of Bernstein coefficients encloses the *entire*
            # polynomial. Rescaling cannot repair an inadmissible cell mean.
            theta=1.0
            lo<0 && (theta=avg>0 ? min(theta, avg/(avg-lo)) : 0.0)
            hi>1 && (theta=avg<1 ? min(theta, (1-avg)/(hi-avg)) : 0.0)
            @. c=avg+theta*(c-avg)
            check.mean_change=max(check.mean_change, abs(sum(c)/check.np-avg))
            check.corrections+=1
        end
        check.worst_after=max(check.worst_after, -minimum(c), maximum(c)-1)
    end
    check.largest_bad_fraction=max(check.largest_bad_fraction, bad_area)
    return nothing
end

# An experimental fallback for an inadmissible *mean*, separate from the
# polynomial scaling. Allow exchanges only through a connected patch of the
# same material. If the patch has insufficient capacity, leave the violation
# visible to the independent mean check. Never transfer through a barrier.
mutable struct PatchAudit
    bounds::TriangleBounds
    neighbors::Vector{Vector{Int}}
    means::Vector{Float64}
    material::Vector{Int}
    rings::Int
    repairs::Int
    moved::Float64
    drift::Float64
end

function PatchAudit(sys, rings)
    adj=[Int[] for _ in sys.areas]
    for pair in values(edge_owners(sys.cells))
        length(pair)==2 || continue
        i, j=pair
        sys.materials[i]==sys.materials[j] || continue
        push!(adj[i], j)
        push!(adj[j], i)
    end
    foreach(sort!, adj)
    return PatchAudit(TriangleBounds(sys.np, true, sys.areas), adj, zeros(length(adj)),
                      sys.materials, rings, 0, 0.0,
                      0.0)
end

function redistribute_mean!(mean, weight, neighbors, rings, cell)
    target=mean[cell]<0 ? 0.0 : 1.0
    change=(target-mean[cell])*weight[cell]
    available(i)=0<=mean[i]<=1 ? abs(target-mean[i])*weight[i] : 0.0
    patch=[cell]
    start=1
    for _ in 1:rings
        stop=length(patch)
        for j in start:stop, neighbor in neighbors[patch[j]]
            neighbor in patch || push!(patch, neighbor)
        end
        stop==length(patch) && break
        donors=@view patch[2:end]
        capacity=sum(available, donors)
        if capacity>=abs(change)
            for j in donors
                mean[j]-=change*(available(j)/capacity)/weight[j]
            end
            mean[cell]=target
            return abs(change)
        end
        start=stop+1
    end
    return 0.0
end

function repair_mean!(audit, cell)
    moved=redistribute_mean!(audit.means, audit.bounds.areas, audit.neighbors, audit.rings,
                             cell)
    audit.repairs+=moved>0
    audit.moved+=moved
end

function (audit::PatchAudit)(u)
    cells=reshape(u, audit.bounds.np, :)
    for (i, c) in enumerate(eachcol(cells))
        audit.means[i]=sum(c)/length(c)
    end
    before=copy(audit.means)
    for i in eachindex(before)
        -1e-10<=before[i]<=1+1e-10 || repair_mean!(audit, i)
    end
    for (i, c) in enumerate(eachcol(cells))
        c .+= audit.means[i]-before[i]
    end
    audit.bounds(u)
    net=zeros(maximum(audit.material))
    for (i, c) in enumerate(eachcol(cells))
        net[audit.material[i]]+=audit.bounds.areas[i]*(sum(c)/length(c)-before[i])
    end
    audit.drift=max(audit.drift, maximum(abs, net))
    return nothing
end

# Move any excess to the nearest available normal coefficients at the same
# tangential index. Preserve the integrated profile for each such column
# never send mass to another segment or to a grain. If a column's mean is
# inadmissible leave it for the ordinary block limiter. This is a conservative
# projection, not a change to the stage fluxes or to the physical resistance.
function limit_column!(col, w)
    low, high = extrema(col)
    low >= 0 && high <= 1 && return false
    0 <= dot(w, col) <= 1 || return false
    for k in eachindex(col)
        0 <= col[k] <= 1 && continue
        target = clamp(col[k], 0.0, 1.0)
        remaining = (col[k] - target)*w[k]
        for d in 1:(length(w) - 1)
            for l in (k-d, k+d)
                1 <= l <= length(w) || continue
                if remaining > 0
                    amount = min(remaining, max(0.0, (1-col[l])*w[l]))
                else
                    amount = max(remaining, min(0.0, -col[l]*w[l]))
                end
                col[l] += amount/w[l]
                remaining -= amount
            end
            iszero(remaining) && break
        end
        col[k] = target + remaining/w[k]
    end
    return true
end

function limit_columns!(u, sys)
    film = sys.film
    isnothing(film) && return 0
    count = 0
    for j in findall(film.bonded)
        idx = sys.blocks[sys.nt+j]
        for col in eachrow(reshape(view(u, idx), sys.pl[j]+1, :))
            count += limit_column!(col, film.weights)
        end
    end
    return count
end

# Only edges of the same grain, or segments of the very same patch, may
# participate in the mean repair. A geometric intersection never authorizes
# transfer between materials. Store the complete correction budget.
mutable struct Bounds
    rings::Int
    failed::Int
    scaled::Int
    repaired::Int
    moved::Float64
    drift::Float64
    excess::Float64
    initial_excess::Float64
end
Bounds(rings)=Bounds(rings, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)

"""
    limit!(u, core, check::Bounds, troubled=nothing; columns=true)

Apply the conservative Bernstein coefficient limiter on the unit interval.
`Bounds(-1)` audits without changing the state, `Bounds(0)` permits only local
corrections, and a positive radius permits redistribution over the supplied
same-region adjacency. Always check `failed`, `excess` and `drift`: an
inadmissible mean with insufficient neighboring capacity cannot be repaired.
"""
function limit!(u, core, check::Bounds, troubled = nothing; columns = true)
    columns && check.rings >= 0 && !isnothing(core.film) && limit_columns!(u, core)
    (; blocks, capacity, adj)=core
    # Shared span endpoints receive contributions from both adjacent spans.
    function average(i, v)
        if i > core.nt && isfilm(core.film, i-core.nt) && core.film.layers > 1
            return dot(view(core.z, blocks[i]), v)/capacity[i]
        end
        return sum(v)/length(v)
    end
    before=[average(i, view(u, ids)) for (i, ids) in enumerate(blocks)]
    means=copy(before)
    for i in eachindex(means)
        violation=max(-before[i], before[i]-1)
        check.initial_excess=max(check.initial_excess, violation)
        if !isnothing(troubled) && violation>1e-10
            troubled[i]=true
        end
        (violation<=1e-10 || check.rings<=0) && continue
        moved=redistribute_mean!(means, capacity, adj, check.rings, i)
        check.repaired+=moved>0
        check.moved+=moved
    end
    for (i, ids) in enumerate(blocks)
        v=view(u, ids)
        avg=means[i]
        delta=avg-before[i]
        check.failed+=!(-1e-10<=avg<=1+1e-10)
        if check.rings>=0
            low, high=extrema(v)
            a=low+delta
            b=high+delta
            theta=1.0
            a<0 && (theta=avg>0 ? min(theta, avg/(avg-a)) : 0.0)
            b>1 && (theta=avg<1 ? min(theta, (1-avg)/(b-avg)) : 0.0)
            check.scaled+=theta<1
            if theta<1 || !iszero(delta)
                @. v=avg+theta*(v-before[i])
            end
        end
        check.excess=max(check.excess, -minimum(v), maximum(v)-1)
        means[i]=average(i, v)-before[i]
    end
    net=zeros(maximum(core.group))
    for i in eachindex(means)
        net[core.group[i]]+=capacity[i]*means[i]
    end
    check.drift=max(check.drift, maximum(abs, net)/sum(capacity))
    return nothing
end
