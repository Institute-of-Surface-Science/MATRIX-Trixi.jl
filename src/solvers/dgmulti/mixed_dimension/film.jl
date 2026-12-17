# Unknowns are activities; concentration in the film
# is partition * activity. The transverse coordinate always goes from the
# designated minus phase to the plus phase, independently of mesh edge order.
struct FilmSpace
    degree::Int
    layers::Int
    knots::Vector{Float64}
    partition::Float64
    minus::BitVector
    bonded::BitVector
    normal::Vector{Float64} # D_perp / w, before solubility weighting
    mass::Matrix{Float64}
    stiffness::Matrix{Float64}
    weights::Vector{Float64}
end

isfilm(::Nothing, i) = false
isfilm(f::FilmSpace, i) = f.bonded[i]

# Symmetric fixed grading in the normal coordinate only.
function film_knots(layers, grading)
    layers >= 1 && isfinite(grading) && grading >= 0 ||
        throw(ArgumentError("Invalid film grading"))
    x = collect(range(0.0, 1.0; length = layers+1))
    if !iszero(grading)
        x .= 0.5 .+ tanh.(grading .* (2 .* x .- 1)) ./ (2tanh(grading))
        all(diff(x) .> 0) || throw(ArgumentError("Degenerate film intervals"))
    end
    return x
end

function face_scale(film, minus)
    h = minus ? film.knots[2] : 1 - film.knots[end-1]
    return inv(h)
end

"""
    film_space(g, bonded, minus, degree; layers=1, partition=1.0, normal_D, grading=0.0)

Resolve a film in the normal coordinate using shared span endpoints. The
normal direction goes from `minus` cells to the opposite phase independently
of segment ordering. The resolved layer represents its own resistance; ideal
faces impose continuity weakly without a second physical resistance.
"""
function film_space(g, bonded, minus, degree::Integer; layers::Integer = 1, partition = 1.0,
                    normal_D = g.tangent ./ g.width, grading = 0.0)
    degree in 1:5 && layers >= 1 && isfinite(partition) && partition > 0 ||
        throw(ArgumentError("Invalid film degree, layer count or partition coefficient"))
    length(bonded) == length(normal_D) == length(g.width) && length(minus) == length(g.D) ||
        throw(DimensionMismatch("One film flag and diffusivity per segment, one phase flag per triangle"))
    owners = edge_owners(g.cells)
    for j in findall(bonded)
        isfinite(g.width[j]) && g.width[j] > 0 || throw(ArgumentError("Invalid film width"))
        adj = owners[minmax(g.edges[j, :]...)]
        length(adj) == 2 && count(minus[adj]) == 1 ||
            throw(ArgumentError("Film needs two distinct phases"))
        isfinite(normal_D[j]) && normal_D[j] > 0 ||
            throw(ArgumentError("Nonpositive normal diffusivity"))
        # A non-default exchange law may represent additional contact resistance.
        # It cannot silently be discarded or counted again as a half-film.
        isapprox(g.beta[j], 2g.tangent[j]/g.width[j]^2) ||
            throw(ArgumentError("Resolved film requires ideal physical face contact"))
    end
    x, w = quadrature(degree)
    B, dB = line_values(degree, x), line_gradient(degree, x)
    knots = film_knots(layers, grading)
    n = degree*layers + 1
    mass, stiffness = zeros(n, n), zeros(n, n)
    M, K = B' * Diagonal(w) * B, dB' * Diagonal(w) * dB
    # C⁰ normal spans with tangential index varying fastest in each block.
    for k in 0:(layers - 1)
        ids = k*degree .+ (1:(degree + 1))
        scale = iszero(grading) ? layers : inv(knots[k+2] - knots[k+1])
        mass[ids, ids] .+= M / scale
        stiffness[ids, ids] .+= scale * K
    end
    return FilmSpace(degree, layers, knots, partition, minus, bonded, normal_D ./ g.width,
                     mass, stiffness,
                     vec(sum(mass; dims = 1)))
end

# Symmetric Nitsche transmission: the normal stiffness already contains the
# whole film resistance. This numerical penalty imposes continuity of activity.
function film_contact(g, film, p, q, ref, gradient, blocks, j, i, penalty, t)
    a, b = g.edges[j, :]
    L = norm(g.x[:, a] - g.x[:, b])
    tri, X = g.cells[i, :], g.physical[i]
    u, v = findfirst(==(a), tri), findfirst(==(b), tri)
    edge = X[:, v] - X[:, u]
    outward = [edge[2], -edge[1]]
    dot(outward, X[:, 6-u-v] - X[:, u]) > 0 && (outward .*= -1)
    area, dx, dy = gradient
    host = bernstein(p, trace_coordinates(tri, a, b, t))
    d = g.D[i] * g.scale[i]
    # Refer both fluxes to the centreline measure, even at mapped corners.
    dn = (d/L) * (host/ref.B) * (outward[1]*dx + outward[2]*dy)
    A = d * dot(edge, edge)/(2area*L) * (p+1)^2
    D = film.partition * film.normal[j] * face_scale(film, film.minus[i])
    B = D * (film.degree+1)^2
    block = blocks[length(g.D)+j]
    qn = q+1
    face = film.minus[i] ? block[1:qn] : block[(end - q):end]
    inner = face .+ (film.minus[i] ? qn : -qn)
    V = line_values(q, t)
    jump = hcat(host, -V, zero(V))
    # Derivative in the direction from the adjacent triangle into the film.
    normal = (D * film.degree * A/(A+B)) * V
    derivative = hcat((B/(A+B)) * dn, -normal, normal)
    return (; ids = vcat(blocks[i], face, inner), jump, derivative,
            tau = 2penalty*A*B/(A+B))
end

function contact_form(c, weights)
    weighted = Diagonal(weights) * c.jump
    H = c.derivative' * weighted
    return c.tau * c.jump' * weighted - H - H'
end

"""
    add_transmission!(entries, g, film, pg, pl, blocks, refs, gradients, segment, sides,
                      penalty, t, w; conductance, bypass, observe)

Couple the two host traces to opposite faces of one film segment. `conductance`
is a pair ordered from minus to plus. Each entry is either `nothing` (ideal
Nitsche contact) or a nonnegative conductance evaluated at the common quadrature
points. `bypass` couples the hosts directly. `observe(ids, flux, path)` receives
the corresponding oriented flux operators per unit length, before time stepping
or limiting. Paths 1, 2 and 3 point from minus to film, film to plus, and
minus to plus. The normal coordinate does not depend on vertex ordering.
"""
function add_transmission!(entries, g, film, pg, pl, blocks, refs, gradients, segment,
                           sides,
                           penalty, t, w; conductance = (nothing, nothing), bypass = 0.0,
                           observe = nothing)
    a, b = g.edges[segment, :]
    L = norm(g.x[:, a] - g.x[:, b])
    length(sides) == 2 && count(film.minus[sides]) == 1 ||
        throw(ArgumentError("A resolved interface must have one host on each side"))
    length(conductance) == 2 || throw(DimensionMismatch("Expected two face laws"))
    isfinite(bypass) && bypass >= 0 || throw(ArgumentError("Invalid bypass conductance"))
    hosts = film.minus[first(sides)] ? (first(sides), last(sides)) :
            (last(sides), first(sides))
    degree(i) = pg isa Integer ? pg : pg[i]
    q = pl isa Integer ? pl : pl[segment]
    for (path, i) in enumerate(hosts)
        p = degree(i)
        c = film_contact(g, film, p, q, refs[p], gradients[i], blocks, segment, i, penalty,
                         t)
        coefficient = conductance[path]
        if isnothing(coefficient)
            add_block!(entries, c.ids, L * contact_form(c, w))
            flux = c.tau * c.jump - c.derivative
        else
            all(v -> isfinite(v) && v >= 0, coefficient) ||
                throw(ArgumentError("Invalid face conductance"))
            flux = coefficient .* c.jump
            add_block!(entries, c.ids, c.jump' * Diagonal(L * w) * flux)
        end
        isnothing(observe) || observe(c.ids, path == 1 ? flux : -flux, path)
    end
    if bypass > 0
        V(i) = bernstein(degree(i), trace_coordinates(g.cells[i, :], a, b, t))
        i, j = hosts
        jump = hcat(V(i), -V(j))
        flux = bypass * jump
        ids = vcat(blocks[i], blocks[j])
        add_block!(entries, ids, jump' * Diagonal(L * w) * flux)
        isnothing(observe) || observe(ids, flux, 3)
    end
    return nothing
end

# Condense the common junction trace at each thickness coordinate. Scalar
# arms have a constant profile. This preserves transfer of the higher modes
# between neighbouring bonded segments without creating point storage.
function film_vertex!(K, ends, film)
    length(ends) >= 2 || return
    total = sum(e.tau for e in ends)
    total > 0 || return
    for (i, e) in enumerate(ends)
        normal_mass = length(e.pairs) == 1 ? ones(1, 1) : film.mass
        end_ids = [id for pair in e.pairs for id in pair]
        add_block!(K, end_ids, -e.tau * e.alpha^2 * kron(normal_mass, [1.0 -1.0; -1.0 1.0]))
        for j in 1:(i - 1)
            f = ends[j]
            tau = e.tau * f.tau / total
            # Integral of the squared profile jump. Each normal coefficient
            # acts on two tangential endpoint DOFs.
            pairs = vcat(e.pairs, f.pairs)
            ids = [id for pair in pairs for id in pair]
            m = length(film.weights)
            jump = zeros(m, length(ids))
            for k in 1:m
                ie = length(e.pairs) == 1 ? 1 : k
                jf = length(e.pairs) + (length(f.pairs) == 1 ? 1 : k)
                jump[k, 2ie-1] = 1-e.alpha
                jump[k, 2ie] = e.alpha
                jump[k, 2jf-1] = f.alpha-1
                jump[k, 2jf] = -f.alpha
            end
            add_block!(K, ids, tau * jump' * film.mass * jump)
        end
    end
end
