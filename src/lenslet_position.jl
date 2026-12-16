function get_lensletmap(profiles)
    lensletmap = zeros(Int, 2048, 2048)
    for (i, p) in enumerate(profiles)
        if !is_profile(p)
            continue
        end
        mask = view(lensletmap, p.bbox) .> 0
        view(lensletmap, p.bbox) .= i
        view(lensletmap, p.bbox)[mask] .= 100000
    end
    return lensletmap
end


function transform_grid(grid, offset, scale, θ)
    R = @SArray [
        cos(θ) -sin(θ)
        sin(θ) cos(θ)
    ]
    return scale .* (R * grid) .+ offset
end

function poly_coeffs_size(order::Integer)
    order >= 0 || error("order must be non-negative")
    return (order + 1) * (order + 2) ÷ 2
end

function poly_order_from_coeffs_size(ncoeff::Integer)
    ncoeff >= 0 || error("number of coefficients must be non-negative")
    order_value = (-3 + sqrt(1 + 8 * ncoeff)) / 2
    isinteger(order_value) || error("invalid number of coefficients: $ncoeff")
    order = Int(order_value)
    return order
end

"""
    build_poly_matrix(grid, order) -> A

Build the design matrix for a 2D polynomial fit of degree `order` from a `2×N` grid.

Each column of `A` corresponds to a monomial basis term `x^(deg-p) * y^p`, ordered as:
- column 1: 1  (constant)
- deg=1, p=0..1:  x, y
- deg=2, p=0..2:  x², xy, y²
- deg=3, p=0..3:  x³, x²y, xy², y³
- ...

The column ordering matches `transform_grid_poly`, so coefficients obtained by fitting with
`A` can be used directly with `transform_grid_poly`.

# Returns
- `Matrix{T}` of size `(N, poly_coeffs_size(order))`
"""
function build_poly_matrix(grid::AbstractMatrix{T}, order::Integer) where {T}
    order >= 0 || error("order must be non-negative")
    gx = grid[1, :]
    gy = grid[2, :]
    n = size(grid, 2)
    ncols = poly_coeffs_size(order)
    A = ones(T, n, ncols)

    xpows = Vector{Vector{T}}(undef, order + 1)
    ypows = Vector{Vector{T}}(undef, order + 1)
    xpows[1] = ones(T, n)
    ypows[1] = ones(T, n)
    @inbounds for p in 2:(order + 1)
        xpows[p] = xpows[p - 1] .* gx
        ypows[p] = ypows[p - 1] .* gy
    end

    k = 2
    @inbounds for deg in 1:order
        for p in 0:deg
            A[:, k] .= xpows[deg - p + 1] .* ypows[p + 1]
            k += 1
        end
    end
    return A
end

function filter_grid(grid)
    mask = 1 .< grid[1, :] .< 2048 .&& 1 .< grid[2, :] .< 2048
    grid = grid[:, mask]
    return grid
end

function build_boxes(grid, lamp; threshold = 4, bboxparams = BboxParams(), xshift_bbox = false)
    medlamp = median(lamp.value)
    mask = trues(size(grid, 2))
    boxes = Vector{ProfileBBox}(undef, size(grid, 2))
    @inbounds   for i in axes(grid, 2)
        box = get_bbox(grid[1, i], grid[2, i]; bbox_params = bboxparams)
        if box isa LensletError
            mask[i] = false
            continue
        end
        if mean(view(lamp, box)).value < medlamp / threshold
            mask[i] = false
            continue
        end
        if xshift_bbox
            shifted_box = get_bbox(get_meanx(lamp, box), grid[2, i]; bbox_params = bboxparams)
            if shifted_box isa LensletError
                mask[i] = false
            else
                boxes[i] = shifted_box
            end
        else
            boxes[i] = box
        end
    end
    return mask, boxes[mask]
end

function transform_grid(grid, x)
    length(x) == 4 &&  return transform_grid(grid, x[1:2], x[3], x[4])
    length(x) == 5 &&  return transform_grid(grid, x[1:2], x[3:4], x[5])
    error("x should have length 4 or 5")
end

function dist_grid(kdtree::KDTree, grid; maxdist = 14.0)
    _, dists = knn(kdtree, grid, 1)
    return mapreduce(x -> ifelse(x[1] < maxdist, abs(x[1]), maxdist), +, dists)
end

# fixed number of chunks, so that the summation order (hence the result) does not depend on the number of threads
const GRID_DISTANCE_CHUNKS = 64

"""
    grid_distance(kdtree, grid0, x; maxdist = 14.0)

Same as `dist_grid(kdtree, filter_grid(transform_grid(grid0, x)); maxdist = maxdist)`:
the sum over the points of `grid0` transformed by `x` (see [`transform_grid`](@ref)) that
fall inside the detector of their distance to the nearest point of `kdtree`, clipped at
`maxdist`. Computed point by point without allocating, in parallel.
"""
function grid_distance(kdtree::KDTree, grid0::AbstractMatrix, x; maxdist = 14.0)
    offset, scale, θ = _grid_parameters(x)
    sc = sincos(θ)
    return tmapreduce(+, index_chunks(axes(grid0, 2); n = GRID_DISTANCE_CHUNKS)) do points
        _grid_distance(kdtree, grid0, points, offset, scale, sc, maxdist)
    end
end

# (offset, scale, θ) as used by transform_grid(grid, x)
function _grid_parameters(x)
    length(x) == 4 && return (x[1], x[2]), (x[3], x[3]), x[4]
    length(x) == 5 && return (x[1], x[2]), (x[3], x[4]), x[5]
    error("x should have length 4 or 5")
end

function _grid_distance(kdtree, grid0, points, offset, scale, (s, c), maxdist)
    total = 0.0
    @inbounds for i in points
        g1 = grid0[1, i]
        g2 = grid0[2, i]
        p1 = scale[1] * (c * g1 - s * g2) + offset[1]
        p2 = scale[2] * (s * g1 + c * g2) + offset[2]
        (1 < p1 < 2048 && 1 < p2 < 2048) || continue
        _, d = nn(kdtree, SVector(p1, p2))
        total += ifelse(d < maxdist, abs(d), maxdist)
    end
    return total
end

function adjust_grid_param!(
        kdtree::KDTree, grid0, x;
        maxeval = 10_000,
        verbose = false
    )
    cost(x) = grid_distance(kdtree, grid0, x)
    Newuoa.optimize!(cost, x, 1.0, 1.0e-9; check = false, maxeval = maxeval, verbose = verbose)
    return x
end

function hexagonal_grid(halflen)
    B = @SArray [
        1 1 / 2
        0 √3 / 2
    ]

    idx = -halflen:halflen
    grid = Array{Float64}(undef, 2, length(idx)^2)
    n = 1
    for v in Iterators.product(idx, idx)
        coord = B * vcat(v...)
        grid[:, n] = coord
        n = n + 1
    end
    return grid[:, 1:(n - 1)]
end


function fit_lenslet_grid(centers; halflensequence = (1, 5, 15, 25, 50, 100, 150), maxeval = 1000, verbose = 0, scale = 15.0, θ = 0.0, offset = nothing, center = [1024.0, 1024.0])
    kdtree = KDTree(centers)

    centeridx, _ = knn(kdtree, center, 1)
    if isnothing(offset)
        offset = centers[:, centeridx[1]][:]
    end
    x = vcat(offset..., scale..., θ)

    for hl in halflensequence
        grid = hexagonal_grid(hl)
        adjust_grid_param!(kdtree, grid, x; maxeval = maxeval, verbose = (verbose > 1))
    end
    (verbose > 0) && @info "Final grid parameters: offset=($(x[1]), $(x[2])), scale=$(x[3]), θ=$(rem2pi(x[4], RoundNearest)))"
    grid = filter_grid(transform_grid(hexagonal_grid(150), x))
    return grid, x
end


function estimate_lenslet_warping(grid, centers; verbose = 0, order = 3)
    kdtree = KDTree(grid)
    idx, dist = knn(kdtree, centers, 1)
    xc = [x[1] for x in idx]
    selected = [d[1] .< 14.0 for d in dist]
    xc = xc[selected]
    grd = view(grid, :, xc)
    A = build_poly_matrix(grd, order)
    ML = inv(A' * A) * A'
    px = ML * (grd[1, :] .- centers[1, selected])
    py = ML * (grd[2, :] .- centers[2, selected])
    if verbose > 0
        @info "Estimated lenslet warping polynomial coefficients (order $order):"
        for i in 1:length(px)
            @info "  x coeff $i: $(px[i]), y coeff $i: $(py[i])"
        end
    end
    coefs = hcat(px, py)
    return coefs
end

function correct_lenslet_warping(grid, coefs)
    A = build_poly_matrix(grid, poly_order_from_coeffs_size(size(coefs, 1)))
    correction = A * coefs
    corrected_grid = grid .- correction'
    return corrected_grid
end


function cross_correlation(λ, lasers, laser_line_width, lasers_λs)
    T = Float64
    # FFTW.ESTIMATE: the default MEASURE picks the algorithm by timing it, so the rounding of
    # the result, and the calibration, would change from one Julia session to the next.
    F = LinOpDFT(T, (2048, 2048); flags = FFTW.ESTIMATE)
    Δλ = (λ[end] - λ[1]) / (length(λ) - 1)

    # The correlations are linear in the templates: sum the templates (and their squares)
    # of all lines first, then correlate once.
    templates = zeros(T, 2048, 2048)
    squares = zeros(T, 2048, 2048)
    for laser_λ in lasers_λs
        laser_template = gaussian.(laser_line_width, T.(-2:2)) .* (gaussian.(laser_line_width * Δλ, T.(λ .- laser_λ)))'
        laser_template ./= sum(laser_template)

        laser_template ./= sqrt(sum(laser_template .^ 2))
        flipped = laser_template[end:-1:1, end:-1:1]
        view(templates, 1023:1027, 1004:1047) .+= flipped
        view(squares, 1023:1027, 1004:1047) .+= flipped .^ 2
    end
    A = inv(F) * ((F * fftshift(templates)) .* (F * (lasers.value .* lasers.precision)))
    b = inv(F) * ((F * fftshift(squares)) .* (F * lasers.precision))
    corr = A ./ b
    map!(x -> ifelse(isfinite(x), x, 0.0), corr)
    return corr
end


function initialize_bboxes(
        lamp, lasers;
        calib_params::FastPICParams = FastPICParams()
    )
    @unpack_FastPICParams calib_params
    @unpack_BboxParams bbox_params

    corr = cross_correlation(wavelengths, lasers, laser_line_width[1], lasers_λs)
    medlamp = median(lamp.value)

    centers = filter_grid(transform_grid(hexagonal_grid(150), lenslets_offset, lenslets_scale, lenslets_θ))

    valid = falses(size(centers, 2))
    @inbounds for i in axes(centers, 2)
        bbox = get_bbox(centers[1, i], centers[2, i]; bbox_params = bbox_params)
        if bbox isa LensletError
            continue
        end
        if get_value(mean(view(lamp, bbox))) < medlamp / lenslets_threshold
            continue
        end
        valid[i] = true
        idx = argmax(view(corr, bbox))
        idx += first(bbox) .- CartesianIndex(1, 1)
        centers[1, i] = idx[1]
        centers[2, i] = idx[2]
    end
    centers = centers[:, valid]
    grid, x = fit_lenslet_grid(centers; offset = lenslets_offset, scale = lenslets_scale, θ = lenslets_θ)
    poly_coefs = estimate_lenslet_warping(grid, centers; order = lenslets_warping_order)
    warped_grid = correct_lenslet_warping(grid, poly_coefs)
    valid_lenslets, bboxes = build_boxes(warped_grid, lamp; threshold = lenslets_threshold, bboxparams = bbox_params)
    return grid[:, valid_lenslets], warped_grid[:, valid_lenslets], bboxes, x[3], x[4], poly_coefs

end

function build_lenslet_map(profiles::AbstractVector{<:Profile}, Npix, lenslet_width; pad = 0)
    sz = (Npix + 2 * pad, Npix + 2 * pad)
    lenslet_radius = lenslet_width / 2048 * Npix

    lensletmap = -1 .* ones(Int, sz...)
    centers = hcat((vcat(p.position...) for p in profiles)...) ./ 2048 .* Npix .+ pad
    kdtree = KDTree(centers)
    for i in CartesianIndices(lensletmap)
        idx, dist = knn(kdtree, vcat(Tuple(i)...), 1)
        if dist[1] < lenslet_radius
            lensletmap[i] = idx[1]
        end
    end
    return lensletmap
end

@inline function gaussian(width, d::T) where {T}
    fwhm2sigma2 = (1 / (2 * sqrt(2 * log(2))))^2
    return exp(-d^2 / T(2 * width^2 * fwhm2sigma2))
end
