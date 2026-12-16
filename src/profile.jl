"""
    Profile{T,N,C}

A parametric model of the spectrum of each SPHERE/IFS lenslet.

# Fields
- `type::Type{T}`: Numeric type for computations (e.g., Float64)
- `bbox::CartesianIndices{2, Tuple{UnitRange{Int64}, UnitRange{Int64}}}`: Spatial extent on the detector
- `ycenter::Float64`: Central position along the dispersion axis
- `cfwhm::Array{Float64,N}`: Polynomial coefficients for FWHM variation (N=1 symmetric, N=2 asymmetric)
- `cx::Vector{Float64}`: Polynomial coefficients for lateral center position variation
- `spectral_coefs::C`: Polynomial coefficients for wavelength solution (can be `nothing` if not calibrated)

# Examples
```julia
bbox = CartesianIndices((10:50, 100:150))
cfwhm = [2.5, 0.1]  # FWHM coefficients
cx = [25.0, 0.05]   # Center position coefficients
profile = Profile(Float64, bbox, 125.0, cfwhm, cx)
```
"""
const ProfileBBox = CartesianIndices{2, Tuple{UnitRange{Int64}, UnitRange{Int64}}}

bbox_ranges(bbox::ProfileBBox) = bbox.indices
bbox_ranges(bbox::ProfileBBox, dim::Int) = bbox.indices[dim]

function grow_bbox(bbox::ProfileBBox, dx::Integer, dy::Integer, limits::ProfileBBox)
    widths = (dx, dy)
    _bbox_ranges = bbox_ranges(bbox)
    limit_ranges = bbox_ranges(limits)
    ranges = ntuple(2) do dim
        axis = _bbox_ranges[dim]
        limit = limit_ranges[dim]
        lo = max(first(axis) - widths[dim], first(limit))
        hi = min(last(axis) + widths[dim], last(limit))
        Int64(lo):Int64(hi)
    end
    return CartesianIndices(ranges)
end

struct Profile{T, N, C}
    type::Type{T}
    bbox::ProfileBBox
    ycenter::Float64
    cfwhm::Array{Float64, N}
    cx::Vector{Float64}
    spectral_coefs::C
    position::Tuple{Float64, Float64}
    function Profile(T::Type, bbox::ProfileBBox, ycenter::Real, cfwhm::AbstractArray{T2, N}, cx::AbstractVector, spectral_coefs::C, position::NTuple{2, Float64} = (0.0, 0.0)) where {N, T2 <: Real, C <: Union{Nothing, <:AbstractVector{Float64}}}
        @assert T <: Real
        size(cfwhm, 1) ≥ 1 || throw(ArgumentError("cfwhm must have at least one row"))
        length(cx) ≥ 1 || throw(ArgumentError("cx must have at least one element"))
        return new{T, N, C}(T, bbox, ycenter, collect(cfwhm), collect(cx), spectral_coefs, position)
    end
end

Base.eltype(::Profile{T}) where {T} = T
Base.eltype(::Type{<:Profile{T}}) where {T} = T

Optimisers.trainable(x::Profile) = (; cfwhm = x.cfwhm, cx = x.cx)
"""
    is_profile(value)

Return `true` when `value` is a `Profile` and `false` for a `LensletError`.
This predicate is intended for filtering lenslet-indexed heterogeneous vectors.
"""
is_profile(value) = value isa Profile

"""
    is_calibrated(profile::Profile)

Return `true` when `profile` has wavelength-calibration coefficients and can be
used by calibrated-only operations such as PIC construction.
"""
is_calibrated(profile::Profile) = profile.spectral_coefs isa AbstractVector{Float64}

function filter_profiles(x::AbstractVector{<:Union{Profile, LensletError}})
    P = Base.typesplit(eltype(x), LensletError)
    good_profile = findall(is_profile, x)
    filtered = P[x[i] for i in good_profile]
    return good_profile, filtered
end

Profile(T::Type, bbox::ProfileBBox, cfwhm::AbstractArray, cx::AbstractVector) =
    Profile(T, bbox, mean(bbox_ranges(bbox, 2)), cfwhm, cx, nothing)
Profile(T::Type, bbox::ProfileBBox, cfwhm::AbstractArray, cx::AbstractVector, position::NTuple{2}) =
    Profile(T, bbox, mean(bbox_ranges(bbox, 2)), cfwhm, cx, nothing, position)

#Profile(bbox, ycenter, cfwhm, cx) = Profile(Float64, bbox, ycenter, cfwhm, cx, nothing)

((; type, bbox, ycenter, cfwhm, cx)::Profile)() =
    get_footprint(type, bbox, ycenter, cfwhm, cx)

((; type, bbox, ycenter, cfwhm, cx)::Profile)(::Type{T2}) where {T2} =
    get_footprint(T2, bbox, ycenter, cfwhm, cx)

((; type, ycenter, cfwhm, cx)::Profile)(bbox::ProfileBBox) =
    get_footprint(type, bbox, ycenter, cfwhm, cx)

"""
    get_footprint(::Type{T}, bbox::ProfileBBox, ycenter::Float64, cfwhm::Array, cx::Vector) where {T,N}

Generate a 2D Gaussian-like profile model over the specified bounding box.

The profile models a spectrum as a 1D Gaussianwith position-dependent center and width:
- Center position: `xcenter(y) = Σ cx[i] * ((y - ycenter)^(i-1))`
- FWHM: `width(y) = Σ cfwhm[i,:] * ((y - ycenter)^(i-1))`

For N=2, supports asymmetric profiles with different left/right widths.

# Arguments
- `T`: Output array element type
- `bbox`: Spatial region to evaluate the profile
- `ycenter`: Reference position along dispersion axis
- `cfwhm`: FWHM polynomial coefficients (size: order × N)
- `cx`: Center position polynomial coefficients

# Returns
- `Array{T,2}`: 2D profile image 
"""
function get_footprint(
        ::Type{T},
        bbox::ProfileBBox,
        ycenter::Float64,
        cfwhm::Array{Float64, N},
        cx::Vector{Float64}
    ) where {T, N}

    N == 1 || error("get_footprint : N ≠ 1 not yet implemented for get_footprint")


    xorder = length(cx)
    fwhmorder = size(cfwhm, 1)

    order = max(xorder, fwhmorder)

    _, ay = bbox_ranges(bbox)
    ypo = ((ay .- ycenter)) .^ reshape(0:order, 1, order + 1)

    xcenter = view(ypo, :, 1:xorder) * cx

    width = view(ypo, :, 1:fwhmorder) * cfwhm


    img = zeros(T, size(bbox)...)

    x_range = bbox_ranges(bbox, 1)
    ax = (first(x_range) - 0.5):(last(x_range) + 0.5)

    @inbounds @simd for j in axes(img, 2)
        integ = Vector{T}(undef, length(ax))
        for i in axes(ax, 1) #5
            integ[i] = T(1 / 2 * erf((ax[i] - xcenter[j]) * 2 * sqrt(log(2)) / width[j]))
        end
        img[:, j] .= diff(integ)
    end

    return img
end

"""
    scaled_profile_loss(x, nfwhm, value, precision, bbox, ycenter)

Negative log-likelihood of the symmetric (`N = 1`) profile with parameters
`x = [cfwhm; cx]` (`nfwhm` FWHM coefficients first), each detector row being scaled
by its best non-negative amplitude. Equal to

    loglikelihood(ScaledL2Loss(dims = 1, nonnegative = true), data,
                  get_footprint(Float64, bbox, ycenter, x[1:nfwhm], x[nfwhm+1:end]))

where `value` and `precision` are the data inside `bbox` (indexed from 1), but computed
in a single pass without allocating: it is the loss minimized by `fit_profile`.
"""
function scaled_profile_loss(x::AbstractVector, nfwhm::Int, value::AbstractMatrix, precision::AbstractMatrix, bbox::ProfileBBox, ycenter::Real)
    xs, ys = bbox_ranges(bbox)
    size(value) == size(precision) == (length(xs), length(ys)) || throw(DimensionMismatch("data and bbox sizes differ"))
    x0 = first(xs) - 0.5
    k0 = 2 * sqrt(log(2))
    total = 0.0
    @inbounds for (j, y) in enumerate(ys)
        dy = y - ycenter
        xcenter = evalpoly(dy, view(x, (nfwhm + 1):length(x)))
        k = k0 / evalpoly(dy, view(x, 1:nfwhm))
        previous = erf((x0 - xcenter) * k) / 2
        smd = 0.0 # Σ model·w·data
        smm = 0.0 # Σ model·w·model
        sdd = 0.0 # Σ data·w·data
        for i in eachindex(xs)
            current = erf((x0 + i - xcenter) * k) / 2
            m = current - previous
            previous = current
            w = precision[i, j]
            d = value[i, j]
            smd += m * w * d
            smm += m * w * m
            sdd += d * w * d
        end
        α = smd / smm
        (α < 0 || !isfinite(α)) && (α = 0.0)
        total += α * α * smm - 2 * α * smd + sdd
    end
    return total / 2
end

get_footprint((; type, bbox, ycenter, cfwhm, cx)::Profile) =
    get_footprint(type, bbox, ycenter, cfwhm, cx)

get_footprint((; type, ycenter, cfwhm, cx)::Profile, bbox) =
    get_footprint(type, bbox, ycenter, cfwhm, cx)


"""
    get_bbox(center_x::Float64, center_y::Float64; bbox_params::BboxParams = BboxParams())

Generate a bounding box centered on the given coordinates.

Creates a rectangular region around the specified center, with dimensions
and offsets determined by the bbox_params configuration.

# Arguments
- `center_x`, `center_y`: Center coordinates
- `bbox_params`: Configuration for bounding box dimensions

# Returns
- `ProfileBBox` if valid, or `lenslet_out_of_bounds` if outside the detector
"""
function get_bbox(center_x::Real, center_y::Real; bbox_params::BboxParams = BboxParams())
    @unpack_BboxParams bbox_params
    xmin = round(Int, center_x - BBOX_DX_LOWER, RoundNearestTiesUp)
    xmax = round(Int, center_x + BBOX_DX_UPPER, RoundNearestTiesUp)
    ymin = round(Int, center_y - BBOX_DY_LOWER, RoundNearestTiesUp)
    ymax = round(Int, center_y + BBOX_DY_UPPER, RoundNearestTiesUp)
    bbox = CartesianIndices((xmin:xmax, ymin:ymax))

    size(bbox) == (BBOX_WIDTH, BBOX_HEIGHT) || return lenslet_out_of_bounds
    (xmin ≥ 1 && xmax ≤ 2048 && ymin ≥ 1 && ymax ≤ 2048) || return lenslet_out_of_bounds
    return bbox
end

# Fixed scale of the wavelength polynomial variable `(pixel - ref) / WAVELENGTH_PIXEL_SCALE`.
# `laser_calibration` (fit) and `get_wavelength` (evaluation) must use the same basis.
const WAVELENGTH_PIXEL_SCALE = 19.0

"""
    get_wavelength(coefs, ref, pixel)

Convert pixel coordinates to wavelength using polynomial calibration.

Computes: `λ = Σ coefs[i] * ((pixel - ref)/WAVELENGTH_PIXEL_SCALE)^(i-1)`

# Arguments
- `coefs`: Polynomial coefficients for wavelength solution
- `ref`: Reference pixel position
- `pixel`: Pixel coordinates to convert

# Returns
Wavelength values corresponding to input pixels
"""
function get_wavelength(
        coefs::Vector{<:Union{Nothing, Vector{Float64}}},
        reference_pixel,
        pixel;
        ntasks = 4 * Threads.nthreads()
    )

    wvlngth = tmap(coefs; ntasks = ntasks) do coef
        if isnothing(coef)
            return nothing
        else
            return get_wavelength(coef, reference_pixel, pixel)
        end
    end
    return collect(wvlngth)
end

get_wavelength(coefs, reference_pixel, pixel) =
    get_wavelength(Val(length(coefs) - 1), Val(length(pixel)), coefs, reference_pixel, pixel)

function get_wavelength(::Val{order}, ::Val{len}, coefs, reference_pixel, pixel) where {order, len}
    fullA = SMatrix{len, order + 1}(((pixel .- reference_pixel) ./ WAVELENGTH_PIXEL_SCALE) .^ reshape(0:order, 1, :))
    return fullA * coefs
end


function get_wavelength(profile::Profile{T, N, <:AbstractVector{Float64}}) where {T, N}
    return get_wavelength(profile.spectral_coefs, profile.ycenter - first(profile.bbox)[2], axes(profile.bbox, 2))
end

function get_wavelength(profile::Profile{T, N, Nothing}) where {T, N}
    throw(ArgumentError("profile has not been wavelength-calibrated"))
end

function get_wavelength(profiles::AbstractVector{<:Union{Profile, LensletError}}; ntasks = 4 * Threads.nthreads())
    wvlngth = tmap(profiles; ntasks = ntasks) do p
        if !is_profile(p)
            return p isa LensletError ? p : lenslet_invalid_data
        else
            return get_wavelength(p)
        end
    end
    return collect(wvlngth)
end

function profile_shiftx!(profiles::AbstractVector{<:Union{Profile, LensletError}}, shift::Real)
    tmap!(profiles, profiles; ntasks = Threads.nthreads()) do profile
        if is_profile(profile)
            profile.cx[1] += shift
        end
        return profile
    end
    return profiles
end

function profile_shifty!(profiles::AbstractVector{<:Union{Profile, LensletError}}, shift::Real)
    tmap!(profiles, profiles; ntasks = Threads.nthreads()) do profile
        if is_profile(profile)
            @reset profile.ycenter += shift
        end
        return profile
    end
    return profiles
end

function profile_shift!(profiles::AbstractVector{<:Union{Profile, LensletError}}, shift)
    length(shift) == 2 || throw(ArgumentError("shift must be a 2-element vector or tuple"))
    tmap!(profiles, profiles; ntasks = Threads.nthreads()) do profile
        if is_profile(profile)
            profile.cx[1] += shift[1]
            @reset profile.ycenter += shift[2]
        end
        return profile
    end
    return profiles
end
