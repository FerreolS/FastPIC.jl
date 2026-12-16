"""
    get_lower_uppersamples(λ::AbstractVector)

Compute lower and upper bounds for wavelength bins from sample points.

Creates bin edges by taking midpoints between adjacent samples, with extrapolated
edges at the boundaries using linear extrapolation.

# Arguments
- `λ::AbstractVector`: Wavelength sample points (assumed to be monotonically increasing)

# Returns
- `Tuple{Vector, Vector}`: Lower and upper bin edges for each sample point

# Algorithm
- Interior edges: midpoints between adjacent samples `(λ[i] + λ[i+1])/2`
- Boundary edges: linear extrapolation `(3λ[1] - λ[2])/2` and `(3λ[end] - λ[end-1])/2`

# Examples
```julia
λ = [1.0, 2.0, 3.0, 4.0]
lower, upper = get_lower_uppersamples(λ)
# lower = [0.5, 1.5, 2.5, 3.5]
# upper = [1.5, 2.5, 3.5, 4.5]
```
"""
function get_lower_uppersamples(λ::AbstractVector)
    lower = [(3 * λ[1] .- λ[2]) / 2; (λ[1:(end - 1)] .+ λ[2:end]) / 2]
    upper = [(λ[2:end] .+ λ[1:(end - 1)]) / 2; (3 * λ[end] .- λ[end - 1]) / 2]
    return lower, upper
end

"""
    reverse_cumsum(v)

Compute reverse cumulative sum of a vector.

Equivalent to `reverse(cumsum(reverse(v)))` but more efficient.
The result satisfies: `out[i] = sum(v[i:end])`.

# Arguments
- `v`: Input vector

# Returns
- Vector of same type and size as input with reverse cumulative sums

# Examples
```julia
reverse_cumsum([1, 2, 3, 4])  # Returns [10, 9, 7, 4]
```
"""
function reverse_cumsum(v)
    out = similar(v)
    out[end] = v[end]
    @inbounds for i in (length(v) - 1):-1:1
        out[i] = out[i + 1] + v[i]
    end
    return out
end

"""
    build_sparse_interpolation_integration_matrix(knots, lowersample, uppersamples; kernel::Kernel{T,N} = CatmullRomSpline()) where {T,N}

Build a sparse matrix for integrating interpolated functions over bins.

Constructs a matrix `A` such that `A * f` gives the integral of the interpolated
function `f` (defined at `knots`) over each bin defined by `[lowersample[i], uppersamples[i]]`.

# Arguments
- `knots`: Grid points where the function values are defined
- `lowersample`: Lower bounds of integration bins
- `uppersamples`: Upper bounds of integration bins  
- `kernel`: Interpolation kernel (default: Catmull-Rom spline)

# Returns
- `SparseMatrixCSC`: Integration matrix of size `(length(lowersample), length(knots))`

# Algorithm
Uses the interpolation kernel to compute exact integrals of the interpolated function
over each bin by integrating the kernel weights between the bin boundaries.

# Examples
```julia
knots = 1.0:0.1:10.0
lower = [1.05, 2.15, 3.25]
upper = [1.95, 2.85, 3.75]
A = build_sparse_interpolation_integration_matrix(knots, lower, upper)
# A * f gives integrals of interpolated f over the three bins
```
"""
function build_sparse_interpolation_integration_matrix(knots::AbstractArray{T}, lowersample, uppersamples, kernel::Kernel = CatmullRomSpline{T}()) where {T}

    lin = length(uppersamples)
    lin == length(lowersample) || throw(DimensionMismatch("uppersamples and lowersample must have the same length"))
    col = length(knots)

    L, C, V = build_sparse_interpolation_integration_coordinate_list(knots, lowersample, uppersamples; kernel = kernel)

    return sparse(L, C, V, lin, col)
end
function build_sparse_interpolation_integration_coordinate_list(::Type{T}, knots::AbstractArray, profile::Profile; kernel::Kernel = CatmullRomSpline{T}()) where {T}

    lowersample, uppersamples = get_lower_uppersamples(get_wavelength(profile))


    return build_sparse_interpolation_integration_coordinate_list(map(T, knots), map(T, lowersample), map(T, uppersamples); kernel = kernel)

end

function build_sparse_interpolation_integration_coordinate_list(knots::AbstractArray{T}, lowersample, uppersamples; kernel::Kernel = CatmullRomSpline{T}()) where {T}

    lk = length(kernel)
    lin = length(uppersamples)
    lin == length(lowersample) || throw(DimensionMismatch("uppersamples and lowersample must have the same length"))
    col = length(knots)

    nelement = col * lin
    L = zeros(Int, nelement)
    C = zeros(Int, nelement)
    V = zeros(T, nelement)
    c = 1

    for (l, (lsample, usample)) in enumerate(zip(lowersample, uppersamples))
        uoffweights = InterpolationKernels.compute_offset_and_weights(kernel, T.(find_index(knots, usample) - 1 / 2))
        loffweights = InterpolationKernels.compute_offset_and_weights(kernel, T.(find_index(knots, lsample) - 1 / 2))
        uweights = vcat(uoffweights[2]...)[2:end]
        uoff::Int = round(Int, uoffweights[1]) + 1

        lweights = vcat(loffweights[2]...)[2:end]
        loff::Int = round(Int, loffweights[1]) + 1

        lv = uoff - loff + lk - 1
        v = ones(T, lv)
        v[(lv - lk + 2):end] .= reverse_cumsum(uweights)
        v[1:(lk - 1)] .-= reverse_cumsum(lweights)
        off = min.(max.((loff + 1):(loff + lv), 1), col)
        L[c:(c + lv - 1)] .= l
        C[c:(c + lv - 1)] .= off
        V[c:(c + lv - 1)] .= v
        c += lv
    end
    return L[1:(c - 1)], C[1:(c - 1)], V[1:(c - 1)]
end

"""
    integrate_interpolated!(out, knots, λ, values; kernel = CatmullRomSpline{T}())

Allocation-free equivalent of
`build_sparse_interpolation_integration_matrix(knots, get_lower_uppersamples(λ)...) * values`:
`out[l]` is the integral of the function interpolated from `values` (sampled at `knots`)
over the `l`-th bin of `λ`.

Throws an `ArgumentError` when the bins are not increasing or are, on average, wider than
`knots`, the cases where the sparse builder fails.
"""
function integrate_interpolated!(out, knots::AbstractRange{T}, λ, values; kernel::K = CatmullRomSpline{T}()) where {T, K <: Kernel}
    n = length(λ)
    n == length(out) || throw(DimensionMismatch("out and λ must have the same length"))
    lk = length(kernel)
    col = length(knots)
    used = 0
    @inbounds for l in 1:n
        first_col, lv, uweights, lweights = _bin_support(kernel, knots, λ, l)
        used = _check_bin(lv, lk, used, col, n)
        s = zero(T)
        for k in 1:lv
            s += _bin_weight(T, k, lv, lk, uweights, lweights) * values[clamp(first_col + k, 1, col)]
        end
        out[l] = s
    end
    return out
end

"""
    accumulate_normal_equations!(A, b, knots, λ, value, precision; kernel = CatmullRomSpline{T}())

With `M = build_sparse_interpolation_integration_matrix(knots, get_lower_uppersamples(λ)...)`,
add `M' * Diagonal(precision) * M` to `A` and `M' * (precision .* value)` to `b`, without
building `M`. Throws an `ArgumentError` on the same invalid bins as [`integrate_interpolated!`](@ref).
"""
function accumulate_normal_equations!(A, b, knots::AbstractRange{T}, λ, value, precision; kernel::K = CatmullRomSpline{T}()) where {T, K <: Kernel}
    n = length(λ)
    n == length(value) == length(precision) || throw(DimensionMismatch("λ, value and precision must have the same length"))
    lk = length(kernel)
    col = length(knots)
    used = 0
    @inbounds for l in 1:n
        first_col, lv, uweights, lweights = _bin_support(kernel, knots, λ, l)
        used = _check_bin(lv, lk, used, col, n)
        w = precision[l]
        wd = w * value[l]
        for i in 1:lv
            ci = clamp(first_col + i, 1, col)
            mi = _bin_weight(T, i, lv, lk, uweights, lweights)
            b[ci] += wd * mi
            for j in 1:lv
                A[ci, clamp(first_col + j, 1, col)] += w * mi * _bin_weight(T, j, lv, lk, uweights, lweights)
            end
        end
    end
    return A, b
end

# Bin `l` of `λ` spans [lsample, usample] (see get_lower_uppersamples). Its integration weights
# are entries k = 1:lv on knots clamp(first_col + k, 1, length(knots)).
@inline function _bin_support(kernel::K, knots::AbstractRange{T}, λ, l) where {K <: Kernel, T}
    n = length(λ)
    n ≥ 2 || throw(ArgumentError("at least two wavelengths are needed to define bins"))
    @inbounds begin
        lsample = l == 1 ? (3 * λ[1] - λ[2]) / 2 : (λ[l - 1] + λ[l]) / 2
        usample = l == n ? (3 * λ[n] - λ[n - 1]) / 2 : (λ[l] + λ[l + 1]) / 2
    end
    uoff, uweights = InterpolationKernels.compute_offset_and_weights(kernel, T(find_index(knots, usample) - 1 / 2))
    loff, lweights = InterpolationKernels.compute_offset_and_weights(kernel, T(find_index(knots, lsample) - 1 / 2))
    first_col = round(Int, loff) + 1
    lv = round(Int, uoff) + 1 - first_col + length(kernel) - 1
    return first_col, lv, uweights, lweights
end

# the sparse builder fails (BoundsError) on non-increasing bins, or when the bins span more
# than length(knots) entries on average: spectral_refinement relies on that failure
@inline function _check_bin(lv, lk, used, col, n)
    lv ≥ lk - 1 || throw(ArgumentError("wavelength bins are not increasing"))
    used += lv
    used ≤ col * n || throw(ArgumentError("wavelength bins are wider than the knot grid"))
    return used
end

# weight k of a bin: 1 inside, reverse cumulative kernel weights on both edges
@inline function _bin_weight(::Type{T}, k, lv, lk, uweights, lweights) where {T}
    w = one(T)
    @inbounds if k ≥ lv - lk + 2
        w = zero(T)
        for r in (k - (lv - lk + 1) + 1):lk
            w += uweights[r]
        end
    end
    @inbounds if k ≤ lk - 1
        for r in (k + 1):lk
            w -= lweights[r]
        end
    end
    return w
end

build_sparse_interpolation_integration_matrix(knots, profile::Profile) = build_sparse_interpolation_integration_matrix(Float64, knots, profile)

function build_sparse_interpolation_integration_matrix(::Type{T}, knots, profile::Profile; kernel::Kernel{T, N} = CatmullRomSpline{T}()) where {T, N}
    lowersample, uppersamples = get_lower_uppersamples(get_wavelength(profile))

    lin = length(uppersamples)
    lin == length(lowersample) || throw(DimensionMismatch("uppersamples and lowersample must have the same length"))
    col = length(knots)

    L, C, V = build_sparse_interpolation_integration_coordinate_list(knots, lowersample, uppersamples; kernel = kernel)

    return sparse(L, C, V, lin, col)
    # return build_sparse_interpolation_integration_matrix(knots, lower, upper; kernel = kernel)
end
"""
    find_index(knots::AbstractRange, sample)

Find the fractional index of a sample point within a uniform grid.

For a uniform grid defined by `knots`, computes the continuous index position
where `sample` would be located. Returns 1.0 for the first knot, 2.0 for the
second knot, etc., with fractional values for intermediate positions.

# Arguments
- `knots::AbstractRange`: Uniform grid points
- `sample`: Point to locate within the grid

# Returns
- `Float64`: Fractional index position (1-based)

# Examples
```julia
knots = 1.0:0.5:5.0  # [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
find_index(knots, 2.25)  # Returns 3.5 (halfway between indices 3 and 4)
```

# Notes
This function assumes `knots` is a uniform range. For non-uniform grids,
use a different search algorithm.
"""
function find_index(knots::AbstractRange, sample)
    return (sample - first(knots)) / step(knots) + 1
end
