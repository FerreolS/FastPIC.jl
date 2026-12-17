"""
    LaserModel

Model for laser emission lines used in spectral calibration.

# Fields
- `position::Vector{Float64}`: Pixel positions of laser lines
- `fwhm::Vector{Float64}`: Full width at half maximum of each laser line in pixels

# Examples
```julia
laser_model = LaserModel([10.5, 25.3, 40.1], [2.0, 2.1, 1.9])
```
"""
struct LaserModel
    #   wavelength::Vector{Float64}
    position::Vector{Float64}
    fwhm::Vector{Float64}
end
#trainable(x::LaserModel) = (; position=x.position, fwhm=x.fwhm)

LaserModel(position::AbstractVector, fwhm::AbstractVector) =
    LaserModel(collect(position), collect(fwhm))

"""
    compute_laser_images(laser::LaserModel, idx::AbstractVector)

Generate 1D Gaussian profiles for laser lines at specified pixel positions.

# Arguments
- `laser::LaserModel`: Laser model containing positions and FWHM values
- `idx::AbstractVector`: Pixel indices where to evaluate the profiles

# Returns
- `Matrix{Float64}`: 2D array where each column is a Gaussian profile for one laser line
"""
function compute_laser_images(
        (; position, fwhm)::LaserModel,
        idx::AbstractVector
    )
    fwhm2sigma = 1 / (2 * sqrt(2 * log(2)))
    fw = 2 .* (fwhm .* fwhm2sigma)
    return exp.(-((idx .- reshape(position, 1, :)) ./ reshape(fw, 1, :)) .^ 2)
end

# width `w` of the line profile `exp(-((x - position) / w)^2)` used for a given FWHM
const LASER_FWHM_TO_WIDTH = 1 / sqrt(2 * log(2))

@inline _laser_basis(::Val{N}, x, positions, widths) where {N} =
    SVector{N + 1, Float64}(ntuple(k -> k <= N ? exp(-((x - positions[k]) / widths[k])^2) : 1.0, Val(N + 1)))

"""
    laser_l2(::Val{N}, positions, widths, xs, value, precision) -> (loss, amplitudes)

Weighted least-squares fit, at coordinates `xs`, of `N` lines
`exp(-((x - positions[k]) / widths[k])^2)` plus a constant to the data (`value`,
`precision`). Returns the L2 negative log-likelihood of the fitted model and its
`N + 1` amplitudes (the constant last). Same model as [`compute_laser_images`](@ref)
with [`compute_lasers_amplitudes`](@ref), computed without allocating.
"""
function laser_l2(::Val{N}, positions, widths, xs, value, precision) where {N}
    A = zero(SMatrix{N + 1, N + 1, Float64})
    b = zero(SVector{N + 1, Float64})
    @inbounds for i in eachindex(xs, value, precision)
        g = _laser_basis(Val(N), xs[i], positions, widths)
        w = precision[i]
        A += w * (g * g')
        b += (w * value[i]) * g
    end
    amplitudes = try
        A \ b
    catch
        pinv(A) * b
    end
    loss = 0.0
    @inbounds for i in eachindex(xs, value, precision)
        r = value[i] - dot(_laser_basis(Val(N), xs[i], positions, widths), amplitudes)
        loss += r^2 * precision[i]
    end
    return loss / 2, amplitudes
end

"""
    compute_lasers_amplitudes(::Val{N}, model::Array{T,2}, data::WeightedArray) where {T<:Real, N}

Compute optimal amplitudes for laser lines using weighted least squares.

Solves the linear system `A * amplitudes = b` where A is the cross-correlation matrix
of the laser profiles weighted by data precision.

# Arguments
- `::Val{N}`: Number of laser lines (compile-time constant)
- `model::Array{T,2}`: Matrix of laser profiles (pixels × lines)
- `data::WeightedArray`: Observed data with uncertainties

# Returns
- `StaticVector{N,T}`: Optimal amplitudes for each laser line
"""
function compute_lasers_amplitudes(
        ::Val{N},
        model::Array{T, 2},
        (; value, precision)::WeightedArray
    ) where {T <: Real, N}

    A = @MMatrix zeros(T, N, N)
    b = @MVector zeros(T, N)

    @inbounds for index in 1:N
        mw = model[:, index] .* precision
        b[index] = mw' * value
        A[index, index] = mw' * model[:, index]
        for i in 1:(index - 1)
            A[i, index] = A[index, i] = mw' * model[:, i]
        end
    end
    amp = try
        A \ b
    catch e
        #        @debug "Linear solve failed for laser amplitudes: $e. Using pseudo-inverse"
        pinv(A) * b
    end
    return amp

end

"""
    laser_cost(data::WeightedArray, lasers::LaserModel)

Compute the negative log-likelihood cost for laser model fitting.
The model is composed of Gaussian profiles at the laser positions plus a constant baseline.

# Arguments
- `data::WeightedArray`: Observed laser spectrum data
- `lasers::LaserModel`: Current laser model parameters

# Returns
- `Float64`: Negative log-likelihood value (lower is better fit)
"""
function laser_cost(
        data::WeightedArray,
        lasers::LaserModel
    )
    widths = LASER_FWHM_TO_WIDTH .* lasers.fwhm
    return first(laser_l2(Val(length(lasers.position)), lasers.position, widths, axes(data, 1), get_value(data), data.precision))
end


"""
    fit_laser(data::WeightedArray, laser::LaserModel)

Fit laser line positions and widths to observed data using BOBYQA optimization.

# Arguments
- `data::WeightedArray`: Observed laser spectrum with uncertainties
- `laser::LaserModel`: Initial guess for laser parameters

# Returns
- `LaserModel`: Optimized laser model with fitted positions and FWHM values

# Examples
```julia
initial_model = LaserModel([10.0, 25.0, 40.0], [2.0, 2.0, 2.0])
fitted_model = fit_laser(laser_data, initial_model)
```
"""
function fit_laser(
        data::WeightedArray,
        laser::LaserModel
    )
    vec, re = Optimisers.destructure(laser) # vec = [position; fwhm]
    _fit_laser!(Val(length(laser.position)), vec, data)
    return re(vec)
end

function _fit_laser!(::Val{N}, x, data) where {N}
    xs = axes(data, 1)
    value = get_value(data)
    precision = data.precision
    function f(z)
        positions = SVector{N, Float64}(ntuple(k -> z[k], Val(N)))
        widths = SVector{N, Float64}(ntuple(k -> LASER_FWHM_TO_WIDTH * z[N + k], Val(N)))
        return first(laser_l2(Val(N), positions, widths, xs, value, precision))
    end
    Bobyqa.optimize!(f, x, 1.0, 40.0, 1.0, 1.0e-15; check = false, maxeval = 10_000, verbose = 0)
    return x
end

"""
    get_laser_precision(laser::LaserModel, data::WeightedArray)

Compute the Fisher information matrix for laser line parameter uncertainties.

# Arguments
- `laser::LaserModel`: Fitted laser model
- `data::WeightedArray`: Observed data used for fitting

# Returns
- `StaticMatrix`: Precision matrix (inverse covariance) for laser line amplitudes
"""
get_laser_precision(laser::LaserModel, data::WeightedArray) = get_laser_precision(Val(length(laser.position)), laser, data)

function get_laser_precision(
        ::Val{N},
        laser::LaserModel,
        (; value, precision)::WeightedArray
    ) where {N}
    images = compute_laser_images(laser, axes(value, 1))
    W = @MMatrix zeros(Float64, N, N)

    @inbounds for index in 1:N
        mw = images[:, index] .* precision
        W[index, index] = mw' * images[:, index]
        for i in 1:(index - 1)
            W[i, index] = W[index, i] = mw' * images[:, i]
        end
    end
    return W
end


"""
    laser_calibration(order, ref, lasers_λs, laser_positions, Wpos)

Compute polynomial wavelength calibration coefficients from laser line data.

Fits a polynomial of the form: `λ = Σ coefs[i] * ((pixel - ref)/WAVELENGTH_PIXEL_SCALE)^(i-1)`,
the basis evaluated by [`get_wavelength`](@ref).

# Arguments
- `order::Int`: Polynomial order for wavelength solution
- `ref::Float64`: Reference pixel position
- `lasers_λs::Vector{Float64}`: Known wavelengths of laser lines
- `laser_positions::Vector{Float64}`: Fitted pixel positions of laser lines
- `Wpos::Matrix{Float64}`: Precision matrix for laser positions

# Returns
- `Vector{Float64}`: Polynomial coefficients for wavelength calibration
"""
laser_calibration(order, ref, lasers_λs, laser_positions, Wpos) = laser_calibration(Val(order), Val(length(laser_positions)), ref, lasers_λs, laser_positions, Wpos)

function laser_calibration(::Val{order}, ::Val{lines}, ref, lasers_λs, laser_positions, Wpos) where {order, lines}
    A = MMatrix{lines, order + 1}(((laser_positions .- ref) ./ WAVELENGTH_PIXEL_SCALE) .^ reshape(0:order, 1, :))
    lhs = A' * Wpos * A
    rhs = A' * Wpos * lasers_λs
    coefs = lhs \ rhs
    return coefs
end

"""
    build_λrange(λs; superres=1)

Build a common wavelength grid covering all input wavelength ranges.

# Arguments
- `λs`: Wavelength arrays (Matrix or Vector of Vectors)
- `superres::Real=1`: Super-resolution factor for sampling density

# Returns
- `StepRangeLen`: Common wavelength grid with uniform sampling

# Examples
```julia
λ_grid = build_λrange(wavelength_arrays; superres=2.0)
```
"""
function build_λrange(λs::AbstractMatrix{<:Real}; superres = 1)
    nb_el = round(Int, size(λs, 1) * superres)
    blue = λs[1, :]
    red = λs[end, :]
    return range(start = minimum(blue), stop = maximum(red), step = median((red .- blue)) ./ nb_el)
end

function build_λrange(λs::Vector{<:Union{Nothing, Vector{Float64}}}; superres = 1)
    λ = filter(!isnothing, λs)
    nb_el = round(Int, maximum(length.(λ)) * superres)
    blue = minimum.(λ)
    red = maximum.(λ)
    return range(start = minimum(blue), stop = maximum(red), step = median((red .- blue)) ./ nb_el)
end


"""
    estimate_template(profiles,λ, spectra; regul=1, warp=nothing)

Estimate a common spectral template from multiple observed spectra.

Uses Tikhonov regularization to solve for a smooth template spectrum that best
explains all input spectra when convolved with their respective wavelength solutions.
It estimates also the mean transmission factor for each lenslet.

# Arguments
- `λ::AbstractVector`: Common wavelength grid
- `spectra::Vector`: Observed spectra with uncertainties
- `regul::Real=1`: Tikhonov regularization parameter
- `warp`: [`TemplateWarp`](@ref) between the template and the lenslets, or `nothing`

# Returns
- `Tuple{Vector{Float64}, Vector{Float64}}`: Template spectrum and transmission factors
"""
function estimate_template(
        profiles::AbstractVector{<:Union{<:Profile, LensletError}},
        λ,
        spectra;
        regul = 0.1,
        zero_boundary_regul = 10,
        warp = nothing
    )
    nλ = length(λ)
    valid_lenslets = map(is_profile, profiles)
    any(valid_lenslets) || throw(ArgumentError("estimate_template: no lenslet left with a wavelength solution"))
    transmission = ones(Float64, length(valid_lenslets))
    if regul == 0
        A = zeros(Float64, nλ, nλ)
    else
        diagA = 2 * regul * ones(Float64, nλ)
        diagA[1] = regul + zero_boundary_regul^2
        diagA[end] = regul + zero_boundary_regul^2

        A = Array(BandedMatrix((0 => diagA, 1 => -regul * ones(nλ - 1), -1 => -regul * ones(nλ - 1)), (nλ, nλ)))
    end
    b = zeros(Float64, nλ)
    for idx in findall(valid_lenslets)
        (; value, precision) = spectra[idx]
        accumulate_normal_equations!(A, b, λ, lenslet_warp(warp, profiles[idx])(get_wavelength(profiles[idx])), value, precision)
    end


    template = A \ b

    OhMyThreads.tforeach(findall(valid_lenslets)) do idx
        (; value, precision) = spectra[idx]
        m = lamp_model(lenslet_warp(warp, profiles[idx])(get_wavelength(profiles[idx])), template, λ)
        mp = m .* precision
        denom = m'mp
        transmission[idx] = denom == 0 ? 1.0 : (mp'value) / denom
    end

    medtrans = median(transmission[findall(valid_lenslets)])

    transmission .*= 1 ./ medtrans
    template .*= medtrans

    return template, transmission
end


"""
    lamp_model(λ, spectrum_template, template_wavelength)

Project a high-resolution lamp template onto a given lenslet wavelength grid.
It builds a sparse matrix that represents the interpolation and integration process, then applies it to the template spectrum.

# Arguments
- `λ::AbstractVector{<:Real}`: The target wavelength grid (e.g., the wavelengths corresponding to lenslet pixels).
- `spectrum_template::AbstractVector{<:Real}`: The intensity values of the high-resolution template lamp spectrum.
- `template_wavelength::AbstractVector{<:Real}`: The wavelength grid corresponding to `spectrum_template`.

# Returns
- `AbstractVector{<:Real}`: The modeled lamp spectrum on the wavelength grid `λ`.

# See Also
- [`get_lower_uppersamples`](@ref)
- [`build_sparse_interpolation_integration_matrix`](@ref)
"""
function lamp_model(λ, spectrum_template, template_wavelength)
    model = similar(spectrum_template, float(eltype(spectrum_template)), length(λ))
    return integrate_interpolated!(model, template_wavelength, λ, spectrum_template)
end


"""
    laser_model(λ, fwhm_pixels, lasers_λs, data)

Build a model of the lasers that fits the  measured data.

The function models each laser peak (e.g., as a Gaussian) on the lenslet's wavelength grid `λ`. 
It also includes a constant background term. The amplitudes of the laser peaks and the background are 
determined by a linear least-squares fit to the provided `data`.

# Arguments
- `λ::AbstractVector{<:Real}`: The wavelength grid of the spectrometer.
- `fwhm_pixels::Union{Real, AbstractVector{<:Real}}`: The Full Width at Half Maximum (FWHM) of the laser peaks, expressed in units of pixels. Can be a single value for all lasers or a vector with a value for each laser.
- `lasers_λs::AbstractVector{<:Real}`: A vector containing the central wavelengths of the lasers to be modeled.
- `data::AbstractVector{<:Real}`: The measured spectral data to which the model will be fitted.

# Returns
- `AbstractVector{<:Real}`: The best-fit model of the laser spectra, including the background, on the wavelength grid `λ`.

# See Also
- [`LaserModel`](@ref)
- [`compute_laser_images`](@ref)
- [`compute_lasers_amplitudes`](@ref)
"""
function laser_model(λ, fwhm_pixels, lasers_λs, data)
    N = Val(length(lasers_λs))
    positions, widths = laser_lines(N, λ, fwhm_pixels, lasers_λs)
    _, amplitudes = laser_l2(N, positions, widths, λ, get_value(data), data.precision)
    return [dot(_laser_basis(N, x, positions, widths), amplitudes) for x in λ]
end

"""
    laser_loss(::Val{N}, λ, fwhm_pixels, lasers_λs, data)

`loglikelihood(data, laser_model(λ, fwhm_pixels, lasers_λs, data))`, without allocating.
"""
function laser_loss(::Val{N}, λ, fwhm_pixels, lasers_λs, data) where {N}
    positions, widths = laser_lines(Val(N), λ, fwhm_pixels, lasers_λs)
    return first(laser_l2(Val(N), positions, widths, λ, get_value(data), data.precision))
end

_getindex_or_scalar(x::Number, _) = x
_getindex_or_scalar(x, k) = x[k]

# line positions and widths (in λ units) of the lasers on the wavelength grid λ
function laser_lines(::Val{N}, λ, fwhm_pixels, lasers_λs) where {N}
    positions = SVector{N, Float64}(ntuple(k -> lasers_λs[k], Val(N)))
    widths = SVector{N, Float64}(
        ntuple(Val(N)) do k
            i = max(2, searchsortedlast(λ, lasers_λs[k]))
            LASER_FWHM_TO_WIDTH * _getindex_or_scalar(fwhm_pixels, k) * (λ[i] - λ[i - 1])
        end
    )
    return positions, widths
end

"""
    spectral_refinement(coefs, lamp, lamp_template, wavelength, reference_pixel, lasers_λs, fwhm_pixels, laser; rhoend = 1e-6, warp = LensletWarp(0.0, 1.0, 0.0, 0.0))

Refine wavelength calibration coefficients using both lamp and laser data.

Optimizes wavelength solution to minimize combined residuals from lamp template
and laser line fits.

# Arguments
- `coefs::Vector{Float64}`: Initial wavelength calibration coefficients
- `lamp::WeightedArray`: Observed lamp spectrum
- `lamp_template::Vector{Float64}`: Reference lamp template
- `wavelength::AbstractVector`: Template wavelength grid
- `reference_pixel::Float64`: Reference pixel position
- `lasers_λs::Vector{Float64}`: Known laser wavelengths
- `fwhm_pixels::Vector{Float64}`: Laser line widths in pixels
- `laser::WeightedArray`: Observed laser spectrum
- `rhoend::Real = 1e-6`: Final trust-region radius of NEWUOA (stopping tolerance, units of 1e-8 m)
- `warp::LensletWarp`: Template wavelengths seen by the lenslet (see [`lenslet_warp`](@ref))
- `fixed`: Coefficients following `coefs` in the solution, kept fixed (see [`share_curvature!`](@ref))

# Returns
- `Vector{Float64}`: Refined wavelength calibration coefficients (followed by `fixed`)
"""
function spectral_refinement(coefs, lamp, lamp_template, wavelength, reference_pixel, lasers_λs, fwhm_pixels, laser; rhoend = 1.0e-6, warp = LensletWarp(0.0, 1.0, 0.0, 0.0), fixed = Float64[])
    nlines = Val(length(lasers_λs))
    function loss(x)
        wvlngth = get_wavelength(isempty(fixed) ? x : vcat(x, fixed), reference_pixel, axes(lamp, 1))
        lamp_spectrum = lamp_model(warp(wvlngth), lamp_template, wavelength)
        return loglikelihood(ScaledL2Loss(), lamp, lamp_spectrum) + laser_loss(nlines, wvlngth, fwhm_pixels, lasers_λs, laser)
    end
    #scale = 1e-7 .* vcat(10. .^ (-(1:length(coefs))))
    scale = 1.0e-8 .* ones(length(coefs))
    coefs = Vector{Float64}(coefs) # Newuoa updates a DenseVector{Float64} in place; laser_calibration returns an SVector
    Newuoa.optimize!(loss, coefs, 1, rhoend; scale = scale, check = false, maxeval = 10_000, verbose = 0)
    return vcat(coefs, fixed)
end

"""
    recalibrate_wavelengths!(profiles,λ,  order, lamp_spectra, laser_spectra, lasers_λs, lasers_model; kwargs...)

Iteratively refine wavelength calibrations for all valid lenslets.

Performs iterative refinement where each iteration:
1. Estimates a common lamp template from all spectra
2. Refines individual wavelength solutions using template + laser constraints
3. Updates the template with improved calibrations

# Arguments
- `λ::AbstractVector`: Common wavelength grid
- `order::Int`: Final polynomial order for wavelength solutions
- `lamp_spectra::Vector`: Observed lamp spectra
- `laser_spectra::Vector`: Observed laser spectra  
- `lasers_λs::Vector{Float64}`: Known laser wavelengths
- `lasers_model::Vector`: Fitted laser models

# Keyword Arguments
- `verbose::Bool=false`: Enable progress reporting
- `ntasks::Int=4*Threads.nthreads()`: Number of parallel tasks
- `regul::Real=1`: Tikhonov regularization parameter
- `loop::Int=2`: Number of refinement iterations
- `warp`: [`TemplateWarp`](@ref) between the template and the lenslets, or `nothing`

# Returns
- `Tuple{Vector, Vector{Float64}, Vector{Float64}}`: Refined coefficients, template, transmission
"""
function recalibrate_wavelengths(
        profiles::AbstractVector{<:Union{Profile, LensletError}},
        lλ,
        order,
        lamp_spectra,
        laser_spectra,
        lasers_λs,
        lasers_model;
        verbose = false,
        ntasks = Threads.nthreads() * 4,
        template_regul = 0.1,
        template_zero_boundary_regul = 10,
        loop = 2, # TODO put in calib_params
        warp = nothing
    )
    valid_lenslets = map(is_profile, profiles)

    template, transmission = estimate_template(profiles, lλ, lamp_spectra; regul = template_regul, zero_boundary_regul = template_zero_boundary_regul, warp = warp)


    progressbar = verbose ? Progress(sum(valid_lenslets) * loop; showspeed = true, desc = "Spectral recalibration $loop loops") : nothing
    output_profiles = similar(profiles)
    for _ in 1:loop
        @localize template  tmap!(output_profiles, profiles, 1:length(profiles); ntasks = ntasks) do profile, i
            if !is_profile(profile)
                return profile
            end
            keep = usable_lines(lasers_model[i])
            coef = pad_coefs(profile.spectral_coefs, min(order, length(keep)))
            try
                coef = spectral_refinement(coef, lamp_spectra[i], template, lλ, profile.ycenter - first(profile.bbox)[2], lasers_λs[keep], lasers_model[i].fwhm[keep], laser_spectra[i]; warp = lenslet_warp(warp, profile))
                @reset profile.spectral_coefs = coef
            catch e
                @debug "Spectral refinement failed for lenslet $i: $e"
                valid_lenslets[i] = false
                profile = lenslet_spectral_refinement_failed
            end
            isnothing(progressbar) || next!(progressbar)
            return profile
        end
        profiles = output_profiles
        template, transmission = estimate_template(profiles, lλ, lamp_spectra; regul = template_regul, zero_boundary_regul = template_zero_boundary_regul, warp = warp)
    end
    isnothing(progressbar) || finish!(progressbar)
    return profiles, template, transmission
end
"""
    spectral_calibration!(profiles, lasers_models, lamp_spectra, laser_spectra, template, lλ; calib_params::FastPICParams=FastPICParams(), warp=nothing)

Perform spectral calibration in-place, updating the profile models.

# Arguments
- `::Type{L}`: Type for laser spectrum storage
- `lasers`: 2D laser calibration data
- `profiles`: Spatial profile models for spectrum extraction
- `calib_params::FastPICParams`: Configuration parameters
- `warp`: [`TemplateWarp`](@ref) between the template and the lenslets, or `nothing`

# Returns
- `Vector{Union{Profile, LensletError}}`: Updated profile models

# Side Effects
Updates the `profiles` vector in-place, setting invalid entries to `LensletError` values.
Only the usable laser lines of each lenslet are used (see [`usable_lines`](@ref)), and the
polynomial order is at most their number (`min(spectral_final_order, nlines)`). With
`shared_curvature_neighbours > 0`, the coefficients of order ≥ 2 shared by
[`share_curvature!`](@ref) stay fixed and only the offset and the slope are refined: the
solutions keep the order `spectral_initial_order`. With `lamp_wavelength_refinement = false`
the lamp does not move the solutions of the lenslets whose laser lines are all usable: offset
and slope are refitted to the laser lines alone (see [`fit_offset_slope`](@ref)), or the
laser-only solutions are kept without shared curvature. Lenslets that lost a line are still
refined with the lamp, which then predicts the missing line better than the remaining ones.
Lenslets whose refined solution misses their laser lines by more than
`wavelength_laser_threshold` pixels (see [`laser_residual`](@ref)) become
`lenslet_laser_mismatch`; those whose lamp fit χ² exceeds `wavelength_lamp_chi2_threshold`
times the median become `lenslet_lamp_fit_outlier`.
"""
function spectral_calibration!(
        profiles::AbstractVector{<:Union{Profile, LensletError}},
        lasers_models::AbstractVector{<:Union{LaserModel, LensletError}},
        lamp_spectra::Vector{<:Union{WeightedVector, LensletError}},
        laser_spectra::Vector{<:Union{WeightedVector, LensletError}},
        template::Vector{<:Real},
        lλ::AbstractVector{<:Real}, ;
        calib_params::FastPICParams = FastPICParams(),
        warp = nothing
    )
    @unpack_FastPICParams calib_params
    progressbar = calibration_verbose ? Progress(length(profiles); showspeed = true, desc = "Spectral calibration") : nothing
    chi2s = fill(NaN, length(profiles)) # lamp fit χ² of the refined lenslets
    tmap!(profiles, profiles, lamp_spectra, laser_spectra, lasers_models, 1:length(profiles); ntasks = ntasks) do profile, lamp_spectrum, laser_spectrum, lasers_model, i
        if !is_profile(profile)
            return profile
        end

        if lasers_model isa LensletError
            return lenslet_laser_fit_failed
        end

        if (lamp_spectrum isa LensletError)||(laser_spectrum isa LensletError)
            return lenslet_missing_wavelength
        end

        keep = usable_lines(lasers_model)
        if shared_curvature_neighbours > 0 && length(profile.spectral_coefs) > 2
            # shared curvature (see share_curvature!): only the offset and the slope are refined
            coef, fixed = profile.spectral_coefs[1:2], profile.spectral_coefs[3:end]
        else
            coef, fixed = pad_coefs(profile.spectral_coefs, min(spectral_final_order, length(keep))), Float64[]
        end
        try
            reference_pixel = profile.ycenter - first(profile.bbox)[2]
            lw = lenslet_warp(warp, profile)
            coef = if !lamp_wavelength_refinement && length(keep) == length(lasers_λs)
                # all lines usable: they are more precise than the lamp, which only checks the solution (χ²)
                isempty(fixed) ? profile.spectral_coefs : fit_offset_slope(lasers_model, laser_spectrum, reference_pixel, lasers_λs, fixed)
            else
                spectral_refinement(coef, lamp_spectrum, template, lλ, reference_pixel, lasers_λs[keep], lasers_model.fwhm[keep], laser_spectrum; rhoend = spectral_refinement_rhoend, warp = lw, fixed = fixed)
            end
            if laser_residual(coef, reference_pixel, lasers_model.position[keep], lasers_λs[keep]) > wavelength_laser_threshold
                profile = lenslet_laser_mismatch
            else
                @reset profile.spectral_coefs = coef
                chi2s[i] = lamp_chi2(lamp_spectrum, lw(get_wavelength(profile)), template, lλ)
            end
        catch e
            @debug "Spectral refinement failed for lenslet $i: $e"
            profile = lenslet_spectral_refinement_failed
        end
        isnothing(progressbar) || next!(progressbar)
        return profile
    end

    isnothing(progressbar) || finish!(progressbar)
    return reject_lamp_fit_outliers!(profiles, chi2s, wavelength_lamp_chi2_threshold)
end

# coefficients of a wavelength solution of polynomial order `order`: those of `coefs`, completed with zeros
pad_coefs(coefs, order) = vcat(coefs[1:min(end, order + 1)], zeros(max(0, order + 1 - length(coefs))))

"""
    laser_residual(coefs, reference_pixel, positions, lasers_λs)

Largest distance, in pixels, between the laser lines fitted at `positions` and the
lines of wavelengths `lasers_λs` placed by the wavelength solution `coefs` (see
[`get_wavelength`](@ref)): the wavelength error at each fitted line divided by the
local dispersion. `Inf` where the solution does not increase with the pixel.
"""
function laser_residual(coefs, reference_pixel, positions, lasers_λs)
    residual = 0.0
    for (position, λk) in zip(positions, lasers_λs)
        u = (position - reference_pixel) / WAVELENGTH_PIXEL_SCALE
        λ = zero(u)
        dλ = zero(u)
        for c in Iterators.reverse(coefs) # Horner scheme for the polynomial and its derivative
            dλ = dλ * u + λ
            λ = λ * u + c
        end
        dλ /= WAVELENGTH_PIXEL_SCALE
        dλ > 0 || return Inf
        residual = max(residual, abs(λ - λk) / dλ)
    end
    return residual
end

"""
    lamp_chi2(lamp, wavelength, template, template_wavelength)

Reduced χ² (per pixel of nonzero precision) of the lamp spectrum `lamp` fitted by the
`template` seen at the wavelengths `wavelength` (warped, see [`lenslet_warp`](@ref)): the lamp term of
[`spectral_refinement`](@ref). `Inf` when fewer than half of the pixels of `lamp` are
valid: the lamp then cannot check the solution.
"""
function lamp_chi2(lamp, wavelength, template, template_wavelength)
    n = count(!iszero, lamp.precision)
    2n < length(lamp) && return Inf
    return 2 * loglikelihood(ScaledL2Loss(), lamp, lamp_model(wavelength, template, template_wavelength)) / n
end

"""
    reject_lamp_fit_outliers!(profiles, chi2s, threshold)

Replace by `lenslet_lamp_fit_outlier` the profiles whose lamp fit χ² (`chi2s`, `NaN` for
lenslets not evaluated) exceeds `threshold` times the median of the evaluated ones.
"""
function reject_lamp_fit_outliers!(profiles, chi2s, threshold)
    evaluated = filter(!isnan, chi2s)
    isempty(evaluated) && return profiles
    limit = threshold * median(evaluated)
    for i in eachindex(profiles, chi2s)
        chi2s[i] > limit && (profiles[i] = lenslet_lamp_fit_outlier)
    end
    return profiles
end

"""
    laser_calibration!(::Type{L}, lasers, profiles; calib_params::FastPICParams=FastPICParams()) where {L}

Extract and fit laser spectra to establish initial wavelength calibrations.

# Arguments
- `::Type{L}`: Type for laser spectrum storage
- `lasers`: 2D laser calibration data
- `profiles`: Spatial profile models for spectrum extraction
- `calib_params::FastPICParams`: Configuration parameters

# Returns
- `Tuple{Vector, Vector, Vector, Vector, Vector{Bool}}`:
  - Extracted laser spectra
  - Fitted laser models  
  - Initial wavelength coefficients
  - Initial wavelength grids
  - Updated valid lenslets mask

# Side Effects
Updates the `profiles` vector in-place, setting invalid entries to `LensletError` values.

A laser line that is inconsistent with the others (see [`select_laser_lines`](@ref)),
e.g. because of bad pixels, is dropped: it gets a `NaN` position in the returned laser
model and the laser spectrum is masked around it. The initial solution is then fitted on
the remaining lines, with a polynomial order of at most their number minus one. Lenslets
left with fewer than two lines become `lenslet_missing_wavelength`.
"""
function laser_calibration!(
        profiles,
        lasers::WeightedArray{T, 2};
        calib_params::FastPICParams = FastPICParams()
    ) where {T}
    @unpack_FastPICParams calib_params

    NLENS = length(profiles)

    profile_type = ZippedVector{WeightedValue{T}, 2, true, Tuple{Vector{T}, Vector{T}}}

    laser_spectra = Vector{Union{profile_type, LensletError}}(undef, NLENS)
    fill!(laser_spectra, lenslet_spectrum_extraction_failed)

    λs = Vector{Union{Nothing, Vector{Float64}}}(undef, NLENS)
    fill!(λs, nothing)

    laser_model = LaserModel(laser_line_pix, laser_line_width)
    las = Vector{Union{LaserModel, LensletError}}(undef, NLENS)
    fill!(las, lenslet_laser_fit_failed)

    valid_lenslets = map(is_profile, profiles)
    progressbar = calibration_verbose ? Progress(sum(valid_lenslets); showspeed = true, desc = "Spectral calibration") : nothing

    # first pass: fit all the lines of every lenslet
    tforeach(findall(valid_lenslets); ntasks = ntasks) do i
        profile = profiles[i]
        if sum(view(lasers, profile.bbox).precision) != 0
            try
                laser_spectra[i] = extract_spectrum(lasers, profile; restrict = laser_extract_restrict)
                las[i] = fit_laser(laser_spectra[i], laser_model)
            catch e
                @debug "Error on lenslet $i" exception = (e, catch_backtrace())
                profiles[i] = lenslet_missing_wavelength
            end
        end
        isnothing(progressbar) || next!(progressbar)
    end
    isnothing(progressbar) || finish!(progressbar)

    # second pass: drop the lines inconsistent with the others, then calibrate on the remaining ones
    fitted = filter(i -> las[i] isa LaserModel && is_profile(profiles[i]), eachindex(las))
    pattern, fwhms = laser_line_pattern(las[fitted], laser_spectra[fitted], laser_model)
    tforeach(fitted; ntasks = ntasks) do i
        profile = profiles[i]
        try
            selected = select_laser_lines(las[i], laser_spectra[i], pattern, fwhms; tolerance = laser_line_tolerance)
            isnothing(selected) && throw("fewer than 2 usable laser lines for lenslet $i")
            model, spectrum = selected
            keep = usable_lines(model)
            W = get_laser_precision(LaserModel(model.position[keep], model.fwhm[keep]), spectrum)
            if any(diag(W) .< 1.0e-6)
                throw("W singular  for lenslet $i")
            end
            coefs = laser_calibration(
                min(spectral_initial_order, length(keep) - 1), profile.ycenter - first(profile.bbox)[2], lasers_λs[keep], model.position[keep], W
            )
            if any(isnan.(coefs))
                throw("NaN found in coefs for lenslet $i")
            end
            las[i] = model
            laser_spectra[i] = spectrum
            @reset profile.spectral_coefs = coefs
            λs[i] = get_wavelength(profile)
            profiles[i] = profile
        catch e
            @debug "Error on lenslet $i" exception = (e, catch_backtrace())
            profiles[i] = lenslet_missing_wavelength
        end
    end
    return laser_spectra, las, λs
end

"""
    share_curvature!(profiles, lasers_models, laser_spectra, lasers_λs, order; neighbours = 50, ntasks)

Share the curvature of the laser-only wavelength solutions (from [`laser_calibration!`](@ref))
between neighbouring lenslets: the coefficients of order 2 to `order` of each solution are
replaced by their median over the `neighbours` lenslets nearest on the detector whose
solution has that order (all their laser lines usable), and the offset and slope are
refitted to the lenslet's own usable lines with those coefficients fixed.

The dispersion varies smoothly across the field: the curvature fitted to the three laser
lines of one lenslet is mostly laser noise, which the extrapolation beyond the outer lines
amplifies. Shared, the curvature halves the lenslet-to-lenslet scatter of the extrapolated
wavelengths. Lenslets with two usable lines also get a curvature this way. Nothing changes
when `order < 2` or no lenslet has a solution of that order.
"""
function share_curvature!(profiles, lasers_models, laser_spectra, lasers_λs, order; neighbours = 50, ntasks = 4 * Threads.nthreads())
    order ≥ 2 || return profiles
    calibrated = findall(p -> is_profile(p) && is_calibrated(p), profiles)
    donors = filter(i -> length(profiles[i].spectral_coefs) == order + 1, calibrated)
    isempty(donors) && return profiles
    tree = KDTree(reduce(hcat, [collect(profiles[i].position) for i in donors]))
    curvatures = [profiles[i].spectral_coefs[3:end] for i in donors]
    k = min(neighbours, length(donors))
    tforeach(calibrated; ntasks = ntasks) do i
        profile = profiles[i]
        nearest, _ = knn(tree, collect(profile.position), k)
        shared = [median(curvatures[j][n] for j in nearest) for n in 1:(order - 1)]
        @reset profile.spectral_coefs = fit_offset_slope(lasers_models[i], laser_spectra[i], profile.ycenter - first(profile.bbox)[2], lasers_λs, shared)
        profiles[i] = profile
    end
    return profiles
end

"""
    fit_offset_slope(laser, laser_spectrum, reference_pixel, lasers_λs, fixed)

Wavelength solution through the usable lines of `laser` (see [`usable_lines`](@ref)) whose
coefficients of order ≥ 2 are `fixed`: offset and slope are the weighted least-squares fit
of the line positions, weighted by their precision in `laser_spectrum`.
"""
function fit_offset_slope(laser, laser_spectrum, reference_pixel, lasers_λs, fixed)
    keep = usable_lines(laser)
    W = get_laser_precision(LaserModel(laser.position[keep], laser.fwhm[keep]), laser_spectrum)
    u = (laser.position[keep] .- reference_pixel) ./ WAVELENGTH_PIXEL_SCALE
    A = [ones(length(u)) u]
    b = lasers_λs[keep] .- sum((fixed[n] .* u .^ (n + 1) for n in eachindex(fixed)); init = zeros(length(u)))
    return vcat((A' * W * A) \ (A' * W * b), fixed)
end

"""
    usable_lines(laser::LaserModel)

Indices of the laser lines of `laser` that can be used: those not dropped by
[`select_laser_lines`](@ref) (a dropped line has a `NaN` position).
"""
usable_lines(laser::LaserModel) = findall(isfinite, laser.position)

# lines whose amplitude precision is lower carry no information (masked pixels)
const LASER_MIN_PRECISION = 1.0e-6
# accepted range of a line FWHM, relative to the median FWHM of that line over the lenslets
const LASER_FWHM_RANGE = (0.5, 2.0)

"""
    laser_line_pattern(lasers, spectra, initial)

Typical positions and FWHMs of the laser lines in a lenslet: their medians over the
lenslets whose lines all carry information. Returns the positions and FWHMs of the
`initial` model when no lenslet qualifies.
"""
function laser_line_pattern(lasers, spectra, initial::LaserModel)
    complete = [
        m for (m, s) in zip(lasers, spectra)
            if all(≥(LASER_MIN_PRECISION), diag(get_laser_precision(m, s)))
    ]
    isempty(complete) && return copy(initial.position), copy(initial.fwhm)
    positions = reduce(hcat, [m.position for m in complete])
    fwhms = reduce(hcat, [m.fwhm for m in complete])
    return vec(median(positions; dims = 2)), vec(median(fwhms; dims = 2))
end

"""
    select_laser_lines(laser, spectrum, pattern, fwhms; tolerance = 1.0, min_lines = 2)

Check the lines of the laser fit `laser` of `spectrum` against the typical line
`pattern` and `fwhms` (see [`laser_line_pattern`](@ref)). A line is dropped when it
carries no information (masked pixels), when its FWHM is outside
`LASER_FWHM_RANGE` times the typical one, or when its position is farther than
`tolerance` pixels from the one given by the pattern shifted to the other lines (the
median shift of the lines).

Returns `(laser, spectrum)` unchanged when all the lines are kept, `nothing` when fewer
than `min_lines` remain, and otherwise a copy of `spectrum` masked around the dropped
lines with a refit of the remaining lines, the dropped ones having a `NaN` position
and FWHM.
"""
function select_laser_lines(laser::LaserModel, spectrum, pattern, fwhms; tolerance = 1.0, min_lines = 2)
    informative = diag(get_laser_precision(laser, spectrum)) .≥ LASER_MIN_PRECISION
    count(informative) ≥ min_lines || return nothing
    offsets = laser.position .- pattern
    shift = median(offsets[informative])
    ratio = laser.fwhm ./ fwhms
    good = informative .& (abs.(offsets .- shift) .≤ tolerance) .&
        (LASER_FWHM_RANGE[1] .≤ ratio .≤ LASER_FWHM_RANGE[2])
    all(good) && return laser, spectrum
    count(good) ≥ min_lines || return nothing

    masked = deepcopy(spectrum)
    n = length(masked)
    for k in findall(!, good)
        center = pattern[k] + shift
        halfwidth = 2 * fwhms[k] + tolerance
        masked.precision[max(1, floor(Int, center - halfwidth)):min(n, ceil(Int, center + halfwidth))] .= 0
    end
    refit = fit_laser(masked, LaserModel(pattern[good] .+ shift, fwhms[good]))
    offsets = refit.position .- pattern[good]
    all(abs.(offsets .- median(offsets)) .≤ tolerance) || return nothing

    position = fill(NaN, length(pattern))
    fwhm = fill(NaN, length(pattern))
    position[good] .= refit.position
    fwhm[good] .= refit.fwhm
    return LaserModel(position, fwhm), masked
end
