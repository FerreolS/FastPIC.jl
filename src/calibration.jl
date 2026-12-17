"""
    BboxParams

Configuration parameters for spectral trace bounding boxes.

Defines the spatial extent around each lenslet where spectral data is extracted
and processed. The bounding box is centered on the lenslet position with
configurable margins in both spatial dimensions.

# Fields
- `BBOX_DX_LOWER::Int = 2`: Lower margin in x-direction (pixels)
- `BBOX_DX_UPPER::Int = 2`: Upper margin in x-direction (pixels) 
- `BBOX_DY_LOWER::Int = 21`: Lower margin in y-direction (dispersion axis, pixels)
- `BBOX_DY_UPPER::Int = 18`: Upper margin in y-direction (dispersion axis, pixels)
- `BBOX_WIDTH::Int`: Total width (computed automatically)
- `BBOX_HEIGHT::Int`: Total height (computed automatically)

# Examples
```julia
# Default parameters
bbox_params = BboxParams()

```
"""
@with_kw struct BboxParams
    BBOX_DX_LOWER::Int = 2
    BBOX_DX_UPPER::Int = 2
    BBOX_DY_LOWER::Int = 22 #23
    BBOX_DY_UPPER::Int = 18 #16
    BBOX_WIDTH::Int = BBOX_DX_LOWER + 1 + BBOX_DX_UPPER
    BBOX_HEIGHT::Int = BBOX_DY_LOWER + 1 + BBOX_DY_UPPER
end

"""
    LensletError

Error values used to describe why calibration failed for one lenslet. A
successful calibration is represented by a `Profile`, not by an enum value.
"""
@enum LensletError begin
    lenslet_out_of_bounds
    lenslet_invalid_data
    lenslet_profile_fit_failed
    lenslet_missing_wavelength
    lenslet_laser_fit_failed
    lenslet_spectral_refinement_failed
    lenslet_spectrum_extraction_failed
    refine_lamp_model_failed
    lenslet_laser_mismatch # refined wavelength solution misses the fitted laser lines
    lenslet_lamp_fit_outlier # lamp spectrum badly fitted by the template through the refined wavelength solution
end

"""
    FastPICParams{R <: Real}

Comprehensive configuration parameters for FastPIC calibration pipeline.

Contains all settings needed for profile calibration, spectral calibration,
and data processing workflows. Parameters are organized by functionality
and include sensible defaults for typical SPHERE/IFS data.

# Type Parameters
- `R <: Real`: Numeric type for computations (typically Float32 or Float64)

# Key Parameter Groups

## Basic Configuration
- `nλ::Int = 3`: Number of laser wavelengths (3 or 4)
- `NLENS::Int = 18908`: Total number of lenslets in the detector
- `bbox_params::BboxParams`: Bounding box configuration

## Lenslet Positions
- `LASERS_CXY0S_INIT_PATH::String`: Path to initial lenslet positions file
- `lasers_cxy0s_init::Matrix{R}`: Initial (x,y) positions for each lenslet

## Profile Calibration
- `profile_precision::Type = Float32`: Numeric precision for profile fitting
- `profile_order::Int = 3`: Polynomial order for profile parameterization
- `extra_width::Int = 2`: Extra pixels around bbox for crosstalk lenslet modeling
- `profile_loop::Int = 2`: Number of profile refinement iterations
- `lamp_cfwhms_init::VecOrMat{R}`: Initial FWHM coefficients for profiles
- `fit_profile_maxeval::Int = 10_000`: Maximum evaluations for profile optimization
- `fit_profile_rhoend::Float64 = 1e-5`: Final trust-region radius (stopping tolerance, scaled units) of the profile optimization
- `lamp_extract_restrict::Float64 = 0`: Minimum profile amplitude for extraction
- `outliers_threshold::Float64 = 3.0`: Sigma threshold for outlier filtering

## Spectral Calibration  
- `spectral_initial_order::Int = 2`: Initial polynomial order for wavelength solution
- `spectral_final_order::Int = 3`: Final polynomial order for wavelength solution
- `lasers_λs::Vector{R}`: Known laser wavelengths in meters
- `laser_extract_restrict::Float64 = 0`: Minimum amplitude for laser extraction
- `laser_line_tolerance::Float64 = 1`: Maximum distance (pixels) between a fitted laser line and its position expected from the other lines; farther lines (or lines on masked pixels, or of abnormal width) are dropped and the wavelength solution is fitted on the remaining ones, with a lower polynomial order if needed
- `shared_curvature_neighbours::Int = 50`: Number of nearest lenslets whose laser-only wavelength solutions give each lenslet its coefficients of order ≥ 2 (median); each lenslet then fits only its offset and slope, and the solutions keep the order `spectral_initial_order` (see [`share_curvature!`](@ref)). 0 fits every coefficient per lenslet, up to `spectral_final_order`
- `lamp_wavelength_refinement::Bool = false`: `false`: the wavelength solutions of the lenslets with all their laser lines usable come from the lines alone (with the shared curvature, more precise than the lamp), and the lamp only sets the template, the warp and the lamp-fit rejection; lenslets that lost a line are still refined with the lamp. `true`: the lamp spectrum refines every solution together with the laser lines
- `spectral_recalibration_loop::Int = 2`: Number of wavelength refinement iterations
- `spectral_superres::Float64 = 2`: Super-resolution factor for spectral modeling
- `spectral_refinement_rhoend::Float64 = 1e-6`: Final trust-region radius (stopping tolerance, units of 1e-8 m) of the wavelength refinement
- `wavelength_laser_threshold::Float64 = 0.5`: Maximum distance (pixels) between the fitted laser lines and their position given by the refined wavelength solution; farther lenslets are rejected (`lenslet_laser_mismatch`)
- `wavelength_lamp_chi2_threshold::Float64 = 15`: Maximum reduced χ² of the lamp fit after wavelength refinement, in units of its median over the lenslets; worse lenslets are rejected (`lenslet_lamp_fit_outlier`)
- `template_regul::Float64 = 0.1`: Tikhonov regularization parameter
- `template_zero_boundary_regul::Float64 = 10.0`: Tikhonov regularization parameter for the zero boundary condition
- `template_warp_order::Int = 5`: Polynomial order, in the lenslet position, of the shifts of the blue and red band edges of the lamp between the template and each lenslet (see [`TemplateWarp`](@ref)); 0 disables them
- `template_warp_loop::Int = 2`: Number of alternate estimations of the template warp and of the template

## Performance
- `ntasks::Int`: Number of parallel tasks (default: 4 × number of threads)

# Examples
```julia
# Default parameters for standard processing
params = FastPICParams()
```

# Notes
The `@deftype R` macro ensures all numeric parameters use the specified precision type.
Assertion checks validate parameter consistency and ranges.
"""
@with_kw struct FastPICParams{R <: Real}
    @deftype R
    nλ::Int = 3
    @assert (nλ == 3 || nλ == 4)

    bbox_params::BboxParams = BboxParams()
    calibration_verbose::Bool = true

    # Position of the lenslets
    wavelengths::Union{Vector{Float64}, StepRangeLen{Float64, Base.TwicePrecision{Float64}, Base.TwicePrecision{Float64}, Int64}} = nλ == 3 ? (9.154687770028847e-7:1.0833107523054241e-8:1.381292400494217e-6) : (8.991207048168501e-7:1.942247101600781e-8:1.7342869585051859e-6)
    lenslets_offset::Vector{Float64} = [1024.0, 1024.0]
    lenslets_scale::Float64 = 15.5
    lenslets_θ::Float64 = 0.85
    lenslets_threshold::Float64 = 5.0
    lenslets_warping_order::Int = 3


    # Profile Calibration parameters
    profile_precision::Type = Float32
    profile_order::Int = 3
    @assert profile_order ≥ 1
    extra_width::Int = 5 # extra width around bbox to consider neighboring lenslets when refining the model
    profile_loop::Int = 2 # number of outer loop of profile refinement
    lamp_cfwhms_init::VecOrMat{R} = vcat(2.35, zeros(profile_order))
    #@assert size(lamp_cfwhms_init, 2) ≤ 2
    fit_profile_maxeval::Int = 10_000
    fit_profile_rhoend::Float64 = 1.0e-5 # stopping tolerance of the profile fit (scaled units); 1e-5 moves centers by < 1e-5 px
    fit_profile_verbose::Bool = false
    lamp_extract_restrict::Float64 = 0.0 # minimum relative amplitude of the profile to consider when extracting the spectrum
    outliers_threshold::Float64 = 3.0 # threshold (in sigma) to consider a lenslet spectrum as an outlier when filtering the lamp spectra


    # Spectral calibration parameters
    spectral_initial_order::Int = 2
    @assert spectral_initial_order ≥ 1
    spectral_final_order::Int = 3
    @assert spectral_final_order ≥ spectral_initial_order
    lasers_λs::Vector{R} = [987.72e-9, 1123.71e-9, 1309.37e-9, 1545.1e-9][1:nλ]
    laser_line_width::Vector{Float64} = fill(1.6, nλ) # FWHM of the laser lines in nm, used for fitting the laser spectra
    laser_line_pix::Vector{Float64} = nλ == 3 ? [8.0, 21.0, 36.0] : [5.0, 13, 22, 33] # initial guess for the laser line positions in pixels (relative to the center of the lenslet), used for fitting the laser spectra

    laser_extract_restrict::Float64 = 0.0 # minimum relative amplitude of the profile to consider when extracting the spectrum
    shared_curvature_neighbours::Int = 50 # lenslets sharing their curvature (coefficients of order ≥ 2) with each lenslet; 0: per-lenslet solutions up to spectral_final_order
    @assert shared_curvature_neighbours ≥ 0
    lamp_wavelength_refinement::Bool = false # false: wavelength solutions from the laser lines alone when all of them are usable; true: refined with the lamp
    laser_line_tolerance::Float64 = 1.0 # drop a laser line farther (pixels) from its position expected from the other lines; the solution is fitted on the remaining lines
    spectral_superres::Float64 = 2 # super-resolution factor when fitting the spectral model
    spectral_refinement_rhoend::Float64 = 1.0e-6 # stopping tolerance of the wavelength refinement (units of 1e-8 m); 1e-6 moves λ by ~1e-5 nm
    wavelength_laser_threshold::Float64 = 0.5 # reject a lenslet whose refined wavelength solution puts a laser line farther (pixels) from its fitted position; Inf disables
    wavelength_lamp_chi2_threshold::Float64 = 15.0 # reject a lenslet whose lamp fit χ² exceeds this many times the median over the lenslets; Inf disables
    template_regul::Float64 = 0.1 # Tikhonov regularization parameter for spectral recalibration
    template_zero_boundary_regul::Float64 = 10.0 # Tikhonov regularization parameter for the zero boundary condition in spectral recalibration
    template_warp_order::Int = 5 # polynomial order (in the lenslet position) of the shifts of the band edges of the template; 0 disables
    @assert template_warp_order ≥ 0
    template_warp_loop::Int = 2 # number of alternate estimations of the template warp and of the template

    bad_pixel_radius::Int = 2 # radius (in lenslets) around a  pixe to estimate the statistics for bad pixel detection
    bad_pixel_threshold::Float64 = 5.0 # threshold (in sigma) to consider a pixel as a bad pixel

    transmission_threshold::Float64 = 0.02 # threshold (%) for the transmission factor to consider it  valid
    pixelwise_transmission::Bool = false # whether to estimate the transmission for each pixel of the spectrum (true) or only one value per lenslet (false)

    ntasks::Int = 4 * Threads.nthreads()
end


"""
    calibrate(lamp, lasers; calib_params::FastPICParams = FastPICParams(), valid_lenslets = trues(calib_params.NLENS))

Perform complete FastPIC calibration using lamp and laser reference data.

This is the main entry point for the FastPIC calibration pipeline, combining:
1. Spatial profile calibration from lamp data
2. Spectral outlier filtering  
3. Wavelength calibration using laser lines
4. Template estimation and refinement

# Arguments
- `lamp`: 2D weighted array of lamp calibration data
- `lasers`: 2D weighted array of laser calibration data
- `calib_params::FastPICParams`: Configuration parameters (default: FastPICParams())
- `valid_lenslets`: Boolean mask for valid lenslets (default: all true)

# Returns
- `Tuple` containing:
  - `profiles`: Vector of fitted Profile objects for each lenslet
  - `template`: Common lamp template spectrum
  - `transmission`: Transmission factors for each lenslet. With `pixelwise_transmission`, the
    flat field of each pixel relative to the template at the lenslet wavelengths, not warped:
    it holds the field-dependent band edges that science spectra share.
  - `lλ`: Common wavelength grid
  - `lenslet_width`, `lenslet_θ`, `poly_coefs`: Lenslet grid geometry
  - `warp`: [`TemplateWarp`](@ref) between the template and the lenslets (`nothing` when
    disabled or too few lenslets): the lamp spectrum of `profile` is modelled by
    `lamp_model(lenslet_warp(warp, profile)(get_wavelength(profile)), template, lλ)`.
    The wavelength solutions themselves are not warped.

# Workflow
1. **Profile Calibration**: Fit spatial profile models to lamp data using iterative refinement
2. **Outlier Filtering**: Remove spectral outliers using robust statistics
3. **Spectral Calibration**: Establish wavelength solutions using laser lines and lamp template
4. **Quality Control**: Update valid lenslet mask based on calibration success

# Examples
```julia
# Standard calibration
profiles, template, trans, λ, width, θ, poly_coefs, warp = calibrate(lamp_data, laser_data)

# High-precision calibration with custom parameters
params = FastPICParams(profile_order=4, spectral_final_order=4)
profiles, template, trans, λ, width, θ, poly_coefs, warp = calibrate(
    lamp_data, laser_data; calib_params=params
)

# Subset calibration for specific lenslets
valid_subset = falses(18908)
valid_subset[1000:2000] .= true
profiles, template, trans, λ, width, θ, poly_coefs, warp = calibrate(
    lamp_data, laser_data; valid_lenslets=valid_subset
)
```

# Performance Notes
- Uses parallel processing with `calib_params.ntasks` workers
- Memory usage scales with number of valid lenslets and profile complexity
- Typical processing time: few minutes depending on parameters 

# Quality Control
The function automatically updates the `valid_lenslets` mask, setting entries to `false` for:
- Lenslets with failed profile fits
- Lenslets with failed wavelength calibrations  
- Lenslets identified as spectral outliers
- Lenslets outside detector boundaries
"""
function calibrate(lamp, lasers; calib_params::FastPICParams = FastPICParams(), valid_lenslets = nothing)
    verbose = calib_params.calibration_verbose
    total_time = @elapsed begin

        verbose && print("initializing lenslet profiles... ")
        t = @elapsed begin
            centers, warped_grid, bboxes, lenslet_width, lenslet_θ, poly_coefs = initialize_bboxes(lamp, lasers; calib_params = calib_params)
            profiles = initialize_profile(bboxes, warped_grid; calib_params = calib_params, centers = centers)
            if valid_lenslets !== nothing
                profiles = profiles[valid_lenslets]
            end
        end
        verbose && println("  done in $t s")

        verbose && print("refining lamp bad pixels... ")
        t = @elapsed refine_bad_pixels!(lamp, lenslet_width, lenslet_θ; radius = calib_params.bad_pixel_radius, depth = -1, threshold = calib_params.bad_pixel_threshold)
        verbose && println("  done in $t s")

        calibrate_profile!(profiles, lamp, calib_params = calib_params)

        verbose && print("extracting lamp spectra... ")
        t = @elapsed begin
            lamp_spectra = extract_spectra(lamp, profiles; restrict = calib_params.lamp_extract_restrict, ntasks = calib_params.ntasks)
            filter_spectra_outliers!(lamp_spectra; threshold = calib_params.outliers_threshold)
        end
        verbose && println("  done in $t s")

        laser_spectra, lasers_models, λs = laser_calibration!(profiles, lasers; calib_params = calib_params)
        if calib_params.shared_curvature_neighbours > 0
            share_curvature!(profiles, lasers_models, laser_spectra, calib_params.lasers_λs, calib_params.spectral_initial_order; neighbours = calib_params.shared_curvature_neighbours, ntasks = calib_params.ntasks)
        end

        lλ = build_λrange(λs; superres = calib_params.spectral_superres)

        verbose && print("estimating template and transmission... ")
        t = @elapsed template, transmission = estimate_template(profiles, lλ, lamp_spectra; regul = calib_params.template_regul, zero_boundary_regul = calib_params.template_zero_boundary_regul)
        verbose && println("  done in $t s")

        # the wavelength solutions are still those of the lasers alone: the warp between the
        # template and the lenslets is measured now, and kept for the rest of the calibration
        verbose && print("estimating template warp... ")
        t = @elapsed begin
            warp = nothing
            for _ in 1:calib_params.template_warp_loop
                warp = estimate_template_warp(profiles, lamp_spectra, template, lλ; order = calib_params.template_warp_order, ntasks = calib_params.ntasks)
                isnothing(warp) && break
                template, transmission = estimate_template(profiles, lλ, lamp_spectra; regul = calib_params.template_regul, zero_boundary_regul = calib_params.template_zero_boundary_regul, warp = warp)
            end
        end
        verbose && println("  done in $t s")

        for loop_idx in 1:calib_params.profile_loop
            verbose && println("loop $loop_idx of $(calib_params.profile_loop) ")

            verbose && print("build_crosstalk_model... ")
            t = @elapsed Xtalk_model = build_crosstalk_model(profiles, template, lλ, transmission; crosstalk_width = calib_params.extra_width, ntasks = calib_params.ntasks, warp = warp)
            verbose && println("  done in $t s")

            corrected_lamp = lamp .- Xtalk_model

            calibrate_profile!(profiles, corrected_lamp, calib_params = calib_params)

            verbose && print("re-extracting lamp spectra... ")
            t = @elapsed lamp_spectra = extract_spectra(corrected_lamp, profiles; restrict = calib_params.lamp_extract_restrict, ntasks = calib_params.ntasks)
            verbose && println("  done in $t s")

            spectral_calibration!(profiles, lasers_models, lamp_spectra, laser_spectra, template, lλ; calib_params = calib_params, warp = warp)

            verbose && print("re-estimating template and transmission... ")
            t = @elapsed template, transmission = estimate_template(profiles, lλ, lamp_spectra; regul = calib_params.template_regul, zero_boundary_regul = calib_params.template_zero_boundary_regul, warp = warp)
            verbose && println("  done in $t s")
        end

        _, profiles = filter_profiles(profiles)
        verbose && println("finalizing... ")
        verbose && print("build_crosstalk_model... ")
        t = @elapsed Xtalk_model = build_crosstalk_model(profiles, template, lλ, transmission; crosstalk_width = calib_params.extra_width, ntasks = calib_params.ntasks, warp = warp)
        verbose && println("  done in $t s")
        corrected_lamp = lamp .- Xtalk_model
        verbose && print("re-extracting lamp spectra... ")
        t = @elapsed           lamp_spectra = extract_spectra(corrected_lamp, profiles; restrict = calib_params.lamp_extract_restrict, ntasks = calib_params.ntasks)
        verbose && println("  done in $t s")
        verbose && print("re-estimating template and transmission... ")
        t = @elapsed template, transmission = estimate_template(profiles, lλ, lamp_spectra; regul = calib_params.template_regul, zero_boundary_regul = calib_params.template_zero_boundary_regul, warp = warp)
        verbose && println("  done in $t s")

        if calib_params.pixelwise_transmission
            verbose && print("estimating pixelwise transmission... ")
            # without the warp: the flat field is relative to the common template at the true
            # wavelengths, so it keeps the field-dependent band edges, which science spectra share
            t = @elapsed             transmission = estimate_transmission(profiles, lamp_spectra, template, lλ; ntasks = calib_params.ntasks, threshold = calib_params.transmission_threshold)
            verbose && println("  done in $t s")
        end
    end
    verbose && @info "total calibration time: $total_time s"

    return profiles, template, transmission, lλ, lenslet_width, lenslet_θ, poly_coefs, warp
end
