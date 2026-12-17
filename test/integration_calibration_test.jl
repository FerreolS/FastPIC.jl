@testset "Integration: calibration pipeline (artifact data)" begin

    using AstroFITS
    using WeightedData
    import WeightedData: WeightedArray, get_value
    using LazyArtifacts


    test_data_path = artifact"calibrationtestdata"
    files = joinpath.(test_data_path, ("wave.fits", "specpos.fits"))


    nλ = 3

    wave = openfits(files[1])
    lasers = WeightedArray(read(wave[1])[:, :, 1], read(wave[2])[:, :, 1])
    close(wave)

    specpos = openfits(files[2])
    lamp = WeightedArray(read(specpos[1])[:, :, 1], read(specpos[2])[:, :, 1])
    close(specpos)


    valid_lenslets = nothing
    no_rejection = ()
    # Testing on a small subset for development
    valid_lenslets = vcat(194, 273, 416, 512, 591, 646, 742, 789, 1083, 1135, 1203, 1500, 1600, 1700, 1800, 1900, 2000, 4000, 5000, 6000, 7000, 8000, 9000, 10000)

    # The lamp template estimated from a few lenslets is too loose: it biases every wavelength
    # solution by ~0.6 px at the laser lines, and the rejection of unreliable solutions would
    # (rightly) discard all the lenslets. This smoke test of the pipeline disables it.
    no_rejection = (; wavelength_laser_threshold = Inf, wavelength_lamp_chi2_threshold = Inf)
    calib_params = FastPICParams(; nλ = nλ, pixelwise_transmission = true, no_rejection...)
    profiles, template, transmission, lλ, lenslet_width, lenslet_θ, poly_coefs, warp = calibrate(
        lamp,
        lasers,
        calib_params = calib_params,
        valid_lenslets = valid_lenslets,
    )


    λ = lλ[10:2:end]
    PIC = build_PIC_operators(profiles; Npix = 301, λ, lenslet_width, pad = 5)

    lamp_spectra = extract_spectra(lamp, profiles; transmission = transmission, restrict = 0, nonnegative = true)

    data = flatten_spectra(lamp_spectra)
    out = PIC' * data.value

    @test length(profiles) == length(valid_lenslets)
    @test length(lamp_spectra) == length(profiles)
    @test length(template) == length(lλ)

    valid = findall(is_profile, profiles)
    @test !isempty(valid)
    @test all(isfinite, template)
    @test all(i -> all(isfinite, get_value(transmission[i])), valid)
    @test all(isfinite, data.value)
    @test all(isfinite, data.precision)
    @test all(isfinite, out)

    @testset "spectral_final_order == spectral_initial_order" begin
        params = FastPICParams(; nλ = nλ, spectral_initial_order = 2, spectral_final_order = 2, no_rejection...)
        same_order_profiles = first(calibrate(lamp, lasers; calib_params = params, valid_lenslets = valid_lenslets[1:8]))
        calibrated = filter(is_profile, same_order_profiles)
        @test !isempty(calibrated)
        @test all(p -> length(p.spectral_coefs) == 3, calibrated)
    end
end
