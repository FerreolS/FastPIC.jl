@testset "Unit: profile helpers" begin
    using WeightedData
    import WeightedData: WeightedArray, ScaledL2Loss, loglikelihood

    @testset "filter_spectra_outliers! flags strong outlier" begin
        spectra = [
            WeightedArray([1.0, 1.0, 1.0], ones(3)),
            WeightedArray([1.0, 100.0, 1.0], ones(3)),
            WeightedArray([1.0, 1.0, 1.0], ones(3)),
        ]

        FastPIC.filter_spectra_outliers!(spectra; threshold = 1)

        @test spectra[2].value[2] == 0
        @test spectra[2].precision[2] == 0
        @test spectra[1].value[2] == 1.0
        @test spectra[3].value[2] == 1.0
    end

    @testset "filter_spectra_outliers returns copy" begin
        source = [
            WeightedArray([1.0, 100.0, 1.0], ones(3)),
            WeightedArray([1.0, 1.0, 1.0], ones(3)),
            WeightedArray([1.0, 1.0, 1.0], ones(3)),
        ]

        result = FastPIC.filter_spectra_outliers(source; threshold = 1)

        @test result !== source
        @test source[1].value[2] == 100.0
        @test result[1].value[2] == 0
        @test result[1].precision[2] == 0
    end

    @testset "get_bbox reports geometry status" begin
        bbox = FastPIC.get_bbox(1024, 1024)
        @test bbox isa FastPIC.ProfileBBox
        @test size(bbox) == (FastPIC.BboxParams().BBOX_WIDTH, FastPIC.BboxParams().BBOX_HEIGHT)
        @test FastPIC.get_bbox(0, 0) === FastPIC.lenslet_out_of_bounds

        limits = CartesianIndices((1:10, 1:10))
        @test FastPIC.grow_bbox(CartesianIndices((5:7, 4:6)), 2, 1, limits) ==
            CartesianIndices((3:9, 3:7))
        off_origin = CartesianIndices((10:20, 100:110))
        off_origin_limits = CartesianIndices((1:50, 1:150))
        @test FastPIC. grow_bbox(off_origin, 2, 3, off_origin_limits) ==
            CartesianIndices((8:22, 97:113))
    end

    @testset "profile calibration state is explicit" begin
        bbox = CartesianIndices((1:3, 1:4))
        profile = FastPIC.Profile(Float64, bbox, [2.5], [2.0])
        @test profile.bbox isa CartesianIndices{2, Tuple{UnitRange{Int64}, UnitRange{Int64}}}
        @test profile.bbox == CartesianIndices((1:3, 1:4))
        @test profile() == profile(bbox)
        @test !FastPIC.is_calibrated(profile)
        @test_throws ArgumentError FastPIC.get_wavelength(profile)
    end

    @testset "profile constructors share validation path" begin
        bbox = CartesianIndices((1:3, 1:4))
        shorthand = FastPIC.Profile(Float64, bbox, [2.5], [2.0], (3.0, 4.0))
        explicit = FastPIC.Profile(Float64, bbox, mean(FastPIC.bbox_ranges(bbox, 2)), [2.5], [2.0], nothing, (3.0, 4.0))
        @test shorthand.bbox == explicit.bbox
        @test shorthand.ycenter == explicit.ycenter
        @test shorthand.cfwhm == explicit.cfwhm
        @test shorthand.cx == explicit.cx
        @test shorthand.position == explicit.position
    end

    @testset "laser_calibration and get_wavelength use the same basis" begin
        ref = 20.0
        positions = [8.1, 21.2, 36.3]
        λs = [987.72e-9, 1123.71e-9, 1309.37e-9]
        W = [1.0 0 0; 0 1.0 0; 0 0 1.0]
        coefs = FastPIC.laser_calibration(2, ref, λs, positions, W)
        @test FastPIC.get_wavelength(coefs, ref, positions) ≈ λs rtol = 1.0e-12
    end

    @testset "scaled_profile_loss matches footprint + ScaledL2Loss" begin
        bbox = CartesianIndices((100:104, 2:42))
        ycenter = 21.7
        cfwhm = [2.4, 0.01, -3.0e-4]
        cx = [102.2, -0.015, 5.0e-5, 1.0e-6]
        truth = FastPIC.get_footprint(Float64, bbox, ycenter, [2.5, 0.0, 0.0], [102.0, 0.0, 0.0, 0.0])
        amplitudes = reshape(range(1, 2; length = 41), 1, :)
        values = truth .* amplitudes .+ 0.01 .* sin.(1:5)
        values[:, 7] .*= -1        # negative amplitude: clamped to zero
        precisions = fill(4.0, 5, 41)
        precisions[:, 9] .= 0      # column without information
        precisions[2, 12] = 0
        data = WeightedArray(values, precisions)
        x = vcat(cfwhm, cx)
        reference = loglikelihood(ScaledL2Loss(dims = 1, nonnegative = true), data, FastPIC.get_footprint(Float64, bbox, ycenter, cfwhm, cx))
        @test FastPIC.scaled_profile_loss(x, 3, values, precisions, bbox, ycenter) ≈ reference rtol = 1.0e-10
        FastPIC.scaled_profile_loss(x, 3, values, precisions, bbox, ycenter)
        @test (@allocated FastPIC.scaled_profile_loss(x, 3, values, precisions, bbox, ycenter)) == 0
    end

    @testset "fit_profile recovers a known profile" begin
        bbox = CartesianIndices((100:104, 2:42))
        truth = FastPIC.Profile(Float64, bbox, [2.2, 0.005], [102.3, -0.01])
        values = zeros(110, 45)
        values[bbox] .= truth() .* reshape(range(1, 2; length = 41), 1, :)
        data = WeightedArray(values, ones(110, 45))
        start = FastPIC.Profile(Float32, bbox, [2.5, 0.0], [102.0, 0.0])
        fitted = FastPIC.fit_profile(data, start)
        @test fitted.cx ≈ truth.cx atol = 1.0e-4
        @test fitted.cfwhm ≈ truth.cfwhm atol = 1.0e-4
    end

    @testset "optimizer tolerances are parameters" begin
        params = FastPICParams()
        @test params.fit_profile_rhoend == 1.0e-5
        @test params.spectral_refinement_rhoend == 1.0e-6
        bbox = CartesianIndices((100:104, 2:42))
        truth = FastPIC.Profile(Float64, bbox, [2.2, 0.005], [102.3, -0.01])
        values = zeros(110, 45)
        values[bbox] .= truth() .* reshape(range(1, 2; length = 41), 1, :)
        data = WeightedArray(values, ones(110, 45))
        start = FastPIC.Profile(Float32, bbox, [2.5, 0.0], [102.0, 0.0])
        loose = FastPIC.fit_profile(data, start)
        tight = FastPIC.fit_profile(data, start; rhoend = 1.0e-9)
        @test loose.cx ≈ tight.cx atol = 1.0e-5
        @test loose.cfwhm ≈ tight.cfwhm atol = 1.0e-5
    end

    @testset "estimate_shift* take keyword options" begin
        profile = FastPIC.Profile(Float64, CartesianIndices((100:104, 2:42)), [2.5], [102.0])
        truth = FastPIC.Profile(Float64, profile.bbox, [2.5], [102.3])
        values = zeros(110, 45)
        values[profile.bbox] .= truth() .* reshape(range(1, 2; length = 41), 1, :)
        data = WeightedArray(values, ones(110, 45))

        @test FastPIC.estimate_shift(data, [profile]; ntasks = 1, verbose = false)[1] ≈ 0.3 atol = 1.0e-3
        @test first(FastPIC.estimate_shiftx(data, [profile]; ntasks = 1)) ≈ 0.3 atol = 1.0e-3
        @test FastPIC.estimate_shifty(data, [profile]; ntasks = 1, restrict = 0) isa Tuple
    end
end
