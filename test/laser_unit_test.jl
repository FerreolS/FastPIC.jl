@testset "Unit: laser fits" begin
    using WeightedData
    import WeightedData: WeightedArray, loglikelihood

    truth = FastPIC.LaserModel([8.3, 21.1, 35.8], [1.7, 1.6, 1.8])
    pixels = 1:41
    images = hcat(FastPIC.compute_laser_images(truth, pixels), ones(41))
    values = images * [100.0, 80.0, 60.0, 2.0] .+ 0.3 .* sin.(pixels)
    precisions = fill(0.5, 41)
    precisions[30] = 0
    data = WeightedArray(values, precisions)

    # the model as built before laser_l2
    function reference_model(laser, xs, data)
        imgs = hcat(FastPIC.compute_laser_images(laser, xs), ones(length(xs)))
        return imgs * FastPIC.compute_lasers_amplitudes(Val(size(imgs, 2)), imgs, data)
    end

    @testset "laser_cost matches the image-based model" begin
        laser = FastPIC.LaserModel([8.0, 21.0, 36.0], [1.6, 1.6, 1.6])
        @test FastPIC.laser_cost(data, laser) ≈ loglikelihood(data, reference_model(laser, pixels, data)) rtol = 1.0e-10
    end

    @testset "laser_model and laser_loss match the image-based model" begin
        λ = collect(range(9.5e-7, 1.4e-6; length = 41))
        lasers_λs = [1.0e-6, 1.12e-6, 1.3e-6]
        fwhm = [1.7, 1.6, 1.8]
        idx = max.(2, [searchsortedlast(λ, l) for l in lasers_λs])
        laser = FastPIC.LaserModel(lasers_λs, fwhm .* (λ[idx] .- λ[idx .- 1]))
        expected = reference_model(laser, λ, data)
        @test FastPIC.laser_model(λ, fwhm, lasers_λs, data) ≈ expected rtol = 1.0e-10
        @test FastPIC.laser_model(λ, 1.7, lasers_λs, data) ≈ reference_model(FastPIC.LaserModel(lasers_λs, 1.7 .* (λ[idx] .- λ[idx .- 1])), λ, data) rtol = 1.0e-10
        @test FastPIC.laser_loss(Val(3), λ, fwhm, lasers_λs, data) ≈ loglikelihood(data, expected) rtol = 1.0e-10
        FastPIC.laser_loss(Val(3), λ, fwhm, lasers_λs, data)
        @test (@allocated FastPIC.laser_loss(Val(3), λ, fwhm, lasers_λs, data)) == 0
    end

    @testset "fit_laser recovers known lines" begin
        clean = WeightedArray(images * [100.0, 80.0, 60.0, 2.0], ones(41))
        fitted = FastPIC.fit_laser(clean, FastPIC.LaserModel([8.0, 21.0, 36.0], [1.6, 1.6, 1.6]))
        @test fitted.position ≈ truth.position atol = 1.0e-5
        @test fitted.fwhm ≈ truth.fwhm atol = 1.0e-5
    end

    @testset "bad laser lines are dropped" begin
        positions = [8.3, 21.5, 36.6]
        fwhms = [1.7, 1.6, 1.65]
        spectrum(pos) = hcat(FastPIC.compute_laser_images(FastPIC.LaserModel(pos, fwhms), pixels), ones(41)) * [100.0, 80.0, 60.0, 2.0]
        guess = FastPIC.LaserModel([8.0, 21.0, 36.0], [1.6, 1.6, 1.6])
        pattern = positions .- 0.4 # typical positions, the lenslet being shifted by 0.4 px

        clean = WeightedArray(spectrum(positions), ones(41))
        fitted = FastPIC.fit_laser(clean, guess)
        selected = FastPIC.select_laser_lines(fitted, clean, pattern, fwhms)
        @test selected[1] === fitted && selected[2] === clean
        @test FastPIC.usable_lines(fitted) == 1:3

        # first line on masked pixels
        precision = ones(41)
        precision[5:12] .= 0
        masked = WeightedArray(spectrum(positions), precision)
        model, used = FastPIC.select_laser_lines(FastPIC.fit_laser(masked, guess), masked, pattern, fwhms)
        @test isnan(model.position[1]) && isnan(model.fwhm[1])
        @test FastPIC.usable_lines(model) == [2, 3]
        @test model.position[2:3] ≈ positions[2:3] atol = 1.0e-4
        @test all(iszero, used.precision[3:13]) && used.precision[2] == used.precision[14] == 1 # 8.3 ± (2 fwhm + tolerance)
        @test masked.precision[3] == 1 # the input is not modified

        # first line 3 px away from where the others put it (e.g. a bad pixel)
        displaced = WeightedArray(spectrum([11.3, positions[2], positions[3]]), ones(41))
        model, used = FastPIC.select_laser_lines(FastPIC.fit_laser(displaced, guess), displaced, pattern, fwhms)
        @test FastPIC.usable_lines(model) == [2, 3]
        @test model.position[2:3] ≈ positions[2:3] atol = 1.0e-3
        @test FastPIC.select_laser_lines(FastPIC.fit_laser(displaced, guess), displaced, pattern, fwhms; tolerance = 5) isa Tuple{FastPIC.LaserModel, Any}

        # two bad lines: fewer than two lines left
        precision[30:41] .= 0
        twobad = WeightedArray(spectrum(positions), precision)
        @test isnothing(FastPIC.select_laser_lines(FastPIC.fit_laser(twobad, guess), twobad, pattern, fwhms))

        # typical pattern: medians over the lenslets whose lines all carry information
        lasers = [FastPIC.LaserModel(positions .+ d, fwhms .* f) for (d, f) in ((0.0, 1.0), (0.2, 1.1), (-0.1, 0.9))]
        p, w = FastPIC.laser_line_pattern(vcat(lasers, fitted), [clean, clean, clean, masked], guess)
        @test p ≈ positions .+ 0.0 atol = 0.11
        @test w ≈ fwhms
        @test FastPIC.laser_line_pattern(FastPIC.LaserModel[], [], guess) == (guess.position, guess.fwhm)
    end

    @testset "pad_coefs" begin
        @test FastPIC.pad_coefs([1.0, 2.0, 3.0], 3) == [1.0, 2.0, 3.0, 0.0]
        @test FastPIC.pad_coefs([1.0, 2.0, 3.0], 2) == [1.0, 2.0, 3.0]
        @test FastPIC.pad_coefs([1.0, 2.0, 3.0, 4.0], 2) == [1.0, 2.0, 3.0]
        @test FastPIC.pad_coefs(FastPIC.StaticArrays.SVector(1.0, 2.0), 3) == [1.0, 2.0, 0.0, 0.0]
    end
end
