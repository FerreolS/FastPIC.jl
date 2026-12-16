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
end
