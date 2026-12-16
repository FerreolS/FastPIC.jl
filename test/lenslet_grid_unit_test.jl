@testset "Unit: lenslet grid" begin
    truth = [1024.3, 1020.7, 15.55, 0.857]
    centers = FastPIC.filter_grid(FastPIC.transform_grid(FastPIC.hexagonal_grid(60), truth))
    kdtree = FastPIC.KDTree(centers)

    @testset "grid_distance matches dist_grid ∘ filter_grid ∘ transform_grid" begin
        grid0 = FastPIC.hexagonal_grid(80)
        for x in ([1030.0, 1027.0, 15.5, 0.85], [1020.0, 1030.0, 15.6, 15.4, 0.86], truth)
            reference = FastPIC.dist_grid(kdtree, FastPIC.filter_grid(FastPIC.transform_grid(grid0, x)))
            @test FastPIC.grid_distance(kdtree, grid0, x) ≈ reference rtol = 1.0e-12
        end
        @test_throws ErrorException FastPIC.grid_distance(kdtree, grid0, [1.0, 2.0, 3.0])
    end

    @testset "cross_correlation matches the per-line correlation" begin
        using WeightedData
        import WeightedData: WeightedArray
        params = FastPICParams()
        λ, width, lasers_λs = params.wavelengths, params.laser_line_width[1], params.lasers_λs
        rng_values = [sin(i / 37) * cos(j / 53) + 1.2 for i in 1:2048, j in 1:2048]
        lasers = WeightedArray(rng_values, [((i + j) % 7 == 0 ? 0.0 : 1.0 + 0.1 * sin(i)) for i in 1:2048, j in 1:2048])

        # previous implementation: one correlation per laser line
        F = FastPIC.LinOpDFT(Float64, (2048, 2048))
        Δλ = (λ[end] - λ[1]) / (length(λ) - 1)
        A = zeros(2048, 2048)
        b = zeros(2048, 2048)
        fvalue = F * (lasers.value .* lasers.precision)
        fprecision = F * lasers.precision
        for laser_λ in lasers_λs
            t = FastPIC.gaussian.(width, Float64.(-2:2)) .* (FastPIC.gaussian.(width * Δλ, λ .- laser_λ))'
            t ./= sum(t)
            t ./= sqrt(sum(t .^ 2))
            image = zeros(2048, 2048)
            image[1023:1027, 1004:1047] .= t[end:-1:1, end:-1:1]
            image = FastPIC.fftshift(image)
            A .+= inv(F) * ((F * image) .* fvalue)
            b .+= inv(F) * ((F * (image .^ 2)) .* fprecision)
        end
        reference = A ./ b
        map!(x -> ifelse(isfinite(x), x, 0.0), reference)

        corr = FastPIC.cross_correlation(λ, lasers, width, lasers_λs)
        @test corr ≈ reference rtol = 1.0e-10
    end

    @testset "fit_lenslet_grid recovers a known grid" begin
        grid, x = FastPIC.fit_lenslet_grid(centers; offset = [1026.0, 1022.0], scale = 15.5, θ = 0.85, halflensequence = (1, 5, 15, 25, 50))
        @test x[1:3] ≈ truth[1:3] atol = 1.0e-3
        @test rem2pi(x[4] - truth[4], RoundNearest) ≈ 0 atol = 1.0e-5
    end
end
