@testset "Unit: template warp" begin
    using WeightedData
    import WeightedData: WeightedArray

    knots = range(8.0e-7, 1.45e-6; length = 160)
    template = 1 .+ 0.5 .* sin.(range(0, 14; length = 160))
    edges = (1.0e-6, 1.3e-6)
    ref = 21.4
    coefs = [1.12e-6, 2.2e-7, 4.0e-9, -1.0e-9]
    λ = FastPIC.get_wavelength(coefs, ref, 1:41)

    @testset "basis and lenslet warp" begin
        @test FastPIC.warp_basis((1024.0, 1024.0), 2) == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        @test FastPIC.warp_basis((2048.0, 512.0), 2) ≈ [1.0, -0.5, 0.25, 1.0, -0.5, 1.0] # X^i Y^j, i + j ≤ 2
        @test length(FastPIC.warp_basis((0.0, 0.0), 5)) == FastPIC.warp_nterms(5) == 21
        @test FastPIC.lenslet_warp(nothing, (; position = (10.0, 20.0)))(λ) == λ
        warp = FastPIC.TemplateWarp(1, edges..., [1.0e-9, 2.0e-9, 0.0], [-1.0e-9, 0.0, 0.5e-9])
        @test all(FastPIC.edge_shifts(warp, (1024.0, 2048.0)) .≈ (3.0e-9, -1.0e-9)) # X = 0, Y = 1
        w = FastPIC.lenslet_warp(warp, (; position = (1024.0, 2048.0)))
        @test w([1.0e-6, 1.3e-6, 1.15e-6]) ≈ [1.0e-6 + 3.0e-9, 1.3e-6 - 1.0e-9, 1.15e-6 + 1.0e-9] # each edge moves by its shift, linear in between
    end

    @testset "band_edges" begin
        grid = range(9.0e-7, 1.4e-6; length = 501)
        band = [abs(l - 1.15e-6) < 1.5e-7 ? 2.0 : 0.0 for l in grid]
        blue, red = FastPIC.band_edges(band, grid)
        @test blue ≈ 1.0e-6 atol = step(grid)
        @test red ≈ 1.3e-6 atol = step(grid)
    end

    # a smooth field of lenslets whose lamp sees the template through a known warp
    truth = FastPIC.TemplateWarp(1, FastPIC.band_edges(template, knots)..., [0.0, 1.5e-9, -1.0e-9], [0.0, -2.0e-9, 1.0e-9])
    positions = [(x, y) for x in range(124.0, 1924.0; length = 10) for y in range(124.0, 1924.0; length = 10)]
    profiles = map(positions) do (x, y)
        bbox = CartesianIndices((round(Int, x):(round(Int, x) + 4), round(Int, y):(round(Int, y) + 40)))
        FastPIC.Profile(Float64, bbox, first(bbox)[2] + ref, [2.0], [2.0], coefs, (x, y))
    end
    spectra = [WeightedArray(2 .* FastPIC.lamp_model(FastPIC.lenslet_warp(truth, p)(λ), template, knots), ones(41)) for p in profiles]

    @testset "estimate_template_warp" begin
        warp = FastPIC.estimate_template_warp(profiles, spectra, template, knots; order = 1, ntasks = 4)
        @test warp.order == 1
        for p in profiles
            w, t = FastPIC.lenslet_warp(warp, p), FastPIC.lenslet_warp(truth, p)
            @test w.blue_shift ≈ t.blue_shift atol = 1.0e-12
            @test w.red_shift ≈ t.red_shift atol = 1.0e-12
        end
        # the order is lowered to keep 20 lenslets per coefficient: 100 lenslets allow order 1 (3 terms), not 2 (6)
        @test FastPIC.estimate_template_warp(profiles, spectra, template, knots; order = 5).order == 1
        @test isnothing(FastPIC.estimate_template_warp(profiles[1:50], spectra[1:50], template, knots))
        @test isnothing(FastPIC.estimate_template_warp(profiles, spectra, template, knots; order = 0))
        # lenslets without a solution or a spectrum are ignored
        withbad = Union{FastPIC.Profile, LensletError}[profiles; FastPIC.lenslet_laser_mismatch]
        @test FastPIC.estimate_template_warp(withbad, [spectra; [spectra[1]]], template, knots; order = 1).blue_shift ≈ warp.blue_shift
    end

    @testset "estimate_template and lamp models through the warp" begin
        regular = range(first(knots), last(knots); length = 120)
        t0, tr0 = FastPIC.estimate_template(profiles, regular, spectra; regul = 1.0e-6)
        tw, trw = FastPIC.estimate_template(profiles, regular, spectra; regul = 1.0e-6, warp = truth)
        fit(tpl, warp) = maximum(maximum(abs.(s.value .- tr * FastPIC.lamp_model(FastPIC.lenslet_warp(warp, p)(λ), tpl, regular))) for (p, s, tr) in zip(profiles, spectra, warp === nothing ? tr0 : trw))
        @test fit(tw, truth) < fit(t0, nothing) / 5
        models = FastPIC.build_spectra_models(profiles, tw, regular, trw; warp = truth)
        @test models[7] ≈ trw[7] .* FastPIC.lamp_model(FastPIC.lenslet_warp(truth, profiles[7])(λ), tw, regular)
        @test FastPIC.build_spectra_models(profiles, tw, regular) == FastPIC.build_spectra_models(profiles, tw, regular; warp = nothing)
    end

    @testset "the flat field keeps the field-dependent band" begin
        # relative to the template at the true wavelengths (as in calibrate), the transmission
        # holds what the warp changes in each lamp spectrum; relative to the warped model, nothing
        flat = FastPIC.estimate_transmission(profiles, spectra, template, knots)
        warped = FastPIC.estimate_transmission(profiles, spectra, template, knots; warp = truth)
        for (p, f, fw) in zip(profiles, flat, warped)
            expected = 2 .* FastPIC.lamp_model(FastPIC.lenslet_warp(truth, p)(λ), template, knots) ./ FastPIC.lamp_model(λ, template, knots)
            valid = (f.precision .> 0) .& (fw.precision .> 0)
            @test f.value[valid] ≈ expected[valid] rtol = 1.0e-10
            @test all(≈(2; rtol = 1.0e-10), fw.value[valid])
        end
    end

    @testset "spectral_refinement through the warp" begin
        lasers_λs = [987.72e-9, 1123.71e-9, 1309.37e-9]
        fwhm = [2.0, 2.0, 2.0]
        function crossing(λk)
            lo, hi = -10.0, 50.0
            for _ in 1:200
                mid = (lo + hi) / 2
                FastPIC.get_wavelength(coefs, ref, [mid])[1] < λk ? (lo = mid) : (hi = mid)
            end
            return (lo + hi) / 2
        end
        lines = crossing.(lasers_λs)
        laser = WeightedArray([sum(exp(-((p - l) / (FastPIC.LASER_FWHM_TO_WIDTH * 2.0))^2) for l in lines) for p in 1:41], fill(100.0, 41))
        w = FastPIC.LensletWarp(edges..., 2.0e-9, -3.0e-9)
        lamp = WeightedArray(3 .* FastPIC.lamp_model(w(λ), template, knots), fill(1.0e4, 41))
        with = FastPIC.spectral_refinement(coefs, lamp, template, knots, ref, lasers_λs, fwhm, laser; warp = w)
        without = FastPIC.spectral_refinement(coefs, lamp, template, knots, ref, lasers_λs, fwhm, laser)
        # through the warp, lamp and lasers agree; without it, the lamp pulls the solution off the lasers
        @test FastPIC.laser_residual(with, ref, lines, lasers_λs) < 0.02
        @test FastPIC.laser_residual(without, ref, lines, lasers_λs) > 0.1
    end

    @test Base.isexported(FastPIC, :lenslet_warp) # to model lamp spectra from the warp returned by calibrate

    params = FastPICParams()
    @test params.template_warp_order == 5
    @test params.template_warp_loop == 2
end
