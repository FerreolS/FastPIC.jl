@testset "Unit: shared curvature" begin
    using WeightedData
    import WeightedData: WeightedArray

    lasers_λs = [987.72e-9, 1123.71e-9, 1309.37e-9]
    ref = 21.4
    curvature = 4.0e-9
    # pixel where the solution `coefs` reaches λk (bisection)
    function crossing(coefs, λk)
        lo, hi = -10.0, 50.0
        for _ in 1:200
            mid = (lo + hi) / 2
            FastPIC.get_wavelength(coefs, ref, [mid])[1] < λk ? (lo = mid) : (hi = mid)
        end
        return (lo + hi) / 2
    end
    spectrum(lines) = WeightedArray([sum(exp(-((p - l) / (FastPIC.LASER_FWHM_TO_WIDTH * 2.0))^2) for l in lines if isfinite(l)) for p in 1:41], fill(100.0, 41))

    # 60 lenslets on a grid, all with the same curvature and slightly different offsets and slopes
    positions = [(x, y) for x in range(200.0, 1800.0; length = 6) for y in range(200.0, 1800.0; length = 10)]
    truths = [[1.12e-6 + 1.0e-10 * i, 2.2e-7 - 1.0e-11 * i, curvature] for i in eachindex(positions)]
    lines = [crossing.(Ref(t), lasers_λs) for t in truths]
    lines[1][3] += 0.3             # a noisy line: lenslet 1 fits a wrong curvature on its own
    lines[2][2] = NaN              # lenslet 2 has only two usable lines
    models = [FastPIC.LaserModel(l, fill(2.0, 3)) for l in lines]
    spectra = [spectrum(l) for l in lines]
    function make_profile((x, y), m, s)
        keep = FastPIC.usable_lines(m)
        W = FastPIC.get_laser_precision(FastPIC.LaserModel(m.position[keep], m.fwhm[keep]), s)
        coefs = FastPIC.laser_calibration(length(keep) - 1, ref, lasers_λs[keep], m.position[keep], W)
        bbox = CartesianIndices((round(Int, x):(round(Int, x) + 4), round(Int, y):(round(Int, y) + 40)))
        return FastPIC.Profile(Float64, bbox, first(bbox)[2] + ref, [2.0], [2.0], collect(coefs), (x, y))
    end
    profiles = Union{FastPIC.Profile, LensletError}[make_profile(p, m, s) for (p, m, s) in zip(positions, models, spectra)]
    profiles[end] = FastPIC.lenslet_laser_mismatch
    @test abs(profiles[1].spectral_coefs[3] - curvature) > 1.0e-10
    @test length(profiles[2].spectral_coefs) == 2

    shared = FastPIC.share_curvature!(deepcopy(profiles), models, spectra, lasers_λs, 2; neighbours = 10, ntasks = 4)
    @test shared[end] == FastPIC.lenslet_laser_mismatch
    for i in 1:(length(profiles) - 1)
        @test length(shared[i].spectral_coefs) == 3
        @test shared[i].spectral_coefs[3] ≈ curvature rtol = 1.0e-9   # median of the neighbours
    end
    # the offset and slope are refitted to the lenslet's own lines with the shared curvature
    for i in 2:(length(profiles) - 1)
        @test shared[i].spectral_coefs ≈ truths[i] rtol = 1.0e-9
    end
    @test FastPIC.laser_residual(shared[1].spectral_coefs, ref, lines[1][1:2], lasers_λs[1:2]) < 0.3
    # nothing to share below order 2
    unchanged = FastPIC.share_curvature!(deepcopy(profiles), models, spectra, lasers_λs, 1)
    @test all(unchanged[i].spectral_coefs == profiles[i].spectral_coefs for i in 1:(length(profiles) - 1))

    @testset "spectral_refinement keeps the fixed coefficients" begin
        t = truths[5]
        λ = FastPIC.get_wavelength(t, ref, 1:41)
        knots = range(8.0e-7, 1.45e-6; length = 160)
        template = 1 .+ 0.5 .* sin.(range(0, 14; length = 160))
        lamp = WeightedArray(3 .* FastPIC.lamp_model(λ, template, knots), fill(1.0e4, 41))
        laser = spectrum(lines[5])
        refined = FastPIC.spectral_refinement(t[1:2] .+ [1.0e-10, 0.0], lamp, template, knots, ref, lasers_λs, fill(2.0, 3), laser; fixed = t[3:3])
        @test length(refined) == 3
        @test refined[3] == curvature
        @test refined ≈ t rtol = 1.0e-6
    end

    @testset "fit_offset_slope fits the lines with the curvature fixed" begin
        t = truths[7]
        @test FastPIC.fit_offset_slope(models[7], spectra[7], ref, lasers_λs, t[3:3]) ≈ t rtol = 1.0e-9
        # lenslet 2 lost line 2: the two remaining lines still give the solution
        @test FastPIC.fit_offset_slope(models[2], spectra[2], ref, lasers_λs, [curvature]) ≈ truths[2] rtol = 1.0e-9
        # no fixed coefficient: a straight line through the lines
        straight = [1.12e-6, 2.2e-7]
        straight_lines = crossing.(Ref(straight), lasers_λs)
        @test FastPIC.fit_offset_slope(FastPIC.LaserModel(straight_lines, fill(2.0, 3)), spectrum(straight_lines), ref, lasers_λs, Float64[]) ≈ straight rtol = 1.0e-9
    end

    @test FastPICParams().shared_curvature_neighbours == 50
    @test !FastPICParams().lamp_wavelength_refinement
end
