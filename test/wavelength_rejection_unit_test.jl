@testset "Unit: rejection of unreliable wavelength solutions" begin
    using WeightedData
    import WeightedData: WeightedArray, ScaledL2Loss, loglikelihood

    lasers_λs = [987.72e-9, 1123.71e-9, 1309.37e-9]
    ref = 21.4
    coefs = [1.12e-6, 2.2e-7, 4.0e-9, -1.0e-9]
    λ(p) = FastPIC.get_wavelength(coefs, ref, [p])[1]
    # pixel where the solution reaches λk (bisection)
    function crossing(λk)
        lo, hi = -10.0, 50.0
        for _ in 1:200
            mid = (lo + hi) / 2
            λ(mid) < λk ? (lo = mid) : (hi = mid)
        end
        return (lo + hi) / 2
    end
    exact = crossing.(lasers_λs)

    @testset "laser_residual" begin
        @test FastPIC.laser_residual(coefs, ref, exact, lasers_λs) < 1.0e-9
        # the distance, in pixels, of the worst line (linearised: exact to first order)
        @test FastPIC.laser_residual(coefs, ref, exact .+ [0.0, 0.2, -0.05], lasers_λs) ≈ 0.2 rtol = 1.0e-2
        @test FastPIC.laser_residual(coefs, ref, exact .+ [-0.4, 0.1, 0.0], lasers_λs) ≈ 0.4 rtol = 1.0e-2
        # exact for a linear solution
        linear = [1.12e-6, 2.2e-7]
        @test FastPIC.laser_residual(linear, ref, [ref + 1.5 * FastPIC.WAVELENGTH_PIXEL_SCALE], [1.12e-6 + 1.5 * 2.2e-7 + 2.2e-7 * 0.3 / FastPIC.WAVELENGTH_PIXEL_SCALE]) ≈ 0.3 rtol = 1.0e-9
        # a solution decreasing at a line is rejected whatever the distance
        @test FastPIC.laser_residual(-coefs, ref, exact, -lasers_λs) == Inf
        @test FastPIC.laser_residual([1.12e-6, 0.0], ref, exact, lasers_λs) == Inf
    end

    knots = range(9.0e-7, 1.4e-6; length = 120)
    template = 1 .+ 0.5 .* sin.(range(0, 12; length = 120))
    wavelength = FastPIC.get_wavelength(coefs, ref, 1:41)
    model = FastPIC.lamp_model(wavelength, template, knots)

    @testset "lamp_chi2" begin
        precision = fill(4.0, 41)
        precision[[1, 2, 40]] .= 0
        @test FastPIC.lamp_chi2(WeightedArray(3 .* model, precision), wavelength, template, knots) < 1.0e-20
        noisy = WeightedArray(3 .* model .+ 0.1 .* cos.(1:41), precision)
        @test FastPIC.lamp_chi2(noisy, wavelength, template, knots) ≈ 2 * loglikelihood(ScaledL2Loss(), noisy, model) / 38
        @test FastPIC.lamp_chi2(WeightedArray(model, zeros(41)), wavelength, template, knots) == Inf
        half = [i <= 20 ? 0.0 : 1.0 for i in 1:41] # 21 valid pixels of 41
        @test isfinite(FastPIC.lamp_chi2(WeightedArray(3 .* model, half), wavelength, template, knots))
        half[21] = 0                                # 20 of 41
        @test FastPIC.lamp_chi2(WeightedArray(3 .* model, half), wavelength, template, knots) == Inf
    end

    @testset "reject_lamp_fit_outliers!" begin
        profiles = Any[:a, :b, :c, :d, FastPIC.lenslet_laser_mismatch, :f]
        chi2s = [1.0, 2.0, 3.0, 21.0, NaN, Inf]
        FastPIC.reject_lamp_fit_outliers!(profiles, chi2s, 10)   # median of the evaluated (NaN excluded) 3 → limit 30
        @test profiles == Any[:a, :b, :c, :d, FastPIC.lenslet_laser_mismatch, FastPIC.lenslet_lamp_fit_outlier]
        FastPIC.reject_lamp_fit_outliers!(profiles, chi2s, 6)    # limit 18
        @test profiles[4] == FastPIC.lenslet_lamp_fit_outlier
        kept = Any[:a, :b, :c]
        FastPIC.reject_lamp_fit_outliers!(kept, [1.0, 1.0e6, Inf], Inf)
        @test kept == Any[:a, :b, :c]
        @test FastPIC.reject_lamp_fit_outliers!(Any[:a], [NaN], 10) == Any[:a]
    end

    @testset "estimate_template needs a calibrated lenslet" begin
        spectra = [WeightedArray(ones(41), ones(41)) for _ in 1:2]
        @test_throws ArgumentError FastPIC.estimate_template([FastPIC.lenslet_laser_mismatch, FastPIC.lenslet_lamp_fit_outlier], knots, spectra)
    end

    params = FastPICParams()
    @test params.wavelength_laser_threshold == 0.5
    @test params.wavelength_lamp_chi2_threshold == 15.0
end
