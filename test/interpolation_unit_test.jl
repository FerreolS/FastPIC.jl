@testset "Unit: interpolation" begin
    using WeightedData
    import WeightedData: WeightedArray
    knots = range(9.5e-7, 1.65e-6; length = 85)
    values = [sin(k / 7) + 2 for k in 1:85]
    sparse_reference(λ) = FastPIC.build_sparse_interpolation_integration_matrix(knots, FastPIC.get_lower_uppersamples(λ)...) * values

    @testset "integrate_interpolated! matches the sparse integration matrix" begin
        for λ in (
                collect(range(1.0e-6, 1.6e-6; length = 41)),       # inside the grid
                collect(range(9.0e-7, 1.7e-6; length = 41)),       # overlapping both grid edges
                1.0e-6 .+ 1.4e-8 .* (0:40) .+ 2.0e-11 .* (0:40) .^ 2, # non-uniform bins
            )
            out = FastPIC.integrate_interpolated!(zeros(length(λ)), knots, λ, values)
            @test out ≈ sparse_reference(λ) rtol = 1.0e-12
            @test FastPIC.lamp_model(λ, values, knots) ≈ out
        end
    end

    @testset "integrate_interpolated! rejects invalid bins" begin
        @test_throws ArgumentError FastPIC.integrate_interpolated!(zeros(41), knots, reverse(collect(range(1.0e-6, 1.6e-6; length = 41))), values)
        @test_throws ArgumentError FastPIC.integrate_interpolated!(zeros(41), knots, collect(range(-1.0e-4, 1.0e-4; length = 41)), values)
    end

    @testset "accumulate_normal_equations! matches the sparse products" begin
        λ = 1.0e-6 .+ 1.4e-8 .* (0:40) .+ 2.0e-11 .* (0:40) .^ 2
        value = cos.(1:41) .+ 2
        precision = [isodd(k) ? 2.0 : 0.5 for k in 1:41]
        M = FastPIC.build_sparse_interpolation_integration_matrix(knots, FastPIC.get_lower_uppersamples(λ)...)
        A = fill(0.1, 85, 85)
        b = fill(0.2, 85)
        FastPIC.accumulate_normal_equations!(A, b, knots, λ, value, precision)
        @test A ≈ 0.1 .+ Array(M' * (precision .* M)) rtol = 1.0e-12
        @test b ≈ 0.2 .+ M' * (precision .* value) rtol = 1.0e-12
    end

    @testset "estimate_template matches the sparse-matrix algorithm" begin
        bbox(i) = CartesianIndices(((100 + 10i):(104 + 10i), 2:42))
        coefs(i) = [1.25e-6 + 2.0e-9 * i, 3.0e-7, 1.0e-8]
        profiles = Union{FastPIC.Profile, FastPIC.LensletError}[FastPIC.Profile(Float64, bbox(i), 21.0, [2.5], [102.0 + 10i], coefs(i)) for i in 1:6]
        profiles[4] = FastPIC.lenslet_invalid_data
        spectra = Union{WeightedArray{Float64, 1}, FastPIC.LensletError}[WeightedArray(1.5 .+ sin.((1:41) ./ (3 + i)), fill(1.0 + i, 41)) for i in 1:6]
        λs = Union{Nothing, Vector{Float64}}[collect(FastPIC.get_wavelength(p)) for p in profiles if FastPIC.is_profile(p)]
        λgrid = FastPIC.build_λrange(λs; superres = 2)
        template, transmission = FastPIC.estimate_template(profiles, λgrid, spectra; regul = 0.1, zero_boundary_regul = 10)

        # reference: the sparse-matrix implementation
        nλ = length(λgrid)
        diagA = fill(0.2, nλ)
        diagA[[1, nλ]] .= 0.1 + 10^2
        A = Array(FastPIC.BandedMatrix((0 => diagA, 1 => fill(-0.1, nλ - 1), -1 => fill(-0.1, nλ - 1)), (nλ, nλ)))
        b = zeros(nλ)
        valid = findall(FastPIC.is_profile, profiles)
        MI = Dict(i => FastPIC.build_sparse_interpolation_integration_matrix(λgrid, profiles[i]) for i in valid)
        for i in valid
            (; value, precision) = spectra[i]
            b .+= MI[i]' * (precision .* value)
            A .+= Array(MI[i]' * (precision .* MI[i]))
        end
        reference = A \ b
        t = ones(6)
        for i in valid
            m = MI[i] * reference
            t[i] = (m .* spectra[i].precision)' * spectra[i].value / ((m .* spectra[i].precision)' * m)
        end
        med = FastPIC.median(t[valid])
        @test template ≈ reference .* med rtol = 1.0e-10
        @test transmission ≈ t ./ med rtol = 1.0e-10
    end

    @testset "integrate_interpolated! does not allocate" begin
        λ = collect(range(1.0e-6, 1.6e-6; length = 41))
        out = zeros(41)
        FastPIC.integrate_interpolated!(out, knots, λ, values)
        @test (@allocated FastPIC.integrate_interpolated!(out, knots, λ, values)) == 0
    end
end
