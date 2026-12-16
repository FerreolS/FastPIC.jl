@testset "Unit: interpolation" begin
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

    @testset "integrate_interpolated! does not allocate" begin
        λ = collect(range(1.0e-6, 1.6e-6; length = 41))
        out = zeros(41)
        FastPIC.integrate_interpolated!(out, knots, λ, values)
        @test (@allocated FastPIC.integrate_interpolated!(out, knots, λ, values)) == 0
    end
end
