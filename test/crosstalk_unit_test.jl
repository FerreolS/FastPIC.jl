@testset "Unit: crosstalk matrix" begin
    # Lenslet A has neighbour B on its right (their edge columns are within 2 px).
    # Lenslet C overlaps B, so the lenslet map holds the overlap sentinel there.
    profile(xs, ys) = FastPIC.Profile(Float64, CartesianIndices((xs, ys)), [2.5], [Float64(first(xs) + 2)])
    A = profile(100:104, 100:140)
    B = profile(106:110, 110:150)
    C = profile(106:110, 130:170)

    @testset "adjacent lenslets" begin
        M = FastPIC.build_crosstalk_matrix([A, B])
        n = 2 * 41
        @test size(M) == (n, n)
        @test all(isone, M[i, i] for i in 1:n)
        offdiag = [M[i, j] for i in 1:n, j in 1:n if i != j && !iszero(M[i, j])]
        @test !isempty(offdiag)
        @test all(x -> isfinite(x) && x > 0, offdiag)
    end

    @testset "overlapping lenslets" begin
        M = FastPIC.build_crosstalk_matrix([A, B, C])
        @test size(M) == (3 * 41, 3 * 41)
        @test all(isfinite, M)
    end

    @testset "detector model accumulates overlapping lenslets" begin
        spectra = [fill(1.0, 41), fill(2.0, 41)]
        model = FastPIC.build_detector_model([A, B], spectra; extra_width = 2)
        expected = zeros(2048, 2048)
        for (p, s) in zip((A, B), spectra)
            lbox = FastPIC.grow_bbox(p.bbox, 2, 0, CartesianIndices((1:2048, 1:2048)))
            view(expected, lbox) .+= p(lbox) .* reshape(s, 1, :)
        end
        @test model ≈ expected
    end

    @testset "crosstalk model is summed in lenslet order" begin
        coefs = [1.12e-6, 2.2e-7, 4.0e-9, -1.0e-9]
        # a row of lenslets 6 px apart: each pixel receives several neighbours
        lenslets = [
            FastPIC.Profile(Float32, CartesianIndices((x:(x + 4), y:(y + 40))), y + 20.3, [2.4], [x + 2.1], coefs)
                for (x, y) in zip(200:6:290, 300 .+ (0:15) .% 3)
        ]
        profiles = Vector{Union{eltype(lenslets), FastPIC.LensletError}}(lenslets)
        profiles[5] = FastPIC.lenslet_laser_mismatch
        knots = range(9.0e-7, 1.4e-6; length = 120)
        template = 1 .+ 0.5 .* sin.(range(0, 12; length = 120))
        transmission = range(0.8, 1.2; length = length(profiles))

        # reference: the contributions added one lenslet after the other
        detector = CartesianIndices((1:2048, 1:2048))
        expected = zeros(Float32, 2048, 2048)
        for (i, p) in enumerate(profiles)
            FastPIC.is_profile(p) || continue
            lbox = FastPIC.grow_bbox(p.bbox, 5, 0, detector)
            A = Float32.(p(lbox) .* reshape(FastPIC.lamp_model(FastPIC.get_wavelength(p), template, knots) .* transmission[i], 1, :))
            A[(first(p.bbox)[1] - first(lbox)[1] + 1):(last(p.bbox)[1] - first(lbox)[1] + 1), :] .= 0
            view(expected, lbox) .+= A
        end
        for ntasks in (1, 3, 16)
            model = FastPIC.build_crosstalk_model(profiles, template, knots, transmission; crosstalk_width = 5, ntasks = ntasks)
            @test model == expected
        end
        @test count(!iszero, expected) > 0

        # a lenslet contributes around its bbox, not inside it
        alone = FastPIC.build_crosstalk_model(lenslets[1:1], template, knots; crosstalk_width = 5)
        @test all(iszero, view(alone, lenslets[1].bbox))
        @test any(!iszero, view(alone, 205, 300:340))
    end
end
