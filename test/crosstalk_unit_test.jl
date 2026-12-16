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
end
