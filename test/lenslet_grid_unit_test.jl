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

    @testset "fit_lenslet_grid recovers a known grid" begin
        grid, x = FastPIC.fit_lenslet_grid(centers; offset = [1026.0, 1022.0], scale = 15.5, θ = 0.85, halflensequence = (1, 5, 15, 25, 50))
        @test x[1:3] ≈ truth[1:3] atol = 1.0e-3
        @test rem2pi(x[4] - truth[4], RoundNearest) ≈ 0 atol = 1.0e-5
    end
end
