using FastPIC
using Test
using LazyArtifacts

@testset "FastPIC.jl" begin
    include("profile_unit_test.jl")
    include("spectra_extraction_unit_test.jl")
    include("crosstalk_unit_test.jl")
    include("interpolation_unit_test.jl")
    include("laser_unit_test.jl")
    include("lenslet_grid_unit_test.jl")
    include("wavelength_rejection_unit_test.jl")
    include("template_warp_unit_test.jl")
    include("shared_curvature_unit_test.jl")
    include("integration_calibration_test.jl")
end
