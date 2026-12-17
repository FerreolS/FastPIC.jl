"""
    TemplateWarp(order, blue_edge, red_edge, blue_shift, red_shift)

Smooth field-dependent shifts of the two band edges of the lamp, between the common
lamp template and each lenslet. The lamp has no spectral feature of its own: its
wavelength information is in the edges of the band, set by filters whose transmission
depends on the position in the field, while the laser lines do not move.

`blue_edge` and `red_edge` are the wavelengths (in meters) of the band edges of the
template (see [`band_edges`](@ref)); `blue_shift` and `red_shift` are the coefficients of
polynomials of total degree `order` in the lenslet position `(x, y)` on the detector (see
[`warp_basis`](@ref)), giving how far (in meters) each edge of the lamp seen by the lenslet
lies from the template's. In between and beyond, the shift is linear in λ: the lenslet
sees the template at the wavelengths

    λ + δb + (δr - δb) (λ - blue_edge) / (red_edge - blue_edge)

The shifts act on the lamp model only, never on the wavelength solutions. Without them,
the lamp pulls the solutions away from the lasers by up to about 0.5 pixel in some
regions. See [`estimate_template_warp`](@ref).
"""
struct TemplateWarp
    order::Int
    blue_edge::Float64
    red_edge::Float64
    blue_shift::Vector{Float64}
    red_shift::Vector{Float64}
end

"""
    warp_basis(position, order)

Monomials `X^i * Y^j` (`i + j ≤ order`) of the detector position `position = (x, y)`,
with `X = (x - 1024) / 1024` and `Y = (y - 1024) / 1024`.
"""
function warp_basis((x, y), order)
    X = (x - 1024) / 1024
    Y = (y - 1024) / 1024
    return [X^i * Y^j for i in 0:order for j in 0:(order - i)]
end

warp_nterms(order) = (order + 1) * (order + 2) ÷ 2

"""
    LensletWarp(blue_edge, red_edge, blue_shift, red_shift)

The [`TemplateWarp`](@ref) at one lenslet: `w(λ)` gives the template wavelengths seen by
the lenslet pixels of wavelengths `λ`, the band edges of the template being shifted by
`blue_shift` and `red_shift` (in meters).
"""
struct LensletWarp
    blue_edge::Float64
    red_edge::Float64
    blue_shift::Float64
    red_shift::Float64
end

(w::LensletWarp)(λ) = λ .+ w.blue_shift .+ (w.red_shift - w.blue_shift) .* (λ .- w.blue_edge) ./ (w.red_edge - w.blue_edge)

"""
    edge_shifts(warp::TemplateWarp, position)

Shifts (in meters) of the blue and red band edges of the lamp at the detector `position`.
"""
function edge_shifts(warp::TemplateWarp, position)
    basis = warp_basis(position, warp.order)
    return dot(basis, warp.blue_shift), dot(basis, warp.red_shift)
end

"""
    lenslet_warp(warp, profile)

The [`LensletWarp`](@ref) of `profile` (at its `position`); the identity when `warp` is
`nothing`.
"""
lenslet_warp(::Nothing, profile) = LensletWarp(0.0, 1.0, 0.0, 0.0)
lenslet_warp(warp::TemplateWarp, profile) = LensletWarp(warp.blue_edge, warp.red_edge, edge_shifts(warp, profile.position)...)

"""
    band_edges(template, template_wavelength)

Wavelengths of the blue and red edges of the band of `template`: its first and last
crossings of half its maximum (linearly interpolated).
"""
function band_edges(template, template_wavelength)
    half = maximum(template) / 2
    i = findfirst(≥(half), template)
    j = findlast(≥(half), template)
    crossing(a, b) = template_wavelength[a] + (half - template[a]) / (template[b] - template[a]) * (template_wavelength[b] - template_wavelength[a])
    blue = i > firstindex(template) ? crossing(i - 1, i) : first(template_wavelength)
    red = j < lastindex(template) ? crossing(j, j + 1) : last(template_wavelength)
    return blue, red
end

# unit of the per-lenslet fit of the edge shifts: nm
const WARP_SHIFT_UNIT = 1.0e-9

"""
    fit_lenslet_warp(spectrum, wavelength, template, template_wavelength, edges)

Shifts (in meters) of the blue and red band edges `edges` of the template that best fit
the lamp `spectrum` of a lenslet of wavelengths `wavelength` (see [`TemplateWarp`](@ref)).
`(NaN, NaN)` when the fit fails.
"""
function fit_lenslet_warp(spectrum, wavelength, template, template_wavelength, (blue, red))
    loss(x) = loglikelihood(
        ScaledL2Loss(), spectrum,
        lamp_model(LensletWarp(blue, red, WARP_SHIFT_UNIT * x[1], WARP_SHIFT_UNIT * x[2])(wavelength), template, template_wavelength)
    )
    x = [0.0, 0.0]
    try
        Newuoa.optimize!(loss, x, 1, 1.0e-4; check = false, maxeval = 2000, verbose = 0)
    catch e
        @debug "Template warp fit failed: $e"
        return (NaN, NaN)
    end
    return (WARP_SHIFT_UNIT * x[1], WARP_SHIFT_UNIT * x[2])
end

"""
    fit_warp_polynomial(B, values; clip = 4, niter = 5)

Coefficients of the least-squares fit `B * c ≈ values` over the finite `values`, with
`niter` rounds of rejection of the residuals larger than `clip` robust standard
deviations.
"""
function fit_warp_polynomial(B, values; clip = 4, niter = 5)
    good = isfinite.(values)
    c = zeros(size(B, 2))
    for _ in 1:niter
        c = B[good, :] \ values[good]
        residual = values .- B * c
        σ = 1.4826 * median(abs.(residual[good]))
        σ > 0 || break
        good = isfinite.(values) .& (abs.(residual) .<= clip * σ)
    end
    return c
end

"""
    estimate_template_warp(profiles, spectra, template, template_wavelength; order = 5, ntasks)

Estimate the [`TemplateWarp`](@ref) of polynomial `order` from the lamp `spectra` and
the wavelength solutions of `profiles`, which must be set by the laser lines alone (as
after [`laser_calibration!`](@ref)): the lamp must not have pulled them already.

The band edges are those of `template` (see [`band_edges`](@ref)). The shifts of the two
edges fitting best each lamp spectrum (see [`fit_lenslet_warp`](@ref)) are fitted by
polynomials of the lenslet position, robustly (outliers clipped at 4σ). Their means over
the lenslets are zero: the template stays in the mean frame of the lasers. The order is lowered until there are at least 20 lenslets per coefficient;
`nothing` (no warp) when there are too few lenslets even for order 1.
"""
function estimate_template_warp(
        profiles::AbstractVector{<:Union{Profile, LensletError}},
        spectra,
        template,
        template_wavelength;
        order = 5,
        ntasks = 4 * Threads.nthreads()
    )
    lenslets = [i for i in eachindex(profiles, spectra) if is_profile(profiles[i]) && is_calibrated(profiles[i]) && !(spectra[i] isa LensletError)]
    while order ≥ 1 && length(lenslets) < 20 * warp_nterms(order)
        order -= 1
    end
    order ≥ 1 || return nothing
    edges = band_edges(template, template_wavelength)
    fits = tmap(lenslets; ntasks = ntasks) do i
        fit_lenslet_warp(spectra[i], get_wavelength(profiles[i]), template, template_wavelength, edges)
    end
    B = reduce(vcat, [warp_basis(profiles[i].position, order)' for i in lenslets])
    coefs = map((first, last)) do component
        c = fit_warp_polynomial(B, component.(fits))
        c[1] -= mean(B * c) # B[:, 1] == 1: zero mean over the lenslets
        c
    end
    return TemplateWarp(order, edges..., coefs...)
end
