"""
    TemplateWarp(order, center, shift, stretch)

Smooth field-dependent wavelength warp between the common lamp template and the
lenslets. The lamp spectrum of a lenslet whose wavelengths are `λ` is the template
seen at the wavelengths

    λ + shift(x, y) + stretch(x, y) * (λ - center)

where `shift` (in meters) and `stretch` (dimensionless) are polynomials of total degree
`order` in the lenslet position `(x, y)` on the detector (see [`warp_basis`](@ref)),
whose coefficients are the fields `shift` and `stretch`.

The lamp has no spectral feature of its own: its wavelength information is in the
edges of the band, set by filters whose transmission depends on the position in the
field, while the laser lines do not move. Without the warp, the lamp pulls the
wavelength solutions away from the lasers by up to about 0.5 pixel in some regions.
See [`estimate_template_warp`](@ref).
"""
struct TemplateWarp
    order::Int
    center::Float64
    shift::Vector{Float64}
    stretch::Vector{Float64}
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
    LensletWarp(shift, stretch, center)

The [`TemplateWarp`](@ref) at one lenslet: `w(λ) = λ .+ shift .+ stretch .* (λ .- center)`
gives the template wavelengths seen by the lenslet pixels of wavelengths `λ`.
"""
struct LensletWarp
    shift::Float64
    stretch::Float64
    center::Float64
end

(w::LensletWarp)(λ) = λ .+ w.shift .+ w.stretch .* (λ .- w.center)

"""
    lenslet_warp(warp, profile)

The [`LensletWarp`](@ref) of `profile` (at its `position`); the identity when `warp` is
`nothing`.
"""
lenslet_warp(::Nothing, profile) = LensletWarp(0.0, 0.0, 0.0)
function lenslet_warp(warp::TemplateWarp, profile)
    basis = warp_basis(profile.position, warp.order)
    return LensletWarp(dot(basis, warp.shift), dot(basis, warp.stretch), warp.center)
end

# units of the per-lenslet fit: shift in nm, stretch in 1e-3
const WARP_SHIFT_UNIT = 1.0e-9
const WARP_STRETCH_UNIT = 1.0e-3

"""
    fit_lenslet_warp(spectrum, wavelength, template, template_wavelength, center)

Shift (in meters) and stretch of the template wavelengths that best fit the lamp
`spectrum` of a lenslet of wavelengths `wavelength` (see [`TemplateWarp`](@ref)).
`(NaN, NaN)` when the fit fails.
"""
function fit_lenslet_warp(spectrum, wavelength, template, template_wavelength, center)
    loss(x) = loglikelihood(
        ScaledL2Loss(), spectrum,
        lamp_model(LensletWarp(WARP_SHIFT_UNIT * x[1], WARP_STRETCH_UNIT * x[2], center)(wavelength), template, template_wavelength)
    )
    x = [0.0, 0.0]
    try
        Newuoa.optimize!(loss, x, 1, 1.0e-4; check = false, maxeval = 2000, verbose = 0)
    catch e
        @debug "Template warp fit failed: $e"
        return (NaN, NaN)
    end
    return (WARP_SHIFT_UNIT * x[1], WARP_STRETCH_UNIT * x[2])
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

The shift and stretch fitting best each lamp spectrum (see [`fit_lenslet_warp`](@ref))
are fitted by polynomials of the lenslet position, robustly (outliers clipped at 4σ).
Their means over the lenslets are zero: the template stays in the mean frame of the
lasers. The order is lowered until there are at least 20 lenslets per coefficient;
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
    center = (first(template_wavelength) + last(template_wavelength)) / 2
    fits = tmap(lenslets; ntasks = ntasks) do i
        fit_lenslet_warp(spectra[i], get_wavelength(profiles[i]), template, template_wavelength, center)
    end
    B = reduce(vcat, [warp_basis(profiles[i].position, order)' for i in lenslets])
    coefs = map((first, last)) do component
        c = fit_warp_polynomial(B, component.(fits))
        c[1] -= mean(B * c) # B[:, 1] == 1: zero mean over the lenslets
        c
    end
    return TemplateWarp(order, center, coefs...)
end
