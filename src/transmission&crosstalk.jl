function build_crosstalk_operator(profiles::AbstractVector{<:Profile})
    Np = length(profiles)
    Nl = length(get_wavelength(profiles[1]))
    sizein = (Np, Nl)
    Ctlk = build_crosstalk_matrix(profiles)
    Xtlk = LinOpSparse(Ctlk, sizein, sizein)
    return Xtlk
end


function get_neighbor_lenslets(lmap, bbox)
    detector = CartesianIndices((1:2048, 1:2048))
    lbox = grow_bbox(bbox, 2, 0, detector)
    return unique(view(lmap, lbox)[[1, end], :])
end

get_neighbor_lenslets(lmap, (; bbox)::Profile) = get_neighbor_lenslets(lmap, bbox)

function build_crosstalk_matrix(profiles::AbstractVector{<:Profile{T}}) where {T}
    lmap = get_lensletmap(profiles)
    I = Vector{Int}()
    J = Vector{Int}()
    V = Vector{T}()
    nprofiles = length(profiles)
    nelements = nprofiles * length(axes(profiles[1].bbox, 2))
    sizehint!(I, nelements * 2)
    sizehint!(J, nelements * 2)
    sizehint!(V, nelements * 2)
    for (idx, profile) in enumerate(profiles)
        if !is_profile(profile)
            continue
        end
        bbox = profile.bbox
        _bbox_ranges = bbox_ranges(bbox)
        ymin = first(_bbox_ranges[2])
        neighbors = get_neighbor_lenslets(lmap, bbox)
        for neighbor in neighbors
            # 0: no lenslet; > nprofiles: overlap sentinel from get_lensletmap
            (neighbor == 0 || neighbor == idx || neighbor > nprofiles) && continue
            neighbor_profile = profiles[neighbor]
            neighbor_ranges = bbox_ranges(neighbor_profile.bbox)
            sharedy = _bbox_ranges[2] ∩ neighbor_ranges[2]
            nrange = (first(sharedy) - ymin + 1):(last(sharedy) - ymin + 1)
            sharedbbx = CartesianIndices((_bbox_ranges[1], sharedy))
            neighbor_ymin = first(neighbor_ranges[2])
            nbr_range = (first(sharedy) - neighbor_ymin + 1):(last(sharedy) - neighbor_ymin + 1)
            values = sum(neighbor_profile(sharedbbx) .* profile(sharedbbx); dims = 1)[:]
            append!(I, (nrange .- 1) .* nprofiles .+ idx)
            append!(J, (nbr_range .- 1) .* nprofiles .+ neighbor)
            append!(V, values)
        end
    end
    return sparse(I, J, V, nelements, nelements) .+ sparse(LinearAlgebra.I, nelements, nelements)
end


function build_crosstalk_model(
        profiles::AbstractVector{<:Union{Profile, LensletError}},
        template,
        λ,
        transmission = nothing;
        crosstalk_width = 6,
        ntasks = 4 * Threads.nthreads()
    )
    T = eltype(Base.typesplit(eltype(profiles), LensletError))

    T == Union{} && throw(ArgumentError("Profiles contains only LensletError"))
    detector = CartesianIndices((1:2048, 1:2048))

    models = build_spectra_models(profiles, template, λ, transmission; ntasks = ntasks)

    Xtalk_model = zeros(T, size(detector))
    Xtalk_model_indices = LinearIndices(Xtalk_model)

    Xtalk_model_view = unsafe_wrap(AtomicMemory{T}, pointer(Xtalk_model), length(Xtalk_model); own = false)

    tforeach(profiles, models; ntasks = ntasks) do profile, model

        if is_profile(profile)
            bbox = profile.bbox
            bboxL = grow_bbox(bbox, crosstalk_width, 0, detector)

            A = OffsetArray(zeros(T, size(bboxL)), bbox_ranges(bboxL)...)
            OffsetArrays.no_offset_view(view(A, bboxL)) .= profile(bboxL) .* reshape(model, 1, :)
            view(A, bbox) .= zero(T)
            @inbounds for (k, idx) in enumerate(view(Xtalk_model_indices, bboxL))
                Atomix.@atomic   Xtalk_model_view[idx] += A[k]
            end
        end
    end
    return Xtalk_model
end

function diagAtA_estimation(A::LinOp, K::Int = 10)
    # Estimate the diagonal of A'A using Girard's method
    spA = LinOps.inputspace(A)
    diag_estimate = zeros(spA)
    for _ in 1:K
        z = rand((-1, 1), spA)
        diag_estimate .+= (A' * A * z) .* z
    end
    return diag_estimate ./ K
end


function build_spectra_models(
        profiles::AbstractVector{<:Union{Profile, LensletError}},
        template,
        λ,
        transmission = nothing;
        ntasks = 4 * Threads.nthreads()
    )

    models = Vector{Union{Nothing, Vector{Float64}}}(undef, length(profiles))
    fill!(models, nothing)
    if transmission === nothing
        tforeach(findall(is_profile, profiles); ntasks = ntasks) do i
            MI = build_sparse_interpolation_integration_matrix(λ, profiles[i])
            models[i] = (MI * template)
        end
    else
        tforeach(findall(is_profile, profiles); ntasks = ntasks) do i
            MI = build_sparse_interpolation_integration_matrix(λ, profiles[i])
            models[i] = (MI * template) .* transmission[i]
        end
    end

    return models
end


function estimate_transmission(
        profiles::Vector{<:Profile},
        lamp_spectra::Vector{<:WeightedVector{T}},
        lamp_template,
        templateλ;
        threshold = 0.02,
        ntasks = 4 * Threads.nthreads()
    ) where {T}
    modeled_spectra = build_spectra_models(profiles, lamp_template, templateλ)
    transmission = tmap(WeightedVector{T}, lamp_spectra, modeled_spectra; ntasks = ntasks) do lamp_spec, model_spec
        t = lamp_spec ./ model_spec
        med = median(model_spec)
        t[model_spec .< threshold * med] .= WeightedValue{T}(0, 0)
        t[lamp_spec.value .> (3 * maximum(model_spec))] .= WeightedValue{T}(0, 0)
        return t
    end
    return transmission
end


function build_detector_model(profiles, modeled_spectra; extra_width = 2, T = Float64)
    detectorbbox = CartesianIndices((1:2048, 1:2048))
    model = zeros(T, 2048, 2048)
    model_indices = LinearIndices(model)
    model_view = unsafe_wrap(AtomicMemory{T}, pointer(model), length(model); own = false)
    for (i, profile) in enumerate(profiles)
        if !is_profile(profile)
            continue
        end
        lbox = grow_bbox(profile.bbox, extra_width, 0, detectorbbox)
        if modeled_spectra isa AbstractVector
            prfl = profile(lbox) .* reshape(modeled_spectra[i], 1, :) #.* reshape(transmission[i, :].value, 1, :)
        else
            prfl = profile(lbox) .* reshape(modeled_spectra[i, :], 1, :) #.* reshape(transmission[i, :].value, 1, :)
        end
        bbox_indices = view(model_indices, lbox)
        @inbounds for (k, idx) in enumerate(bbox_indices)
            Atomix.@atomic model_view[idx] += prfl[k]
        end
    end

    return model
end
