"""
    Dualstep(; kwargs...) for dual_timestep, MPI is yet not introduced.
"""
mutable struct Dualstep <: Peridynamics.AbstractTimeSolver
    end_time::Float64
    n_steps::Int
    Δt::Float64
    safety_factor::Float64
    ADRn_steps::Int
    Λ::Float64
    ADRerror::Float64

    function Dualstep(; time::Real=-1, steps::Int=-1, stepsize::Real=-1, safety_factor::Real=0.7,
                        ADRsteps::Int=-1, d_factor::Real=1.0, ADRerror::Real=1e-5)
        if time < 0 && steps < 0
            msg = "specify either time or number of steps!"
            throw(ArgumentError(msg))
        end
        if !(0 < safety_factor < 1)
            msg = "wrong safety factor specified! condition: 0 < safety_factor < 1"
            throw(ArgumentError(msg))
        end
        if stepsize > 0
            @warn "stepsize specified! Please be sure that the CFD-condition holds!"
        end
        
        if ADRsteps ≤ 0
            msg = "`ADR_steps` should be larger than zero!\n"
            throw(ArgumentError(msg))
        end
        if d_factor ≤ 0
            msg = "`damping_factor` should be larger than zero!\n"
            throw(ArgumentError(msg))
        end     
        new(time, steps, stepsize, safety_factor, ADRsteps, d_factor, ADRerror)
    end
end

function Base.show(io::IO, @nospecialize(vv::Dualstep))
    print(io, typeof(vv))
    fields = Vector{Symbol}()
    for field in fieldnames(typeof(vv))
        value = Peridynamics.getfield(vv, field)
        if value > 0
            push!(fields, field)
        end
    end
    print(io, Peridynamics.msg_fields_in_brackets(vv, Tuple(fields)))
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", @nospecialize(vv::Dualstep))
    if get(io, :compact, false)
        show(io, vv)
    else
        println(io, typeof(vv), ":")
        fields = Vector{Symbol}()
        for field in fieldnames(typeof(vv))
            value = Peridynamics.getfield(vv, field)
            if value > 0
                push!(fields, field)
            end
        end
        print(io, Peridynamics.msg_fields(vv, Tuple(fields)))
    end
    return nothing
end

function Peridynamics.init_time_solver!(vv::Dualstep, dh::Peridynamics.AbstractDataHandler)
    t_factors, _ = modify_tm(dh)
    return Peridynamics.init_time_solver!(vv, dh, t_factors)
end

function Peridynamics.init_time_solver!(vv::Dualstep, dh::Peridynamics.AbstractDataHandler,
                                        t_factors::Vector{Vector{Float64}})
    limit = calc_stable_timestep_th(dh, vv.safety_factor, t_factors)
    isfinite(limit) && limit > 0 || error("invalid thermal stable time step!")
    vv.Δt = vv.Δt < 0 ? limit : min(vv.Δt, limit)
    if vv.end_time < 0
        vv.end_time = vv.n_steps * vv.Δt
    elseif vv.n_steps < 0
        vv.n_steps = steps_to_reach(vv.end_time, vv.Δt)
    elseif vv.n_steps >= 0
        if vv.Δt > vv.end_time / vv.n_steps
            vv.Δt =  vv.end_time / vv.n_steps
        else
            vv.n_steps = steps_to_reach(vv.end_time, vv.Δt)
        end
    end
    Dualstep_check(vv)
    return nothing
end

function Dualstep_check(vv::Dualstep)
    if vv.end_time < 0
        error("`end_time` of Dualstep smaller than zero!\n")
    end
    if vv.n_steps < 0
        error("`n_steps` of Dualstep smaller than zero!\n")
    end
    if vv.Δt < 0
        error("`Δt` of Dualstep smaller than zero!\n")
    end
    if !(0 < vv.safety_factor < 1)
        error("`safety_factor` of Dualstep has invalid value!\n")
    end
    if vv.ADRn_steps < 0
        error("`n_steps` of Dualstep smaller than zero!\n")
    end
    if vv.Λ < 0
        error("`Λ` of Dualstep smaller than zero!\n")
    end
    if !(0 < vv.ADRerror < 1)
        error("`ADRerror` of Dualstep has invalid value!\n")
    end
    return nothing
end

function solve_dual_thermomech_struct!(dh::Peridynamics.AbstractDataHandler, job::Job)
    return solve_dual_thermomech_struct!(dh, job, modify_tm(dh)...)
end

function solve_dual_thermomech_struct!(dh::Peridynamics.AbstractDataHandler, job::Job,
                                       t_factors::Vector{Vector{Float64}}, m_factors::Vector{Vector{Float64}})
    options = job.options
    vv = job.time_solver
    Δt = vv.Δt
    adr = Peridynamics.DynamicRelaxation(steps = vv.ADRn_steps, damping_factor=vv.Λ)
    Peridynamics.init_density_matrix!(dh, adr)
    conv, radi = find_sec_bcs_points(dh)    
    
    if mpi_isroot()
        p = Progress(vv.n_steps; dt=1, desc="TIME INTEGRATION LOOP", color=:normal,
                     barlen=40, enabled=Peridynamics.progress_bars())
    end

    for n in 1:vv.n_steps
        thermomech_dualstep_pd!(dh, options, Δt, n, t_factors, m_factors, conv, radi, vv)
        Peridynamics.mpi_isroot() && next!(p)
    end
    Peridynamics.mpi_isroot() && Peridynamics.finish!(p)
    return dh

end

function thermomech_dualstep_pd!(dh::Peridynamics.AbstractThreadsBodyDataHandler, options::Peridynamics.AbstractJobOptions, Δt::Float64, n::Int,
                        t_factors::Vector{Vector{Float64}}, m_factors::Vector{Vector{Float64}},
                        conv::Vector{Vector{Int}}, radi::Vector{Vector{Int}}, vv::Dualstep; t::Float64=n * Δt,
                        previous_positions=nothing)
    aΔt = 1.0
    cn1s = Vector{Float64}(undef, length(dh.chunks))
    cn2s = similar(cn1s)
    fixed = [Int[] for _ in dh.chunks]

    @threads :static for chunk_id in eachindex(dh.chunks)
        chunk = dh.chunks[chunk_id]
        n == 1 && fill!(chunk.storage.velocity, 0.0)
        Peridynamics.apply_boundary_conditions!(chunk, t)
        second_bcs!(chunk, conv[chunk_id], radi[chunk_id])
    end

    @threads :static for chunk_id in eachindex(dh.chunks)
        Peridynamics.exchange_loc_to_halo!(dh, chunk_id)
        cou_calc_pflux!(dh.chunks[chunk_id], t_factors[chunk_id])
    end

    @threads :static for chunk_id in eachindex(dh.chunks)
        Peridynamics.exchange_halo_to_loc!(dh, chunk_id)
        chunk = dh.chunks[chunk_id]
        update_temperature!(chunk, Δt)
        # Detect prescribed DOFs once. A non-finite BC leaves that component free.
        s = chunk.storage
        copyto!(s.velocity_half_old, s.displacement)
        fill!(s.displacement, NaN)
        fill!(s.velocity_half, NaN)
        Peridynamics.apply_boundary_conditions!(chunk, t)
        for i in eachindex(s.displacement)
            u, v = s.displacement[i], s.velocity_half[i]
            (isfinite(u) || isfinite(v)) && push!(fixed[chunk_id], i)
            if !isfinite(u)
                s.displacement[i] = s.velocity_half_old[i] + (isfinite(v) ? Δt * v : 0.0)
            end
            s.position[i] = chunk.system.position[i] + s.displacement[i]
        end
        fill!(s.velocity_half, 0.0)
        fill!(s.velocity_half_old, 0.0)
    end

    small_steps = 0
    converged = false
    for adrn in 1:vv.ADRn_steps
        @threads :static for chunk_id in eachindex(dh.chunks)
            chunk = dh.chunks[chunk_id]
            adrn == 1 && Peridynamics.exchange_loc_to_halo!(dh, chunk_id, :temperature)
            Peridynamics.exchange_loc_to_halo!(dh, chunk_id, :position)
            new_calc_force_density!(chunk, m_factors[chunk_id], t, aΔt; update_damage=false)
        end
        cn = adrn == 1 ? 0.0 : calc_dualstep_damping(dh.chunks, aΔt, cn1s, cn2s)

        @threads :static for chunk_id in eachindex(dh.chunks)
            chunk = dh.chunks[chunk_id]
            if adrn == 1
                Peridynamics.relaxation_first_step!(chunk, aΔt)
            else
                Peridynamics.relaxation_step!(chunk, aΔt, cn)
            end
            for i in fixed[chunk_id]
                chunk.storage.velocity_half[i] = chunk.storage.velocity_half_old[i] = 0.0
            end
            Peridynamics.update_disp_and_pos!(chunk, aΔt)
        end

        v_error = cal_error(dh.chunks, aΔt)
        small_steps = v_error <= vv.ADRerror ? small_steps + 1 : 0
        if small_steps == 2
            converged = true
            break
        end
        if adrn == vv.ADRn_steps
            isnothing(previous_positions) && error("ADR not converged at thermal step $n after $adrn iterations.")
            @warn "ADR reached its iteration limit without committing damage" time=t iterations=adrn relative_increment=v_error
        end
    end

    @threads :static for chunk_id in eachindex(dh.chunks)
        # Commit fracture only at the converged displacement, once per thermal step.
        chunk = dh.chunks[chunk_id]
        Peridynamics.exchange_loc_to_halo!(dh, chunk_id, :position)
        new_calc_force_density!(chunk, m_factors[chunk_id], t, aΔt; update_damage=converged)
        if isnothing(previous_positions)
            fill!(chunk.storage.velocity, 0.0)
        else
            # StaggeredTM passes the previous physical configuration, not an ADR iterate.
            for (i, point) in enumerate(chunk.system.chunk_handler.loc_points), d in 1:3
                chunk.storage.velocity[d, i] =
                    (chunk.storage.position[d, i] - previous_positions[d, point]) / Δt
            end
        end
        fill!(chunk.storage.velocity_half, 0.0)
        fill!(chunk.storage.velocity_half_old, 0.0)
        Peridynamics.export_results(dh, options, chunk_id, n, t)
    end

    return isnothing(previous_positions) ? nothing : converged
end

function cal_error(chunks, aΔt=1.0)
    du2 = sum(c -> sum(abs2, c.storage.velocity_half), chunks)
    u2 = sum(c -> sum(abs2, c.storage.displacement), chunks)
    iszero(u2) && return iszero(du2) ? 0.0 : Inf
    return aΔt * sqrt(du2 / u2)
end

# Peridynamics 0.4.2 returns a clipped damping coefficient per chunk.
# Sum the raw Rayleigh quotient terms before taking the square root and clipping.
function calc_dualstep_damping(chunks, Δt, cn1s, cn2s)
    @threads :static for k in eachindex(chunks)
        s = chunks[k].storage
        num = den = 0.0
        for i in eachindex(s.displacement)
            u2 = s.displacement[i]^2
            v = s.velocity_half_old[i]
            if !iszero(v)
                num -= u2 * (s.b_int[i] - s.b_int_old[i]) / (Δt * s.density_matrix[i] * v)
            end
            den += u2
        end
        cn1s[k], cn2s[k] = num, den
    end
    total = sum(cn2s)
    cn = iszero(total) ? 0.0 : 2 * sqrt(max(0.0, sum(cn1s) / total))
    return cn > 2.0 ? 1.9 : cn
end

function Peridynamics.req_point_data_fields_timesolver(::Type{Dualstep})
    fields = (:position, :displacement, :velocity, :velocity_half, :velocity_half_old,
            :b_int, :b_int_old, :b_ext, :density_matrix, :temperature, :pflux, :hsource)
    return fields
end

function Peridynamics.req_data_fields_timesolver(::Type{Dualstep})
    return ()
end

function Peridynamics.log_timesolver(options::Peridynamics.AbstractJobOptions, vv::Dualstep)
    msg = "Dualstep TIME SOLVER\n"
    msg *= Peridynamics.msg_qty("number of time steps", vv.n_steps)
    msg *= Peridynamics.msg_qty("time step size", vv.Δt)
    msg *= Peridynamics.msg_qty("time step safety factor", vv.safety_factor)
    msg *= Peridynamics.msg_qty("simulation time", vv.end_time)
    msg *= Peridynamics.msg_qty("maximum steps of ADR", vv.ADRn_steps)
    msg *= Peridynamics.msg_qty("Damping factor of ADR", vv.Λ)
    msg *= Peridynamics.msg_qty("Tolerance of ADR", vv.ADRerror)
    Peridynamics.log_it(options, msg)
    return nothing
end

