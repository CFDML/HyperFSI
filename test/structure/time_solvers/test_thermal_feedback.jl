@testitem "Corrected bond sums and half-step thermal feedback" begin
    H, P = HyperFSI, Peridynamics
    # One unit bond of unit volumes. With two chunks its other endpoint is a halo.
    for mixed in (false, true), chunks in (1, 2)
        mat = BBTMMaterial()
        body = Body(mat, [0. 1.; 0. 0.; 0. 0.], ones(2))
        point_set!(x -> x[1] == 0, body, :left)
        point_set!(x -> x[1] == 1, body, :right)
        props = (; horizon=1.1, rho=1000., epsilon_c=0.1, aph=1e-5, cv=1000.,
                  rft=300., h=25., hσ=5.73e-8, hϵ=0.9, tem∞=300., thick=1.)
        material!(body; props..., E=1e9, kc=1.)
        mixed && material!(body, :right; props..., E=4e9, kc=9.)
        temperature_ic!(body, :all_points, 10.)
        velocity_bc!(t -> 0.01 + t, body, :left, :x)
        vv = Thermomechstep(steps=1)
        dh = P.threads_data_handler(body, vv, chunks)
        tf = [fill(4., length(c.system.bonds)) for c in dh.chunks]
        mf = [fill(9., length(c.system.bonds)) for c in dh.chunks]
        P.init_time_solver!(vv, dh, tf, mf)
        P.initialize!(dh, vv)
        p, q = first(body.point_params), last(body.point_params)
        bc, kp = (p.bc+q.bc)/2, (p.kp+q.kp)/2
        @test vv.Δt_mech ≈ vv.safety_factor * sqrt(2p.rho/(9bc))
        @test vv.Δt_therm ≈ vv.safety_factor * p.rho*p.cv/(4kp)

        dt = 0.5 * vv.Δt_mech
        # Thermal expansion accelerates the unconstrained right point from rest.
        vleft = 0.01 + dt
        vright = 0.5 * dt * 9bc * p.aph * 10 / p.rho
        flux = -4 * 0.5 * p.rft * bc * p.aph * (vright-vleft)
        opts = Job(body,vv).options
        conv, radi = H.find_sec_bcs_points(dh)
        H.thermomechstep_pd!(dh, opts, dt, 1, tf, mf, conv, radi)
        for c in dh.chunks, i in P.each_point_idx(c)
            s = c.storage
            v = c.system.position[1,i] == 0 ? vleft : vright
            @test s.displacement[1,i] ≈ dt*v
            @test s.pflux[1,i] ≈ flux
            @test s.temperature[1,i] ≈ 10 + dt*flux/(p.rho*p.cv) atol=1e-12 rtol=0
        end
    end
end

@testitem "ADR freezes damage until equilibrium and restarts each heat step" setup=[PDFixtures] begin
    H, P = HyperFSI, Peridynamics
    # Free cooling: the initial constrained strain exceeds the threshold, but
    # the relaxed body contracts uniformly and should retain every bond.
    function cool(nchunks, limit)
        body = PDFixtures.square_body(BBTMMaterial(); epsilon_c=1e-4, rft=300.)
        temperature_bc!(t -> -100., body, :all_points)
        vv = Dualstep(steps=2, ADRsteps=limit, ADRerror=1e-8)
        job = Job(body, vv)
        dh = PDFixtures.make_dh(job; nchunks)
        tf, mf = H.modify_tm(dh)
        P.init_time_solver!(vv, dh, tf)
        P.initialize!(dh, vv)
        if limit == 1
            @test_throws ErrorException H.solve_dual_thermomech_struct!(dh, job, tf, mf)
        else
            H.solve_dual_thermomech_struct!(dh, job, tf, mf)
            @test all(c -> all(iszero, c.storage.velocity), dh.chunks)
            @test all(c -> all(iszero, c.storage.velocity_half_old), dh.chunks)
        end
        @test all(c -> all(c.storage.bond_active) && all(iszero, c.storage.damage), dh.chunks)
        return PDFixtures.gather(dh)
    end
    cool(2, 1)
    X, _, U = cool(1, 3000)
    @test U ≈ last(cool(2, 3000)) atol=1e-10
    @test maximum(abs, U[1,:] .+ 0.0012 .* (X[1,:] .- 0.04)) < 1e-8
end
