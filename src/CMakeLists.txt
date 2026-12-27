#=========================================================================================
# AthenaXXX astrophysical plasma code
# Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
# Licensed under the 3-clause BSD License (the "LICENSE")
#=========================================================================================

# list of files to be compiled into executable name
add_executable(
    athena
        main.cpp
        globals.cpp
        parameter_input.cpp

        bvals/bvals.cpp
        bvals/buffs_cc.cpp
        bvals/buffs_fc.cpp
        bvals/bvals_cc.cpp
        bvals/bvals_dep.cpp
        bvals/bvals_dep_general.cpp
        bvals/bvals_fc.cpp
        bvals/bvals_part.cpp
        bvals/bvals_tasks.cpp
        bvals/flux_correct_cc.cpp
        bvals/flux_correct_fc.cpp
        bvals/prolongation.cpp
        bvals/prolong_prims.cpp
        bvals/physics/hydro_bcs.cpp
        bvals/physics/bfield_bcs.cpp
        bvals/physics/radiation_bcs.cpp
        bvals/physics/z4c_bcs.cpp

        coordinates/adm.cpp
        coordinates/coordinates.cpp
        coordinates/excision.cpp

        cyclic_zoom/cyclic_zoom.cpp
        cyclic_zoom/zoom_criteria.cpp
        cyclic_zoom/zoom_data.cpp
        cyclic_zoom/zoom_datablock.cpp
        cyclic_zoom/zoom_fluxes.cpp
        cyclic_zoom/zoom_loadbalance.cpp
        cyclic_zoom/zoom_mesh.cpp
        cyclic_zoom/zoom_refinement.cpp
        cyclic_zoom/zoom_region.cpp
        cyclic_zoom/zoom_restart.cpp
        cyclic_zoom/zoom_srcterms.cpp

        diffusion/ambipolar.cpp
        diffusion/conduction.cpp
        diffusion/resistivity.cpp
        diffusion/sts_rkl2.cpp
        diffusion/viscosity.cpp

        driver/driver.cpp

        gravity/sparse_mg.cpp
        gravity/composite.cpp
        gravity/mesh_geometry.cpp
        gravity/gpu_irregular.cpp
        gravity/geometric_mg.cpp
        gravity/vacuum_mesh.cpp
        gravity/vacuum_boundary.cpp
        gravity/self_gravity.cpp
        gravity/restart.cpp
        gravity/slab_boundary.cpp
        pgen/tests/self_gravity_wave.cpp
        pgen/dust_amr/dust_freefall.cpp
        pgen/dust_amr/dust_jeans.cpp
        pgen/dust_amr/dust_sg_shwave.cpp
        pgen/dust_amr/dust_gas_shwave.cpp
        pgen/dust_amr/dust_setup.cpp
        pgen/dust_amr/dust_refine_from.cpp
        pgen/dust_amr/dust_clouds_from.cpp
        pgen/dust_amr/dust_snapshots.cpp
        pgen/dust_amr/dust_si_unstrat.cpp
        pgen/dust_amr/dust_si_strat.cpp
        pgen/dust_amr/dust_damping_amr.cpp
        pgen/dust_amr/dusty_wave_amr.cpp

        dust/dust.cpp
        dust/dust_newdt.cpp
        dust/dust_dtdiag.cpp
        dust/dust_pm.cpp
        dust/dust_push.cpp
        dust/dust_solver.cpp
        dust/dust_cloud.cpp
        dust/dust_cloud_device.cpp
        dust/dust_resample.cpp
        dust/dust_resample_device.cpp
        dust/dust_leaf.cpp
        dust/dust_cloud3d.cpp
        dust/dust_imex3d.cpp
        dust/dust_center.cpp
        dust/dust_imex3d_dc.cpp
        dust/dust_gravity.cpp
        dust/dust_gravity_points.cpp
        dust/dust_halo.cpp
        dust/dust_split_velocity.cpp
        dust/dust_amr.cpp
        dust/dust_restart.cpp
        dust/dust_science.cpp
        dust/dust_species.cpp
        dust/dust_tasks.cpp

        dyn_grmhd/dyn_grmhd.cpp
        dyn_grmhd/dyn_grmhd_fluxes.cpp
        dyn_grmhd/dyn_grmhd_fofc.cpp

        eos/eos.cpp
        eos/ideal_hyd.cpp
        eos/ideal_mhd.cpp
        eos/isothermal_hyd.cpp
        eos/isothermal_mhd.cpp
        eos/ideal_srhyd.cpp
        eos/ideal_grhyd.cpp
        eos/ideal_srmhd.cpp
        eos/ideal_grmhd.cpp
        eos/noop_dyngrmhd.cpp
        eos/primitive-solver/eos_compose.cpp
        eos/primitive-solver/eos_hybrid.cpp
        eos/primitive-solver/piecewise_polytrope.cpp
        eos/primitive-solver/unit_system.cpp

        geodesic-grid/geodesic_grid.cpp
        geodesic-grid/spherical_grid.cpp
        geodesic-grid/gauss_legendre.cpp

        gravity/gravity.cpp
        gravity/mg_gravity.cpp

        hydro/hydro.cpp
        hydro/hydro_fluxes.cpp
        hydro/hydro_fofc.cpp
        hydro/hydro_newdt.cpp
        hydro/hydro_sts.cpp
        hydro/hydro_tasks.cpp
        hydro/hydro_update.cpp

        ion-neutral/ion-neutral.cpp
        ion-neutral/ion-neutral_tasks.cpp

        mesh/build_tree.cpp
        mesh/load_balance.cpp
        mesh/mesh.cpp
        mesh/meshblock.cpp
        mesh/meshblock_pack.cpp
        mesh/meshblock_tree.cpp
        mesh/mesh_refinement.cpp
        mesh/refinement_criteria.cpp

        multigrid/multigrid.cpp
        multigrid/multigrid_bvals.cpp
        multigrid/multigrid_driver.cpp
        multigrid/multigrid_tasks.cpp

        mhd/mhd.cpp
        mhd/mhd_corner_e.cpp
        mhd/mhd_ct.cpp
        mhd/mhd_fluxes.cpp
        mhd/mhd_fofc.cpp
        mhd/mhd_newdt.cpp
        mhd/mhd_sts.cpp
        mhd/mhd_tasks.cpp
        mhd/mhd_update.cpp

        outputs/io_wrapper.cpp
        outputs/outputs.cpp
        outputs/basetype_output.cpp
        outputs/cartgrid.cpp
        outputs/derived_variables.cpp
        outputs/binary.cpp
        outputs/pbin.cpp
        outputs/phst.cpp
        outputs/eventlog.cpp
        outputs/formatted_table.cpp
        outputs/history.cpp
        outputs/restart.cpp
        outputs/spherical_surface.cpp
        outputs/coarsened_binary.cpp
        outputs/track_prtcl.cpp
        outputs/vtk_mesh.cpp
        outputs/vtk_prtcl.cpp

        particles/particles.cpp
        particles/particles_pushers.cpp
        particles/particles_tasks.cpp
        outputs/pdf.cpp

        pgen/pgen.cpp
        pgen/tests/advection.cpp
        pgen/tests/cpaw.cpp
        pgen/tests/cshock.cpp
        pgen/tests/divb_amr.cpp
        pgen/tests/diffusion.cpp
        pgen/tests/dust_damping.cpp
        pgen/tests/dust_nsh.cpp
        pgen/tests/dusty_wave.cpp
        pgen/tests/gr_bondi.cpp
        pgen/tests/gr_monopole.cpp
        pgen/tests/linear_wave.cpp
        pgen/tests/lw_implode.cpp
        pgen/tests/orszag_tang.cpp
        pgen/tests/mri3d.cpp
        pgen/tests/oblique_shock.cpp
        pgen/tests/iso_collision.cpp
        pgen/tests/shock_tube.cpp
        pgen/tests/shwave.cpp
        pgen/tests/simple_wave.cpp
        pgen/tests/streaming_linear.cpp
        pgen/tests/streaming_linear_multi.cpp
        pgen/tests/rad_beam.cpp
        pgen/tests/rad_linear_wave.cpp
        pgen/tests/z4c_boosted_puncture.cpp
        pgen/tests/z4c_linear_wave.cpp
        pgen/tests/jeans_wave.cpp
        pgen/tests/binary_gravity.cpp
        pgen/tests/be_collapse.cpp

        pgen/unit_tests/eos_compose.cpp
        pgen/unit_tests/gauss_legendre.cpp
        pgen/unit_tests/prolong_amp_unit.cpp
        pgen/unit_tests/dust_refine_tags.cpp
        pgen/unit_tests/particle_counts.cpp
        pgen/unit_tests/sg_coarse_grid.cpp
        pgen/unit_tests/sg_geometry.cpp
        pgen/unit_tests/sg_phase_update.cpp
        pgen/unit_tests/sg_slab_window.cpp
        pgen/unit_tests/sg_solver_scaling.cpp

        radiation/radiation.cpp
        radiation/radiation_fluxes.cpp
        radiation/radiation_newdt.cpp
        radiation/radiation_source.cpp
        radiation/radiation_tasks.cpp
        radiation/radiation_tetrad.cpp
        radiation/radiation_update.cpp

        shearing_box/orbital_advection.cpp
        shearing_box/orbital_advection_cc.cpp
        shearing_box/orbital_advection_fc.cpp
        shearing_box/orbital_advection_tasks.cpp
        shearing_box/shearing_box.cpp
        shearing_box/shearing_box_cc.cpp
        shearing_box/shearing_box_fc.cpp
        shearing_box/shearing_box_flux.cpp
        shearing_box/shearing_box_pull.cpp
        shearing_box/shearing_box_plan.cpp
        shearing_box/shearing_box_srcterms.cpp
        shearing_box/shearing_box_tasks.cpp

        srcterms/srcterms.cpp
        srcterms/srcterms_newdt.cpp
        srcterms/turb_driver.cpp

        tasklist/numerical_relativity.cpp

        units/units.cpp
        utils/change_rundir.cpp
        utils/derived_vars.cpp
        utils/show_config.cpp
        utils/lagrange_interpolator.cpp
        utils/tov/tov.cpp
        utils/tr_table.cpp
        utils/cart_grid.cpp
        utils/watchdog.cpp
        utils/spherical_surface.cpp


        z4c/compact_object_tracker.cpp
        z4c/fastflow.cpp
	    z4c/horizon_dump.cpp
        z4c/tmunu.cpp
        z4c/z4c.cpp
        z4c/z4c_adm.cpp
        z4c/z4c_calcrhs.cpp
        z4c/z4c_newdt.cpp
        z4c/z4c_tasks.cpp
        z4c/z4c_update.cpp
        z4c/z4c_gauge.cpp
        z4c/z4c_Sbc.cpp
        z4c/z4c_calculate_weyl_scalars.cpp
        z4c/z4c_wave_extr.cpp
        z4c/z4c_amr.cpp
        z4c/cce/cce.cpp
        z4c/driftcontrol/driftcontrol.cpp
)

# (hidden key <gravity>/test_gpu_assembly) the irregular self-gravity rows on the device: compiled
# without floating-point contraction; the code calls fma where the host compiler contracts
set(gravity_irregular_options -ffp-contract=off)
if (Kokkos_ENABLE_CUDA)
  list(APPEND gravity_irregular_options --fmad=false)
endif()
set_source_files_properties(gravity/gpu_irregular.cpp PROPERTIES
                            COMPILE_OPTIONS "${gravity_irregular_options}")

# custom problem generator to be included in compile
# specify on command line using '-D PROBLEM=file' where 'file' is name of file in
# pgen/ directory (not including .cpp extension)

if (NOT ${PROBLEM} STREQUAL "built_in_pgens")
  target_sources(athena
      PRIVATE
          pgen/${PROBLEM}.cpp
  )
endif()

# enable include of header files with /src/ as root of path
target_include_directories(athena PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
