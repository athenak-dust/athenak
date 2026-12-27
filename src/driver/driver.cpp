//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file driver.cpp
//  \brief implementation of functions in class Driver

#include <iostream>
#include <iomanip>    // std::setprecision()
#include <limits>
#include <algorithm>
#include <cstdlib>    // exit
#include <string> // string

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/coordinates.hpp"
#include "outputs/outputs.hpp"
#include "hydro/hydro.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "z4c/z4c.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "ion-neutral/ion-neutral.hpp"
#include "radiation/radiation.hpp"
#include "driver.hpp"
#include "dust/dust.hpp"
#include "gravity/self_gravity.hpp"
#include "gravity/restart.hpp"
#include "gravity/gravity.hpp"
#include "utils/utils.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {

[[noreturn]] void DriverFatalError(const char *file, int line, const std::string &msg) {
  std::cout << "### FATAL ERROR in " << file << " at line " << line << std::endl
            << msg << std::endl;
  std::exit(EXIT_FAILURE);
}

// The multigrid potential phi changes only in MGGravityDriver::Solve (every stage of a
// cycle) and is not carried through a regrid: it belongs to the current mesh only if the
// last solve saw this mesh and converged (MGGravityDriver::phi_mesh_seq).  Before the
// first solve of a run it is zero; after a regrid not yet seen by a solve it is indexed
// by the old blocks (wrong blocks, or past its end if this rank now has more blocks).
bool MGPotentialCurrent(Mesh *pm) {
  auto *pmg = pm->pmb_pack->pmggrav;
  return pmg == nullptr || pmg->pmgd->phi_mesh_seq == pm->GetAMRLoadBalanceUpdateSeq();
}

// Solve the multigrid potential again if it is not current, and keep it.  Only after the
// main loop (Driver::Finalize): a solve during the run would change the evolution, since
// the next stage solve starts from phi.  Collective; every rank calls it.
void EnsureMGPotential(Driver *pdrv, Mesh *pm) {
  if (MGPotentialCurrent(pm)) return;
  pm->pmb_pack->pmggrav->pmgd->Solve(pdrv, 0);
}

// Load and write one output.  An output of grav_phi when phi is not current (the initial
// outputs, before the first solve; during the run only after a solve that failed to
// converge, which also stops the run: the stage solves of a cycle come after the previous
// cycle's regrid and before this cycle's outputs) is not written for this frame: no file,
// file_number and last_time advance as usual, one warning per output block.  Every rank
// takes the same branch.  (In-loop outputs write the potential of the last stage's
// density, as upstream; static and zero-step runs get theirs from the solve in
// Driver::Finalize.)
void MakeOutput(BaseTypeOutput *out, Mesh *pm, ParameterInput *pin) {
  if (out->needs_mg_phi && !MGPotentialCurrent(pm)) {
    if (!out->mg_phi_skip_warned && global_variable::my_rank == 0) {
      std::cout << "### WARNING: <" << out->out_params.block_name << "> (grav_phi): the "
                << "multigrid potential has not been solved for this mesh yet (or its "
                << "last solve failed to converge); the frame "
                << out->out_params.file_number << " at time " << pm->time << " (cycle "
                << pm->ncycle << ") is not written.  The potential is first solved "
                << "in the first stage of the first cycle." << std::endl;
    }
    out->mg_phi_skip_warned = true;
    out->SkipOutputFile(pm, pin);
    return;
  }
  out->LoadOutputData(pm);
  out->WriteOutputFile(pm, pin);
}

} // namespace

//----------------------------------------------------------------------------------------
// constructor, initializes data structures and parameters
//
// First, define each time-integrator by setting weights for each step of the algorithm
// and the CFL number stability limit when coupled to the single-stage spatial operator.
// Currently, the explicit, multistage time-integrators must be expressed as 2S-type
// algorithms as in Ketcheson (2010) Algorithm 3, which incudes 2N (Williamson) and 2R
// (van der Houwen) popular 2-register low-storage RK methods. The 2S-type integrators
// depend on a bidiagonally sparse Shu-Osher representation; at each stage l:
//
//    U^{l} = a_{l,l-2}*U^{l-2} + a_{l-1}*U^{l-1}
//          + b_{l,l-2}*dt*Div(F_{l-2}) + b_{l,l-1}*dt*Div(F_{l-1}),
//
// where U^{l-1} and U^{l-2} are previous stages and a_{l,l-2}, a_{l,l-1}=(1-a_{l,l-2}),
// and b_{l,l-2}, b_{l,l-1} are weights that are different for each stage and
// integrator. Previous timestep U^{0} = U^n is given, and the integrator solves
// for U^{l} for 1 <= l <= nstages.
//
// The 2x RHS evaluations of Div(F) and source terms per stage is avoided by adding
// another weighted average / caching of these terms each stage. The API and framework
// is extensible to three register 3S* methods, although none are currently implemented.

// Notation: exclusively using "stage", equivalent in lit. to "substage" or "substep"
// (infrequently "step"), to refer to the intermediate values of U^{l} between each
// "timestep" = "cycle" in explicit, multistage methods.

Driver::Driver(ParameterInput *pin, Mesh *pmesh, Real wtlim, Kokkos::Timer* ptimer) :
  impl_src("ru",1,1,1,1,1,1),
  tlim(-1.0),
  nlim(-1),
  ndiag(1),
  nimp_stages(0),
  nexp_stages(0),
  pwall_clock_(ptimer),
  wall_time(wtlim),
  nmb_updated_(0),
  npart_updated_(0),
  lb_efficiency_(0) {
  // set time-evolution option (no default)
  {
    std::string evolution_t = pin->GetString("time","evolution");
    if (evolution_t.compare("static") == 0) {
      time_evolution = TimeEvolution::tstatic;  // cannot use 'static' (keyword);
    } else if (evolution_t.compare("kinematic") == 0) {
      time_evolution = TimeEvolution::kinematic;
    } else if (evolution_t.compare("dynamic") == 0) {
      time_evolution = TimeEvolution::dynamic;
    } else {
      std::cout<<"### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
               <<"<hydro> evolution = '"<< evolution_t <<"' not implemented"<< std::endl;
      std::exit(EXIT_FAILURE);
    }
  } // extra brace to limit scope of string

  // read <time> parameters controlling driver if run requires time-evolution
  if (time_evolution != TimeEvolution::tstatic) {
    integrator = pin->GetOrAddString("time", "integrator", "rk2");
    tlim = pin->GetReal("time", "tlim");
    nlim = pin->GetOrAddInteger("time", "nlim", -1);
    ndiag = pin->GetOrAddInteger("time", "ndiag", 1);

    if (integrator == "rk1") {
      // RK1: first-order Runge-Kutta / the forward Euler (FE) method
      nimp_stages = 0;
      nexp_stages = 1;
      cfl_limit = 1.0;
      gam0[0] = 0.0;
      gam1[0] = 1.0;
      beta[0] = 1.0;
    } else if (integrator == "rk2") {
      // Heun's method / SSPRK (2,2): Gottlieb (2009) equation 3.1
      // Optimal (in error bounds) explicit two-stage, second-order SSPRK
      nimp_stages = 0;
      nexp_stages = 2;
      cfl_limit = 1.0;  // c_eff = c/nstages = 1/2 (Gottlieb (2009), pg 271)
      gam0[0] = 0.0;
      gam1[0] = 1.0;
      beta[0] = 1.0;

      gam0[1] = 0.5;
      gam1[1] = 0.5;
      beta[1] = 0.5;
    } else if (integrator == "rk3") {
      // SSPRK (3,3): Gottlieb (2009) equation 3.2
      // Optimal (in error bounds) explicit three-stage, third-order SSPRK
      nimp_stages = 0;
      nexp_stages = 3;
      cfl_limit = 1.0;  // c_eff = c/nstages = 1/3 (Gottlieb (2009), pg 271)
      gam0[0] = 0.0;
      gam1[0] = 1.0;
      beta[0] = 1.0;

      gam0[1] = 0.25;
      gam1[1] = 0.75;
      beta[1] = 0.25;

      gam0[2] = 2.0/3.0;
      gam1[2] = 1.0/3.0;
      beta[2] = 2.0/3.0;
    } else if (integrator == "rk4") {
      // RK4()4[2S] from Table 2 of Ketcheson (2010)
      // Non-SSP, explicit four-stage, fourth-order RK
      // Stability properties are similar to classical (non-SSP) RK4
      // (but ~2x L2 principal error norm).
      // Refer to Colella (2011) for linear stability analysis of constant coeff.
      nimp_stages = 0;
      nexp_stages = 4;

      // Colella (2011) eq 101; 1st order flux is most severe constraint
      cfl_limit = 1.3925;

      gam0[0] = 0.0;
      gam1[0] = 1.0;
      beta[0] = 1.193743905974738;

      gam0[1] = 0.121098479554482;
      gam1[1] = 0.721781678111411;
      beta[1] = 0.099279895495783;

      gam0[2] = -3.843833699660025;
      gam1[2] = 2.121209265338722;
      beta[2] = 1.131678018054042;

      gam0[3] = 0.546370891121863;
      gam1[3] = 0.198653035682705;
      beta[3] = 0.310665766509336;

      delta[0] = 1.0;
      delta[1] = 0.217683334308543;
      delta[2] = 1.065841341361089;
      delta[3] = 0.0;
    } else if (integrator == "imex2") {
      // IMEX-SSP2(3,2,2): Pareschi & Russo (2005) Table III.
      // two-stage explicit, three-stage implicit, second-order ImEx
      // Note explicit steps identical to RK2
      nimp_stages = 3;
      nexp_stages = 2;
      cfl_limit = 1.0;
      gam0[0] = 1.0;
      gam1[0] = 0.0;
      beta[0] = 1.0;

      gam0[1] = 0.5;
      gam1[1] = 0.5;
      beta[1] = 0.5;

      a_twid[0][0] = -1.0;
      a_twid[0][1] = 0.0;
      a_twid[0][2] = 0.0;

      a_twid[1][0] = 0.5;
      a_twid[1][1] = 0.0;
      a_twid[1][2] = 0.0;

      a_twid[2][0] = 0.0;
      a_twid[2][1] = 0.25;
      a_twid[2][2] = 0.25;
      a_impl = 0.5;
    } else if (integrator == "imex2+") {
      // IMEX(4,3,2): Krapp et al. (2024, arXiv:2310.04435), Eq.30.
      // three-stage explicit, four-stage implicit, second-order ImEx
      // two implicit stages added, adapting Athenak's overall architecture
      // Note explicit steps may not reduce to RK2 based on the parameters chosen
      nimp_stages = 4;
      nexp_stages = 3;
      cfl_limit = 1.0;
      SetImEx2PlusCoefficients(1.707106781186547);   //1+1/sqrt(2)
    } else if (integrator == "imex3") {
      // IMEX-SSP3(4,3,3): Pareschi & Russo (2005) Table VI.
      // three-stage explicit, four-stage implicit, third-order ImEx
      // Note explicit steps identical to RK3
      nimp_stages = 4;
      nexp_stages = 3;
      cfl_limit = 1.0;
      gam0[0] = 1.0;
      gam1[0] = 0.0;
      beta[0] = 1.0;

      gam0[1] = 0.25;
      gam1[1] = 0.75;
      beta[1] = 0.25;

      gam0[2] = 2.0/3.0;
      gam1[2] = 1.0/3.0;
      beta[2] = 2.0/3.0;

      Real a = 0.24169426078821;
      Real b = 0.06042356519705;
      Real e = 0.12915286960590;
      a_twid[0][0] = -2.0*a;
      a_twid[0][1] = 0.0;
      a_twid[0][2] = 0.0;
      a_twid[0][3] = 0.0;

      a_twid[1][0] = a;
      a_twid[1][1] = 1.0 - 2.0*a;
      a_twid[1][2] = 0.0;
      a_twid[1][3] = 0.0;

      a_twid[2][0] = b;
      a_twid[2][1] = e - ((1.0-a)/4.0);
      a_twid[2][2] = 0.5 - b - e - 1.25*a;
      a_twid[2][3] = 0.0;

      a_twid[3][0] = (-2.0/3.0)*b;
      a_twid[3][1] = (1.0 - 4.0*e)/6.0;
      a_twid[3][2] = (4.0*(b + e + a) - 1.0)/6.0;
      a_twid[3][3] = 2.0*(1.0 - a)/3.0;
      a_impl = a;
    // Error, unrecognized integrator name.
    } else {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
         << std::endl << "integrator=" << integrator << " not implemented. "
         << "Valid choices are [rk1,rk2,rk3,rk4,imex2,imex2+,imex3]." << std::endl;
      exit(EXIT_FAILURE);
    }

    ValidateSTSConfiguration(pmesh);
  }

  // The final explicit stage of imex2+ (beta = 0, gam0 = 1, gam1 = 0) leaves u unchanged:
  // its fluxes, flux corrections, RK update and beta-weighted source terms are skipped
  // (SkipIdentityStage).  Skipping drops that stage's flux-correction messages (refined
  // meshes, shear flux matching) on every rank alike.
  {
    for (int s=1; s<=nexp_stages; ++s) {
      if (beta[s-1] == 0.0 && gam0[s-1] == 1.0 && gam1[s-1] == 0.0 &&
          global_variable::my_rank == 0) {
        std::cout << "# IMEX_STAGE3 " << integrator << " stage " << s
                  << " is the identity: its beta-weighted hydro work is skipped" << std::endl;
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn Driver::SetImEx2PlusCoefficients()
//! \brief Sets all gamma-dependent coefficients of the imex2+ IMEX(4,3,2) integrator
//! (Krapp et al. 2024, Eq.30). Called from the constructor with gamma = 1+1/sqrt(2), and
//! by DustGasDrag::GammaSwitch once per cycle when the gamma-switch (their Eq. 18) is
//! enabled. Only rows/entries that depend on gamma are recomputed; all other a_twid
//! entries are zero for this tableau.

void Driver::SetImEx2PlusCoefficients(Real gamma_new) {
  gamma = gamma_new;
  gam0[0] = 1.0;
  gam1[0] = 0.0;
  beta[0] = gamma;

  gam0[1] = (2.0*gamma-1.0)/(2.0*gamma*gamma);
  gam1[1] = (1.0-(2.0*gamma-1.0)/(2.0*gamma*gamma));
  beta[1] = 1.0/(2.0*gamma);

  gam0[2] = 1.0;
  gam1[2] = 0.0;
  beta[2] = 0.0;

  for (int i=0; i<4; ++i) {
    for (int s=0; s<4; ++s) {
      a_twid[i][s] = 0.0;
    }
  }
  a_twid[2][2] = (1.0-2.0*gamma*gamma)/2.0/gamma;

  a_impl = gamma;
}

//----------------------------------------------------------------------------------------
//! \fn Driver::ResetSTSController()
//! \brief Clear cycle-local STS controller state.

void Driver::ResetSTSController() {
  sts.enabled = false;
  sts.integrator = parabolic::STSIntegrator::none;
  sts.sweep = STSSweep::none;
  sts.dt_cycle = 0.0;
  sts.dt_sweep = 0.0;
  sts.dt_parabolic_min = std::numeric_limits<float>::max();
  sts.nstages = 0;
  sts.current_stage = 0;
  sts.coeffs = parabolic::RKL2Coefficients{};
}

//----------------------------------------------------------------------------------------
//! \fn Driver::ValidateSTSConfiguration()
//! \brief Validate global STS settings against registered diffusion processes.

void Driver::ValidateSTSConfiguration(Mesh *pm) {
  int nsts_processes = 0;
  const parabolic::ParabolicProcessDescriptor *first_sts_process = nullptr;
  bool has_hydro_sts = false;
  bool has_mhd_sts = false;

  for (const auto &process : pm->pmb_pack->parabolic_processes) {
    if (!process.UsesSTS()) {
      continue;
    }
    ++nsts_processes;
    if (first_sts_process == nullptr) {
      first_sts_process = &process;
    }
    has_hydro_sts |= process.owner == parabolic::ParabolicProcessOwner::hydro;
    has_mhd_sts |= process.owner == parabolic::ParabolicProcessOwner::mhd;
  }

  if (pm->sts_integrator == parabolic::STSIntegrator::none) {
    if (first_sts_process != nullptr) {
      DriverFatalError(__FILE__, __LINE__,
                       "Parabolic process '" + first_sts_process->name +
                       "' selects STS, but <time>/sts_integrator = none");
    }
    return;
  }

  if (nsts_processes == 0) {
    DriverFatalError(__FILE__, __LINE__,
                     "<time>/sts_integrator = rkl2 requires at least one active "
                     "diffusion process with *_integrator = sts");
  }
  if (pm->pmb_pack->pionn != nullptr) {
    DriverFatalError(__FILE__, __LINE__,
                     "STS is not supported with <ion-neutral> physics");
  }
  // the dust module assembles its own hydro task list, which has no parabolic stages:
  // the STS sweeps would do nothing (and the explicit step leaves the STS diffusion out)
  if (pm->pmb_pack->pdust != nullptr) {
    DriverFatalError(__FILE__, __LINE__,
                     "STS diffusion is not supported with the <dust> module");
  }
  // our self-gravity kicks change u0 around the explicit step, and primitives and
  // ghost zones are refreshed only at the end of the cycle: the post-sweep would read
  // stale ones
  if (pm->pmb_pack->pgrav != nullptr) {
    DriverFatalError(__FILE__, __LINE__,
                     "STS diffusion is not supported with <gravity>/enabled = true");
  }
  if (pm->pmb_pack->prad != nullptr) {
    DriverFatalError(__FILE__, __LINE__,
                     "Hydro/MHD STS diffusion is not supported with <radiation> physics");
  }
  if (pm->pmb_pack->pcoord->is_special_relativistic ||
      pm->pmb_pack->pcoord->is_general_relativistic ||
      pm->pmb_pack->pcoord->is_dynamical_relativistic) {
    DriverFatalError(__FILE__, __LINE__,
                     "STS diffusion currently supports only Newtonian Hydro and MHD");
  }

  hydro::Hydro *phydro = pm->pmb_pack->phydro;
  if (has_hydro_sts && phydro != nullptr &&
      (phydro->porb_u != nullptr || phydro->psbox_u != nullptr)) {
    DriverFatalError(__FILE__, __LINE__,
                     "Hydro STS is not supported with shearing-box or orbital advection");
  }

  mhd::MHD *pmhd = pm->pmb_pack->pmhd;
  if (has_mhd_sts && pmhd != nullptr &&
      (pmhd->porb_u != nullptr || pmhd->porb_b != nullptr ||
       pmhd->psbox_u != nullptr || pmhd->psbox_b != nullptr)) {
    DriverFatalError(__FILE__, __LINE__,
                     "MHD STS is not supported with shearing-box or orbital advection");
  }
}

//----------------------------------------------------------------------------------------
//! \fn Driver::RefreshSTSCycleState()
//! \brief Refresh cycle-local STS controller data from the Mesh timestep budget.

void Driver::RefreshSTSCycleState(Mesh *pm) {
  ResetSTSController();
  sts.integrator = pm->sts_integrator;
  sts.dt_cycle = pm->dt;
  sts.dt_parabolic_min = pm->dt_parabolic_sts;

  if (sts.integrator == parabolic::STSIntegrator::none || sts.dt_cycle <= 0.0 ||
      sts.dt_parabolic_min >= std::numeric_limits<float>::max()) {
    return;
  }

  sts.dt_sweep = 0.5*sts.dt_cycle;
  sts.nstages = parabolic::ComputeRKL2StageCount(sts.dt_sweep,
                                                 sts.dt_parabolic_min);
  sts.enabled = sts.nstages > 0;
}

//----------------------------------------------------------------------------------------
//! \fn Driver::BeginSTSSweep()
//! \brief Initialize the controller for one pre- or post-RK parabolic sweep.

void Driver::BeginSTSSweep(Mesh *pm, STSSweep sweep) {
  RefreshSTSCycleState(pm);
  if (sts.enabled) {
    sts.sweep = sweep;
  }
}

//----------------------------------------------------------------------------------------
//! \fn Driver::SetSTSStage()
//! \brief Set the coefficients for one RKL2 stage.

void Driver::SetSTSStage(int stage) {
  sts.current_stage = stage;
  sts.coeffs = parabolic::ComputeRKL2Coefficients(stage, sts.nstages);
}

//----------------------------------------------------------------------------------------
//! \fn Driver::EndSTSSweep()
//! \brief Clear sweep-local state.

void Driver::EndSTSSweep() {
  sts.sweep = STSSweep::none;
  sts.current_stage = 0;
  sts.coeffs = parabolic::RKL2Coefficients{};
}

//----------------------------------------------------------------------------------------
//! \fn Driver::ExecuteTaskList()
//! \brief Perform tasks over all MeshBlocks for the TaskList specified by string "tl".
//! Integer argument "stage" can be used to indicate at which step in overall algorithm
//! these tasks are to be performed, e.g. which stage of a multi-stage RK integrator.

void Driver::ExecuteTaskList(Mesh *pm, std::string tl, int stage) {
  MeshBlockPack* pmbp = pm->pmb_pack;
  for (int p=0; p<(pm->nmb_packs_thisrank); ++p) {
    if (!(pmbp->tl_map[tl]->Empty())) {pmbp->tl_map[tl]->Reset();}
  }
  int npack_left = (pm->nmb_packs_thisrank);
  pmbp->tl_map[tl]->prof_prefix = tl;
  Kokkos::Profiling::pushRegion("TL:" + tl);
  while (npack_left > 0) {
    if (pmbp->tl_map[tl]->Empty()) {
      npack_left--;
    } else {
      if (!pmbp->tl_map[tl]->IsComplete()) {
        auto status = pmbp->tl_map[tl]->DoAvailable(this, stage);
        if (status == TaskListStatus::complete) { npack_left--; }
      }
    }
  }
  Kokkos::Profiling::popRegion();
  return;
}

//----------------------------------------------------------------------------------------
// Driver::Initialize()
// Tasks to be performed before execution of Driver, such as setting ghost zones (BCs),
//  outputting ICs, and computing initial time step

void Driver::Initialize(Mesh *pmesh, ParameterInput *pin, Outputs *pout, bool res_flag) {
  //---- Step 1.  Set conserved variables in ghost zones for all physics
  InitBoundaryValuesAndPrimitives(pmesh);

  // A restarted dynamic dust mesh gets its cooldown ages back and redoes the mesh check
  // that followed the outputs of the restart cycle, before the time step; refinable
  // clouds get their MeshBlock ids from their positions (any mesh)
  if (res_flag) gravity::ResumeRestart(pmesh, this, pin);
  // Phi is a derived elliptic field. Recompute from the restored density and
  // physical time; never carry a pre-regrid potential or an old shear phase.
  if (pmesh->pmb_pack->pgrav != nullptr) {
    pmesh->pmb_pack->pgrav->Solve(pmesh->time);
  }
  // (the multigrid potential is not solved here, as upstream: its first solve is in the
  // first stage; MakeOutput skips an initial grav_phi frame)

  //---- Step 2.  Compute time step (if problem involves time evolution)
  hydro::Hydro *phydro = pmesh->pmb_pack->phydro;
  mhd::MHD *pmhd = pmesh->pmb_pack->pmhd;
  radiation::Radiation *prad = pmesh->pmb_pack->prad;
  z4c::Z4c *pz4c = pmesh->pmb_pack->pz4c;
  if (time_evolution != TimeEvolution::tstatic) {
    if (phydro != nullptr) {
      (void) pmesh->pmb_pack->phydro->NewTimeStep(this, nexp_stages);
    }
    if (pmhd != nullptr) {
      (void) pmesh->pmb_pack->pmhd->NewTimeStep(this, nexp_stages);
    }
    if (prad != nullptr) {
      (void) pmesh->pmb_pack->prad->NewTimeStep(this, nexp_stages);
    }
    if (pz4c != nullptr) {
      (void) pmesh->pmb_pack->pz4c->NewTimeStep(this, nexp_stages);
    }
    if (pmesh->pmb_pack->pdust != nullptr && !res_flag) {
      pmesh->pmb_pack->pdust->FirstTimeStep(this);
    }

    pmesh->NewTimeStep(tlim);
    RefreshSTSCycleState(pmesh);
  }

  //---- Step 3.  Cycle through output Types and load data / write files.
  if (!res_flag) { // only write outputs at the beginning of the run
    for (auto &out : pout->pout_list) {
      MakeOutput(out, pmesh, pin);
    }
  }

  //---- Step 4.  Initialize various counters, timers, etc.
  run_time_.reset();
  nmb_updated_ = 0;

  // allocate memory for stiff source terms with ImEx integrators
  // only implemented for ion-neutral two fluid for now
  ion_neutral::IonNeutral *pionn = pmesh->pmb_pack->pionn;
  if (pionn != nullptr) {
    if (nimp_stages == 0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
          << std::endl << "IonNeutral MHD can only be run with ImEx integrators."
          << std::endl;
      std::exit(EXIT_FAILURE);
    }
    int nmb = std::max((pmesh->pmb_pack->nmb_thispack), (pmesh->nmb_maxperrank));
    auto &indcs = pmesh->mb_indcs;
    int ncells1 = indcs.nx1 + 2*(indcs.ng);
    int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(impl_src, nimp_stages, nmb, 8, ncells3, ncells2, ncells1);
  }

  return;
}


//----------------------------------------------------------------------------------------
//! \fn Driver::Execute()
//! \brief Executes "main loop" by running all relevant task lists over all MeshBlockPacks
//! until a relevant stopping criteria is found (e.g. t > tlim). Calls AMR driver, and
//! performs outputs. Updates counters like (ncycle, time, etc.)

void Driver::Execute(Mesh *pmesh, ParameterInput *pin, Outputs *pout, bool wdflag) {
  if (global_variable::my_rank == 0) {
    std::cout << "\nSetup complete, executing task list(s)...\n" << std::endl;
  }

  if (time_evolution == TimeEvolution::tstatic) {
    std::cout << "\nStatic time evolution selected, solving steady-state problem...\n"
              << std::endl;
    // TODO(@user): add work for time static problems here
  } else {
    Real elapsed_time = -1.;
    if (wall_time > 0.) {
      elapsed_time = UpdateWallClock();
    }
    while ((pmesh->time < tlim) && (pmesh->ncycle < nlim || nlim < 0) &&
           (elapsed_time < wall_time) && !pmesh->stop_max_nmb) {
      Kokkos::Profiling::pushRegion("DRV:cycle_diag");
      if (global_variable::my_rank == 0) {OutputCycleDiagnostics(pmesh);}
      Kokkos::Profiling::popRegion();

      if (wdflag) {WatchDog(0);}

      if (sts.enabled) {
        BeginSTSSweep(pmesh, STSSweep::pre);
        for (int sts_stage=1; sts_stage<=sts.nstages; ++sts_stage) {
          SetSTSStage(sts_stage);
          ExecuteTaskList(pmesh, "before_parabolic_stagen", sts_stage);
          ExecuteTaskList(pmesh, "parabolic_stagen", sts_stage);
          ExecuteTaskList(pmesh, "after_parabolic_stagen", sts_stage);
        }
        EndSTSSweep();
      }

      // Problem work may change density (e.g. Li2018 mass normalization).
      // Apply it before gravity samples the source or performs either kick.
      // (user_work_before_close_solve: called before the closing solve instead, below)
      const bool work_at_close = pmesh->pmb_pack->pgrav != nullptr &&
                                 pmesh->pgen->user_work_before_close_solve;
      if (pmesh->pgen->user_work_in_loop_func != nullptr && !work_at_close) {
        (pmesh->pgen->user_work_in_loop_func)(pmesh);
      }

      // Symmetric gravity split around hydro, with symmetric orbital halfsteps
      // for gravity-enabled 3D boxes. The gravity-disabled task path is unchanged.
      // Checkpoints occur only after both half-kicks. The kick leaves density and
      // internal energy unchanged; primitives and ghost values must be refreshed.
      auto *pgrav = pmesh->pmb_pack->pgrav;
      const bool matter_prepared = pgrav != nullptr && pmesh->pmb_pack->pdust != nullptr;
      if (matter_prepared) ExecuteTaskList(pmesh, "before_timeintegrator", 0);
      if (pgrav != nullptr) {
        if (pgrav->UsesOrbitalSplit()) pgrav->SetHydroBoundaryTime(pmesh->time);
        Kokkos::Profiling::pushRegion("DRV:SG_Solve_open");
        pgrav->Solve(pmesh->time);
        Kokkos::Profiling::popRegion();
        // the shear-phase host assembly for the closing solve overlaps the step
        pgrav->PrefetchPhase(pmesh->time + pmesh->dt);
        pgrav->BeginEnergyStep();   // test_energy_source = flux / diag; else no-op
        Kokkos::Profiling::pushRegion("DRV:SG_Kick_open");
        pgrav->KickMatter(0.5*pmesh->dt);
        Kokkos::Profiling::popRegion();
        Kokkos::Profiling::pushRegion("DRV:InitBV_open");
        InitBoundaryValuesAndPrimitives(pmesh);
        Kokkos::Profiling::popRegion();
        if (pgrav->UsesOrbitalSplit()) {
          pgrav->OrbitalStep(0.5*pmesh->dt);
          pgrav->SetHydroBoundaryTime(pmesh->time+0.5*pmesh->dt);
          InitBoundaryValuesAndPrimitives(pmesh);
        }
      }

      // Execute TaskLists
      // Work before time integrator indicated by "0" in stage
      if (!matter_prepared) ExecuteTaskList(pmesh, "before_timeintegrator", 0);

      const int gravity_dfloor = pmesh->ecounter.neos_dfloor;
      const int gravity_efloor = pmesh->ecounter.neos_efloor;
      const int gravity_tfloor = pmesh->ecounter.neos_tfloor;

      // time-integrator tasks for each stage of integrator
      for (int stage=1; stage<=(nexp_stages); ++stage) {
        ExecuteTaskList(pmesh, "before_stagen", stage);
        // solve gravity at each RK stage so the potential is consistent
        // with the current density (required for 2nd-order accuracy)
        if (pmesh->pmb_pack->pmggrav != nullptr)
            {pmesh->pmb_pack->pmggrav->pmgd->Solve(this, stage);}
        ExecuteTaskList(pmesh, "stagen", stage);
        ExecuteTaskList(pmesh, "after_stagen", stage);
        // S <- gam0 S + beta dt F: the identity on a skipped stage (no fluxes computed)
        if (pgrav != nullptr && !SkipIdentityStage(stage)) {
          pgrav->AccumulateMassFlux(gam0[stage-1], beta[stage-1]*pmesh->dt);
        }
      }

      // Work after time integrator indicated by "1" in stage
      ExecuteTaskList(pmesh, "after_timeintegrator", 1);

      if (pgrav != nullptr) {
        if (pgrav->UsesOrbitalSplit()) {
          // The last RK stage already filled midpoint ghosts. C2P can still
          // alter conserved cells through floors; then refresh collectively.
          // Scalar clipping has no event counter, so retain the refresh there.
          int changed = (pmesh->ecounter.neos_dfloor != gravity_dfloor ||
                         pmesh->ecounter.neos_efloor != gravity_efloor ||
                         pmesh->ecounter.neos_tfloor != gravity_tfloor ||
                         pmesh->pmb_pack->phydro->nscalars > 0) ? 1 : 0;
#if MPI_PARALLEL_ENABLED
          if (global_variable::nranks > 1) {
            MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
          }
#endif
          if (changed) InitBoundaryValuesAndPrimitives(pmesh);
          pgrav->OrbitalStep(0.5*pmesh->dt);
          pgrav->SetHydroBoundaryTime(pmesh->time+pmesh->dt);
          // Gravity needs only active cells. Preserve any post-remap EOS floor
          // correction without another exchange/prolongation; the final kick
          // is followed by the complete boundary/primitive refresh below.
          auto *hydro = pmesh->pmb_pack->phydro;
          const auto &ind = pmesh->mb_indcs;
          hydro->peos->ConsToPrim(hydro->u0, hydro->w0, false,
              ind.is, ind.ie, ind.js, ind.je, ind.ks, ind.ke);
        }
        // the problem work of the next cycle done now, so that the closing field
        // already sees it and the next opening solve may keep that field (kdk_reuse)
        if (work_at_close && pmesh->pgen->user_work_in_loop_func != nullptr) {
          (pmesh->pgen->user_work_in_loop_func)(pmesh);
        }
        Kokkos::Profiling::pushRegion("DRV:SG_Solve_close");
        pgrav->Solve(pmesh->time+pmesh->dt);
        Kokkos::Profiling::popRegion();
        Kokkos::Profiling::pushRegion("DRV:SG_Kick_close");
        pgrav->KickMatter(0.5*pmesh->dt);
        Kokkos::Profiling::popRegion();
        pgrav->EndEnergyStep();     // test_energy_source = flux / diag; else no-op
      }

      // Diffusion coefficients may depend on the post-RK state. Refresh the global
      // stability bound before choosing the second Strang-split half-sweep.
      if (pmesh->sts_integrator != parabolic::STSIntegrator::none) {
        pmesh->RefreshSTSParabolicTimeStep();
        BeginSTSSweep(pmesh, STSSweep::post);
        if (sts.enabled) {
          for (int sts_stage=1; sts_stage<=sts.nstages; ++sts_stage) {
            SetSTSStage(sts_stage);
            ExecuteTaskList(pmesh, "before_parabolic_stagen", sts_stage);
            ExecuteTaskList(pmesh, "parabolic_stagen", sts_stage);
            ExecuteTaskList(pmesh, "after_parabolic_stagen", sts_stage);
          }
          EndSTSSweep();
        }
      }

      // Work outside of TaskLists:
      // increment time, ncycle, etc.
      pmesh->time = pmesh->time + pmesh->dt;
      pmesh->ncycle++;
      pmesh->dt_last_completed = pmesh->dt;
      if (pgrav != nullptr) {
        Kokkos::Profiling::pushRegion("DRV:InitBV_end");
        InitBoundaryValuesAndPrimitives(pmesh);
        Kokkos::Profiling::popRegion();
        pgrav->ClearHydroBoundaryTime();
        Kokkos::Profiling::pushRegion("DRV:NewTimeStep");
        (void) pmesh->pmb_pack->phydro->NewTimeStep(this, nexp_stages);
        if (pmesh->pmb_pack->pdust != nullptr)
          (void) pmesh->pmb_pack->pdust->NewTimeStep(this,nexp_stages);
        Kokkos::Profiling::popRegion();
      }
      nmb_updated_ += pmesh->nmb_total;
      npart_updated_ += pmesh->nprtcl_total;
      // load balancing efficiency
      if (global_variable::nranks > 1) {
        int minnmb = std::numeric_limits<int>::max();
        for (int i=0; i<global_variable::nranks; ++i) {
          minnmb = std::min(minnmb, pmesh->nmb_eachrank[i]);
        }
        lb_efficiency_ += static_cast<float>(minnmb*(global_variable::nranks))/
            static_cast<float>(pmesh->nmb_total);
      }

      // Test for/make outputs.  A restart file written here is followed by
      // the mesh check of this cycle, which the dust module records in the file.
      if (pmesh->pmb_pack->pdust != nullptr) pmesh->pmb_pack->pdust->amr_check_after_output = true;
      if (pmesh->pmb_pack->pgrav != nullptr) pmesh->pmb_pack->pgrav->amr_check_after_output = true;
      for (auto &out : pout->pout_list) {
        // compare at floating point (32-bit) precision to reduce effect of round off
        float time_32 = static_cast<float>(pmesh->time);
        float next_32 = static_cast<float>(out->out_params.last_time+out->out_params.dt);
        float tlim_32 = static_cast<float>(tlim);
        int &dcycle_ = out->out_params.dcycle;

        if (((out->out_params.dt > 0.0) && ((time_32 >= next_32) && (time_32<tlim_32))) ||
            ((dcycle_ > 0) && ((pmesh->ncycle)%(dcycle_) == 0)) ) {
          MakeOutput(out, pmesh, pin);
        }
      }

      if (pmesh->pmb_pack->pdust != nullptr) pmesh->pmb_pack->pdust->amr_check_after_output = false;
      if (pmesh->pmb_pack->pgrav != nullptr) pmesh->pmb_pack->pgrav->amr_check_after_output = false;

      // AMR
      Kokkos::Profiling::pushRegion("DRV:AMR");
      if (pmesh->adaptive) {
        if (pmesh->pmb_pack->pdust != nullptr) {   // dust profile timer
          auto *pd = pmesh->pmb_pack->pdust;
          ProfTimer pt(pd->prof_time[pd->kProfAmr], pd->prof_count[pd->kProfAmr]);
          pmesh->pmr->AdaptiveMeshRefinement(this, pin);
        } else {
          pmesh->pmr->AdaptiveMeshRefinement(this, pin);
        }
      }
      Kokkos::Profiling::popRegion();
      // compute new timestep AFTER all Meshblocks refined/derefined
      Kokkos::Profiling::pushRegion("DRV:MeshNewTimeStep");
      pmesh->NewTimeStep(tlim);
      Kokkos::Profiling::popRegion();
      RefreshSTSCycleState(pmesh);

      // Update wall clock time if needed.
      if (wall_time > 0.) {
        elapsed_time = UpdateWallClock();
      }
    }  // end while
    // a dropped regrid (max_nmb_per_rank): the restart file of the final outputs
    // marks this cycle's mesh check as pending, so a restart with a larger limit redoes it first
    if (pmesh->stop_max_nmb && pmesh->pmb_pack->pdust != nullptr) {
      pmesh->pmb_pack->pdust->amr_check_after_output = true;
    }
    if (pmesh->stop_max_nmb && pmesh->pmb_pack->pgrav != nullptr) {
      pmesh->pmb_pack->pgrav->amr_check_after_output = true;
    }
  }    // end of (time_evolution != tstatic) clause
  return;
}

//----------------------------------------------------------------------------------------
//! \fn Driver::Finalize()
//! \brief Tasks to be performed after execution of Driver, such as making final output
//!  and printing diagnostic messages

void Driver::Finalize(Mesh *pmesh, ParameterInput *pin, Outputs *pout) {
  // the multigrid potential for the final mesh (the last cycle may have regridded after
  // its last solve), when the final outputs or the problem's final function read it
  bool final_func_ok = true;
  if (pmesh->pmb_pack->pmggrav != nullptr) {
    bool need = pmesh->pmb_pack->pmggrav->final_func_reads_phi;
    for (auto &out : pout->pout_list) need = need || out->needs_mg_phi;
    if (need) EnsureMGPotential(this, pmesh);
    // the final function must not read a potential whose solve failed (same on all ranks)
    final_func_ok = !(pmesh->pmb_pack->pmggrav->final_func_reads_phi &&
                      !MGPotentialCurrent(pmesh));
  }
  // cycle through output Types and load data / write files
  //  This design allows for asynchronous outputs to implemented in the future.
  for (auto &out : pout->pout_list) {
    MakeOutput(out, pmesh, pin);
  }
  // the PC2 stiffness records kept on the device (stiff_thresh <= 0) for the end-of-run
  // DUST_STIFFNESS summary (collective)
  if (pmesh->pmb_pack->pdust != nullptr) pmesh->pmb_pack->pdust->SyncStiffness();

  // call any problem specific functions to do work after main loop
  if (pmesh->pgen->pgen_final_func != nullptr) {
    if (final_func_ok) {
      (pmesh->pgen->pgen_final_func)(pin, pmesh);
    } else if (global_variable::my_rank == 0) {
      std::cout << "### WARNING: the problem's final function is not called: it reads "
                << "the multigrid potential, whose last solve failed" << std::endl;
    }
  }

  float exe_time = run_time_.seconds();

  if (time_evolution != TimeEvolution::tstatic) {
#if MPI_PARALLEL_ENABLED
    // Collect number of MeshBlocks communicated during load balancing across all ranks
    if (pmesh->adaptive) {
      MPI_Allreduce(MPI_IN_PLACE, &(pmesh->pmr->nmb_sent_thisrank), 1, MPI_INT, MPI_SUM,
                    MPI_COMM_WORLD);
    }
#endif
    // switch summary of the amplitude-aware prolongation
    if (pmesh->pmr != nullptr && pmesh->pmr->prolong_amp_eps > 0.0 &&
        global_variable::my_rank == 0) {
      auto c = Kokkos::create_mirror_view_and_copy(HostMemSpace(),
                                                   pmesh->pmr->prolong_amp_count);
      const char *dn[3] = {"x1", "x2", "x3"};
      for (int d=0; d<3; ++d) {
        if (c(10*d) == 0) continue;
        const double n = static_cast<double>(c(10*d));
        auto frac = [](int64_t a, int64_t b) {
          return (b > 0) ? static_cast<double>(a)/static_cast<double>(b) : 0.0;};
        std::cout << "# PROLONG_AMP_SUMMARY eps=" << pmesh->pmr->prolong_amp_eps
                  << " dir=" << dn[d] << " cell_dirs=" << c(10*d)
                  << " center=" << c(10*d+1)/n << " mixed=" << c(10*d+2)/n
                  << " mc=" << c(10*d+3)/n
                  << " var_stencils_mixed=" << c(10*d+4)
                  << " (MC!=central " << frac(c(10*d+5), c(10*d+4)) << ")"
                  << " var_stencils_mc=" << c(10*d+6)
                  << " (MC!=central " << frac(c(10*d+7), c(10*d+6)) << ")";
        if (d == 0) std::cout << " positivity_scaled_cells=" << c(8);
        std::cout << std::endl;
      }
    }
    if (global_variable::my_rank == 0) {
      // Print diagnostic messages related to the end of the simulation
      OutputCycleDiagnostics(pmesh);
      if (pmesh->stop_max_nmb) {
        std::cout << std::endl << "Terminating on max_nmb_per_rank (a regrid would exceed it; "
                  << "restart file written: restart with a larger value)" << std::endl;
      } else if (pmesh->ncycle == nlim) {
        std::cout << std::endl << "Terminating on cycle limit" << std::endl;
      } else if (pmesh->time >= tlim) {
        std::cout << std::endl << "Terminating on time limit" << std::endl;
      } else {
        std::cout << std::endl << "Terminating on wall clock limit" << std::endl;
      }

      std::cout << "time=" << pmesh->time << " cycle=" << pmesh->ncycle << std::endl;
      std::cout << "tlim=" << tlim << " nlim=" << nlim << std::endl;

      if (pmesh->adaptive) {
        std::cout << std::endl << "Current number of MeshBlocks = " << pmesh->nmb_total
          << std::endl << pmesh->pmr->nmb_created << " MeshBlocks created, "
          << pmesh->pmr->nmb_deleted << " deleted by AMR" << std::endl;
#if MPI_PARALLEL_ENABLED
        std::cout << pmesh->pmr->nmb_sent_thisrank << " communicated for load balancing, "
          <<"load balancing efficiency = " << (lb_efficiency_/pmesh->ncycle) << std::endl;
#endif
      }

      // Calculate and print the zone-cycles/cpu-second
      // Note the need for 64-bit integers since nmb_updated can easily exceed 2^32.
      std::uint64_t zonecycles = nmb_updated_ *
                                 static_cast<uint64_t>(pmesh->NumberOfMeshBlockCells());
      float zcps = static_cast<float>(zonecycles) / exe_time;
      float pups = static_cast<float>(npart_updated_) / exe_time;

      std::cout << std::endl << "MeshBlock-cycles = " << nmb_updated_ << std::endl;
      std::cout << "cpu time used  = " << exe_time << std::endl;
      std::cout << "zone-cycles/cpu_second = " << zcps << std::endl;
      std::cout << "particle-updates/cpu_second = " << pups << std::endl;
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn Driver::OutputCycleDiagnostics()
//! \brief Simple function to print diagnostics every 'ndiag' cycles to stdout

void Driver::OutputCycleDiagnostics(Mesh *pm) {
//  const int dtprcsn = std::numeric_limits<Real>::max_digits10 - 1;
  const int dtprcsn = 6;
  if (pm->ncycle % ndiag == 0) {
    Real elapsed = pwall_clock_->seconds();
    std::cout << "elapsed=" << std::scientific << std::setprecision(dtprcsn) << elapsed
              << " cycle=" << pm->ncycle
              << " time=" << pm->time << " dt=" << pm->dt << std::endl;
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn Driver::UpdateWallClock()
//! \brief Update and sync the wall clock across all MPI ranks. This is necessary because
//! the different MPI ranks may 1) initialize their timers at slightly different times,
//! and 2) may reach the end of a loop to update their timers at slightly different times.
//! This may result in a weird problem where one or more ranks have timers that fall
//! slightly below the wall clock time while others determine that it's time to quit.

Real Driver::UpdateWallClock() {
  Real tnow = 0.0;
  if (global_variable::my_rank == 0) {
    tnow = pwall_clock_->seconds();
  }
#if MPI_PARALLEL_ENABLED
  MPI_Bcast(&tnow, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif
  return tnow;
}

//----------------------------------------------------------------------------------------
//! \fn Driver::InitBoundaryValuesAndPrimitives()
//! \brief Sets boundary conditions on conserved and initializes primitives.  Used both
//! on initialization, and when new MBs created with AMR.

void Driver::InitBoundaryValuesAndPrimitives(Mesh *pm) {
  // Note: with MPI, sends on ALL MBs must be complete before receives execute

  // Initialize Z4c
  z4c::Z4c *pz4c = pm->pmb_pack->pz4c;
  if (pz4c != nullptr) {
    (void) pz4c->RestrictU(this, 0);
    (void) pz4c->InitRecv(this, -1);  // stage < 0 suppresses InitFluxRecv
    (void) pz4c->SendU(this, 0);
    (void) pz4c->ClearSend(this, -1);
    (void) pz4c->ClearRecv(this, -1);
    (void) pz4c->RecvU(this, 0);
    (void) pz4c->Z4cBoundaryRHS(this, 0);
    (void) pz4c->Prolongate(this, 0); // coarse grid BCs and prolongation
    (void) pz4c->ApplyPhysicalBCs(this, 0); // fine grid BCs
  }

  // Initialize HYDRO: ghost zones and primitive variables (everywhere)
  // includes communications for shearing box boundaries
  hydro::Hydro *phydro = pm->pmb_pack->phydro;
  if (phydro != nullptr) {
    // following functions return a TaskStatus, but it is ignored so cast to (void)
    (void) phydro->RestrictU(this, 0);
    (void) phydro->InitRecv(this, -1);  // stage < 0 suppresses InitFluxRecv
    (void) phydro->SendU(this, 0);
    (void) phydro->ClearSend(this, -1); // stage = -1 only clear SendU
    (void) phydro->ClearRecv(this, -1); // stage = -1 only clear RecvU
    (void) phydro->RecvU(this, 0);
    (void) phydro->SendU_Shr(this, 0);
    (void) phydro->ClearSend(this, -4); // stage = -4 only clear SendU_Shr
    (void) phydro->ClearRecv(this, -4); // stage = -4 only clear RecvU_Shr
    (void) phydro->RecvU_Shr(this, 0);
    (void) phydro->Prolongate(this, 0); // coarse grid BCs and prolongation
    (void) phydro->ApplyPhysicalBCs(this, 0); // fine grid BCs
    (void) phydro->ConToPrim(this, 0);
  }

  // Initialize MHD: ghost zones and primitive variables (everywhere)
  // includes communications for shearing box boundaries
  mhd::MHD *pmhd = pm->pmb_pack->pmhd;
  dyngr::DynGRMHD *pdyngr = pm->pmb_pack->pdyngr;
  if (pmhd != nullptr) {
    (void) pmhd->RestrictU(this, 0);
    (void) pmhd->RestrictB(this, 0);
    (void) pmhd->InitRecv(this, -1);  // stage < 0 suppresses InitFluxRecv
    (void) pmhd->SendU(this, 0);
    (void) pmhd->SendB(this, 0);
    (void) pmhd->ClearSend(this, -1); // stage = -1 only clear SendU, SendB
    (void) pmhd->ClearRecv(this, -1); // stage = -1 only clear RecvU, RecvB
    (void) pmhd->RecvU(this, 0);
    (void) pmhd->RecvB(this, 0);
    (void) pmhd->SendU_Shr(this, 0);
    (void) pmhd->SendB_Shr(this, 0);
    (void) pmhd->ClearSend(this, -4); // stage = -4 only clear SendU_Shr, SendB_Shr
    (void) pmhd->ClearRecv(this, -4); // stage = -4 only clear RecvU_Shr, SendB_Shr
    (void) pmhd->RecvU_Shr(this, 0);
    (void) pmhd->RecvB_Shr(this, 0);
    (void) pmhd->Prolongate(this, 0); // coarse grid BCs and prolongation
    (void) pmhd->ApplyPhysicalBCs(this, 0); // fine grid BCs
    if (pdyngr == nullptr) {
      (void) pmhd->ConToPrim(this, 0);
    } else {
      if (pz4c != nullptr) {
        (void) pz4c->ConvertZ4cToADM(this, 0);
      }
      (void) pdyngr->ConToPrim(this, 0);
    }
  }

  // Initialize radiation: ghost zones and intensity (everywhere)
  // DOES NOT include communications for shearing box boundaries
  radiation::Radiation *prad = pm->pmb_pack->prad;
  if (prad != nullptr) {
    (void) prad->RestrictI(this, 0);
    (void) prad->InitRecv(this, -1);  // stage < 0 suppresses InitFluxRecv
    (void) prad->SendI(this, 0);
    (void) prad->ClearSend(this, -1);
    (void) prad->ClearRecv(this, -1);
    (void) prad->RecvI(this, 0);
    (void) prad->Prolongate(this, 0); // coarse grid BCs and prolongation
    (void) prad->ApplyPhysicalBCs(this, 0); // fine grid BCs
  }

  return;
}
