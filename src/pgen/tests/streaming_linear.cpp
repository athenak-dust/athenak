//========================================================================================
// AthenaK astrophysical fluid dynamics and numerical relativity code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file streaming_linear.cpp
//! \brief Problem generator for linear streaming-instability growth-rate tests in the
//! axisymmetric (2D r-z) shearing box (Youdin & Goodman 2005; Youdin & Johansen 2007;
//! Yang & Johansen 2016 Sec. 4.2; Bai & Stone 2010 Sec. 4.3). A single dust species and
//! gas are initialized at the NSH drift equilibrium plus an eigenmode perturbation of
//! the linearized system. The eigenfunctions are standing waves in the vertical
//! direction and traveling in the radial direction (YJ16 Eqs. 46-47):
//!   even fields (rho_g, u_x, u_phi, rho_p, v_x, v_phi):
//!     f(x,z,t) = [Re(f~)cos(kx x - wR t) - Im(f~)sin(kx x - wR t)] e^{st} cos(kz z)
//!   odd fields (u_z, v_z):
//!     f(x,z,t) = -[Re(f~)sin(kx x - wR t) + Im(f~)cos(kx x - wR t)] e^{st} sin(kz z)
//! The complex amplitudes f~ (in code units), the wavenumbers, and the complex
//! frequency are supplied through <problem> parameters (computed by an external
//! eigensolver). The particle density wave is imprinted by displacing a quiet-start
//! lattice, chosen by <problem>/cold_start:
//!   radial (default): radial displacements only, xi_x = -(A/kx) sin(kx x) cos(kz z);
//!   yj07: the "cold start" of Youdin & Johansen (2007, App. C) -- the standing wave as two
//!         plane waves k+- = (kx, +-kz) of amplitude A/2, each shifted ALONG k+- (their
//!         eq. C2) plus the second-order shift that removes the 2k+- harmonic (eq. C6).
//!         (the lattice and the 2-D refinable clouds; not the 3-D clouds)
//! Both seed the same density to first order (they differ by a solenoidal shift).
//!   noise: NO eigenmode (Yang & Zhu 2021, MNRAS 508, 5538, Sec. 2): uniform NSH gas and
//!         dust, the quiet-start lattice displaced by independent Gaussian noise in x and z
//!         (same rms in cell units), sized so that the grid rms of the TSC-deposited dust
//!         density, their eq. (5), is <problem>/noise_drhop (default 1e-6) of rho_p0;
//!         <problem>/noise_seed picks the realization (independent of the decomposition).
//!         The eigenmode amplitudes are then optional (default 0); kx, kz still name the
//!         mode projected by the history.  2-D lattice only.
//! With <problem>/dispersion_hist = true (default with cold_start = noise; 2-D lattice) rank 0
//! appends the Yang & Zhu (2021) eqs. (1)-(6) diagnostics to <basename>.disp at the history
//! cadence: rms drho_g/rho0, mean and rms of the mass-weighted gas velocity deviation from
//! NSH, rms drho_p/rho_p0 of the deposit, and the mass-weighted dust velocity dispersion.
//! The multi-species version of this test (Zhu & Yang 2021) is streaming_linear_multi.
//!
//! The dust: one species, <dust>/tau_s_1 (or stokes_1), the dust-to-gas ratio epsilon_1 and
//! ppc_1 particles per (root) cell, a perfect square (the Npar x Npar quiet-start lattice).
//!
//! With <problem>/user_hist = true, the history records the complex Fourier projection
//! of the particle mass distribution and of the gas density/radial-velocity fields onto
//! the (kx, kz) mode, from which the growth rate is measured by linear regression.
//! In the 2D r-z geometry: radial = x1, vertical = x2 (IM2/IPVY), azimuthal = IM3/IPVZ.
//!
//! Other <problem> keys:
//!   etavk, kx, kz         required: eta v_K (radial forcing 2 Omega etavk) and the wavenumbers
//!   rho0                  gas density (default 1)
//!   omega_re              real part wR of the mode frequency (required unless cold_start = noise)
//!   drhog_re, drhog_im, dugx_re, dugx_im, dugp_re, dugp_im, dugz_re, dugz_im, drhop_re,
//!   dvpx_re, dvpx_im, dvpp_re, dvpp_im, dvpz_re, dvpz_im   the eigenmode amplitudes f~ of
//!                         rho_g, u_x, u_phi, u_z, rho_p (real), v_x, v_phi, v_z (required
//!                         unless cold_start = noise)
//!   lattice_shift, lattice_shift_z   shift of the quiet-start lattice along x and z, in
//!                         (root) cells (default 0)
//!   seed_after_split      refinable clouds: split the unperturbed root lattice first, then
//!                         seed every particle at its own site (diagnostic, default false)
//!   prescribed_gas        the gas is the analytic eigenmode at all times, with growth_rate
//!                         (s) and omega_re (diagnostic; back_reaction = false, pc2; default
//!                         false)
//!   kx0_filter            with user_srcs = true: remove the z-dependent kx = 0 part of the
//!                         gas radial momentum every stage (diagnostic, default false);
//!                         kx0_filter_phi also the azimuthal momentum (default false),
//!                         kx0_filter_tstart the time it starts (default 0)
//!   double_precision_snapshots   f64 snapshots of cells and particles at the history cadence
//!                         (one rank, user_hist = true; default false), every snapshot_every-th
//!                         history call (default 1)
//! The restart counters rst_snapshot_number and rst_snapshot_calls are written by the code.

// C headers

// C++ headers
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

// Athena++ headers
#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "particles/particles.hpp"
#include "particles/particle_counts.hpp"
#include "dust/dust.hpp"
#include "dust/dust_species.hpp"
#include "outputs/outputs.hpp"

// user history: Fourier projections onto the seeded mode
void StreamingLinearHistory(HistoryData *pdata, Mesh *pm);
void StreamingLinearHistory3D(HistoryData *pdata, Mesh *pm);   // 3-D refinable clouds
void StreamingKx0Filter(Mesh *pm, const Real bdt);
bool kx0_filter_phi = false;  // also filter the azimuthal momentum (IM3 in the 2-D r-z box)
Real kx0_filter_tstart = 0.0;  // the filter acts from this time on

namespace {

// mode parameters cached for the history function
Real kx_ = 0.0, kz_ = 0.0, rho0_ = 1.0;
// NSH background subtracted by the peak-amplitude history columns (see
// StreamingLinearHistory): gas and particle drift velocities and the dust density
Real ugx_ = 0.0, ugp_ = 0.0, vnx_ = 0.0, vnp_ = 0.0, rhop0_ = 0.0;
bool snapshots_ = false;
int snapshot_number_ = 0;
// refinable clouds: the particle projection is weighted by the cloud's Fourier
// transform sinc^2(k ell/2) per direction, which is invariant under the two-scale split
bool cloud_mode_ = false;
Real cloud_root_dx1_ = 0.0, cloud_root_dx2_ = 0.0;
std::string snapshot_basename_;
int snapshot_every_ = 1, snapshot_calls_ = 0;   // write every N-th history call
// Yang & Zhu (2021) eqs. (1)-(6) dispersions, appended to <basename>.disp by rank 0
bool dispersion_ = false;
std::string dispersion_file_;
// native restart: the snapshot counters are kept in the input block
// <problem> (rst_snapshot_number, rst_snapshot_calls), which every restart file carries
ParameterInput *lina_pin_ = nullptr;

// Opt-in, single-rank diagnostic output at the history cadence. Native binary and
// particle-VTK output round to float, which erases the small LinA perturbations.
// Header: ASCII magic, then time/cycle/ncell/nparticle. Payload: native-endian f64
// cell rows [x,z,dx,dz,rho,mx,mz,mphi], then particle rows
// [x,z,m,vx,vz,vphi,tag,level] (v2; v1 had no level column).
void WriteStreamingSnapshot(Mesh *pm) {
  auto *pack = pm->pmb_pack;
  auto &ind = pm->mb_indcs;
  auto gas = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pack->phydro->u0);
  auto pr = Kokkos::create_mirror_view_and_copy(HostMemSpace(),
                                               pack->ppart->prtcl_rdata);
  auto pi = Kokkos::create_mirror_view_and_copy(HostMemSpace(),
                                               pack->ppart->prtcl_idata);
  int ncell = pack->nmb_thispack*ind.nx1*ind.nx2;
  int npart = pack->ppart->nprtcl_thispack;
  std::vector<double> cells;
  std::vector<double> particles;
  cells.reserve(8*ncell);
  particles.reserve(8*npart);
  for (int m=0; m<pack->nmb_thispack; ++m) {
    const auto &size = pack->pmb->mb_size.h_view(m);
    for (int j=ind.js; j<=ind.je; ++j) {
      for (int i=ind.is; i<=ind.ie; ++i) {
        cells.insert(cells.end(), {size.x1min + (i-ind.is+0.5)*size.dx1,
            size.x2min + (j-ind.js+0.5)*size.dx2, size.dx1, size.dx2,
            gas(m,IDN,ind.ks,j,i), gas(m,IM1,ind.ks,j,i),
            gas(m,IM2,ind.ks,j,i), gas(m,IM3,ind.ks,j,i)});
      }
    }
  }
  for (int p=0; p<npart; ++p) {
    particles.insert(particles.end(), {pr(IPX,p), pr(IPY,p), pr(IPM,p),
        pr(IPVX,p), pr(IPVY,p), pr(IPVZ,p), static_cast<double>(GetTag(pi,p)),
        static_cast<double>(pi(PLEV,p))});
  }
  char number[32];
  std::snprintf(number, sizeof(number), ".%05d.lina", snapshot_number_++);
  if (lina_pin_ != nullptr) lina_pin_->SetInteger("problem", "rst_snapshot_number", snapshot_number_);
  std::string filename = snapshot_basename_ + number;
  FILE *file = std::fopen(filename.c_str(), "wb");
  if (file == nullptr) {
    std::cerr << "Cannot open LinA snapshot " << filename << std::endl;
    std::exit(EXIT_FAILURE);
  }
  bool ok = std::fprintf(file, "AthenaK LinA snapshot v2 f64-native\n"
      "%.17g %d %d %d\n", pm->time, pm->ncycle, ncell, npart) > 0;
  ok = (std::fwrite(cells.data(), sizeof(double), cells.size(), file)
        == cells.size()) && ok;
  ok = (std::fwrite(particles.data(), sizeof(double), particles.size(), file)
        == particles.size()) && ok;
  ok = (std::fclose(file) == 0) && ok;
  if (!ok) {
    std::cerr << "Failed writing LinA snapshot " << filename << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

//----------------------------------------------------------------------------------------
//! \fn SolveNSH2
//! \brief Single-species NSH drift equilibrium (specialization of the solver in
//! dust_setup.cpp): with tau = taus*omega0 dimensionless and kappa2 = 2*(2-q),
//! the closed-form solution of the 4x4 linear system.

void SolveNSH2(const Real omega0, const Real qshear, const Real ax,
               const Real eps, const Real taus,
               Real &ugx, Real &ugp, Real &vx, Real &vp) {
  // solve by direct 4x4 Gaussian elimination for robustness
  const int n = 4;
  Real a[4][5] = {};
  Real it = 1.0/taus;
  // unknowns [u_x, u_phi, v_x, v_phi]
  a[0][0] = -eps*it; a[0][1] = 2.0*omega0; a[0][2] = eps*it; a[0][4] = -ax;
  a[1][0] = -(2.0-qshear)*omega0; a[1][1] = -eps*it; a[1][3] = eps*it;
  a[2][0] = it; a[2][2] = -it; a[2][3] = 2.0*omega0;
  a[3][1] = it; a[3][2] = -(2.0-qshear)*omega0; a[3][3] = -it;
  for (int c=0; c<n; ++c) {
    int piv = c;
    for (int r=c+1; r<n; ++r) {
      if (fabs(a[r][c]) > fabs(a[piv][c])) {piv = r;}
    }
    for (int cc=0; cc<=n; ++cc) {std::swap(a[c][cc], a[piv][cc]);}
    for (int r=c+1; r<n; ++r) {
      Real f = a[r][c]/a[c][c];
      for (int cc=c; cc<=n; ++cc) {a[r][cc] -= f*a[c][cc];}
    }
  }
  Real x[4];
  for (int r=n-1; r>=0; --r) {
    Real sum = a[r][4];
    for (int cc=r+1; cc<n; ++cc) {sum -= a[r][cc]*x[cc];}
    x[r] = sum/a[r][r];
  }
  ugx = x[0]; ugp = x[1]; vx = x[2]; vp = x[3];
}

//----------------------------------------------------------------------------------------
//! \fn NoiseGaussian
//! \brief Two independent standard normal deviates from a counter-based hash of
//! (seed, global lattice index): splitmix64 -> two uniforms -> Box-Muller.  Depends only on
//! the particle's global lattice site, so the realization is independent of the
//! MeshBlock layout and the rank count.

KOKKOS_INLINE_FUNCTION
uint64_t SplitMix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30))*0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27))*0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

KOKKOS_INLINE_FUNCTION
void NoiseGaussian(uint64_t seed, uint64_t id, Real &g1, Real &g2) {
  const uint64_t h1 = SplitMix64(seed ^ SplitMix64(2*id));
  const uint64_t h2 = SplitMix64(seed ^ SplitMix64(2*id + 1));
  // 53-bit uniforms in (0, 1]
  const Real u1 = (static_cast<Real>(h1 >> 11) + 1.0)*(1.0/9007199254740992.0);
  const Real u2 = static_cast<Real>(h2 >> 11)*(1.0/9007199254740992.0);
  const Real r = sqrt(-2.0*log(u1)), th = 6.283185307179586477*u2;
  g1 = r*cos(th);
  g2 = r*sin(th);
}

//----------------------------------------------------------------------------------------
//! \fn TSCNoiseFactor
//! \brief rms of drho_p/rho_p0 per cell for unit rms displacement (in cell units, independent
//! in x and z) of an n x n per-cell quiet-start lattice deposited with TSC:
//!   drho/rho0 = (1/n^2) sum_p [W'(u_x) W(u_z) xi_x + W(u_x) W'(u_z) xi_z],
//! so rms = sqrt(2 S0 S1)/n^2 with S0 = sum_q W(u_q)^2, S1 = sum_q W'(u_q)^2 over the 1-D
//! lattice offsets u_q = (q + 1/2)/n - 1/2 from the cell centre (n = 2: 0.4918).

Real TSCNoiseFactor(const int n) {
  Real s0 = 0.0, s1 = 0.0;
  for (int q = -3*n; q <= 3*n; ++q) {
    const Real u = (static_cast<Real>(q) + 0.5)/static_cast<Real>(n) - 0.5;
    const Real a = std::fabs(u);
    Real w = 0.0, dw = 0.0;
    if (a < 0.5) {
      w = 0.75 - a*a;  dw = 2.0*a;
    } else if (a < 1.5) {
      w = 0.5*(1.5 - a)*(1.5 - a);  dw = 1.5 - a;
    }
    s0 += w*w;
    s1 += dw*dw;
  }
  return std::sqrt(2.0*s0*s1)/static_cast<Real>(n*n);
}

//----------------------------------------------------------------------------------------
//! \fn StreamingEps
//! \brief the dust-to-gas ratio of the single species, <dust>/epsilon_1

Real StreamingEps(ParameterInput *pin) {
  dust::RequireDiscreteSpecies(pin, "streaming_linear");
  const dust::SpeciesTable &spt = dust::Species(pin);
  if (spt.nspecies != 1 || spt.abundance != "epsilon") {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "streaming_linear: one dust species with <dust>/epsilon_1" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  return static_cast<Real>(spt.value[0]);
}

//----------------------------------------------------------------------------------------
//! \fn CacheNSH
//! \brief NSH background for the history's peak-amplitude
//! columns; called at start AND on restart, where the generator returns before its own solve.

void CacheNSH(ParameterInput *pin, MeshBlockPack *pmbp) {
  if (pmbp->pdust == nullptr || pmbp->pdust->nspecies != 1 ||
      !pin->DoesBlockExist("shearing_box")) return;
  Real omega0 = pin->GetReal("shearing_box","omega0");
  Real qshear = pin->GetReal("shearing_box","qshear");
  Real eps = StreamingEps(pin);
  Real ax = 2.0*omega0*pin->GetReal("problem","etavk");
  SolveNSH2(omega0, qshear, ax, eps, pmbp->pdust->taus.h_view(0), ugx_, ugp_, vnx_, vnp_);
  rhop0_ = eps*rho0_;
}

} // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::StreamingLinear()
//! \brief Problem Generator for linear streaming-instability eigenmodes

void ProblemGenerator::StreamingLinear(ParameterInput *pin, const bool restart) {
  // in 3-D the mode lies in the x1-x3 plane (x2 the azimuth, the state uniform in x2);
  // StreamingLinearHistory also projects the 3-D point-particle lattice with x3 vertical
  user_hist_func = (pmy_mesh_->three_d && pmy_mesh_->pmb_pack->pdust != nullptr &&
                    pmy_mesh_->pmb_pack->pdust->Clouds3D()) ? StreamingLinearHistory3D
                                                           : StreamingLinearHistory;
  // dynamic mesh: scheduled refinement request
  if (pmy_mesh_->adaptive && pin->DoesBlockExist("dust")) {
    dust::SetupScheduledRefinement(pin);
    user_ref_func = dust::ScheduledRefinement;
    // optional: refine on the dust density instead of the schedule
    if (dust::GetAmrDensityTrigger(pin)) {
      dust::SetupDensityTrigger(pin);
      user_ref_func = dust::DensityRefinement;
    }
    if (pin->GetOrAddBoolean("problem", "prescribed_gas", false)) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<problem>/prescribed_gas keeps a copy of the mesh layout and is not "
                << "available with adaptive refinement" << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }
  // <problem>/kx0_filter (diagnostic): with <problem>/user_srcs = true,
  // remove the z-dependent k_x = 0 part of the gas radial momentum every stage
  if (pin->GetOrAddBoolean("problem", "kx0_filter", false)) user_srcs_func = StreamingKx0Filter;
  kx0_filter_phi = pin->GetOrAddBoolean("problem", "kx0_filter_phi", false);
  kx0_filter_tstart = pin->GetOrAddReal("problem", "kx0_filter_tstart", 0.0);
  // cache mode parameters for the history function (also needed on restart)
  kx_ = pin->GetReal("problem","kx");
  kz_ = pin->GetReal("problem","kz");
  rho0_ = pin->GetOrAddReal("problem","rho0",1.0);
  snapshots_ = pin->GetOrAddBoolean("problem", "double_precision_snapshots", false);
  if (snapshots_) {
    if (global_variable::nranks != 1 ||
        !pin->GetOrAddBoolean("problem", "user_hist", false)) {
      std::cerr << "LinA snapshots require a single-rank run with user_hist=true"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    snapshot_basename_ = pin->GetString("job", "basename");
    snapshot_number_ = 0;
    snapshot_every_ = std::max(1, pin->GetOrAddInteger("problem", "snapshot_every", 1));
    snapshot_calls_ = 0;
  }
  if (restart && pin->GetOrAddBoolean("problem", "prescribed_gas", false)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<problem>/prescribed_gas (diagnostic) requires a fresh run" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  lina_pin_ = pin;
  {
    const std::string cs = pin->GetOrAddString("problem", "cold_start", "radial");
    dispersion_ = pin->GetOrAddBoolean("problem", "dispersion_hist", cs == "noise");
    if (dispersion_ && (pmy_mesh_->three_d || (pmy_mesh_->pmb_pack->pdust != nullptr &&
        pmy_mesh_->pmb_pack->pdust->smr_transfer_mode == DustSMRTransfer::refinable_cloud))) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<problem>/dispersion_hist (and cold_start = noise) need the 2-D point-"
                << "particle lattice" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    dispersion_file_ = pin->GetString("job", "basename") + ".disp";
  }
  if (restart) {
    // native restart: gas, particles and the dust counters come from the
    // file; here only what the history function needs
    if (snapshots_) {
      snapshot_number_ = pin->GetOrAddInteger("problem", "rst_snapshot_number", 0);
      snapshot_calls_ = pin->GetOrAddInteger("problem", "rst_snapshot_calls", 0);
    }
    MeshBlockPack *pr = pmy_mesh_->pmb_pack;
    if (pr->pdust != nullptr) {
      cloud_mode_ = (pr->pdust->smr_transfer_mode == DustSMRTransfer::refinable_cloud);
      if (cloud_mode_) {
        cloud_root_dx1_ = pr->pdust->cloud_geometry.root_dx1;
        cloud_root_dx2_ = pmy_mesh_->three_d ? pr->pdust->leaf_traversal3d.root_dx3
                                             : pr->pdust->cloud_geometry.root_dx2;
      }
    }
    CacheNSH(pin, pr);
    return;
  }

  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->phydro == nullptr || pmbp->ppart == nullptr || pmbp->pdust == nullptr ||
      !(pin->DoesBlockExist("shearing_box"))) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Streaming test requires <hydro>, <particles>, <dust>, <shearing_box>"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // also a 3-D shearing box (x1 radial, x2 azimuthal, x3 vertical), the mode independent
  // of x2, with the lattice (point particles; none of the 2-D diagnostics below).
  // Refinable clouds in 3-D: their setup is the 3-D branch below
  const bool lina3d = pmy_mesh_->three_d;
  if (pmbp->pdust->nspecies != 1 ||
      (lina3d && ((pmbp->pdust->smr_transfer_mode == DustSMRTransfer::refinable_cloud &&
                   !pmbp->pdust->Clouds3D()) ||
                  pin->GetOrAddBoolean("problem", "prescribed_gas", false) ||
                  pin->GetOrAddBoolean("problem", "double_precision_snapshots", false) ||
                  pin->GetOrAddBoolean("problem", "kx0_filter", false)))) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Streaming test requires a single dust species; in 3-D the lattice or 3-D "
              << "refinable clouds, without the 2-D diagnostics" << std::endl;
    std::exit(EXIT_FAILURE);
  }

  // mode parameters (from the external eigensolver)
  Real kx = kx_, kz = kz_, rho0 = rho0_;
  Real omega0 = pin->GetReal("shearing_box","omega0");
  Real qshear = pin->GetReal("shearing_box","qshear");
  Real etavk = pin->GetReal("problem","etavk");
  Real eps  = StreamingEps(pin);
  Real taus = pmbp->pdust->taus.h_view(0);
  // particle cold start (see the file header)
  std::string cold_start = pin->GetOrAddString("problem","cold_start","radial");
  if (cold_start != "radial" && cold_start != "yj07" && cold_start != "noise") {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<problem>/cold_start must be 'radial', 'yj07' or 'noise', not '"
              << cold_start << "'" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  const bool yj07 = (cold_start == "yj07");
  const bool noise = (cold_start == "noise");
  // eigenmode amplitudes: required for a seeded mode, optional (default 0) with noise
  auto amp = [&](const char *key) {
    return noise ? pin->GetOrAddReal("problem", key, 0.0) : pin->GetReal("problem", key);
  };
  Real wr = amp("omega_re");   // (unused at t=0, kept for reference)
  (void) wr;
  // complex amplitudes (code units): gas density, gas velocities, dust density (real
  // normalization), dust velocities
  Real Agr = amp("drhog_re"), Agi = amp("drhog_im");
  Real Uxr = amp("dugx_re"),  Uxi = amp("dugx_im");
  Real Upr = amp("dugp_re"),  Upi = amp("dugp_im");
  Real Uzr = amp("dugz_re"),  Uzi = amp("dugz_im");
  Real Apr = amp("drhop_re");
  Real Vxr = amp("dvpx_re"),  Vxi = amp("dvpx_im");
  Real Vpr = amp("dvpp_re"),  Vpi = amp("dvpp_im");
  Real Vzr = amp("dvpz_re"),  Vzi = amp("dvpz_im");
  if (noise && (Agr != 0.0 || Agi != 0.0 || Uxr != 0.0 || Uxi != 0.0 || Upr != 0.0 ||
                Upi != 0.0 || Uzr != 0.0 || Uzi != 0.0 || Apr != 0.0 || Vxr != 0.0 ||
                Vxi != 0.0 || Vpr != 0.0 || Vpi != 0.0 || Vzr != 0.0 || Vzi != 0.0)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<problem>/cold_start = noise seeds no eigenmode: remove the mode "
              << "amplitudes (drhog_re ... dvpz_im) from <problem>" << std::endl;
    std::exit(EXIT_FAILURE);
  }

  // radial forcing consistency check (const_accel on the gas)
  Real ax = 2.0*omega0*etavk;
  {
    bool ok = pin->GetOrAddBoolean("hydro_srcterms","const_accel",false);
    Real val = ok ? pin->GetReal("hydro_srcterms","const_accel_val") : 0.0;
    int dir = ok ? pin->GetInteger("hydro_srcterms","const_accel_dir") : 0;
    if (!ok || dir != 1 || fabs(val - ax) > 1.0e-12*fabs(ax)) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Streaming test requires <hydro_srcterms> const_accel "
                << "with const_accel_dir = 1 and const_accel_val = 2*omega0*etavk = "
                << ax << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }

  // NSH background drift
  Real ugx, ugp, vnx, vnp;
  SolveNSH2(omega0, qshear, ax, eps, taus, ugx, ugp, vnx, vnp);

  CacheNSH(pin, pmbp);

  // YJ07 App. C: cos(kx x) cos(kz z) = [cos(k+.x) + cos(k-.x)]/2, k+- = (kx, +-kz); each
  // plane wave of relative amplitude a = A/2 is seeded by
  //   xi = -(k/k^2) a sin(k.x0) + (k/(2 k^2)) a^2 sin(2 k.x0)       (eqs. C2, C6)
  // -> the radial and vertical shifts of the lattice site (x0, z0)
  const Real yj_a = 0.5*Apr/(eps*rho0);
  const Real yj_k2 = kx*kx + kz*kz;
  auto yj07_shift = KOKKOS_LAMBDA(Real x0, Real z0, Real &xi_x, Real &xi_z) {
    Real php = kx*x0 + kz*z0, phm = kx*x0 - kz*z0;
    Real c1 = yj_a/yj_k2, c2 = 0.5*yj_a*yj_a/yj_k2;
    xi_x = kx*(-c1*(sin(php) + sin(phm)) + c2*(sin(2.0*php) + sin(2.0*phm)));
    xi_z = kz*(-c1*(sin(php) - sin(phm)) + c2*(sin(2.0*php) - sin(2.0*phm)));
  };

  // the 3-D LinA (x1 radial, x2 azimuthal, x3 vertical; the state uniform in x2):
  // refinable clouds on the root lattice (npar1d^2 per root cell in x1-x3, one per root cell in
  // x2), split to the leaves, the seed imprinted after the split with seed_after_split
  if (noise && (lina3d ||
                pmbp->pdust->smr_transfer_mode == DustSMRTransfer::refinable_cloud ||
                pin->GetOrAddBoolean("problem", "prescribed_gas", false))) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<problem>/cold_start = noise: 2-D point-particle lattice only (no clouds, "
              << "3-D or prescribed_gas)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (pmy_mesh_->three_d && pmbp->pdust->Clouds3D()) {
    if (yj07) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<problem>/cold_start = yj07 is not implemented for 3-D clouds" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    for (const char *key : {"prescribed_gas", "kx0_filter", "double_precision_snapshots"}) {
      if (pin->GetOrAddBoolean("problem", key, false)) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                  << "<problem>/" << key << " is not available in 3-D" << std::endl;
        std::exit(EXIT_FAILURE);
      }
    }
    auto &ind3 = pmy_mesh_->mb_indcs;
    const int is3 = ind3.is, ie3 = ind3.ie, js3 = ind3.js, je3 = ind3.je;
    const int ks3 = ind3.ks, ke3 = ind3.ke, n1 = ind3.nx1, n3 = ind3.nx3;
    const int nmb3 = pmbp->nmb_thispack;
    auto &ug = pmbp->phydro->u0;
    auto &msz3 = pmbp->pmb->mb_size;
    par_for("stream_gas3d", DevExeSpace(),0,(nmb3-1),ks3,ke3,js3,je3,is3,ie3,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real x = CellCenterX(i-is3, n1, msz3.d_view(m).x1min, msz3.d_view(m).x1max);
      Real z = CellCenterX(k-ks3, n3, msz3.d_view(m).x3min, msz3.d_view(m).x3max);
      Real ce = cos(kx*x), se = sin(kx*x);
      Real cz = cos(kz*z), sz = sin(kz*z);
      Real rho = rho0 + (Agr*ce - Agi*se)*cz;
      Real ux  = ugx  + (Uxr*ce - Uxi*se)*cz;
      Real up  = ugp  + (Upr*ce - Upi*se)*cz;
      Real uz  =      - (Uzr*se + Uzi*ce)*sz;
      ug(m,IDN,k,j,i) = rho;
      ug(m,IM1,k,j,i) = rho*ux;
      ug(m,IM2,k,j,i) = rho*up;   // azimuthal (x2) component
      ug(m,IM3,k,j,i) = rho*uz;   // vertical (x3) component
    });
    particles::Particles *ppar = pmbp->ppart;
    auto &pr = ppar->prtcl_rdata;
    auto &pi = ppar->prtcl_idata;
    const Real ppc = static_cast<Real>(dust::RootPpc(pin));   // ppc_1
    const int npar1d = static_cast<int>(std::lround(std::sqrt(ppc)));
    if (npar1d*npar1d != static_cast<int>(std::lround(ppc)) ||
        pmbp->pdust->smr_transfer_mode != DustSMRTransfer::refinable_cloud) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "3-D streaming test: refinable clouds and <dust>/ppc_1 a perfect square "
                << "(the x1-x3 sub-lattice of each root cell)" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    const int ppc_int = npar1d*npar1d;
    const Real lshift = pin->GetOrAddReal("problem", "lattice_shift", 0.0);
    const Real lshiftz = pin->GetOrAddReal("problem", "lattice_shift_z", 0.0);
    const bool seed_after = pin->GetOrAddBoolean("problem", "seed_after_split", false);
    const Real rhop0 = eps*rho0;
    const auto &lt3 = pmbp->pdust->leaf_traversal3d;
    const Real hx = lt3.root_dx1, hy = lt3.root_dx2, hz = lt3.root_dx3;
    cloud_mode_ = true;
    cloud_root_dx1_ = hx;
    cloud_root_dx2_ = hz;
    auto imprint = [&](auto &h, int p, Real x0, Real y0, Real z0) {
      Real ce = std::cos(kx*x0), se = std::sin(kx*x0);
      Real cz = std::cos(kz*z0), sz = std::sin(kz*z0);
      h(IPX,p) = x0 - (Apr/(kx*rhop0))*se*cz;
      h(IPY,p) = y0;
      h(IPZ,p) = z0;
      h(IPX1,p) = h(IPX,p); h(IPY1,p) = y0; h(IPZ1,p) = z0;
      h(IPVX,p) = vnx + (Vxr*ce - Vxi*se)*cz;
      h(IPVY,p) = vnp + (Vpr*ce - Vpi*se)*cz;   // azimuthal
      h(IPVZ,p) =     - (Vzr*se + Vzi*ce)*sz;   // vertical
      h(IPVX1,p) = h(IPVX,p); h(IPVY1,p) = h(IPVY,p); h(IPVZ1,p) = h(IPVZ,p);
    };
    auto &mblev = pmbp->pmb->mb_lev;
    std::vector<int> first(nmb3 + 1, 0), nr1(nmb3), nr2(nmb3), nr3(nmb3);
    for (int m=0; m<nmb3; ++m) {
      const int ratio = 1 << (mblev.h_view(m) - pmy_mesh_->root_level);
      if ((ind3.nx1 % ratio) != 0 || (ind3.nx2 % ratio) != 0 || (ind3.nx3 % ratio) != 0) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                  << "refinable_cloud lattice requires MeshBlocks that contain whole root cells"
                  << std::endl;
        std::exit(EXIT_FAILURE);
      }
      nr1[m] = ind3.nx1/ratio; nr2[m] = ind3.nx2/ratio; nr3[m] = ind3.nx3/ratio;
      first[m+1] = first[m] + ppc_int*nr1[m]*nr2[m]*nr3[m];
    }
    const int nlattice = first[nmb3];
    Kokkos::realloc(pr, ppar->nrdata, nlattice);
    Kokkos::realloc(pi, ppar->nidata, nlattice);
    auto hr = Kokkos::create_mirror_view(pr);
    auto hi = Kokkos::create_mirror_view(pi);
    const Real taus0 = taus;
    for (int m=0; m<nmb3; ++m) {
      const auto &size = msz3.h_view(m);
      for (int q=0; q<first[m+1]-first[m]; ++q) {
        const int p = first[m] + q;
        const int c = q/ppc_int, sub = q - c*ppc_int;
        const int ip = sub % npar1d, kp = sub/npar1d;
        const int i = c % nr1[m], j = (c/nr1[m]) % nr2[m], kk = c/(nr1[m]*nr2[m]);
        const Real x0 = size.x1min + (i + lshift + (ip + 0.5)/static_cast<Real>(npar1d))*hx;
        const Real y0 = size.x2min + (j + 0.5)*hy;
        const Real z0 = size.x3min + (kk + lshiftz + (kp + 0.5)/static_cast<Real>(npar1d))*hz;
        hi(PGID,p) = pmbp->gids + m;
        SetTag(hi, p, static_cast<std::uint64_t>(p)*global_variable::nranks +
                      global_variable::my_rank);   // unique over ranks
        hi(PSP,p) = 0;
        hi(PLEV,p) = 0;
        for (int col=0; col<ppar->nrdata; ++col) hr(col,p) = 0.0;
        hr(IPTS,p) = taus0;
        hr(IPM,p) = eps*rho0*hx*hy*hz/ppc_int;
        if (seed_after) {
          hr(IPX,p) = x0; hr(IPY,p) = y0; hr(IPZ,p) = z0;
          hr(IPX1,p) = x0; hr(IPY1,p) = y0; hr(IPZ1,p) = z0;
          hr(IPVX,p) = vnx; hr(IPVY,p) = vnp;
          hr(IPVX1,p) = vnx; hr(IPVY1,p) = vnp;
        } else {
          imprint(hr, p, x0, y0, z0);
        }
      }
    }
    Kokkos::deep_copy(pr, hr);
    Kokkos::deep_copy(pi, hi);
    ppar->nprtcl_thispack = nlattice;
    pmy_mesh_->nprtcl_thisrank = nlattice;
    pmy_mesh_->nprtcl_eachrank[global_variable::my_rank] = nlattice;
    pmy_mesh_->nprtcl_total = nlattice;
#if MPI_PARALLEL_ENABLED
    if (global_variable::nranks > 1) {
      MPI_Allgather(&nlattice, 1, MPI_INT, pmy_mesh_->nprtcl_eachrank, 1, MPI_INT, MPI_COMM_WORLD);
      pmy_mesh_->nprtcl_total = particles::TotalCount(pmy_mesh_->nprtcl_eachrank,
                                                      global_variable::nranks);
    }
#endif
    pmbp->pdust->EnsureNextTag();
    pmbp->pdust->SplitToLeaves();
    if (seed_after) {
      auto h2 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), ppar->prtcl_rdata);
      auto i2 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), ppar->prtcl_idata);
      const auto &msz = pmy_mesh_->mesh_size;
      const Real len1 = msz.x1max - msz.x1min, len3 = msz.x3max - msz.x3min;
      for (int p=0; p<ppar->nprtcl_thispack; ++p) {
        imprint(h2, p, h2(IPX,p), h2(IPY,p), h2(IPZ,p));
        Real x = h2(IPX,p), y = h2(IPY,p), z = h2(IPZ,p);
        if (x < msz.x1min) x += len1;
        if (x >= msz.x1max) x -= len1;
        if (z < msz.x3min) z += len3;
        if (z >= msz.x3max) z -= len3;
        h2(IPX,p) = x; h2(IPX1,p) = x; h2(IPZ,p) = z; h2(IPZ1,p) = z;
        // several ranks: the block (and rank) from the position below (RouteToOwnerBlocks)
        if (global_variable::nranks > 1) continue;
        int owner = -1;
        for (int m=0; m<nmb3 && owner<0; ++m) {
          const auto &size = msz3.h_view(m);
          if (x >= size.x1min && x < size.x1max && y >= size.x2min && y < size.x2max &&
              z >= size.x3min && z < size.x3max) owner = m;
        }
        if (owner < 0) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "seed_after_split: particle outside every MeshBlock"
                    << std::endl;
          std::exit(EXIT_FAILURE);
        }
        i2(PGID,p) = pmbp->gids + owner;
      }
      Kokkos::deep_copy(ppar->prtcl_rdata, h2);
      Kokkos::deep_copy(ppar->prtcl_idata, i2);
      if (global_variable::nranks > 1) pmbp->pdust->ResetPGIDFromPositions("seed_after_split");
    }
    long long nroot = nlattice, nsplit = ppar->nprtcl_thispack;
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &nroot, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &nsplit, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
    if (global_variable::my_rank == 0) {
      std::cout << "# refinable_cloud lattice (3-D): " << nroot << " root clouds -> "
                << nsplit << " particles after the initial split"
                << (seed_after ? ", seed imprinted after the split" : "") << std::endl;
    }
    const Real vmax3 = std::max({fabs(vnx), fabs(vnp), 1.0e-30});
    ppar->dtnew = std::min({msz3.h_view(0).dx1, msz3.h_view(0).dx2, msz3.h_view(0).dx3})/vmax3;
    return;
  }

  // initialize gas: NSH background + eigenmode at t=0
  auto &indcs = pmy_mesh_->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb = pmbp->nmb_thispack;
  int nx1 = indcs.nx1, nx2 = indcs.nx2;
  auto &u0 = pmbp->phydro->u0;
  auto &mbsize = pmbp->pmb->mb_size;
  const int nx3g = indcs.nx3;
  par_for("stream_gas", DevExeSpace(),0,(nmb-1),ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real x = CellCenterX(i-is, nx1, mbsize.d_view(m).x1min, mbsize.d_view(m).x1max);
    Real z = lina3d ? CellCenterX(k-ks, nx3g, mbsize.d_view(m).x3min, mbsize.d_view(m).x3max)
                    : CellCenterX(j-js, nx2, mbsize.d_view(m).x2min, mbsize.d_view(m).x2max);
    Real ce = cos(kx*x), se = sin(kx*x);
    Real cz = cos(kz*z), sz = sin(kz*z);
    Real rho = rho0 + (Agr*ce - Agi*se)*cz;
    Real ux  = ugx  + (Uxr*ce - Uxi*se)*cz;
    Real up  = ugp  + (Upr*ce - Upi*se)*cz;
    Real uz  =      - (Uzr*se + Uzi*ce)*sz;
    u0(m,IDN,k,j,i) = rho;
    u0(m,IM1,k,j,i) = rho*ux;
    u0(m,IM2,k,j,i) = lina3d ? rho*up : rho*uz;   // 2-D: vertical (x2); 3-D: azimuthal
    u0(m,IM3,k,j,i) = lina3d ? rho*uz : rho*up;
  });

  // Diagnostic prescribed gas: the gas is the analytic
  // eigenmode at all times, as cell averages over every cell (ghosts included),
  //   f(x,z,t) = [Re f~ cos(kx x - wR t) - Im f~ sin(kx x - wR t)] e^{st} cos(kz z)
  // (odd fields with sin(kz z)); products rho*u are formed from the cell averages (the
  // neglected sub-cell covariance is second order in the perturbation).  The dust is
  // advanced by the usual PC2 gather and kick against this field and does not act on
  // the gas (back_reaction = false).  Requires coupling = pc2.
  if (pin->GetOrAddBoolean("problem", "prescribed_gas", false)) {
    auto *pdust = pmbp->pdust;
    if (pdust->back_reaction || pdust->coupling != DustCoupling::pc2) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<problem>/prescribed_gas requires <dust>/back_reaction = "
                << "false and <dust>/coupling = pc2" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    Real srate = pin->GetReal("problem", "growth_rate");
    Real wrate = pin->GetReal("problem", "omega_re");
    int nmb_ = nmb;
    int is_ = is, js_ = js;
    auto mbsize_ = mbsize;
    pdust->prescribed_gas = [=](Real t, DvceArray5D<Real> &u) {
      Real amp = std::exp(srate*t), phase = wrate*t;
      int n2 = u.extent_int(2), n3 = u.extent_int(3), n4 = u.extent_int(4);
      par_for("prescribed_gas", DevExeSpace(), 0, nmb_-1, 0, n2-1, 0, n3-1, 0, n4-1,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        Real dx = mbsize_.d_view(m).dx1, dz = mbsize_.d_view(m).dx2;
        Real xc = mbsize_.d_view(m).x1min + (i - is_ + 0.5)*dx;
        Real zc = mbsize_.d_view(m).x2min + (j - js_ + 0.5)*dz;
        // cell average of cos/sin(k x + c) = cos/sin(k x_c + c) sin(k dx/2)/(k dx/2)
        Real fx = sin(0.5*kx*dx)/(0.5*kx*dx), fz = sin(0.5*kz*dz)/(0.5*kz*dz);
        Real ce = amp*fx*cos(kx*xc - phase), se = amp*fx*sin(kx*xc - phase);
        Real cz = fz*cos(kz*zc), sz = fz*sin(kz*zc);
        Real rho = rho0 + (Agr*ce - Agi*se)*cz;
        Real ux  = ugx  + (Uxr*ce - Uxi*se)*cz;
        Real up  = ugp  + (Upr*ce - Upi*se)*cz;
        Real uz  =      - (Uzr*se + Uzi*ce)*sz;
        u(m,IDN,k,j,i) = rho;
        u(m,IM1,k,j,i) = rho*ux;
        u(m,IM2,k,j,i) = rho*uz;
        u(m,IM3,k,j,i) = rho*up;
      });
    };
    if (global_variable::my_rank == 0) {
      std::cout << "# streaming_linear: prescribed analytic gas (s = " << srate
                << ", wR = " << wrate << "), dust back-reaction off" << std::endl;
    }
  }

  // initialize particles: quiet-start lattice displaced radially to imprint the dust
  // density wave, with velocities = NSH + eigenmode evaluated at the unperturbed
  // positions. For ppc > 1, the ppc = Npar^2 particles of each cell are placed on an
  // Npar x Npar subcell lattice (as in classic Athena's streaming2d, parnumcell) so
  // they are genuinely distinct phase-space samples, not coincident copies.
  particles::Particles *ppar = pmbp->ppart;
  int npart = ppar->nprtcl_thispack;
  auto &pr = ppar->prtcl_rdata;
  auto &pi = ppar->prtcl_idata;
  auto gids = pmbp->gids;
  int npart_permb = npart/nmb;
  int ncells = indcs.nx1*indcs.nx2*indcs.nx3;
  int ppc_int = npart_permb/ncells;
  int npar1d = static_cast<int>(std::round(std::sqrt(static_cast<Real>(ppc_int))));
  if ((npart_permb != ppc_int*ncells) || (npar1d*npar1d != ppc_int)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Streaming test requires <dust>/ppc_1 to be a perfect square "
              << "(1, 4, 9, 16, ...) for the quiet-start subcell lattice" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  Real ppc = static_cast<Real>(dust::RootPpc(pin));   // ppc_1
  // optional radial (and vertical) shift of the quiet-start lattice, in units of the
  // (root) cell: keeps the lattice off the cell faces
  Real lshift = pin->GetOrAddReal("problem", "lattice_shift", 0.0);
  Real lshiftz = pin->GetOrAddReal("problem", "lattice_shift_z", 0.0);
  Real rhop0 = eps*rho0;
  Real taus0 = taus;
  int lnx1 = indcs.nx1, lnx2 = indcs.nx2;

  // Refinable clouds: the quiet-start lattice is the ROOT lattice everywhere (one
  // root-level cloud per root cell, ppc sub-lattice inside it), independent of the
  // local refinement.  Clouds lying inside the fine region are then split by the exact
  // two-scale rule, exactly as they will be at run time, so the refined lattice is
  // built by the same rule as the dynamics.  By default every particle keeps its
  // analytic seed (displacement and velocity) from its parent's lattice site, so a finer
  // region starts with the seed sampled at the root spacing.  With
  // <problem>/seed_after_split = true the unperturbed root lattice is split first and
  // every particle then receives the seed at its own lattice site (diagnostic).
  cloud_mode_ = (pmbp->pdust->smr_transfer_mode == DustSMRTransfer::refinable_cloud);
  if (cloud_mode_) {
    auto &transfer = pmbp->pdust->cloud_geometry;
    const bool seed_after = pin->GetOrAddBoolean("problem", "seed_after_split", false);
    // analytic LinA seed of the particle at lattice site (x0, z0)
    auto imprint = [&](auto &h, int p, Real x0, Real z0) {
      Real ce = std::cos(kx*x0), se = std::sin(kx*x0);
      Real cz = std::cos(kz*z0), sz = std::sin(kz*z0);
      if (yj07) {
        Real xi_x, xi_z;
        yj07_shift(x0, z0, xi_x, xi_z);
        h(IPX,p) = x0 + xi_x;
        h(IPY,p) = z0 + xi_z;
      } else {
        h(IPX,p) = x0 - (Apr/(kx*rhop0))*se*cz;
        h(IPY,p) = z0;
      }
      h(IPX1,p) = h(IPX,p);
      h(IPY1,p) = h(IPY,p);
      h(IPVX,p) = vnx + (Vxr*ce - Vxi*se)*cz;
      h(IPVY,p) =     - (Vzr*se + Vzi*ce)*sz;
      h(IPVZ,p) = vnp + (Vpr*ce - Vpi*se)*cz;
      h(IPVX1,p) = h(IPVX,p);
      h(IPVY1,p) = h(IPVY,p);
      h(IPVZ1,p) = h(IPVZ,p);
    };
    cloud_root_dx1_ = transfer.root_dx1;
    cloud_root_dx2_ = transfer.root_dx2;
    Real hx = transfer.root_dx1, hz = transfer.root_dx2;
    auto &mblev = pmbp->pmb->mb_lev;
    std::vector<int> first(nmb + 1, 0);
    std::vector<int> nroot1(nmb, 0), nroot2(nmb, 0);
    for (int m=0; m<nmb; ++m) {
      int ratio = 1 << (mblev.h_view(m) - pmy_mesh_->root_level);
      if ((lnx1 % ratio) != 0 || (lnx2 % ratio) != 0) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "refinable_cloud lattice requires MeshBlocks that "
                  << "contain whole root cells" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      nroot1[m] = lnx1/ratio;
      nroot2[m] = lnx2/ratio;
      first[m+1] = first[m] + ppc_int*nroot1[m]*nroot2[m];
    }
    int nlattice = first[nmb];
    Kokkos::realloc(pr, ppar->nrdata, nlattice);
    Kokkos::realloc(pi, ppar->nidata, nlattice);
    auto hr = Kokkos::create_mirror_view(pr);
    auto hi = Kokkos::create_mirror_view(pi);
    for (int m=0; m<nmb; ++m) {
      const auto &size = mbsize.h_view(m);
      for (int q=0; q<first[m+1]-first[m]; ++q) {
        int p = first[m] + q;
        int c = q/ppc_int;
        int sub = q - c*ppc_int;
        int ip = sub % npar1d;
        int jp = sub / npar1d;
        int i = c % nroot1[m];
        int j = c / nroot1[m];
        Real x0 = size.x1min + (static_cast<Real>(i) + lshift
                  + (static_cast<Real>(ip) + 0.5)/static_cast<Real>(npar1d))*hx;
        Real z0 = size.x2min + (static_cast<Real>(j) + lshiftz
                  + (static_cast<Real>(jp) + 0.5)/static_cast<Real>(npar1d))*hz;
        hi(PGID,p) = gids + m;
        // unique over the ranks (one rank: p)
        SetTag(hi, p, static_cast<std::uint64_t>(p)*global_variable::nranks + global_variable::my_rank);
        hi(PSP,p) = 0;
        hi(PLEV,p) = 0;
        for (int col=0; col<ppar->nrdata; ++col) hr(col,p) = 0.0;
        hr(IPTS,p) = taus0;
        hr(IPM,p) = eps*rho0*hx*hz/ppc;
        if (seed_after) {   // unperturbed lattice; the seed is imprinted after the split
          hr(IPX,p) = x0;
          hr(IPY,p) = z0;
          hr(IPX1,p) = x0;
          hr(IPY1,p) = z0;
          hr(IPVX,p) = vnx;
          hr(IPVZ,p) = vnp;
          hr(IPVX1,p) = vnx;
          hr(IPVZ1,p) = vnp;
        } else {
          imprint(hr, p, x0, z0);
        }
      }
    }
    Kokkos::deep_copy(pr, hr);
    Kokkos::deep_copy(pi, hi);
    ppar->nprtcl_thispack = nlattice;
    pmy_mesh_->nprtcl_thisrank = nlattice;
    pmy_mesh_->nprtcl_eachrank[global_variable::my_rank] = nlattice;
    pmy_mesh_->nprtcl_total = nlattice;
    {
      // one pass per refinement level: children of the first pass may lie inside a
      // still finer region (the tag counter is set collectively first)
      pmbp->pdust->EnsureNextTag();
      pmbp->pdust->SplitToLeaves();
    }
    if (seed_after) {
      auto h2 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pr);
      auto i2 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pi);
      const auto &msz = pmy_mesh_->mesh_size;
      const Real len1 = msz.x1max - msz.x1min, len2 = msz.x2max - msz.x2min;
      for (int p=0; p<ppar->nprtcl_thispack; ++p) {
        imprint(h2, p, h2(IPX,p), h2(IPY,p));
        Real x = h2(IPX,p), z = h2(IPY,p);
        if (x < msz.x1min) x += len1;
        if (x >= msz.x1max) x -= len1;
        h2(IPX,p) = x;
        h2(IPX1,p) = x;
        // a sub-lattice with lattice_shift_z < 0 can start below the box (ppc = 25 with
        // lattice_shift_z = -0.125 puts its first sub-row at z < x2min)
        if (z < msz.x2min) z += len2;
        if (z >= msz.x2max) z -= len2;
        h2(IPY,p) = z;
        h2(IPY1,p) = z;
        int owner = -1;
        for (int m=0; m<nmb && owner<0; ++m) {
          const auto &size = mbsize.h_view(m);
          if (x >= size.x1min && x < size.x1max && z >= size.x2min && z < size.x2max) {
            owner = m;
          }
        }
        if (owner < 0) {
          // several ranks: a piece in another rank's block keeps its block;
          // the cloud migration of the first cycle moves it
          if (global_variable::nranks > 1) continue;
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "seed_after_split: particle outside every MeshBlock"
                    << std::endl;
          std::exit(EXIT_FAILURE);
        }
        i2(PGID,p) = gids + owner;
      }
      Kokkos::deep_copy(pr, h2);
      Kokkos::deep_copy(pi, i2);
    }
    if (global_variable::my_rank == 0) {
      std::cout << "# refinable_cloud lattice: " << nlattice << " root clouds -> "
                << ppar->nprtcl_thispack << " particles after the initial split"
                << (seed_after ? ", seed imprinted after the split" : "") << std::endl;
    }
  } else {
  int nrdata = ppar->nrdata;
  // cold_start = noise: Gaussian lattice displacements of rms noise_sig (cell units)
  Real noise_sig = 0.0;
  uint64_t noise_seed = 0;
  int nsub1 = 1;     // global sub-lattice sites along x1 (the hash index)
  Real gx1min = pmy_mesh_->mesh_size.x1min, gx2min = pmy_mesh_->mesh_size.x2min;
  if (noise) {
    const Real target = pin->GetOrAddReal("problem", "noise_drhop", 1.0e-6);
    noise_seed = static_cast<uint64_t>(pin->GetOrAddInteger("problem", "noise_seed", 1));
    const Real fac = TSCNoiseFactor(npar1d);
    noise_sig = target/fac;
    nsub1 = pmy_mesh_->mesh_indcs.nx1*npar1d;
    if (pmbp->pdust->deposit != DustDeposit::tsc ||
        pmy_mesh_->multilevel) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<problem>/cold_start = noise is calibrated for the TSC deposit on a "
                << "uniform mesh" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (global_variable::my_rank == 0) {
      std::cout << "# streaming_linear: cold_start = noise (Yang & Zhu 2021), lattice "
                << npar1d << "x" << npar1d << " per cell, Gaussian displacement rms "
                << noise_sig << " cells in x and z, TSC factor " << fac
                << " -> rms drho_p/rho_p0 = " << target << ", seed " << noise_seed
                << std::endl;
    }
  }
  par_for("stream_part", DevExeSpace(),0,(npart-1), KOKKOS_LAMBDA(const int p) {
    int m = p/npart_permb;
    if (m > (nmb-1)) {m = nmb-1;}
    pi(PGID,p) = gids + m;
    int q = p - m*npart_permb;
    int c = q/ppc_int;
    int sub = q - c*ppc_int;
    int ip = sub % npar1d;
    int jp = sub / npar1d;
    int i = c % lnx1;
    int j = (c/lnx1) % lnx2;
    int k = c/(lnx1*lnx2);   // (3-D) the vertical index; the sub-lattice is in x1-x3
    Real dx1 = mbsize.d_view(m).dx1;
    Real dx2 = mbsize.d_view(m).dx2;
    // subcell quiet-start position: cell left edge + (ip+1/2) dx/Npar
    Real x0 = mbsize.d_view(m).x1min + (static_cast<Real>(i) + lshift
              + (static_cast<Real>(ip) + 0.5)/static_cast<Real>(npar1d))*dx1;
    Real z0 = mbsize.d_view(m).x2min + (static_cast<Real>(j) + lshiftz
              + (static_cast<Real>(jp) + 0.5)/static_cast<Real>(npar1d))*dx2;
    Real y0 = 0.0;
    if (lina3d) {
      y0 = mbsize.d_view(m).x2min + (static_cast<Real>(j) + 0.5)*dx2;
      z0 = mbsize.d_view(m).x3min + (static_cast<Real>(k) + lshiftz
           + (static_cast<Real>(jp) + 0.5)/static_cast<Real>(npar1d))*mbsize.d_view(m).dx3;
    }
    Real ce = cos(kx*x0), se = sin(kx*x0);
    Real cz = cos(kz*z0), sz = sin(kz*z0);
    Real zs = z0;
    if (noise) {
      // global sub-lattice site of (x0, z0) -> decomposition-independent realization
      const uint64_t ig = static_cast<uint64_t>(
          floor((x0 - gx1min)/dx1*static_cast<Real>(npar1d)));
      const uint64_t jg = static_cast<uint64_t>(
          floor((z0 - gx2min)/dx2*static_cast<Real>(npar1d)));
      Real g1, g2;
      NoiseGaussian(noise_seed, jg*static_cast<uint64_t>(nsub1) + ig, g1, g2);
      pr(IPX,p) = x0 + noise_sig*dx1*g1;
      zs = z0 + noise_sig*dx2*g2;
    } else if (yj07) {
      Real xi_x, xi_z;
      yj07_shift(x0, z0, xi_x, xi_z);
      pr(IPX,p) = x0 + xi_x;
      zs = z0 + xi_z;
    } else {
      // radial displacement imprinting drho_p = Apr*cos(kx x)*cos(kz z)
      pr(IPX,p) = x0 - (Apr/(kx*rhop0))*se*cz;
    }
    pr(IPY,p) = lina3d ? y0 : zs;
    pr(IPZ,p) = lina3d ? zs : 0.0;
    pi(PSP,p) = 0;
    pi(PLEV,p) = 0;
    pr(IPTS,p) = taus0;
    Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2;
    if (lina3d) vol *= mbsize.d_view(m).dx3;
    pr(IPM,p) = eps*rho0*vol/ppc;
    pr(IPVX,p) = vnx + (Vxr*ce - Vxi*se)*cz;
    const Real vvert = -(Vzr*se + Vzi*ce)*sz, vazim = vnp + (Vpr*ce - Vpi*se)*cz;
    pr(IPVY,p) = lina3d ? vazim : vvert;   // 2-D: vertical (x2); 3-D: azimuthal (x2)
    pr(IPVZ,p) = lina3d ? vvert : vazim;
    pr(IPRX,p) = 0.0;
    pr(IPRY,p) = 0.0;
    pr(IPRZ,p) = 0.0;
  });
  }

  // particle timestep from drift speeds (perturbations are negligible)
  Real vmax = std::max({fabs(vnx), fabs(vnp), 1.0e-30});
  Real dtnew = std::numeric_limits<float>::max();
  auto &msize = pmbp->pmb->mb_size;
  dtnew = std::min(dtnew, msize.h_view(0).dx1/vmax);
  dtnew = std::min(dtnew, msize.h_view(0).dx2/vmax);
  ppar->dtnew = dtnew;

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void StreamingLinearHistory()
//! \brief User history: complex Fourier projections onto the seeded (kx,kz) mode.
//! Records Re/Im of  sum_p m_p e^{-i kx x_p} cos(kz z_p)   (particle mass distribution)
//! and of  sum_cells (rho_g - rho0) e^{-i kx x} cos(kz z) * Vcell  and the same
//! projection of the gas radial momentum. |projection| grows as e^{st}.

void StreamingLinearHistory(HistoryData *pdata, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  particles::Particles *ppar = pmbp->ppart;
  // the peak-amplitude columns 6-13: 2-D point particles only
  const bool peaks = !pm->three_d && !cloud_mode_;
  pdata->nhist = peaks ? 14 : 6;
  pdata->label[0] = "rhop_re";
  pdata->label[1] = "rhop_im";
  pdata->label[2] = "rhog_re";
  pdata->label[3] = "rhog_im";
  pdata->label[4] = "mgx_re";
  pdata->label[5] = "mgx_im";
  if (peaks) {
    pdata->label[6] = "dg_max";
    pdata->label[7] = "dp_max";
    pdata->label[8] = "dugx_max";
    pdata->label[9] = "dvpx_max";
    pdata->label[10] = "dugy_max";
    pdata->label[11] = "dvpy_max";
    pdata->label[12] = "ugz_max";
    pdata->label[13] = "vpz_max";
  }

  Real kx = kx_, kz = kz_, rho0 = rho0_;

  // particle projection
  auto &pr = ppar->prtcl_rdata;
  auto &pi = ppar->prtcl_idata;
  int npart = ppar->nprtcl_thispack;
  bool cloud = cloud_mode_;
  Real hx = cloud_root_dx1_, hz = cloud_root_dx2_;
  Real pre = 0.0, pim = 0.0;
  const bool h3d = pm->three_d;   // the vertical direction is x3 in 3-D
  Kokkos::parallel_reduce("stream_hp",Kokkos::RangePolicy<>(DevExeSpace(),0,npart),
  KOKKOS_LAMBDA(const int &p, Real &re_, Real &im_) {
    Real w = pr(IPM,p)*cos(kz*(h3d ? pr(IPZ,p) : pr(IPY,p)));
    int lobe1 = 0;
    Real cxr = 0.0, cxi = 0.0;
    if (cloud) {
      // hat cloud of half-width ell: Fourier transform sinc^2(k ell/2) per direction;
      // a transition cloud adds 1/3 of its hat displaced by -/+ ell
      int code = pi(PLEV,p);
      Real scale = 1.0/static_cast<Real>(1 << CloudGeometry::CloudLevel(code));
      Real ax = 0.5*kx*hx*scale, az = 0.5*kz*hz*scale;
      Real sx = (ax == 0.0) ? 1.0 : sin(ax)/ax;
      Real sz = (az == 0.0) ? 1.0 : sin(az)/az;
      int l1 = CloudGeometry::CloudLobe1(code);
      int l2 = CloudGeometry::CloudLobe2(code);
      // (lobe 3, both edge children attached: 1/2 at the particle, 1/4 at -/+ ell)
      if (l2 == 3) {
        Real d = hz*scale, z = pr(IPY,p);
        w = pr(IPM,p)*(0.5*cos(kz*z) + 0.25*cos(kz*(z - d)) + 0.25*cos(kz*(z + d)));
      } else if (l2) {
        Real d = ((l2 == 1) ? -hz : hz)*scale;
        w = pr(IPM,p)*((2.0/3.0)*cos(kz*pr(IPY,p)) + (1.0/3.0)*cos(kz*(pr(IPY,p) + d)));
      }
      if (l1 == 3) {
        Real d = hx*scale, x = pr(IPX,p);
        cxr = 0.5*cos(kx*x) + 0.25*cos(kx*(x - d)) + 0.25*cos(kx*(x + d));
        cxi = 0.5*sin(kx*x) + 0.25*sin(kx*(x - d)) + 0.25*sin(kx*(x + d));
        lobe1 = l1;
      } else if (l1) {
        Real d = ((l1 == 1) ? -hx : hx)*scale;
        cxr = (2.0/3.0)*cos(kx*pr(IPX,p)) + (1.0/3.0)*cos(kx*(pr(IPX,p) + d));
        cxi = (2.0/3.0)*sin(kx*pr(IPX,p)) + (1.0/3.0)*sin(kx*(pr(IPX,p) + d));
        lobe1 = l1;
      }
      w *= SQR(sx)*SQR(sz);
    }
    if (lobe1) {
      re_ += w*cxr;
      im_ -= w*cxi;
    } else {
      re_ += w*cos(kx*pr(IPX,p));
      im_ -= w*sin(kx*pr(IPX,p));
    }
  }, Kokkos::Sum<Real>(pre), Kokkos::Sum<Real>(pim));
  pdata->hdata[0] = pre;
  pdata->hdata[1] = pim;

  // gas projections over active cells
  auto &indcs = pm->mb_indcs;
  int is = indcs.is;
  int js = indcs.js;
  int ks = indcs.ks;
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji = nx2*nx1;
  auto &u0 = pmbp->phydro->u0;
  auto &mbsize = pmbp->pmb->mb_size;
  Real gre = 0.0, gim = 0.0, mre = 0.0, mim = 0.0;
  Kokkos::parallel_reduce("stream_hg",Kokkos::RangePolicy<>(DevExeSpace(),0,nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &gr_, Real &gi_, Real &mr_, Real &mi_) {
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;
    Real x = CellCenterX(i-is, nx1, mbsize.d_view(m).x1min, mbsize.d_view(m).x1max);
    Real z = h3d ? CellCenterX(k-ks, nx3, mbsize.d_view(m).x3min, mbsize.d_view(m).x3max)
                 : CellCenterX(j-js, nx2, mbsize.d_view(m).x2min, mbsize.d_view(m).x2max);
    Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2;
    if (h3d) vol *= mbsize.d_view(m).dx3;
    Real wc = vol*cos(kz*z);
    Real drho = u0(m,IDN,k,j,i) - rho0;
    gr_ += drho*wc*cos(kx*x);
    gi_ -= drho*wc*sin(kx*x);
    mr_ += u0(m,IM1,k,j,i)*wc*cos(kx*x);
    mi_ -= u0(m,IM1,k,j,i)*wc*sin(kx*x);
  }, Kokkos::Sum<Real>(gre), Kokkos::Sum<Real>(gim),
     Kokkos::Sum<Real>(mre), Kokkos::Sum<Real>(mim));
  pdata->hdata[2] = gre;
  pdata->hdata[3] = gim;
  pdata->hdata[4] = mre;
  pdata->hdata[5] = mim;

  // ---- peak perturbation amplitudes (the Athena (C) "amp" .dat columns) --------------
  // max over the box of |perturbation| of the eight fields, the twin of Athena (C)'s
  // OutputModeAmplitude (streaming2d_single.c); x radial, y AZIMUTHAL, z vertical as in
  // Athena's .dat (dugy_max <-> dugp_re/im, ugz_max <-> dugz_re/im).  At t = 0 each is |f~|
  // of that field; NOT mode-selective (a grid-scale sideband dominates them first).  The
  // dust density is the module's own deposit, as the dust_total_rho output writes it
  // (DepositScienceFields, mass only, no audit line: collective, once per history output).
  // The framework MPI_SUMs every column, so the maxima are reduced with MPI_MAX and
  // pre-divided by the rank count.
  if (peaks) {
    DvceArray5D<Real> rhop("stream_rhop", 1, 1, 1, 1, 1);
    pmbp->pdust->DepositScienceFields(rhop, false, true);
    Real ugx0 = ugx_, ugp0 = ugp_, rhop0 = rhop0_;
    Real dgm = 0.0, dpm = 0.0, uxm = 0.0, upm = 0.0, uzm = 0.0;
    Kokkos::parallel_reduce("stream_hmax",Kokkos::RangePolicy<>(DevExeSpace(),0,nmkji),
    KOKKOS_LAMBDA(const int &idx, Real &dg_, Real &dp_, Real &ux_, Real &up_, Real &uz_) {
      int m = (idx)/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/nx1;
      int i = (idx - m*nkji - k*nji - j*nx1) + is;
      k += ks;
      j += js;
      Real d = u0(m,IDN,k,j,i);
      dg_ = fmax(dg_, fabs(d - rho0));
      dp_ = fmax(dp_, fabs(rhop(m,0,k,j,i) - rhop0));
      ux_ = fmax(ux_, fabs(u0(m,IM1,k,j,i)/d - ugx0));      // radial
      up_ = fmax(up_, fabs(u0(m,IM3,k,j,i)/d - ugp0));      // azimuthal (r-z: IM3)
      uz_ = fmax(uz_, fabs(u0(m,IM2,k,j,i)/d));             // vertical (NSH value 0)
    }, Kokkos::Max<Real>(dgm), Kokkos::Max<Real>(dpm), Kokkos::Max<Real>(uxm),
       Kokkos::Max<Real>(upm), Kokkos::Max<Real>(uzm));
    Real vnx0 = vnx_, vnp0 = vnp_;
    Real wxm = 0.0, wpm = 0.0, wzm = 0.0;
    Kokkos::parallel_reduce("stream_hpmax",Kokkos::RangePolicy<>(DevExeSpace(),0,npart),
    KOKKOS_LAMBDA(const int &p, Real &wx_, Real &wp_, Real &wz_) {
      wx_ = fmax(wx_, fabs(pr(IPVX,p) - vnx0));             // radial
      wp_ = fmax(wp_, fabs(pr(IPVZ,p) - vnp0));             // azimuthal (r-z: IPVZ)
      wz_ = fmax(wz_, fabs(pr(IPVY,p)));                    // vertical (NSH value 0)
    }, Kokkos::Max<Real>(wxm), Kokkos::Max<Real>(wpm), Kokkos::Max<Real>(wzm));
    Real mx[8] = {dgm, dpm, uxm, wxm, upm, wpm, uzm, wzm};
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, mx, 8, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
    Real rnorm = 1.0/static_cast<Real>(global_variable::nranks);
    for (int n=0; n<8; ++n) {pdata->hdata[6+n] = mx[n]*rnorm;}

    // ---- Yang & Zhu (2021) eqs. (1)-(6) -> <basename>.disp (rank 0) ------------------
    // volume averages over the active cells; the densities about rho0 / rho_p0 (no
    // cancellation at 1e-6), the velocity deviations from the NSH drift (x radial,
    // y azimuthal, z vertical), the gas ones weighted by rho_g/<rho_g> (eqs. 3-4), the dust
    // ones by the particle mass (eq. 6)
    if (dispersion_) {
      Real c[11] = {0.0};   // vol, vol*dg, vol*dg^2, vol*dp, vol*dp^2,
                            // vol*rho*du_{x,y,z}, vol*rho*du_{x,y,z}^2
      Kokkos::parallel_reduce("stream_disp_g1",
      Kokkos::RangePolicy<>(DevExeSpace(),0,nmkji),
      KOKKOS_LAMBDA(const int &idx, Real &v_, Real &g1_, Real &g2_, Real &p1_, Real &p2_) {
        int m = (idx)/nkji;
        int k = (idx - m*nkji)/nji;
        int j = (idx - m*nkji - k*nji)/nx1;
        int i = (idx - m*nkji - k*nji - j*nx1) + is;
        k += ks;
        j += js;
        const Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2;
        const Real dg = u0(m,IDN,k,j,i) - rho0, dp = rhop(m,0,k,j,i) - rhop0;
        v_ += vol;
        g1_ += vol*dg;
        g2_ += vol*dg*dg;
        p1_ += vol*dp;
        p2_ += vol*dp*dp;
      }, Kokkos::Sum<Real>(c[0]), Kokkos::Sum<Real>(c[1]), Kokkos::Sum<Real>(c[2]),
         Kokkos::Sum<Real>(c[3]), Kokkos::Sum<Real>(c[4]));
      Kokkos::parallel_reduce("stream_disp_g2",
      Kokkos::RangePolicy<>(DevExeSpace(),0,nmkji),
      KOKKOS_LAMBDA(const int &idx, Real &x1_, Real &y1_, Real &z1_, Real &x2_, Real &y2_,
                    Real &z2_) {
        int m = (idx)/nkji;
        int k = (idx - m*nkji)/nji;
        int j = (idx - m*nkji - k*nji)/nx1;
        int i = (idx - m*nkji - k*nji - j*nx1) + is;
        k += ks;
        j += js;
        const Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2;
        const Real d = u0(m,IDN,k,j,i);
        const Real dux = u0(m,IM1,k,j,i)/d - ugx0;     // radial
        const Real duy = u0(m,IM3,k,j,i)/d - ugp0;     // azimuthal (r-z: IM3)
        const Real duz = u0(m,IM2,k,j,i)/d;            // vertical
        x1_ += vol*d*dux;  y1_ += vol*d*duy;  z1_ += vol*d*duz;
        x2_ += vol*d*dux*dux;  y2_ += vol*d*duy*duy;  z2_ += vol*d*duz*duz;
      }, Kokkos::Sum<Real>(c[5]), Kokkos::Sum<Real>(c[6]), Kokkos::Sum<Real>(c[7]),
         Kokkos::Sum<Real>(c[8]), Kokkos::Sum<Real>(c[9]), Kokkos::Sum<Real>(c[10]));
      Real q[7] = {0.0};    // sum m, m*dv_{x,y,z}, m*dv_{x,y,z}^2
      Kokkos::parallel_reduce("stream_disp_p",
      Kokkos::RangePolicy<>(DevExeSpace(),0,npart),
      KOKKOS_LAMBDA(const int &p, Real &m_, Real &x1_, Real &y1_, Real &z1_, Real &x2_,
                    Real &y2_, Real &z2_) {
        const Real mp = pr(IPM,p);
        const Real dvx = pr(IPVX,p) - vnx0;            // radial
        const Real dvy = pr(IPVZ,p) - vnp0;            // azimuthal (r-z: IPVZ)
        const Real dvz = pr(IPVY,p);                   // vertical
        m_ += mp;
        x1_ += mp*dvx;  y1_ += mp*dvy;  z1_ += mp*dvz;
        x2_ += mp*dvx*dvx;  y2_ += mp*dvy*dvy;  z2_ += mp*dvz*dvz;
      }, Kokkos::Sum<Real>(q[0]), Kokkos::Sum<Real>(q[1]), Kokkos::Sum<Real>(q[2]),
         Kokkos::Sum<Real>(q[3]), Kokkos::Sum<Real>(q[4]), Kokkos::Sum<Real>(q[5]),
         Kokkos::Sum<Real>(q[6]));
      Real all[18];
      for (int n=0; n<11; ++n) all[n] = c[n];
      for (int n=0; n<7; ++n) all[11+n] = q[n];
#if MPI_PARALLEL_ENABLED
      MPI_Allreduce(MPI_IN_PLACE, all, 18, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
      if (global_variable::my_rank == 0) {
        const Real vt = all[0];
        const Real mg = rho0 + all[1]/vt;                    // <rho_g>
        const Real drg = std::sqrt(std::fmax(0.0, all[2]/vt - SQR(all[1]/vt)));
        const Real mpd = rhop0 + all[3]/vt;                  // <rho_p>
        const Real drp = std::sqrt(std::fmax(0.0, all[4]/vt - SQR(all[3]/vt)));
        Real ubar[3], du[3], vbar[3], dv[3];
        for (int n=0; n<3; ++n) {
          ubar[n] = all[5+n]/(vt*mg);
          du[n] = std::sqrt(std::fmax(0.0, all[8+n]/(vt*mg) - SQR(ubar[n])));
          vbar[n] = all[12+n]/all[11];
          dv[n] = std::sqrt(std::fmax(0.0, all[15+n]/all[11] - SQR(vbar[n])));
        }
        FILE *fp = std::fopen(dispersion_file_.c_str(), "r");
        const bool fresh = (fp == nullptr);
        if (fp != nullptr) std::fclose(fp);
        fp = std::fopen(dispersion_file_.c_str(), "a");
        if (fp != nullptr) {
          if (fresh) {
            std::fprintf(fp, "# Yang & Zhu (2021) eqs. (1)-(6); x radial, y azimuthal, "
                         "z vertical; velocities from the NSH drift (code units)\n"
                         "# [1]=time [2]=drhog/<rhog> [3]=dugx [4]=dugy [5]=dugz "
                         "[6]=drhop/<rhop> [7]=dvpx [8]=dvpy [9]=dvpz [10]=<dugx>bar "
                         "[11]=<dugy>bar [12]=<dugz>bar [13]=<dvpx>bar [14]=<dvpy>bar "
                         "[15]=<dvpz>bar [16]=<rhog> [17]=<rhop>\n");
          }
          std::fprintf(fp, "%.10e %.8e %.8e %.8e %.8e %.8e %.8e %.8e %.8e %.8e %.8e %.8e "
                       "%.8e %.8e %.8e %.14e %.14e\n", pm->time, drg/mg, du[0], du[1], du[2],
                       drp/mpd, dv[0], dv[1], dv[2], ubar[0], ubar[1], ubar[2], vbar[0],
                       vbar[1], vbar[2], mg, mpd);
          std::fclose(fp);
        }
      }
    }
  }
  if (snapshots_) {
    const bool due = (snapshot_calls_++ % snapshot_every_) == 0;
    if (lina_pin_ != nullptr) lina_pin_->SetInteger("problem", "rst_snapshot_calls", snapshot_calls_);
    if (due) WriteStreamingSnapshot(pm);
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void StreamingLinearHistory3D()
//! \brief StreamingLinearHistory in 3-D (the mode in x1-x3; x3 = vertical): the same
//! projections, summed over x2; the cloud's Fourier factor along x1 and x3 (lobes 1 and 3), its
//! x2 shape integrates out (k_y = 0).

void StreamingLinearHistory3D(HistoryData *pdata, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  particles::Particles *ppar = pmbp->ppart;
  pdata->nhist = 6;
  pdata->label[0] = "rhop_re";
  pdata->label[1] = "rhop_im";
  pdata->label[2] = "rhog_re";
  pdata->label[3] = "rhog_im";
  pdata->label[4] = "mgx_re";
  pdata->label[5] = "mgx_im";
  const Real kx = kx_, kz = kz_, rho0 = rho0_;
  auto &pr = ppar->prtcl_rdata;
  auto &pi = ppar->prtcl_idata;
  const int npart = ppar->nprtcl_thispack;
  const Real hx = cloud_root_dx1_, hz = cloud_root_dx2_;
  Real pre = 0.0, pim = 0.0;
  Kokkos::parallel_reduce("stream_hp3d",Kokkos::RangePolicy<>(DevExeSpace(),0,npart),
  KOKKOS_LAMBDA(const int &p, Real &re_, Real &im_) {
    using T = CloudGeometry;
    const int code = pi(PLEV,p);
    const Real scale = 1.0/static_cast<Real>(1 << T::CloudLevel(code));
    const Real ax = 0.5*kx*hx*scale, az = 0.5*kz*hz*scale;
    const Real sx = (ax == 0.0) ? 1.0 : sin(ax)/ax;
    const Real sz = (az == 0.0) ? 1.0 : sin(az)/az;
    const int l1 = T::CloudLobe1(code), l3 = T::CloudLobe3(code);
    const Real x = pr(IPX,p), z = pr(IPZ,p);
    Real w = pr(IPM,p)*cos(kz*z);
    if (l3 == 3) {
      const Real d = hz*scale;
      w = pr(IPM,p)*(0.5*cos(kz*z) + 0.25*cos(kz*(z - d)) + 0.25*cos(kz*(z + d)));
    } else if (l3) {
      const Real d = ((l3 == 1) ? -hz : hz)*scale;
      w = pr(IPM,p)*((2.0/3.0)*cos(kz*z) + (1.0/3.0)*cos(kz*(z + d)));
    }
    Real cxr = cos(kx*x), cxi = sin(kx*x);
    if (l1 == 3) {
      const Real d = hx*scale;
      cxr = 0.5*cos(kx*x) + 0.25*cos(kx*(x - d)) + 0.25*cos(kx*(x + d));
      cxi = 0.5*sin(kx*x) + 0.25*sin(kx*(x - d)) + 0.25*sin(kx*(x + d));
    } else if (l1) {
      const Real d = ((l1 == 1) ? -hx : hx)*scale;
      cxr = (2.0/3.0)*cos(kx*x) + (1.0/3.0)*cos(kx*(x + d));
      cxi = (2.0/3.0)*sin(kx*x) + (1.0/3.0)*sin(kx*(x + d));
    }
    w *= SQR(sx)*SQR(sz);
    re_ += w*cxr;
    im_ -= w*cxi;
  }, Kokkos::Sum<Real>(pre), Kokkos::Sum<Real>(pim));
  pdata->hdata[0] = pre;
  pdata->hdata[1] = pim;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nkji = nx3*nx2*nx1, nji = nx2*nx1;
  const int nmkji = pmbp->nmb_thispack*nkji;
  auto &u0 = pmbp->phydro->u0;
  auto &mbsize = pmbp->pmb->mb_size;
  Real gre = 0.0, gim = 0.0, mre = 0.0, mim = 0.0;
  Kokkos::parallel_reduce("stream_hg3d",Kokkos::RangePolicy<>(DevExeSpace(),0,nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &gr_, Real &gi_, Real &mr_, Real &mi_) {
    const int m = idx/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    const int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;
    const Real x = CellCenterX(i-is, nx1, mbsize.d_view(m).x1min, mbsize.d_view(m).x1max);
    const Real z = CellCenterX(k-ks, nx3, mbsize.d_view(m).x3min, mbsize.d_view(m).x3max);
    const Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2*mbsize.d_view(m).dx3;
    const Real wc = vol*cos(kz*z);
    const Real drho = u0(m,IDN,k,j,i) - rho0;
    gr_ += drho*wc*cos(kx*x);
    gi_ -= drho*wc*sin(kx*x);
    mr_ += u0(m,IM1,k,j,i)*wc*cos(kx*x);
    mi_ -= u0(m,IM1,k,j,i)*wc*sin(kx*x);
  }, Kokkos::Sum<Real>(gre), Kokkos::Sum<Real>(gim),
     Kokkos::Sum<Real>(mre), Kokkos::Sum<Real>(mim));
  pdata->hdata[2] = gre;
  pdata->hdata[3] = gim;
  pdata->hdata[4] = mre;
  pdata->hdata[5] = mim;
}

//----------------------------------------------------------------------------------------
//! \fn void StreamingKx0Filter()
//! \brief Diagnostic user source: remove the z-dependent k_x = 0 component of
//! the gas radial momentum, i.e. per row of the finest virtual grid the x-average of m_x
//! minus its domain mean (the NSH background, uniform, and every k_x != 0 mode are kept);
//! with <problem>/kx0_filter_phi the same for the azimuthal momentum; from
//! <problem>/kx0_filter_tstart on.
//! A coarse cell covering several finest rows takes the mean of their corrections.
void StreamingKx0Filter(Mesh *pm, const Real bdt) {
  (void) bdt;
  if (pm->time < kx0_filter_tstart) return;
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &u0 = pmbp->phydro->u0;
  auto &size = pmbp->pmb->mb_size;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int nmb = pmbp->nmb_thispack;
  const auto &t = pmbp->pdust->cloud_geometry;
  const int nf2 = t.nfine2;
  const Real fd2 = t.fine_dx2, x2min = t.x2min;
  const Real len1 = pm->mesh_size.x1max - pm->mesh_size.x1min;
  for (int n : {static_cast<int>(IM1), static_cast<int>(IM3)}) {
    if (n == IM3 && !kx0_filter_phi) continue;
    DvceArray1D<Real> row("kx0_row", nf2);
    Kokkos::parallel_for("kx0_sum", Kokkos::MDRangePolicy<Kokkos::Rank<3>>(DevExeSpace(),
        {0, js, is}, {nmb, je + 1, ie + 1}), KOKKOS_LAMBDA(const int m, const int j, const int i) {
      const Real dx = size.d_view(m).dx1, dz = size.d_view(m).dx2;
      const Real z0 = size.d_view(m).x2min + (j - js)*dz;
      const int r = static_cast<int>(Kokkos::round(dz/fd2));
      const int j0 = static_cast<int>(Kokkos::round((z0 - x2min)/fd2));
      for (int q=0; q<r; ++q) Kokkos::atomic_add(&row(j0 + q), u0(m,n,0,j,i)*dx/len1);
    });
    Real mean = 0.0;
    Kokkos::parallel_reduce("kx0_mean", Kokkos::RangePolicy<>(DevExeSpace(), 0, nf2),
    KOKKOS_LAMBDA(const int k, Real &sum) {sum += row(k);}, mean);
    mean /= static_cast<Real>(nf2);
    Kokkos::parallel_for("kx0_apply", Kokkos::MDRangePolicy<Kokkos::Rank<3>>(DevExeSpace(),
        {0, js, is}, {nmb, je + 1, ie + 1}), KOKKOS_LAMBDA(const int m, const int j, const int i) {
      const Real dz = size.d_view(m).dx2;
      const Real z0 = size.d_view(m).x2min + (j - js)*dz;
      const int r = static_cast<int>(Kokkos::round(dz/fd2));
      const int j0 = static_cast<int>(Kokkos::round((z0 - x2min)/fd2));
      Real c = 0.0;
      for (int q=0; q<r; ++q) c += row(j0 + q) - mean;
      u0(m,n,0,j,i) -= c/static_cast<Real>(r);
    });
  }
}



