//========================================================================================
// AthenaK astrophysical fluid dynamics and numerical relativity code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file streaming_linear_multi.cpp
//! \brief Problem generator for linear streaming-instability growth-rate tests with
//! MULTIPLE dust species (Zhu & Yang 2021, MNRAS 501, 467, Table 1) in the axisymmetric
//! (2D r-z) unstratified shearing box: gas and N dust species at the multi-species NSH
//! drift equilibrium plus one eigenmode of the linearised system (the multi-species twin
//! of streaming_linear; Athena (C) twin: streaming2d_linmulti.c).
//!
//! Inputs (<problem>, code units; the eigenvector from an external solver, e.g. ZY21's
//! matrix): kx, kz, etavk, rho0, eps (total, checked), and
//!   drhog_re/_im, dugx_*, dugp_*, dugz_*    gas density and radial / AZIMUTHAL / vertical
//!                                           velocity amplitudes
//!   eps_s                                   dust-to-gas ratio of species s = 1..N
//!   drhop_*_s, dvpx_*_s, dvpp_*_s, dvpz_*_s density and velocity amplitudes of species s
//! with the species' stopping times <dust>/taus_s (legacy keys).  Fields (YJ16 Eqs. 46-47):
//!   even (rho, u_x, u_phi, v_x, v_phi): f = [Re f cos(kx x) - Im f sin(kx x)] cos(kz z)
//!   odd  (u_z, v_z):                    f = -[Re f sin(kx x) + Im f cos(kx x)] sin(kz z)
//! Particles: <particles>/ppc = N x (a perfect square); each species has its own square
//! quiet-start sub-lattice of ppc/N particles per cell (the species' lattices coincide
//! before the shift), shifted by the complex-amplitude cold start of Zhu & Yang (2021,
//! App. A): the first-order shift (their eq. A5) plus the second-order shifts (eq. A7) that
//! remove the 2k+-, 2kz z and 2kx x harmonics, with A_s = (drhop_re_s + i drhop_im_s)/
//! (eps_s rho0).  Velocities: the species' NSH drift + the eigenmode at the shifted position.
//! The pressure gradient acts on the gas: <hydro_srcterms> const_accel = 2 omega0 etavk.
//!
//! With <problem>/user_hist = true the history records the projections of all eight fields
//! onto the mode (StreamingLinearMultiHistory).  In the 2D r-z geometry: radial = x1,
//! vertical = x2 (IM2/IPVY), azimuthal = IM3/IPVZ.

// C++ headers
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

// Athena++ headers
#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "particles/particles.hpp"
#include "dust/dust.hpp"
#include "dust/dust_species.hpp"
#include "outputs/outputs.hpp"
#include "pgen/pgen.hpp"

void StreamingLinearMultiHistory(HistoryData *pdata, Mesh *pm);

namespace {

// mode parameters and NSH background cached for the history function
Real kx_ = 0.0, kz_ = 0.0, rho0_ = 1.0;
Real ugx_ = 0.0, ugp_ = 0.0, vnx_ = 0.0, vnp_ = 0.0, rhop0_ = 0.0;

//----------------------------------------------------------------------------------------
//! \fn SolveNSHMulti
//! \brief Multi-species NSH drift equilibrium, the (2+2N)x(2+2N) system of dust_nsh.cpp
//! (SolveNSH there) by Gaussian elimination with partial pivoting.  Unknowns
//! [u_x, u_phi, v_x,1, v_phi,1, ..., v_x,N, v_phi,N].

void SolveNSHMulti(const Real omega0, const Real qshear, const Real ax,
                   const std::vector<Real> &eps, const std::vector<Real> &taus,
                   Real &ugx, Real &ugp, std::vector<Real> &vx, std::vector<Real> &vp) {
  const int ns = static_cast<int>(eps.size());
  const int n = 2 + 2*ns;
  std::vector<std::vector<Real>> a(n, std::vector<Real>(n+1, 0.0));
  a[0][1] = 2.0*omega0;
  a[1][0] = -(2.0-qshear)*omega0;
  for (int s=0; s<ns; ++s) {
    a[0][0] -= eps[s]/taus[s];  a[0][2+2*s] += eps[s]/taus[s];
    a[1][1] -= eps[s]/taus[s];  a[1][3+2*s] += eps[s]/taus[s];
  }
  a[0][n] = -ax;
  for (int s=0; s<ns; ++s) {
    int rx = 2+2*s, rp = 3+2*s;
    a[rx][rp] = 2.0*omega0;   a[rx][rx] -= 1.0/taus[s];  a[rx][0] += 1.0/taus[s];
    a[rp][rx] = -(2.0-qshear)*omega0;  a[rp][rp] -= 1.0/taus[s];  a[rp][1] += 1.0/taus[s];
  }
  for (int c=0; c<n; ++c) {
    int piv = c;
    for (int r=c+1; r<n; ++r) {
      if (fabs(a[r][c]) > fabs(a[piv][c])) {piv = r;}
    }
    std::swap(a[c], a[piv]);
    for (int r=c+1; r<n; ++r) {
      Real f = a[r][c]/a[c][c];
      for (int cc=c; cc<=n; ++cc) {a[r][cc] -= f*a[c][cc];}
    }
  }
  std::vector<Real> x(n);
  for (int r=n-1; r>=0; --r) {
    Real sum = a[r][n];
    for (int cc=r+1; cc<n; ++cc) {sum -= a[r][cc]*x[cc];}
    x[r] = sum/a[r][r];
  }
  ugx = x[0];  ugp = x[1];
  vx.resize(ns);  vp.resize(ns);
  for (int s=0; s<ns; ++s) {vx[s] = x[2+2*s];  vp[s] = x[3+2*s];}
}

// per-species parameter slots of the multi-species mode (device array, NPAR per species)
enum {SA_AR, SA_AI, SA_VXR, SA_VXI, SA_VPR, SA_VPI, SA_VZR, SA_VZI, SA_VNX, SA_VNP,
      SA_TAUS, SA_EPS, SA_NPAR};

} // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::StreamingLinearMulti()
//! \brief The multi-species mode of the generator (Zhu & Yang 2021; see the file header):
//! NSH drift of N species + an eigenmode, particles seeded with the complex-amplitude cold
//! start of ZY21 App. A on one square sub-lattice per species.

void ProblemGenerator::StreamingLinearMulti(ParameterInput *pin, const bool restart) {
  // stop on <dust> abundance/sampling keys: the species are given by the legacy
  // <dust>/nspecies + taus_N and the dust-to-gas ratios by <problem>/eps_N
  dust::RequireLegacySpeciesInit(pin, "streaming_linear_multi");
  user_hist_func = StreamingLinearMultiHistory;
  Mesh *pm = pmy_mesh_;
  kx_ = pin->GetReal("problem","kx");
  kz_ = pin->GetReal("problem","kz");
  rho0_ = pin->GetOrAddReal("problem","rho0",1.0);
  MeshBlockPack *pmbp = pm->pmb_pack;
  if (pmbp->phydro == nullptr || pmbp->ppart == nullptr || pmbp->pdust == nullptr ||
      !(pin->DoesBlockExist("shearing_box"))) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Streaming test requires <hydro>, <particles>, <dust>, <shearing_box>"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  const int ns = pmbp->pdust->nspecies;
  if (pm->three_d || pm->multilevel ||
      pmbp->pdust->smr_transfer_mode == DustSMRTransfer::refinable_cloud) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Multi-species streaming test requires a uniform 2D r-z mesh and point "
              << "particles" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  Real kx = kx_, kz = kz_, rho0 = rho0_;
  Real omega0 = pin->GetReal("shearing_box","omega0");
  Real qshear = pin->GetReal("shearing_box","qshear");
  Real etavk = pin->GetReal("problem","etavk");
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
  // species: dust-to-gas ratios, stopping times, NSH drift, eigenvector amplitudes
  std::vector<Real> eps(ns), taus(ns);
  Real epstot = 0.0;
  for (int s=0; s<ns; ++s) {
    eps[s] = pin->GetReal("problem","eps_" + std::to_string(s+1));
    taus[s] = pmbp->pdust->taus.h_view(s);
    epstot += eps[s];
  }
  if (pin->DoesParameterExist("problem","eps") &&
      fabs(pin->GetReal("problem","eps") - epstot) > 1.0e-10*epstot) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<problem>/eps = " << pin->GetReal("problem","eps") << " differs from "
              << "the sum of eps_s = " << epstot << std::endl;
    std::exit(EXIT_FAILURE);
  }
  Real ugx, ugp;
  std::vector<Real> vnx, vnp;
  SolveNSHMulti(omega0, qshear, ax, eps, taus, ugx, ugp, vnx, vnp);
  ugx_ = ugx; ugp_ = ugp; rhop0_ = epstot*rho0;
  vnx_ = 0.0;  vnp_ = 0.0;   // mass-weighted dust drift V_NSH (history columns px, py)
  for (int s=0; s<ns; ++s) {vnx_ += eps[s]*vnx[s]/epstot;  vnp_ += eps[s]*vnp[s]/epstot;}
  if (global_variable::my_rank == 0) {
    std::cout << "# streaming multi-species: " << ns << " species, eps = " << epstot
              << ", NSH gas u_x = " << ugx << ", u_phi = " << ugp << std::endl;
  }
  if (restart) return;

  std::string cold_start = pin->GetOrAddString("problem","cold_start","zy21");
  std::string lattice = pin->GetOrAddString("problem","lattice","square");
  if (cold_start != "zy21" || lattice != "square") {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Multi-species streaming test supports only <problem>/cold_start = zy21 "
              << "and lattice = square" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  DualArray1D<Real> sp("stream_species", SA_NPAR*ns);
  auto get = [&](const std::string &nm, int s) {
    return pin->GetReal("problem", nm + "_" + std::to_string(s+1));
  };
  for (int s=0; s<ns; ++s) {
    Real *a = &sp.h_view(SA_NPAR*s);
    a[SA_AR]  = get("drhop_re",s);  a[SA_AI]  = get("drhop_im",s);
    a[SA_VXR] = get("dvpx_re",s);   a[SA_VXI] = get("dvpx_im",s);
    a[SA_VPR] = get("dvpp_re",s);   a[SA_VPI] = get("dvpp_im",s);
    a[SA_VZR] = get("dvpz_re",s);   a[SA_VZI] = get("dvpz_im",s);
    a[SA_VNX] = vnx[s];  a[SA_VNP] = vnp[s];
    a[SA_TAUS] = taus[s];  a[SA_EPS] = eps[s];
  }
  sp.template modify<HostMemSpace>();  sp.template sync<DevExeSpace>();

  // gas: NSH background + eigenmode at t=0
  Real Agr = pin->GetReal("problem","drhog_re"), Agi = pin->GetReal("problem","drhog_im");
  Real Uxr = pin->GetReal("problem","dugx_re"),  Uxi = pin->GetReal("problem","dugx_im");
  Real Upr = pin->GetReal("problem","dugp_re"),  Upi = pin->GetReal("problem","dugp_im");
  Real Uzr = pin->GetReal("problem","dugz_re"),  Uzi = pin->GetReal("problem","dugz_im");
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je, ks = indcs.ks, ke = indcs.ke;
  int nmb = pmbp->nmb_thispack;
  int nx1 = indcs.nx1, nx2 = indcs.nx2;
  auto &u0 = pmbp->phydro->u0;
  auto &mbsize = pmbp->pmb->mb_size;
  par_for("stream_gas_ms", DevExeSpace(),0,(nmb-1),ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real x = CellCenterX(i-is, nx1, mbsize.d_view(m).x1min, mbsize.d_view(m).x1max);
    Real z = CellCenterX(j-js, nx2, mbsize.d_view(m).x2min, mbsize.d_view(m).x2max);
    Real ce = cos(kx*x), se = sin(kx*x), cz = cos(kz*z), sz = sin(kz*z);
    Real rho = rho0 + (Agr*ce - Agi*se)*cz;
    u0(m,IDN,k,j,i) = rho;
    u0(m,IM1,k,j,i) = rho*(ugx + (Uxr*ce - Uxi*se)*cz);
    u0(m,IM2,k,j,i) = rho*(-(Uzr*se + Uzi*ce)*sz);   // vertical (x2)
    u0(m,IM3,k,j,i) = rho*(ugp + (Upr*ce - Upi*se)*cz);   // azimuthal
  });

  // particles: ppc = ns * npar1d^2; particle q of a cell = species q/ppc_s, sub-site
  // q % ppc_s of that species' npar1d x npar1d lattice
  particles::Particles *ppar = pmbp->ppart;
  int npart = ppar->nprtcl_thispack;
  int ncells = indcs.nx1*indcs.nx2*indcs.nx3;
  int ppc_int = (nmb > 0) ? npart/(nmb*ncells) : 0;
  int ppc_s = ppc_int/ns;
  int npar1d = static_cast<int>(std::round(std::sqrt(static_cast<Real>(ppc_s))));
  if (nmb > 0 && (npart != ppc_int*nmb*ncells || ppc_s*ns != ppc_int ||
                  npar1d*npar1d != ppc_s || ppc_s < 1)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Multi-species streaming test requires <particles>/ppc = nspecies x "
              << "(a perfect square), got ppc = " << ppc_int << " for " << ns
              << " species" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (global_variable::my_rank == 0) {
    std::cout << "# streaming multi-species: " << ppc_s << " particles per cell per "
              << "species (" << npar1d << " x " << npar1d << "), ZY21 App. A cold start"
              << std::endl;
  }
  auto &pr = ppar->prtcl_rdata;
  auto &pi = ppar->prtcl_idata;
  auto gids = pmbp->gids;
  auto spd = sp.d_view;
  const Real k02 = kx*kx + kz*kz, k04 = k02*k02;
  const Real kx3 = kx*kx*kx, kz3 = kz*kz*kz;
  int lnx1 = indcs.nx1, lnx2 = indcs.nx2;
  par_for("stream_part_ms", DevExeSpace(),0,(npart-1), KOKKOS_LAMBDA(const int p) {
    const int m = p/(ppc_int*ncells);
    const int q = p - m*ppc_int*ncells;
    const int c = q/ppc_int;
    const int sub = q - c*ppc_int;
    const int s = sub/ppc_s;
    const int site = sub - s*ppc_s;
    const int ip = site % npar1d, jp = site/npar1d;
    const int i = c % lnx1, j = c/lnx1;
    pi(PGID,p) = gids + m;
    Real dx1 = mbsize.d_view(m).dx1, dx2 = mbsize.d_view(m).dx2;
    Real x0 = mbsize.d_view(m).x1min + (i + (ip + 0.5)/npar1d)*dx1;
    Real z0 = mbsize.d_view(m).x2min + (j + (jp + 0.5)/npar1d)*dx2;
    const Real *a = &spd(SA_NPAR*s);
    Real ep = a[SA_EPS];
    // ZY21 App. A: rho_s = rho_s0 [1 + (AR cos kx x - AI sin kx x) cos kz z]
    Real AR = a[SA_AR]/(ep*rho0), AI = a[SA_AI]/(ep*rho0);
    Real pp = kx*x0 + kz*z0, pmn = kx*x0 - kz*z0;
    Real sp1 = sin(pp), sm1 = sin(pmn), cp1 = cos(pp), cm1 = cos(pmn);
    Real sp2 = sin(2.0*pp), sm2 = sin(2.0*pmn), cp2 = cos(2.0*pp), cm2 = cos(2.0*pmn);
    // first order (A5): -(AR/2k0^2)(k+ sin k+.r + k- sin k-.r) - (AI/2k0^2)(k+ cos + k- cos)
    Real f1 = 0.5/k02;
    Real xi_x = -f1*kx*(AR*(sp1 + sm1) + AI*(cp1 + cm1));
    Real xi_z = -f1*kz*(AR*(sp1 - sm1) + AI*(cp1 - cm1));
    // second order (A7)
    Real a2 = (AR*AR - AI*AI)/(8.0*k02), b2 = AR*AI/(4.0*k02);
    xi_x += kx*(a2*(sp2 + sm2) + b2*(cp2 + cm2));
    xi_z += kz*(a2*(sp2 - sm2) + b2*(cp2 - cm2));
    xi_z += (AR*AR + AI*AI)*kz3/(4.0*k04)*sin(2.0*kz*z0);
    xi_x += (AR*AR - AI*AI)*kx3/(4.0*k04)*sin(2.0*kx*x0)
          + AR*AI*kx3/(2.0*k04)*cos(2.0*kx*x0);
    Real x = x0 + xi_x, z = z0 + xi_z;
    pr(IPX,p) = x;
    pr(IPY,p) = z;
    pr(IPZ,p) = 0.0;
    pi(PSP,p) = s;
    pi(PLEV,p) = 0;
    pr(IPTS,p) = a[SA_TAUS];
    pr(IPM,p) = ep*rho0*dx1*dx2/static_cast<Real>(ppc_s);
    // velocities: species NSH drift + eigenmode at the shifted position
    Real ce = cos(kx*x), se = sin(kx*x), cz = cos(kz*z), sz = sin(kz*z);
    pr(IPVX,p) = a[SA_VNX] + (a[SA_VXR]*ce - a[SA_VXI]*se)*cz;
    pr(IPVY,p) =           - (a[SA_VZR]*se + a[SA_VZI]*ce)*sz;   // vertical (x2)
    pr(IPVZ,p) = a[SA_VNP] + (a[SA_VPR]*ce - a[SA_VPI]*se)*cz;   // azimuthal
    pr(IPRX,p) = 0.0;
    pr(IPRY,p) = 0.0;
    pr(IPRZ,p) = 0.0;
  });

  Real vmax = 1.0e-30;
  for (int s=0; s<ns; ++s) {vmax = std::max({vmax, fabs(vnx[s]), fabs(vnp[s])});}
  Real dtnew = std::numeric_limits<float>::max();
  auto &msize = pmbp->pmb->mb_size;
  if (nmb > 0) {
    dtnew = std::min(dtnew, msize.h_view(0).dx1/vmax);
    dtnew = std::min(dtnew, msize.h_view(0).dx2/vmax);
  }
  ppar->dtnew = dtnew;
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void StreamingLinearMultiHistory()
//! \brief User history of the multi-species mode: Re/Im of the projections of every field
//! onto the seeded mode (18 columns; the history limit NHISTORY_VARIABLES is 20):
//!   rhop     sum_p m_p e^{-i kx x_p} cos(kz z_p)                 (all species: total dust)
//!   rhog     sum_cells (rho_g - rho0) e^{-i kx x} cos(kz z) V
//!   mgx      the same for the gas radial momentum rho_g u_x
//!   ux, uy   gas velocity perturbation (u_x - u_NSH,x), (u_phi - u_NSH,phi), with cos(kz z)
//!   uz       vertical gas velocity, with sin(kz z) (the odd field)
//!   px, py   sum_p m_p (v_p - V_NSH) e^{-i kx x_p} cos(kz z_p), V_NSH the MASS-WEIGHTED NSH
//!            drift of the dust (sum_s eps_s v_NSH,s/eps); radial, AZIMUTHAL
//!   pz       sum_p m_p v_z,p e^{-i kx x_p} sin(kz z_p)
//! To first order px = sum_s [rho_s dv_s + drho_s (v_NSH,s - V_NSH)] = rho_p0 dV, with V the
//! mass-weighted dust velocity (ZY21's dust velocity field): frame-independent, and what
//! Athena (C)'s deposited dust momentum gives as dM_p - V_NSH drho_p.  Every column grows
//! as e^{st}; the growth rate of each is measured by a linear fit to ln|projection|.

void StreamingLinearMultiHistory(HistoryData *pdata, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  particles::Particles *ppar = pmbp->ppart;
  pdata->nhist = 18;
  const char *lab[9] = {"rhop", "rhog", "mgx", "ux", "uy", "uz", "px", "py", "pz"};
  for (int n=0; n<9; ++n) {
    pdata->label[2*n]   = std::string(lab[n]) + "_re";
    pdata->label[2*n+1] = std::string(lab[n]) + "_im";
  }
  Real kx = kx_, kz = kz_, rho0 = rho0_, ugx0 = ugx_, ugp0 = ugp_;

  // gas: density, radial momentum, the three velocity perturbations
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji = nx2*nx1;
  auto &u0 = pmbp->phydro->u0;
  auto &mbsize = pmbp->pmb->mb_size;
  Real g[10] = {0.0};
  Kokkos::parallel_reduce("stream_hgm",Kokkos::RangePolicy<>(DevExeSpace(),0,nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &a0, Real &a1, Real &a2, Real &a3, Real &a4,
                Real &a5, Real &a6, Real &a7, Real &a8, Real &a9) {
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;
    Real x = CellCenterX(i-is, nx1, mbsize.d_view(m).x1min, mbsize.d_view(m).x1max);
    Real z = CellCenterX(j-js, nx2, mbsize.d_view(m).x2min, mbsize.d_view(m).x2max);
    Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2;
    Real ce = cos(kx*x), se = sin(kx*x);
    Real wc = vol*cos(kz*z), ws = vol*sin(kz*z);
    Real d = u0(m,IDN,k,j,i);
    Real drho = d - rho0, mx = u0(m,IM1,k,j,i);
    Real dux = mx/d - ugx0, dup = u0(m,IM3,k,j,i)/d - ugp0, uz = u0(m,IM2,k,j,i)/d;
    a0 += drho*wc*ce;  a1 -= drho*wc*se;
    a2 += mx*wc*ce;    a3 -= mx*wc*se;
    a4 += dux*wc*ce;   a5 -= dux*wc*se;
    a6 += dup*wc*ce;   a7 -= dup*wc*se;
    a8 += uz*ws*ce;    a9 -= uz*ws*se;
  }, Kokkos::Sum<Real>(g[0]), Kokkos::Sum<Real>(g[1]), Kokkos::Sum<Real>(g[2]),
     Kokkos::Sum<Real>(g[3]), Kokkos::Sum<Real>(g[4]), Kokkos::Sum<Real>(g[5]),
     Kokkos::Sum<Real>(g[6]), Kokkos::Sum<Real>(g[7]), Kokkos::Sum<Real>(g[8]),
     Kokkos::Sum<Real>(g[9]));

  // particles: total dust density and the mass-weighted dust velocity perturbation
  Real vbx = vnx_, vbp = vnp_;
  auto &pr = ppar->prtcl_rdata;
  int npart = ppar->nprtcl_thispack;
  Real d[8] = {0.0};
  Kokkos::parallel_reduce("stream_hpm",Kokkos::RangePolicy<>(DevExeSpace(),0,npart),
  KOKKOS_LAMBDA(const int &p, Real &a0, Real &a1, Real &a2, Real &a3, Real &a4,
                Real &a5, Real &a6, Real &a7) {
    Real x = pr(IPX,p), z = pr(IPY,p);
    Real ce = cos(kx*x), se = sin(kx*x);
    Real wc = pr(IPM,p)*cos(kz*z), ws = pr(IPM,p)*sin(kz*z);
    Real dvx = pr(IPVX,p) - vbx, dvp = pr(IPVZ,p) - vbp, vz = pr(IPVY,p);
    a0 += wc*ce;      a1 -= wc*se;
    a2 += dvx*wc*ce;  a3 -= dvx*wc*se;
    a4 += dvp*wc*ce;  a5 -= dvp*wc*se;
    a6 += vz*ws*ce;   a7 -= vz*ws*se;
  }, Kokkos::Sum<Real>(d[0]), Kokkos::Sum<Real>(d[1]), Kokkos::Sum<Real>(d[2]),
     Kokkos::Sum<Real>(d[3]), Kokkos::Sum<Real>(d[4]), Kokkos::Sum<Real>(d[5]),
     Kokkos::Sum<Real>(d[6]), Kokkos::Sum<Real>(d[7]));

  // rhop, rhog, mgx, ux, uy, uz, px, py, pz (re, im); the framework sums over ranks
  Real col[18] = {d[0], d[1], g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9],
                  d[2], d[3], d[4], d[5], d[6], d[7]};
  for (int n=0; n<18; ++n) {pdata->hdata[n] = col[n];}
  return;
}
