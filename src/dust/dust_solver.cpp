//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dust_solver.cpp
//! \brief Matrix-free coupled particle-mesh drag solvers of point particles.
//!
//! For each velocity component the backward-Euler stage Schur complement is
//!
//!   A = diag(rho_g) + G^T diag(m_p*c_p/V) G,
//!   b = momentum_g + G^T diag(m_p*c_p/V) v_p,
//!
//! where c_p=a/(t_stop,p+a), m_p and V are the particle's mass and cell volume, and G is the
//! NGP, CIC or TSC gather of <dust>/deposit.  This form, with the same PMWeights in G and G^T,
//! holds on a periodic uniform mesh: A is then SPD, which pcg needs.  In a 3-D shearing box,
//! with physical x3 faces or on a refined mesh (dc1 / dc2 only) the operator is the kick's own:
//! the gather reads the ghost cells of the stage's u* exchange (restriction, shear collection,
//! prolongation, x3 values) and the deposit goes through the stage's deposit remap (ghost cells
//! to the leaves), which are not transposes of each other; next to a coarser block the limited
//! slopes of the prolongation also make it nonlinear.  A fixed point of the sweeps solves the
//! coupled system of the stage, but a single sweep may increase the residual.  What is needed is
//! that the operator is the one of the kick and the back-reaction (dust_imex3d_dc.cpp: the same check as for the clouds).  Ordinary
//! operator applications are non-mutating.  Fixed defect-correction sweeps explicitly
//! update the provisional gas-velocity field; particle velocities and gas momentum are
//! changed only later by GatherKickPMBR and ApplyPMBR after that field has been accepted.
//!
//! The communication-bearing solves below deliberately block inside one task.  This is
//! safe under AthenaK's current execution contract: one MeshBlockPack contains all local
//! MeshBlocks on a rank, IMEX stages invoke this task sequentially, and every numerical
//! continue/accept decision is computed from globally reduced scalars.  A future design
//! with multiple packs, overlapping stages, or concurrent collective streams must move
//! solver progress to a stage-wide controller rather than call these loops concurrently.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

#include "athena.hpp"
#include "driver/driver.hpp"
#include "globals.hpp"
#include "hydro/hydro.hpp"
#include "mesh/mesh.hpp"
#include "particles/particles.hpp"
#include "dust.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace dust {
namespace {

[[noreturn]] void SolverFatal(const std::string &message) {
  std::cerr << "### FATAL ERROR in dust coupled solver on rank "
            << global_variable::my_rank << std::endl << message << std::endl;
#if MPI_PARALLEL_ENABLED
  // This routine is called while the solver may have outstanding point-to-point
  // operations or may be between collectives.  Terminate the whole MPI job rather than
  // leave peer ranks spinning in a boundary exchange or blocked in the next collective.
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
  std::exit(EXIT_FAILURE);
}

void RequireComplete(TaskStatus status, const char *operation) {
  if (status == TaskStatus::fail) {
    SolverFatal(std::string("Boundary operation failed: ") + operation);
  }
}

} // namespace

//----------------------------------------------------------------------------------------
//! Complete one reusable copy exchange.  This boundary object is distinct from the
//! one-shot ustar exchange posted by InitRecvDep at the beginning of the IMEX stage.

void DustGasDrag::CompleteCopyExchange(DvceArray5D<Real> &field) {
  RequireComplete(pbval_solver_copy->InitRecv(3), "copy InitRecv");
  RequireComplete(pbval_solver_copy->PackAndSendCC(field, cdummy), "copy send");
  TaskStatus status;
  do {
    status = pbval_solver_copy->RecvAndUnpackCC(field, cdummy);
    RequireComplete(status, "copy receive");
  } while (status == TaskStatus::incomplete);
  RequireComplete(pbval_solver_copy->ClearSend(), "copy ClearSend");
  RequireComplete(pbval_solver_copy->ClearRecv(), "copy ClearRecv");
  ++solver_halo_count;
}

//----------------------------------------------------------------------------------------
//! Complete one reusable additive exchange of a particle-deposited field.

void DustGasDrag::CompleteAddExchange(DvceArray5D<Real> &field) {
  // (the *Dep calls are the base class calls unless the exchange uses the general remap: 3-D
  // with a shearing box or physical x3 faces, whose shear part the stage has updated to t^n)
  RequireComplete(pbval_solver_add->InitRecvDep(3), "add InitRecv");
  RequireComplete(pbval_solver_add->PackAndSendDeposit(field), "add send");
  TaskStatus status;
  do {
    status = pbval_solver_add->RecvAndSumDeposit(field);
    RequireComplete(status, "add receive");
  } while (status == TaskStatus::incomplete);
  RequireComplete(pbval_solver_add->ClearSendDep(), "add ClearSend");
  RequireComplete(pbval_solver_add->ClearRecvDep(), "add ClearRecv");
  ++solver_halo_count;
}

//----------------------------------------------------------------------------------------
//! The ghost cells of the operator's field as the stage fills those of u*: the plain copy
//! exchange on a periodic uniform mesh, else (3-D shearing box, physical x3 faces, refined mesh)
//! the blocking version of the stage's u* exchange with all its steps.

void DustGasDrag::PointCopyExchange(DvceArray5D<Real> &field) {
  if (point_dc_general) {
    ExchangeUstarBlocking(field, dc_cfield);
    ++solver_halo_count;
  } else {
    CompleteCopyExchange(field);
  }
}

//----------------------------------------------------------------------------------------
//! The particle part of the operator: the TSC gather of field (ghost cells filled) at every
//! particle and the deposit of m_p c_p times it with the same weights into result (ghost cells
//! included, not exchanged).  gath (optional): every particle's gathered velocity.

void DustGasDrag::PointOperatorParticles(DvceArray5D<Real> &field, DvceArray5D<Real> &result,
                                         Real a_dt, DvceArray2D<Real> *gath) {
  particles::Particles *ppar = pmy_pack->ppart;
  auto &pr = ppar->prtcl_rdata;
  auto &pi = ppar->prtcl_idata;
  int npart = ppar->nprtcl_thispack;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  bool three_d = pmy_pack->pmesh->three_d;
  auto &mbsize = pmy_pack->pmb->mb_size;
  auto gids = pmy_pack->gids;
  int scheme = static_cast<int>(deposit);
  auto &field_ = field;
  auto &result_ = result;
  // the gas of the IMEX stage in its t^n frame: the y weights at y + sh x, as the deposit and the
  // kick (ImplicitShearShift; 0 without a 3-D shearing box: y + 0 x = y exactly); the stage's
  // deposit has checked that these stencils stay in the halo (PMCheckHalo)
  const Real sh = dc_point_sh_;
  const bool keep = (gath != nullptr);
  if (keep && (gath->extent_int(0) < npart || gath->extent_int(1) != 3)) {
    Kokkos::realloc(*gath, std::max(1, npart), 3);
  }
  DvceArray2D<Real> gv;
  if (keep) gv = *gath;

  par_for("dust_applya_gtsg",DevExeSpace(),0,(npart-1), KOKKOS_LAMBDA(const int p) {
    int m = pi(PGID,p) - gids;
    int ip, jp, kp;
    Real wx[3], wy[3], wz[3];
    PMWeights(pr(IPX,p), mbsize.d_view(m).x1min, mbsize.d_view(m).x1max, nx1, is,
              scheme, ip, wx);
    PMWeights(pr(IPY,p) + sh*pr(IPX,p), mbsize.d_view(m).x2min, mbsize.d_view(m).x2max, nx2, js,
              scheme, jp, wy);
    if (three_d) {
      PMWeights(pr(IPZ,p), mbsize.d_view(m).x3min, mbsize.d_view(m).x3max, nx3, ks,
                scheme, kp, wz);
    } else {
      kp = ks;
      wz[0] = 0.0; wz[1] = 1.0; wz[2] = 0.0;
    }

    Real gathered[3] = {0.0, 0.0, 0.0};
    int clo = three_d ? 0 : 1, chi = three_d ? 2 : 1;
    for (int c=clo; c<=chi; ++c) {
      for (int b=0; b<3; ++b) {
        Real wcb = wz[c]*wy[b];
        if (wcb == 0.0) continue;
        for (int a=0; a<3; ++a) {
          Real w = wcb*wx[a];
          int kk = kp+c-1, jj = jp+b-1, ii = ip+a-1;
          gathered[0] += w*field_(m,0,kk,jj,ii);
          gathered[1] += w*field_(m,1,kk,jj,ii);
          gathered[2] += w*field_(m,2,kk,jj,ii);
        }
      }
    }

    if (keep) {gv(p,0) = gathered[0]; gv(p,1) = gathered[1]; gv(p,2) = gathered[2];}
    Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2;
    if (three_d) vol *= mbsize.d_view(m).dx3;
    Real cj = a_dt/(pr(IPTS,p) + a_dt);
    Real fac = pr(IPM,p)*cj/vol;
    for (int c=clo; c<=chi; ++c) {
      for (int b=0; b<3; ++b) {
        Real wcb = wz[c]*wy[b]*fac;
        if (wcb == 0.0) continue;
        for (int a=0; a<3; ++a) {
          Real w = wcb*wx[a];
          int kk = kp+c-1, jj = jp+b-1, ii = ip+a-1;
          DepositAdd(&result_(m,0,kk,jj,ii), w*gathered[0]);
          DepositAdd(&result_(m,1,kk,jj,ii), w*gathered[1]);
          DepositAdd(&result_(m,2,kk,jj,ii), w*gathered[2]);
        }
      }
    }
  });

}

//----------------------------------------------------------------------------------------
//! Apply A to all three velocity components.  `field` is unchanged and the complete
//! operator result is returned in `result`.

void DustGasDrag::ApplyCoupledOperator(DvceArray5D<Real> &field,
                                       DvceArray5D<Real> &result, Real a_dt) {
  ApplyCoupledOperatorImpl(field, result, a_dt, false);
}

//----------------------------------------------------------------------------------------
//! Apply one preconditioned defect-correction sweep in place.  `work` holds only the
//! particle scatter term on return; it is scratch storage, not the complete A(field).

void DustGasDrag::ApplyDefectCorrection(DvceArray5D<Real> &field,
                                        DvceArray5D<Real> &work, Real a_dt) {
  ApplyCoupledOperatorImpl(field, work, a_dt, true);
}

//----------------------------------------------------------------------------------------
//! Shared particle gather/scatter implementation for the two explicit contracts above.

void DustGasDrag::ApplyCoupledOperatorImpl(DvceArray5D<Real> &field,
                                           DvceArray5D<Real> &result, Real a_dt,
                                           bool correct_field) {
  PointCopyExchange(field);
  Kokkos::deep_copy(DevExeSpace(), result, 0.0);
  PointOperatorParticles(field, result, a_dt, nullptr);
  CompleteAddExchange(result);

  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int ie = indcs.ie, je = indcs.je, ke = indcs.ke;
  auto &field_ = field;
  auto &result_ = result;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  auto &u0 = pmy_pack->phydro->u0;
  if (correct_field) {
    auto &qdep_ = qdep;
    par_for("dust_applya_dc",DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real rho = u0(m,IDN,k,j,i);
      Real pinv = 1.0/(rho + qdep_(m,0,k,j,i));
      for (int d=0; d<3; ++d) {
        Real av = result_(m,d,k,j,i) + rho*field_(m,d,k,j,i);
        Real rv = u0(m,IM1+d,k,j,i) + qdep_(m,1+d,k,j,i) - av;
        field_(m,d,k,j,i) += pinv*rv;
      }
    });
  } else {
    par_for("dust_applya_rho",DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real rho = u0(m,IDN,k,j,i);
      result_(m,0,k,j,i) += rho*field_(m,0,k,j,i);
      result_(m,1,k,j,i) += rho*field_(m,1,k,j,i);
      result_(m,2,k,j,i) += rho*field_(m,2,k,j,i);
    });
  }
  ++solver_applya_count;
}

//----------------------------------------------------------------------------------------
//! The residual r = b - A u* of the coupled system, printed on rank 0: the volume-weighted rms and
//! the maximum of |r|/(rho + Q) over cells and components (velocity units).  kick = false: work =
//! A u* after k sweeps.  kick = true: work = the kick's impulse deposit after its exchange, with
//! which r = work - (rho u* - momentum): the same residual if the sweeps' operator is the kick's.
//! It is then also compared cell by cell and component by component with the residual of the
//! last operator application (solver_ap = A u*): the largest difference (diff), and the
//! rounding unit of the largest sum of the terms of a cell (eps), both in velocity units.

bool DustGasDrag::PointDcDiagActive() const {
  return drag_diagnostic_interval > 0 && back_reaction && !UsesRefinableClouds() &&
         coupling == DustCoupling::imex &&
         (drag_solver == DustDragSolver::dc1 || drag_solver == DustDragSolver::dc2) &&
         (pmy_pack->pmesh->ncycle % drag_diagnostic_interval) == 0;
}

void DustGasDrag::PointDcResidual(DvceArray5D<Real> &work, const bool kick, const int stage,
                                  const int k) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int ncells = pmy_pack->nmb_thispack*nx3*nx2*nx1;
  const bool three_d = pmy_pack->pmesh->three_d;
  auto &mbsize = pmy_pack->pmb->mb_size;
  auto &u0 = pmy_pack->phydro->u0;
  auto &qdep_ = qdep;
  auto &x = ustar;
  auto wk = work;
  auto ax = solver_ap;
  const Real unit = std::numeric_limits<Real>::epsilon();
  Real sum = 0.0, vtot = 0.0, big = 0.0, diff = 0.0, scale = 0.0;
  Kokkos::parallel_reduce("dust_dc_residual", Kokkos::RangePolicy<>(DevExeSpace(), 0, ncells),
  KOKKOS_LAMBDA(const int idx, Real &s, Real &v, Real &b, Real &e, Real &n) {
    int m = idx;
    const int ii = is + m % nx1; m /= nx1;
    const int jj = js + m % nx2; m /= nx2;
    const int kk = ks + m % nx3; m /= nx3;
    Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2;
    if (three_d) vol *= mbsize.d_view(m).dx3;
    const Real rho = u0(m,IDN,kk,jj,ii);
    const Real pinv = 1.0/(rho + qdep_(m,0,kk,jj,ii));
    for (int d=0; d<3; ++d) {
      const Real r = pinv*(kick ?
          wk(m,d,kk,jj,ii) - (rho*x(m,d,kk,jj,ii) - u0(m,IM1+d,kk,jj,ii)) :
          u0(m,IM1+d,kk,jj,ii) + qdep_(m,1+d,kk,jj,ii) - wk(m,d,kk,jj,ii));
      s += vol*r*r;
      b = fmax(b, fabs(r));
      if (kick) {   // (the momentum of the gas is in both residuals)
        const Real t[4] = {wk(m,d,kk,jj,ii), rho*x(m,d,kk,jj,ii), qdep_(m,1+d,kk,jj,ii),
                           ax(m,d,kk,jj,ii)};
        const Real c = fabs((t[0] - t[1]) - (t[2] - t[3]));
        e = fmax(e, pinv*c);
        n = fmax(n, unit*pinv*(fabs(t[0]) + fabs(t[1]) + fabs(t[2]) + fabs(t[3])));
      }
    }
    v += vol;
  }, Kokkos::Sum<Real>(sum), Kokkos::Sum<Real>(vtot), Kokkos::Max<Real>(big),
     Kokkos::Max<Real>(diff), Kokkos::Max<Real>(scale));
#if MPI_PARALLEL_ENABLED
  Real sv[2] = {sum, vtot};
  MPI_Allreduce(MPI_IN_PLACE, sv, 2, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  Real mx[3] = {big, diff, scale};
  MPI_Allreduce(MPI_IN_PLACE, mx, 3, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  sum = sv[0]; vtot = sv[1]; big = mx[0]; diff = mx[1]; scale = mx[2];
#endif
  if (global_variable::my_rank == 0) {
    const auto prec = std::cout.precision(10);
    std::cout << "# DUST_DC_DIAG cycle=" << pmy_pack->pmesh->ncycle << " stage=" << stage
              << (kick ? " kick" : " sweeps=" + std::to_string(k)) << " rms="
              << std::sqrt(sum/vtot) << " max=" << big;
    if (kick) std::cout << " diff=" << diff << " eps=" << scale;
    std::cout << std::endl;
    std::cout.precision(prec);
  }
}

void DustGasDrag::PointMomentum(const bool impulse, double sum[4]) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int ncells = pmy_pack->nmb_thispack*nx3*nx2*nx1;
  const bool three_d = pmy_pack->pmesh->three_d;
  auto &mbsize = pmy_pack->pmb->mb_size;
  auto &u0 = pmy_pack->phydro->u0;
  auto dm = dmom;
  auto pr = pmy_pack->ppart->prtcl_rdata;
  const int npart = pmy_pack->ppart->nprtcl_thispack;
  for (int d=0; d<4; ++d) sum[d] = 0.0;
  for (int d=0; d<3; ++d) {
    double g = 0.0, ga = 0.0, p = 0.0, pa = 0.0;
    Kokkos::parallel_reduce("dust_dc_gas_momentum", Kokkos::RangePolicy<>(DevExeSpace(), 0, ncells),
    KOKKOS_LAMBDA(const int idx, double &a, double &b) {
      int m = idx;
      const int i = is + m % nx1; m /= nx1;
      const int j = js + m % nx2; m /= nx2;
      const int k = ks + m % nx3; m /= nx3;
      double vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2;
      if (three_d) vol *= mbsize.d_view(m).dx3;
      a += vol*(u0(m,IM1+d,k,j,i) + (impulse ? dm(m,d,k,j,i) : 0.0));
      b += vol*fabs(u0(m,IM1+d,k,j,i));
    }, Kokkos::Sum<double>(g), Kokkos::Sum<double>(ga));
    Kokkos::parallel_reduce("dust_dc_dust_momentum", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
    KOKKOS_LAMBDA(const int n, double &a, double &b) {
      a += pr(IPM,n)*pr(IPVX+2*d,n);
      b += pr(IPM,n)*fabs(pr(IPVX+2*d,n));
    }, Kokkos::Sum<double>(p), Kokkos::Sum<double>(pa));
    sum[d] = g + p;
    sum[3] += ga + pa;
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, sum, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
}

//----------------------------------------------------------------------------------------
//! Volume-weighted global dot products, one MPI collective for three components.

void DustGasDrag::GlobalDot(DvceArray5D<Real> &left, DvceArray5D<Real> &right,
                            Real value[3]) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  int nmb = pmy_pack->nmb_thispack;
  int ncells = nmb*nx3*nx2*nx1;
  bool three_d = pmy_pack->pmesh->three_d;
  auto &mbsize = pmy_pack->pmb->mb_size;
  auto left_ = left;
  auto right_ = right;
  Real local[3] = {0.0, 0.0, 0.0};
  Kokkos::parallel_reduce("dust_solver_dot",Kokkos::RangePolicy<>(DevExeSpace(),0,ncells),
  KOKKOS_LAMBDA(const int idx, Real &sum0, Real &sum1, Real &sum2) {
    int q = idx;
    int i = q % nx1; q /= nx1;
    int j = q % nx2; q /= nx2;
    int k = q % nx3; q /= nx3;
    int m = q;
    Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2;
    if (three_d) vol *= mbsize.d_view(m).dx3;
    sum0 += vol*left_(m,0,k+ks,j+js,i+is)*right_(m,0,k+ks,j+js,i+is);
    sum1 += vol*left_(m,1,k+ks,j+js,i+is)*right_(m,1,k+ks,j+js,i+is);
    sum2 += vol*left_(m,2,k+ks,j+js,i+is)*right_(m,2,k+ks,j+js,i+is);
  }, Kokkos::Sum<Real>(local[0]), Kokkos::Sum<Real>(local[1]),
     Kokkos::Sum<Real>(local[2]));
#if MPI_PARALLEL_ENABLED
  int ierr = MPI_Allreduce(local, value, 3, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  if (ierr != MPI_SUCCESS) SolverFatal("MPI_Allreduce failed in GlobalDot");
#else
  for (int d=0; d<3; ++d) value[d] = local[d];
#endif
  ++solver_reduction_count;
}

//----------------------------------------------------------------------------------------
//! Global squared P^{-1} norm with P=diag(rho+Q), including cell volume.

void DustGasDrag::GlobalPreconditionedNorm(DvceArray5D<Real> &residual, Real value[3]) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  int nmb = pmy_pack->nmb_thispack;
  int ncells = nmb*nx3*nx2*nx1;
  bool three_d = pmy_pack->pmesh->three_d;
  auto &mbsize = pmy_pack->pmb->mb_size;
  auto &u0 = pmy_pack->phydro->u0;
  auto &qdep_ = qdep;
  auto residual_ = residual;
  Real local[3] = {0.0, 0.0, 0.0};
  Kokkos::parallel_reduce("dust_solver_pnorm",Kokkos::RangePolicy<>(DevExeSpace(),0,ncells),
  KOKKOS_LAMBDA(const int idx, Real &sum0, Real &sum1, Real &sum2) {
    int q = idx;
    int i = q % nx1; q /= nx1;
    int j = q % nx2; q /= nx2;
    int k = q % nx3; q /= nx3;
    int m = q;
    int ii = i+is, jj = j+js, kk = k+ks;
    Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2;
    if (three_d) vol *= mbsize.d_view(m).dx3;
    Real invp = vol/(u0(m,IDN,kk,jj,ii) + qdep_(m,0,kk,jj,ii));
    Real rv0 = residual_(m,0,kk,jj,ii);
    Real rv1 = residual_(m,1,kk,jj,ii);
    Real rv2 = residual_(m,2,kk,jj,ii);
    sum0 += invp*rv0*rv0;
    sum1 += invp*rv1*rv1;
    sum2 += invp*rv2*rv2;
  }, Kokkos::Sum<Real>(local[0]), Kokkos::Sum<Real>(local[1]),
     Kokkos::Sum<Real>(local[2]));
#if MPI_PARALLEL_ENABLED
  int ierr = MPI_Allreduce(local, value, 3, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  if (ierr != MPI_SUCCESS) SolverFatal("MPI_Allreduce failed in residual norm");
#else
  for (int d=0; d<3; ++d) value[d] = local[d];
#endif
  ++solver_reduction_count;
}

//----------------------------------------------------------------------------------------
//! Strict row-sum-preconditioned CG.  The three scalar recurrences share matvec passes,
//! messages, and collectives but have independent alpha/beta/convergence decisions.

int DustGasDrag::StrictPCG(Real a_dt, bool residual_is_current) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  auto &u0 = pmy_pack->phydro->u0;
  auto &qdep_ = qdep;
  auto &x = ustar;
  auto &r = solver_r;
  auto &p = solver_p;
  auto &ap = solver_ap;

  if (!residual_is_current) {
    ApplyCoupledOperator(x, ap, a_dt);
    par_for("dust_pcg_initial",DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real pinv = 1.0/(u0(m,IDN,k,j,i) + qdep_(m,0,k,j,i));
      for (int d=0; d<3; ++d) {
        r(m,d,k,j,i) = u0(m,IM1+d,k,j,i) + qdep_(m,1+d,k,j,i) - ap(m,d,k,j,i);
        p(m,d,k,j,i) = pinv*r(m,d,k,j,i);
      }
    });
  } else {
    par_for("dust_pcg_restart",DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real pinv = 1.0/(u0(m,IDN,k,j,i) + qdep_(m,0,k,j,i));
      p(m,0,k,j,i) = pinv*r(m,0,k,j,i);
      p(m,1,k,j,i) = pinv*r(m,1,k,j,i);
      p(m,2,k,j,i) = pinv*r(m,2,k,j,i);
    });
  }

  Real rz[3];
  GlobalDot(r, p, rz);

  // Compute ||b||_{P^-1} without allocating another mesh field.
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  int nmb = pmy_pack->nmb_thispack;
  int ncells = nmb*nx3*nx2*nx1;
  bool three_d = pmy_pack->pmesh->three_d;
  auto &mbsize = pmy_pack->pmb->mb_size;
  Real bnorm_local[3] = {0.0, 0.0, 0.0};
  Kokkos::parallel_reduce("dust_pcg_bnorm",Kokkos::RangePolicy<>(DevExeSpace(),0,ncells),
  KOKKOS_LAMBDA(const int idx, Real &sum0, Real &sum1, Real &sum2) {
    int q = idx;
    int i = q % nx1; q /= nx1;
    int j = q % nx2; q /= nx2;
    int k = q % nx3; q /= nx3;
    int m = q;
    int ii=i+is, jj=j+js, kk=k+ks;
    Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2;
    if (three_d) vol *= mbsize.d_view(m).dx3;
    Real invp = vol/(u0(m,IDN,kk,jj,ii) + qdep_(m,0,kk,jj,ii));
    Real bv0 = u0(m,IM1,kk,jj,ii) + qdep_(m,1,kk,jj,ii);
    Real bv1 = u0(m,IM2,kk,jj,ii) + qdep_(m,2,kk,jj,ii);
    Real bv2 = u0(m,IM3,kk,jj,ii) + qdep_(m,3,kk,jj,ii);
    sum0 += invp*bv0*bv0;
    sum1 += invp*bv1*bv1;
    sum2 += invp*bv2*bv2;
  }, Kokkos::Sum<Real>(bnorm_local[0]), Kokkos::Sum<Real>(bnorm_local[1]),
     Kokkos::Sum<Real>(bnorm_local[2]));
  Real bnorm2[3];
#if MPI_PARALLEL_ENABLED
  int ierr = MPI_Allreduce(bnorm_local, bnorm2, 3, MPI_ATHENA_REAL, MPI_SUM,
                           MPI_COMM_WORLD);
  if (ierr != MPI_SUCCESS) SolverFatal("MPI_Allreduce failed for PCG RHS norm");
#else
  for (int d=0; d<3; ++d) bnorm2[d] = bnorm_local[d];
#endif
  ++solver_reduction_count;

  Real target[3];
  bool converged[3];
  for (int d=0; d<3; ++d) {
    target[d] = drag_atol + drag_rtol*std::sqrt(std::max(bnorm2[d], 0.0));
    converged[d] = std::sqrt(std::max(rz[d], 0.0)) <= target[d];
  }

  // `iteration` is the number of completed PCG updates.  Including drag_iter_max here
  // gives an iterate that converged on the final allowed update one verification-only
  // pass; it does not permit an additional PCG update beyond the configured budget.
  for (int iteration=0; iteration<=drag_iter_max; ++iteration) {
    if (converged[0] && converged[1] && converged[2]) {
      ApplyCoupledOperator(x, ap, a_dt);
      par_for("dust_pcg_true_r",DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
        for (int d=0; d<3; ++d) {
          r(m,d,k,j,i) = u0(m,IM1+d,k,j,i) + qdep_(m,1+d,k,j,i) - ap(m,d,k,j,i);
        }
      });
      Real true_norm2[3];
      GlobalPreconditionedNorm(r, true_norm2);
      bool true_converged = true;
      solver_last_residual = 0.0;
      for (int d=0; d<3; ++d) {
        Real norm = std::sqrt(std::max(true_norm2[d], 0.0));
        solver_last_residual = std::max(solver_last_residual, norm);
        converged[d] = norm <= target[d];
        true_converged = true_converged && converged[d];
        rz[d] = true_norm2[d];
      }
      if (true_converged) return iteration;

      // Recursive convergence was optimistic: restart from the recomputed true residual.
      par_for("dust_pcg_true_restart",DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
        Real pinv = 1.0/(u0(m,IDN,k,j,i) + qdep_(m,0,k,j,i));
        for (int d=0; d<3; ++d) p(m,d,k,j,i) = pinv*r(m,d,k,j,i);
      });
    }

    if (iteration == drag_iter_max) break;
    int update_iteration = iteration + 1;
    ApplyCoupledOperator(p, ap, a_dt);
    Real pap[3];
    GlobalDot(p, ap, pap);
    for (int d=0; d<3; ++d) {
      if (!converged[d] && (!(pap[d] > 0.0) || !std::isfinite(pap[d]))) {
        SolverFatal("PCG lost positive definiteness at iteration " +
                    std::to_string(update_iteration));
      }
    }
    Real alpha0 = converged[0] ? 0.0 : rz[0]/pap[0];
    Real alpha1 = converged[1] ? 0.0 : rz[1]/pap[1];
    Real alpha2 = converged[2] ? 0.0 : rz[2]/pap[2];
    par_for("dust_pcg_xr",DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      x(m,0,k,j,i) += alpha0*p(m,0,k,j,i);
      x(m,1,k,j,i) += alpha1*p(m,1,k,j,i);
      x(m,2,k,j,i) += alpha2*p(m,2,k,j,i);
      r(m,0,k,j,i) -= alpha0*ap(m,0,k,j,i);
      r(m,1,k,j,i) -= alpha1*ap(m,1,k,j,i);
      r(m,2,k,j,i) -= alpha2*ap(m,2,k,j,i);
    });

    Real rz_new[3];
    GlobalPreconditionedNorm(r, rz_new);
    bool now_converged[3];
    for (int d=0; d<3; ++d) {
      now_converged[d] = std::sqrt(std::max(rz_new[d], 0.0)) <= target[d];
    }
    Real beta0 = (converged[0] || now_converged[0]) ? 0.0 : rz_new[0]/rz[0];
    Real beta1 = (converged[1] || now_converged[1]) ? 0.0 : rz_new[1]/rz[1];
    Real beta2 = (converged[2] || now_converged[2]) ? 0.0 : rz_new[2]/rz[2];
    par_for("dust_pcg_p",DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real pinv = 1.0/(u0(m,IDN,k,j,i) + qdep_(m,0,k,j,i));
      p(m,0,k,j,i) = now_converged[0] ? 0.0 : pinv*r(m,0,k,j,i) + beta0*p(m,0,k,j,i);
      p(m,1,k,j,i) = now_converged[1] ? 0.0 : pinv*r(m,1,k,j,i) + beta1*p(m,1,k,j,i);
      p(m,2,k,j,i) = now_converged[2] ? 0.0 : pinv*r(m,2,k,j,i) + beta2*p(m,2,k,j,i);
    });
    for (int d=0; d<3; ++d) {
      converged[d] = now_converged[d];
      rz[d] = rz_new[d];
    }
  }

  SolverFatal("PCG failed to reach the true-residual tolerance in " +
              std::to_string(drag_iter_max) + " iterations");
}

//----------------------------------------------------------------------------------------
//! Build the local guess and execute the selected correction or the strict PCG.

TaskStatus DustGasDrag::SolveCoupledStage(Driver *pdrive, int stage) {
  auto started=std::chrono::steady_clock::now();
  Real a_dt=DragStep(pdrive);
  dc_point_sh_=ImplicitShearShift(pdrive,stage);   // the deposit's / kick's t^n frame
  auto &indcs=pmy_pack->pmesh->mb_indcs;
  int is=indcs.is,ie=indcs.ie,js=indcs.js,je=indcs.je,ks=indcs.ks,ke=indcs.ke;
  int nmb1=pmy_pack->nmb_thispack-1;
  auto &u0=pmy_pack->phydro->u0;
  auto &qdep_=qdep;
  auto &x=ustar;
  auto &r=solver_r;
  auto &ap=solver_ap;

  par_for("dust_solver_local_guess",DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(const int m,const int k,const int j,const int i) {
    Real pinv=1.0/(u0(m,IDN,k,j,i)+qdep_(m,0,k,j,i));
    x(m,0,k,j,i)=(u0(m,IM1,k,j,i)+qdep_(m,1,k,j,i))*pinv;
    x(m,1,k,j,i)=(u0(m,IM2,k,j,i)+qdep_(m,2,k,j,i))*pinv;
    x(m,2,k,j,i)=(u0(m,IM3,k,j,i)+qdep_(m,3,k,j,i))*pinv;
  });

  solver_last_iterations=0;
  solver_last_fast_accept=false;
  solver_last_residual=-1.0;
  solver_last_epsmax=-1.0;
  solver_last_error_bound=-1.0;
  solver_last_acceptance_target=-1.0;
  solver_last_state_scale=-1.0;
  if (drag_solver == DustDragSolver::dc1 || drag_solver == DustDragSolver::dc2) {
    // Fixed defect correction: DC1 takes one sweep and DC2 takes two. DC2 is
    // deliberately accepted after its second sweep without a residual reduction or a
    // PCG fallback, giving a deterministic two-ApplyA production cost.
    // (point_dc_sweeps: 1 / 2 for dc1 / dc2, N with the hidden test_dc_nsweeps = N)
    const bool diag=PointDcDiagActive();
    for (int sweep=0;sweep<point_dc_sweeps;++sweep) {
      if (diag) {   // (the operator does not change the active cells of x)
        ApplyCoupledOperator(x,ap,a_dt);
        PointDcResidual(ap,false,stage,sweep);
      }
      ApplyDefectCorrection(x,ap,a_dt);
    }
    if (diag) {
      ApplyCoupledOperator(x,ap,a_dt);
      PointDcResidual(ap,false,stage,point_dc_sweeps);
    }
  } else if (drag_solver == DustDragSolver::pcg) {
    solver_last_iterations=StrictPCG(a_dt,false);
    ++solver_pcg_stage_count;
    if (global_variable::my_rank == 0) {
      ++solver_pcg_iteration_hist[static_cast<std::size_t>(solver_last_iterations)];
    }
  }

  Kokkos::fence();
  solver_wall_seconds+=std::chrono::duration<double>(
      std::chrono::steady_clock::now()-started).count();
  ++solver_stage_count;
  if (drag_diagnostic_interval>0 && stage==2 &&
      (pmy_pack->pmesh->ncycle%drag_diagnostic_interval)==0 &&
      global_variable::my_rank==0) {
    std::cout << "# DUST_SOLVER_DIAG cycle=" << pmy_pack->pmesh->ncycle
              << " eps_c_max=" << solver_last_epsmax
              << " true_residual=" << solver_last_residual
              << " alg_error_bound=" << solver_last_error_bound
              << " acceptance_target=" << solver_last_acceptance_target
              << " state_scale=" << solver_last_state_scale
              << " pcg_iterations=" << solver_last_iterations
              << " fast_accept=" << (solver_last_fast_accept?1:0) << std::endl;
  }
  return TaskStatus::complete;
}

} // namespace dust
