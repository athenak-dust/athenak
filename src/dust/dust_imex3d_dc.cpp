//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dust_imex3d_dc.cpp
//! \brief <dust>/drag_solver = dc1 (dc2) for 3-D refinable clouds, the default with coupling =
//! imex: one (two) defect-correction sweep(s) of the lumped IMEX drag solve.  Per working stage,
//! after the lumped solve x0 = (M + P)/(rho + Q) of every leaf cell (GasImplicitSolve):
//!
//!   x1 = x0 + (rho + Q)^-1 (M + P - rho x0 - D M G x0),
//!
//! with G the clouds' linear-moment u* gather of the kick (CloudGatherImplicit3D: cell values
//! and slopes, the cloud moments, GatherCode), M = diag(m_p c_p) and D
//! the deposit of the kick's impulse (the cloud's own weights).  The ghost cells of x0 come from
//! a blocking exchange with its own boundary objects in the order of the task chain (restrict,
//! exchange, fine x3 values, shear collection, coarse x3 values / fill / prolongation, fine x3
//! values), at the t^n shear offset; the clouds' positions take ImplicitShearShift as in the
//! kick.  x1 replaces u* before the common u* exchange; the kick and the gas split
//! (imex_consistent_gas) then run as before.  The dt-dependent gather blend
//! (test_imex_residual_to_center_upto_nominal) is off on this path, in A and in the kick (it
//! alone keeps the scheme first order; test_cloud_dc1_blend, which kept it, retired).
//! The center rule and its floor stay in the gas split.
//!
//! The blocking calls run inside one task.  This is safe under the current execution
//! contract (one MeshBlockPack per rank, the IMEX stages call this task in turn on every rank,
//! with or without particles); see dust_solver.cpp.

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "driver/driver.hpp"
#include "particles/particles.hpp"
#include "hydro/hydro.hpp"
#include "shearing_box/shearing_box.hpp"
#include "dust.hpp"
#include "dust_imex3d_gather.hpp"
#include "dust_cloud_imex_kernels.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace dust {
namespace {

void DcRequire(const TaskStatus status, const char *what) {
  if (status == TaskStatus::fail) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "dc1: boundary operation failed: " << what << std::endl;
#if MPI_PARALLEL_ENABLED
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
    std::exit(EXIT_FAILURE);
  }
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::EnsureCloudDcField
//! \brief A 3-component leaf field with the cell extents of u* and at least nslot_min block
//! slots (the halo slots of the deposits: leaf_traversal3d.nfld, at least the local blocks); every
//! extent is checked at every use (a rebuild of the leaf traversal or a wider halo changes nfld).

void DustGasDrag::EnsureCloudDcField(DvceArray5D<Real> &f, const int nslot_min) {
  const int nslot = std::max(nslot_min, pmy_pack->nmb_thispack);
  if (f.extent_int(0) < nslot || f.extent_int(1) != 3 || f.extent(2) != ustar.extent(2) ||
      f.extent(3) != ustar.extent(3) || f.extent(4) != ustar.extent(4)) {
    // (a little room, so that a slightly wider halo does not reallocate again)
    Kokkos::realloc(f, nslot + nslot/8 + 1, 3, ustar.extent(2), ustar.extent(3), ustar.extent(4));
  }
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::ExchangeUstarBlocking
//! \brief The ghost cells of a 3-component velocity field (and its coarse buffer) as the task
//! chain fills those of u* (SendUstar .. RecvUstarShr, FinishUstarGhosts), completed at once
//! with the private objects pbval_dc / psbox_dc (own communicators, requests and buffers; the
//! u* receives the stage has posted are not touched).  The shear offset is that of t^n, as in
//! InitRecvDep.  Used in 2-D and 3-D, by the clouds' dc1 / dc2 and by the point particles' coupled
//! solvers (formerly ExchangeUstarBlocking3D).

void DustGasDrag::ExchangeUstarBlocking(DvceArray5D<Real> &field, DvceArray5D<Real> &cfield) {
  Mesh *pm = pmy_pack->pmesh;
  ProfTimer tx(dc_prof_t_[0], dc_prof_n_[0]);   // (<dust>/amr_profile: the whole exchange)
  // (1) restrict
  if (pm->multilevel) pm->pmr->RestrictCC(field, cfield);
  // (2) the ordinary exchange; the shear receives (or the pull plan) of t^n posted first
  DcRequire(pbval_dc->InitRecv(3), "u* InitRecv");
  if (psbox_dc != nullptr) DcRequire(psbox_dc->InitRecv(pm->time), "u* shear InitRecv");
  DcRequire(pbval_dc->PackAndSendCC(field, cfield), "u* send");
  TaskStatus st;
  do {
    st = pbval_dc->RecvAndUnpackCC(field, cfield);
    DcRequire(st, "u* receive");
  } while (st == TaskStatus::incomplete);
  if (psbox_dc != nullptr) {
    // (3) collected ghost zones: the fine x3 boundary values before the shear (SendUstarShr)
    if (psbox_dc->face_levels) UstarX3BCs(field, false);
    // (4) the shear collection, fine and coarse
    DcRequire(psbox_dc->PackAndSendCC(field, ReconstructionMethod::plm), "u* shear send");
    if (psbox_dc->coarse_on) {
      DcRequire(psbox_dc->PackAndSendCoarseCC(cfield, ReconstructionMethod::plm),
                "u* shear coarse send");
    }
    do {
      st = psbox_dc->RecvAndUnpackCC(field);
      DcRequire(st, "u* shear receive");
    } while (st == TaskStatus::incomplete);
    if (psbox_dc->coarse_on) {
      do {
        st = psbox_dc->RecvAndUnpackCoarseCC(cfield);
        DcRequire(st, "u* shear coarse receive");
      } while (st == TaskStatus::incomplete);
    }
  }
  // (5) coarse x3 values, fill, prolongation; (6) fine x3 values
  FinishUstarGhosts(field, cfield, pbval_dc);
  // drain the private requests
  DcRequire(pbval_dc->ClearSend(), "u* ClearSend");
  DcRequire(pbval_dc->ClearRecv(), "u* ClearRecv");
  if (psbox_dc != nullptr) {
    DcRequire(psbox_dc->ClearSend(), "u* shear ClearSend");
    DcRequire(psbox_dc->ClearRecv(), "u* shear ClearRecv");
  }
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::CloudCoupledOperator, CloudCoupledOperatorT
//! \brief result = D M G field: the gather of the kick (CloudGatherImplicit3D, the same
//! arithmetic, without the gather blend) of every cloud times m_p c_p, deposited with
//! the weights of the kick's impulse deposit, the halo slots summed to their owners.  The ghost
//! cells of field must be filled.  The particles are not changed.  gath (optional): every
//! cloud's gathered velocity (npart, 3).

namespace {
// the traversal of a dimension (a copy is taken by the caller)
template <class LTT> struct TraversalOfT;
template <> struct TraversalOfT<LeafTraversal> {
  static const LeafTraversal &Get(const DustGasDrag &d) {return d.leaf_traversal;}
};
template <> struct TraversalOfT<LeafTraversal3D> {
  static const LeafTraversal3D &Get(const DustGasDrag &d) {return d.leaf_traversal3d;}
};
}  // namespace

// (the 2-D and 3-D host steps written once; the dimension dispatch in one place)
void DustGasDrag::CloudCoupledOperator(Driver *pdrive, int stage, DvceArray5D<Real> &field,
                                       DvceArray5D<Real> &result,
                                       DvceArray2D<Real> *gath, const bool own_weights) {
  if (cloud_dim == 3) {
    CloudCoupledOperatorT<LeafTraversal3D>(pdrive, stage, field, result, gath, own_weights);
  } else {
    CloudCoupledOperatorT<LeafTraversal>(pdrive, stage, field, result, gath, own_weights);
  }
}

template <class LTT>
void DustGasDrag::CloudCoupledOperatorT(Driver *pdrive, int stage, DvceArray5D<Real> &field,
                                        DvceArray5D<Real> &result,
                                        DvceArray2D<Real> *gath, const bool own_weights) {
  constexpr bool k3 = (LeafApi<LTT>::kDim == 3);
  auto pr = pmy_pack->ppart->prtcl_rdata;
  auto pi = pmy_pack->ppart->prtcl_idata;
  const int npart = pmy_pack->ppart->nprtcl_thispack;
  const auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const Real a_dt = DragStep(pdrive);
  // 3-D: the shear shift of the kick's gather (CloudGatherImplicit3D) and the shear geometry at
  // the time of the step.  2-D: the own-weights deposit of the operator check
  Real sh = 0.0;
  if constexpr (k3) {
    sh = ImplicitShearShift(pdrive, stage);
    UpdateShear3D(pmy_pack->pmesh->time);
  } else {
    (void)stage;
  }
  const LTT lt = TraversalOfT<LTT>::Get(*this);
  {
    ProfTimer tp(dc_prof_t_[1], dc_prof_n_[1]);   // the pack and its forward exchange
    if constexpr (k3) {
      PackGatherField3D(field);
    } else {
      PackGatherField(field);
    }
  }
  auto gp = k3 ? gpack3 : gpack;
  EnsureCloudDcField(result, lt.nfld);
  Kokkos::deep_copy(DevExeSpace(), result, 0.0);
  const bool keep = (gath != nullptr);
  if (keep && (gath->extent_int(0) < npart || gath->extent_int(1) != 3)) {
    Kokkos::realloc(*gath, std::max(1, npart), 3);
  }
  DvceArray2D<Real> gv;
  if (keep) gv = *gath;
  const int nord = CloudOrderLength(npart);
  {
    ProfTimer tk(dc_prof_t_[2], dc_prof_n_[2]);   // the particle kernel
    if (keep) {
      CloudOperatorKernelT<LTT, true>(lt, pr, pi, gp, result, gv, a_dt, sh,
                                      own_weights, is, js, ks, npart, cloud_ord, nord);
    } else {
      CloudOperatorKernelT<LTT, false>(lt, pr, pi, gp, result, gv, a_dt, sh,
                                       own_weights, is, js, ks, npart, cloud_ord, nord);
    }
  }
  ProfTimer tr(dc_prof_t_[3], dc_prof_n_[3]);   // the reverse sum of the halo slots
  HaloReverseAdd(result, 0, 3);
}
template void DustGasDrag::CloudCoupledOperatorT<LeafTraversal>(Driver *, int,
    DvceArray5D<Real> &, DvceArray5D<Real> &, DvceArray2D<Real> *, const bool);
template void DustGasDrag::CloudCoupledOperatorT<LeafTraversal3D>(Driver *, int,
    DvceArray5D<Real> &, DvceArray5D<Real> &, DvceArray2D<Real> *, const bool);

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::CloudDefectCorrection
//! \brief cloud_dc_sweeps sweeps (dc1: 1, dc2: 2; N with the hidden test_dc_nsweeps = N) of
//! x <- x + (rho + Q)^-1 (M + P - rho x -
//! D M G x) on u* (the leaf cells of this rank); called by every rank at every working stage.
//! The operator: CloudCoupledOperator (both dimensions).
//! The ghost cells of x by the blocking exchange (the linear gather reads them)

void DustGasDrag::CloudDefectCorrection(Driver *pdrive, int stage) {
  const auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  // dmom is free here: the drag history of the stage has read it (AddDragHistoryGas precedes the
  // solve) and the kick clears it before its deposit; its slots cover the halo (nfld).  No
  // gather blend (as the kick's on the dc1 path, imex_gather_blend off)
  for (int s=0; s<cloud_dc_sweeps; ++s) {
    ExchangeUstarBlocking(ustar, dc_cfield);
    CloudCoupledOperator(pdrive, stage, ustar, dmom, nullptr, false);
    ProfTimer tc(dc_prof_t_[4], dc_prof_n_[4]);   // the correction of the leaf cells
    auto &u0 = pmy_pack->phydro->u0;
    auto qp = qdep;
    auto x = ustar;
    auto wk = dmom;
    par_for("dust_cloud_dc_correct", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      const Real rho = u0(m,IDN,k,j,i);
      const Real pinv = 1.0/(rho + qp(m,0,k,j,i));
      for (int d=0; d<3; ++d) {
        const Real av = wk(m,d,k,j,i) + rho*x(m,d,k,j,i);
        const Real rv = u0(m,IM1+d,k,j,i) + qp(m,1+d,k,j,i) - av;
        x(m,d,k,j,i) += pinv*rv;
      }
    });
  }
}

}  // namespace dust
