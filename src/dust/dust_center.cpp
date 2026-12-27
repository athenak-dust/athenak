//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dust_center.cpp
//! \brief The center cells of point particles in the frame of the gas (3-D shearing box).
//!
//! The implicit stages deposit and gather at y + sh x (ImplicitShearShift), so the cell of a
//! particle's center there can lie beyond an x2 face of the particle's block, by at most one of
//! its cells (PMCheckHalo).  The split of the residual between gas and dust (ApplyPMBR) needs the
//! coupled mass m c of all particles centered in a cell on the rank that owns the cell, and the
//! cell's correction per unit coupled mass back at every particle.  The owner is the one leaf
//! cell that contains the shifted position, at any level.
//!
//! For every x2 face of a block and every leaf block beyond it, a strip holds one entry per cell
//! that a center can fall into, at the resolution of the owner: one layer of cells at the same
//! level or next to a coarser block, two layers next to finer blocks.  CenterForward adds the
//! mass of the strips to the owner cells, CenterBack returns the corrections through the same
//! entries: the sum over the particles is the sum over the cells, so the momentum of gas and dust
//! is conserved to rounding and the result does not depend on the blocks or the ranks.  Entries
//! of other ranks go in one message per pair of ranks and direction.  The blocking calls run
//! inside one task that every rank executes (dust_solver.cpp).

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "particles/particles.hpp"
#include "bvals/mpi_buffer.hpp"
#include "dust.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace dust {
namespace {

[[noreturn]] void CenterFatal(const char *what) {
  std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
            << "center cells of point particles: " << what << std::endl;
#if MPI_PARALLEL_ENABLED
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
  std::exit(EXIT_FAILURE);
}

// a count or index as int: the lists, the kernels and MPI take ints
int ToInt(const std::int64_t n, const char *what) {
  if (n < 0 || n > std::numeric_limits<int>::max()) CenterFatal(what);
  return static_cast<int>(n);
}

// one strip: the block src, its x2 face (0 inner, 1 outer), the leaf block dst beyond it, the
// level of dst minus that of src, and for a finer dst its quarter of the face (x1 half + 2 x3 half)
struct Strip {int rank, src, face, dst, dlev, q;};

// whether dst lies beyond the x2 face of src (periodic x2), and the strip
bool FaceStrip(Mesh *pm, const int src, const int face, const int dst, Strip &s) {
  const LogicalLocation &a = pm->lloc_eachmb[src], &b = pm->lloc_eachmb[dst];
  const std::int64_t n2 = static_cast<std::int64_t>(pm->nmb_rootx2) << (a.level - pm->root_level);
  std::int64_t y = a.lx2 + (face == 0 ? -1 : 1);
  y = (y < 0) ? y + n2 : (y >= n2 ? y - n2 : y);
  s = {0, src, face, dst, b.level - a.level, 0};
  if (s.dlev == 0) return b.lx1 == a.lx1 && b.lx3 == a.lx3 && b.lx2 == y;
  if (s.dlev == -1) return b.lx1 == (a.lx1 >> 1) && b.lx3 == (a.lx3 >> 1) && b.lx2 == (y >> 1);
  if (s.dlev == 1) {
    s.q = (b.lx1 & 1) | ((b.lx3 & 1) << 1);
    return (b.lx1 >> 1) == a.lx1 && (b.lx3 >> 1) == a.lx3 && b.lx2 == 2*y + (face == 0 ? 1 : 0);
  }
  return false;
}

// the cells (of a block's array with ghost cells) of a strip in the order of CenterStrips::Entry
void StripCells(Mesh *pm, const Strip &s, std::vector<int> &cells) {
  const auto &id = pm->mb_indcs;
  const int nc1 = id.nx1 + 2*id.ng, nc2 = id.nx2 + 2*id.ng;
  const LogicalLocation &a = pm->lloc_eachmb[s.src];
  const int half = (s.dlev < 0) ? 2 : 1;
  const int n1 = id.nx1/half, n3 = id.nx3/half, nl = (s.dlev > 0) ? 2 : 1;
  const int o1 = (s.dlev < 0) ? (a.lx1 & 1)*n1 : 0, o3 = (s.dlev < 0) ? (a.lx3 & 1)*n3 : 0;
  for (int l=0; l<nl; ++l) {
    const int j = (s.face == 1) ? id.js + l : id.je - l;
    for (int k=0; k<n3; ++k) {
      for (int i=0; i<n1; ++i) {
        cells.push_back(((id.ks + o3 + k)*nc2 + j)*nc1 + id.is + o1 + i);
      }
    }
  }
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::BuildCenterStrips
//! \brief The strips of this rank's blocks and the entries of other ranks' strips in this rank's
//! cells, from the block list of the current mesh (collective: every rank builds at the same
//! stage).  Both sides order the strips by (source block, face, target block).

void DustGasDrag::BuildCenterStrips() {
  Mesh *pm = pmy_pack->pmesh;
  auto &cs = center_strips;
  const auto &id = pm->mb_indcs;
  const int nmb = pmy_pack->nmb_thispack, gids = pmy_pack->gids, me = global_variable::my_rank;
  const std::int64_t ncell = static_cast<std::int64_t>(id.nx1 + 2*id.ng)*(id.nx2 + 2*id.ng)*
                             (id.nx3 + 2*id.ng);
  (void) ToInt(ncell*nmb, "the cells of the blocks of a rank exceed the int range");
  std::vector<Strip> out, in;
  for (int m=0; m<nmb; ++m) {
    std::set<int> near;
    near.insert(gids + m);
    for (int n=0; n<pmy_pack->pmb->nnghbr; ++n) {
      const int g = pmy_pack->pmb->nghbr.h_view(m,n).gid;
      if (g >= 0) near.insert(g);
    }
    for (const int g : near) {
      Strip s;
      for (int f=0; f<2; ++f) {
        if (FaceStrip(pm, gids + m, f, g, s)) {s.rank = pm->rank_eachmb[g]; out.push_back(s);}
        if (pm->rank_eachmb[g] != me && FaceStrip(pm, g, f, gids + m, s)) {
          s.rank = pm->rank_eachmb[g];
          in.push_back(s);
        }
      }
    }
  }
  auto order = [&](const Strip &x, const Strip &y) {   // the strips within this rank first
    return std::make_tuple(x.rank != me, x.rank, x.src, x.face, x.dst) <
           std::make_tuple(y.rank != me, y.rank, y.src, y.face, y.dst);
  };
  std::sort(out.begin(), out.end(), order);
  std::sort(in.begin(), in.end(), order);

  cs.off = DvceArray3D<int>("dust_center_off", std::max(1, nmb), 2, 4);
  cs.dlev = DvceArray2D<int>("dust_center_dlev", std::max(1, nmb), 2);
  auto off = Kokkos::create_mirror_view(cs.off);
  auto dlev = Kokkos::create_mirror_view(cs.dlev);
  Kokkos::deep_copy(off, -1);
  Kokkos::deep_copy(dlev, 0);
  std::vector<int> cells, tgt;
  cs.send_rank.clear(); cs.send_off.clear(); cs.send_cnt.clear();
  cs.recv_rank.clear(); cs.recv_off.clear(); cs.recv_cnt.clear();
  auto message = [](std::vector<int> &rank, std::vector<int> &from, std::vector<int> &cnt,
                    const int r, const int at, const int n) {
    if (rank.empty() || rank.back() != r) {rank.push_back(r); from.push_back(at); cnt.push_back(0);}
    cnt.back() += n;
  };
  std::int64_t nent = 0, nlocal = 0, nrecv = 0;
  const char *many = "the strips of a rank exceed the int range";
  std::vector<int> covered(2*nmb, 0);
  for (const Strip &s : out) {
    cells.clear();
    StripCells(pm, s, cells);
    const int m = s.src - gids, n = static_cast<int>(cells.size());
    (void) ToInt(nent + n, many);
    off(m, s.face, s.q) = ToInt(nent, many);
    dlev(m, s.face) = s.dlev;
    covered[2*m + s.face] += (s.dlev > 0) ? 1 : 4;
    if (s.rank == me) {
      for (const int c : cells) tgt.push_back(static_cast<int>((s.dst - gids)*ncell + c));
      nlocal += n;
    } else {
      message(cs.send_rank, cs.send_off, cs.send_cnt, s.rank, ToInt(nent, many), n);
    }
    nent += n;
  }
  for (const int c : covered) {
    if (c != 4) CenterFatal("an x2 face without exactly one layer of leaf blocks beyond it");
  }
  for (const Strip &s : in) {
    cells.clear();
    StripCells(pm, s, cells);
    for (const int c : cells) tgt.push_back(static_cast<int>((s.dst - gids)*ncell + c));
    (void) ToInt(nrecv + static_cast<std::int64_t>(cells.size()), many);
    message(cs.recv_rank, cs.recv_off, cs.recv_cnt, s.rank, ToInt(nrecv, many),
            static_cast<int>(cells.size()));
    nrecv += static_cast<std::int64_t>(cells.size());
  }
  (void) ToInt(nlocal + nrecv, many);
  cs.nent = ToInt(nent, many);
  cs.nlocal = static_cast<int>(nlocal);
  cs.nrecv = static_cast<int>(nrecv);
  // the messages back carry three values per entry
  for (const auto *cnt : {&cs.send_cnt, &cs.recv_cnt}) {
    for (const int n : *cnt) {
      (void) ToInt(3*static_cast<std::int64_t>(n), "a message of the strips exceeds the int range");
    }
  }
  Kokkos::deep_copy(cs.off, off);
  Kokkos::deep_copy(cs.dlev, dlev);
  // (kept while they are large enough with an adaptive mesh, as the other message buffers)
  const std::size_t one = 1;
  GrowMPIBuffer(cs.tgt, std::max(one, tgt.size()), cs.reuse);
  GrowMPIBuffer(cs.val, std::max(one, 3*static_cast<std::size_t>(nent)), cs.reuse);
  GrowMPIBuffer(cs.rbuf, std::max(one, 3*static_cast<std::size_t>(nrecv)), cs.reuse);
  if (!tgt.empty()) {
    auto td = Kokkos::subview(cs.tgt, std::make_pair(static_cast<std::size_t>(0), tgt.size()));
    auto th = Kokkos::create_mirror_view(td);
    for (std::size_t e=0; e<tgt.size(); ++e) th(e) = tgt[e];
    Kokkos::deep_copy(td, th);
  }
#if MPI_PARALLEL_ENABLED
  if (cs.comm == MPI_COMM_NULL) MPI_Comm_dup(MPI_COMM_WORLD, &cs.comm);
#endif
  cs.built = true;
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::CenterMessages
//! \brief The messages of the strips, completed at once.  forward: the entries of this rank's
//! strips in other ranks' cells (val) to their owners (rbuf), nvar values each; else back.

void DustGasDrag::CenterMessages(const bool forward, const int nvar) {
#if MPI_PARALLEL_ENABLED
  auto &cs = center_strips;
  const auto &rs = forward ? cs.send_rank : cs.recv_rank, &rr = forward ? cs.recv_rank : cs.send_rank;
  const auto &os = forward ? cs.send_off : cs.recv_off, &orr = forward ? cs.recv_off : cs.send_off;
  const auto &ns = forward ? cs.send_cnt : cs.recv_cnt, &nr = forward ? cs.recv_cnt : cs.send_cnt;
  Real *ps = forward ? cs.val.data() : cs.rbuf.data();
  Real *pr = forward ? cs.rbuf.data() : cs.val.data();
  if (rs.empty() && rr.empty()) return;
  std::vector<MPI_Request> req(rs.size() + rr.size(), MPI_REQUEST_NULL);
  Kokkos::fence();
  bool ok = true;
  const std::size_t nv = nvar;
  const int tag = forward ? 1 : 2;
  for (std::size_t q=0; q<rr.size(); ++q) {
    ok = ok && MPI_Irecv(pr + orr[q]*nv, nr[q]*nvar, MPI_ATHENA_REAL, rr[q], tag, cs.comm,
                         &req[q]) == MPI_SUCCESS;
  }
  for (std::size_t q=0; q<rs.size(); ++q) {
    ok = ok && MPI_Isend(ps + os[q]*nv, ns[q]*nvar, MPI_ATHENA_REAL, rs[q], tag, cs.comm,
                         &req[rr.size() + q]) == MPI_SUCCESS;
  }
  ok = ok && MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE) ==
             MPI_SUCCESS;
  if (!ok) CenterFatal("MPI error in the exchange of the strips");
#else
  (void)forward; (void)nvar;
#endif
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::CenterForward
//! \brief Adds the coupled mass of the strips (val, one value per entry) over the cell volume to
//! res(m,3) of the owner cells.

void DustGasDrag::CenterForward(DvceArray5D<Real> &res) {
  auto &cs = center_strips;
  CenterMessages(true, 1);
  auto r = res;
  auto val = cs.val, rbuf = cs.rbuf;
  auto tgt = cs.tgt;
  auto &mbsize = pmy_pack->pmb->mb_size;
  const int nloc = cs.nlocal, n1 = r.extent_int(4), n2 = r.extent_int(3);
  const int ncell = n1*n2*r.extent_int(2);
  Kokkos::parallel_for("dust_center_add", Kokkos::RangePolicy<>(DevExeSpace(), 0, nloc + cs.nrecv),
  KOKKOS_LAMBDA(const int e) {
    const Real mc = (e < nloc) ? val(e) : rbuf(e - nloc);
    if (mc == 0.0) return;
    const int m = tgt(e)/ncell, c = tgt(e) - m*ncell;
    const int k = c/(n1*n2), j = (c - k*n1*n2)/n1, i = c - (k*n2 + j)*n1;
    const Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2*mbsize.d_view(m).dx3;
    Kokkos::atomic_add(&r(m,3,k,j,i), mc/vol);
  });
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::CenterBack
//! \brief The values res(m,0..2) of the owner cells into the strips (val, three per entry).

void DustGasDrag::CenterBack(DvceArray5D<Real> &res) {
  auto &cs = center_strips;
  auto r = res;
  auto val = cs.val, rbuf = cs.rbuf;
  auto tgt = cs.tgt;
  const int nloc = cs.nlocal, n1 = r.extent_int(4), n2 = r.extent_int(3);
  const int ncell = n1*n2*r.extent_int(2);
  Kokkos::parallel_for("dust_center_get", Kokkos::RangePolicy<>(DevExeSpace(), 0, nloc + cs.nrecv),
  KOKKOS_LAMBDA(const int e) {
    const int m = tgt(e)/ncell, c = tgt(e) - m*ncell;
    const int k = c/(n1*n2), j = (c - k*n1*n2)/n1, i = c - (k*n2 + j)*n1;
    for (int d=0; d<3; ++d) {
      if (e < nloc) {
        val(3*static_cast<std::size_t>(e) + d) = r(m,d,k,j,i);
      } else {
        rbuf(3*static_cast<std::size_t>(e - nloc) + d) = r(m,d,k,j,i);
      }
    }
  });
  CenterMessages(false, 3);
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::CenterMassDiag
//! \brief hidden test_drag_diagnostic_interval: the coupled mass in the active cells, the sum of
//! V res(m,3) after CenterForward, against the sum of m c over the particles.  A particle whose
//! center falls into no active cell would take no part in the split.

void DustGasDrag::CenterMassDiag(const DvceArray5D<Real> &res, const Real a_dt, const int stage) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int ncells = pmy_pack->nmb_thispack*nx3*nx2*nx1;
  const int npart = pmy_pack->ppart->nprtcl_thispack;
  const bool three_d = pmy_pack->pmesh->three_d;
  auto &mbsize = pmy_pack->pmb->mb_size;
  auto pr = pmy_pack->ppart->prtcl_rdata;
  auto r = res;
  double sum[2] = {0.0, 0.0};
  Kokkos::parallel_reduce("dust_center_diag_cells", Kokkos::RangePolicy<>(DevExeSpace(), 0, ncells),
  KOKKOS_LAMBDA(const int idx, double &a) {
    int m = idx;
    const int i = is + m % nx1; m /= nx1;
    const int j = js + m % nx2; m /= nx2;
    const int k = ks + m % nx3; m /= nx3;
    double vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2;
    if (three_d) vol *= mbsize.d_view(m).dx3;
    a += vol*r(m,3,k,j,i);
  }, Kokkos::Sum<double>(sum[0]));
  Kokkos::parallel_reduce("dust_center_diag_dust", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
  KOKKOS_LAMBDA(const int p, double &a) {
    if (pr(IPM,p) > 0.0) a += pr(IPM,p)*(a_dt/(pr(IPTS,p) + a_dt));
  }, Kokkos::Sum<double>(sum[1]));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, sum, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
  if (global_variable::my_rank == 0) {
    std::cout << "# DUST_DC_DIAG cycle=" << pmy_pack->pmesh->ncycle << " stage=" << stage
              << " centered mass error="
              << ((sum[1] > 0.0) ? (sum[0] - sum[1])/sum[1] : sum[0]) << std::endl;
  }
}

}  // namespace dust
