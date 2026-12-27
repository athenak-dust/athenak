#ifndef DUST_DUST_HPP_
#define DUST_DUST_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dust.hpp
//! \brief definitions for DustGasDrag class: Lagrangian dust particles coupled to a
//! Hydro gas by stiff mutual drag.  The module supports the imex2+ IMEX(4,3,2) method
//! (Krapp et al. 2024) and the RK2 PC2 midpoint coupling (the hybrid with its split-BE
//! fallback was retired).  Both use the particle-mesh scatter/gather method of
//! Yang & Johansen (2016) with exact momentum-conserving back-reaction (PMBR), and the
//! O(N) closed-form per-cell drag solve of Benitez-Llambay, Krapp & Pessah (2019)
//! generalized to per-particle stopping times.
//!
//! This module couples the Particles and Hydro modules the same way IonNeutral couples
//! Hydro and MHD: it owns the combined task graph, the deposited fields, and the drag
//! kernels, while particle storage/migration stays in Particles and fluxes/BCs in Hydro.

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <chrono>
#include <string>
#include <type_traits>
#include <vector>

#include "athena.hpp"
#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif
#include "coordinates/cell_locations.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "tasklist/task_list.hpp"
#include "bvals/bvals.hpp"
#include "dust_input.hpp"

// a device function kept out of line (rare paths of the hot cloud kernels, whose speed is
// sensitive to their code size)
#if defined(__CUDACC__)
#define DUST_NOINLINE __noinline__
#else
#define DUST_NOINLINE __attribute__((noinline))
#endif

// forward declarations
class Driver;
class MeshBlockPack;
class ShearingBoxCC;

// constants that enumerate particle-mesh deposit schemes
enum class DustDeposit {ngp=0, cic=1, tsc=2};

// contract for per-particle stopping times.  The default species_fixed mode keeps the
// configured species table authoritative; particle_static permits arbitrary positive
// per-particle values that remain constant; dynamic refreshes their global maximum once
// per cycle.
enum class DustStoppingTimeMode {species_fixed=0, particle_static=1, dynamic=2};

// `local` is the regression baseline.  `dc1` and `dc2` unconditionally accept one and two
// fixed defect corrections (the hidden <dust>/test_dc_nsweeps = N replaces that count,
// dust.cpp); `pcg` solves the coupled system to its tolerance (the reference).
enum class DustDragSolver {local=0, dc1=2, dc2=3, pcg=4};

// Time coupling between the hydro RK update and particle drag: imex (imex2+) or pc2 (rk2).  The
// hybrid coupling with its automatic split backward-Euler was retired.
enum class DustCoupling {imex=0, pc2=1};

// Experimental transfer choices on the narrowly supported static-SMR path. The
// instant_switch choice is retained only as a negative control. refinable_cloud gives
// every particle its own hat cloud: weights are exact integrals of
// the cloud over active leaf cells, and clouds change size only by the exact B-spline
// two-scale split (see DustGasDrag::SplitCloudsP1).
// (the value 2 belonged to a transfer that has been removed)
enum class DustSMRTransfer {none=0, instant_switch=1, refinable_cloud=3};

// <dust>/refinable_mode: preset parameter sets of the refinable clouds.
//   standard (input value "default"): the moving P1 split, G (quantum merge under the pass budget
//     beta = cloud_merge_budget) and R (resampling with the cap eta = cloud_resample_eta), both
//     on their schedules;
//   careful_merge: default plus the quiet-state gates: stage X (the exact stencil
//     re-merge of complete P1 families before G; off in a 3-D shearing box, where the shear
//     separates the members of a family), the structure-relative budget kappa = 1 and the cold
//     gate of R (cloud_resample_cold_alpha = 0.05);
//   split_only: the split alone (no X, no G, no R).
// A key given explicitly overrides its preset value (advanced use).
enum class RefinableMode {standard, careful_merge, split_only};

// Device-copyable description of the refinable-cloud geometry: the finest-level virtual grid
// (every MeshBlock aligns with it) and the 1-D cloud weights.
struct CloudGeometry {
  static constexpr int kCloudWeightCache = 25;   // leaf weights a kernel keeps from its gather

  // Cloud code stored in PLEV: bits 0-3 the cloud level, bits 4-5 (x2) and 6-7 (x1) a
  // transition lobe (0 none, 1 lower, 2 upper, 3 both); bit 8 is set only on gather calls and
  // evaluates the leaf reconstructions at the particle along lobed directions.  A
  // transition cloud (mode 2: lobed weights, point-valued reconstructions) is the rigid union of a
  // level-lev child and the unpaired edge child next to it: along a lobed direction
  // its shape is (2/3) S_ell(x - x_p) + (1/3) S_ell(x - x_p -/+ ell), the P1 (FEM)
  // transition hat with half-widths ell and 2 ell, peaked at the particle.
  static constexpr int kCloudLevelMask = 15;
  static constexpr int kCloudLobeShift2 = 4;
  static constexpr int kCloudLobeShift1 = 6;
  static constexpr int kCloudGatherPoint = 256;
  // 3-D refinable clouds: bits 9-10 the x3 lobe; 2-D codes never set them
  static constexpr int kCloudLobeShift3 = 9;
  KOKKOS_INLINE_FUNCTION
  static int CloudLevel(const int code) {return code & kCloudLevelMask;}
  KOKKOS_INLINE_FUNCTION
  static int CloudLobe3(const int code) {return (code >> kCloudLobeShift3) & 3;}
  KOKKOS_INLINE_FUNCTION
  static int CloudLobe1(const int code) {return (code >> kCloudLobeShift1) & 3;}
  KOKKOS_INLINE_FUNCTION
  static int CloudLobe2(const int code) {return (code >> kCloudLobeShift2) & 3;}
  // Code handed to gathers: the lobed weights and the point value of each leaf's linear
  // reconstruction (the transition mode 2, the only one).
  KOKKOS_INLINE_FUNCTION
  static int GatherCode(const int code) {return code | kCloudGatherPoint;}

  int cloud_nlev = 0;                 // max_level - root_level
  int cloud_max_level = 0;            // clouds are never split beyond this level
  bool cloud_split_everywhere = false; // control: split regardless of the local mesh
  bool cloud_split_overlap = true;     // split once the (shrunk) support touches finer leaves
                                       // instead of once it lies entirely on them
  Real root_dx1 = 0.0, root_dx2 = 0.0;
  Real fine_dx1 = 0.0, fine_dx2 = 0.0;
  int ncoarse1 = 0, ncoarse2 = 0;     // root cells of the mesh
  int nfine1 = 0, nfine2 = 0;         // finest virtual cells
  Real x1min = 0.0, x1max = 0.0;
  Real x2min = 0.0, x2max = 0.0;

  KOKKOS_INLINE_FUNCTION
  static int WrapIndex(const int index, const int extent) {
    int wrapped = index % extent;
    return (wrapped < 0) ? wrapped + extent : wrapped;
  }

  KOKKOS_INLINE_FUNCTION
  static Real WrapPosition(const Real x, const Real xmin, const Real xmax) {
    Real length = xmax - xmin;
    Real wrapped = x;
    while (wrapped < xmin) wrapped += length;
    while (wrapped >= xmax) wrapped -= length;
    return wrapped;
  }

  // Wrap a particle into [min, max) with its RK position registers, before
  // its block is set from the position.  The leaf lookups wrap the position themselves; without
  // writing it back, a particle within round-off of a periodic face (y = -1e-20, or y = ymax after
  // the +L wrap of the routing rounded up) got the block on the other side while it kept its
  // position, and the next routing aborted.
  template <class PR>
  KOKKOS_INLINE_FUNCTION
  static void WrapParticle(const PR &pr, const int p, const Real x1min, const Real x1max,
                           const Real x2min, const Real x2max) {
    const Real x = pr(IPX,p), y = pr(IPY,p);
    const Real xw = WrapPosition(x, x1min, x1max), yw = WrapPosition(y, x2min, x2max);
    if (xw != x) {pr(IPX,p) = xw; pr(IPX1,p) += xw - x;}
    if (yw != y) {pr(IPY,p) = yw; pr(IPY1,p) += yw - y;}
  }

  KOKKOS_INLINE_FUNCTION
  static Real HatCDF(const Real s) {
    if (s <= -1.0) return 0.0;
    if (s >= 1.0) return 1.0;
    return (s <= 0.0) ? 0.5*SQR(1.0 + s) : 1.0 - 0.5*SQR(1.0 - s);
  }

  // Antiderivative of s*(1-|s|), the first moment of the unit hat, clamped outside
  // [-1,1] so that differences give the moment of the hat over any interval.
  KOKKOS_INLINE_FUNCTION
  static Real HatMoment(const Real s) {
    if (s <= -1.0 || s >= 1.0) return 1.0/6.0;
    return (s <= 0.0) ? 0.5*SQR(s) + SQR(s)*s/3.0 : 0.5*SQR(s) - SQR(s)*s/3.0;
  }

  // Minimum-image displacement in a periodic direction.
  KOKKOS_INLINE_FUNCTION
  static Real MinImage(const Real d, const Real length) {
    return d - length*round(d/length);
  }
  KOKKOS_INLINE_FUNCTION
  Real MinImage1(const Real d) const {return MinImage(d, x1max - x1min);}
  KOKKOS_INLINE_FUNCTION
  Real MinImage2(const Real d) const {return MinImage(d, x2max - x2min);}

  KOKKOS_INLINE_FUNCTION
  Real CloudHalfWidth1(const int lev) const {
    return root_dx1/static_cast<Real>(1 << (lev & kCloudLevelMask));
  }
  KOKKOS_INLINE_FUNCTION
  Real CloudHalfWidth2(const int lev) const {
    return root_dx2/static_cast<Real>(1 << (lev & kCloudLevelMask));
  }
};

//----------------------------------------------------------------------------------------
//! CompensatedDrift: the position (x0, c0) -- rounded value and low-order part -- moved by d
//! with compensated (Kahan) summation: column ix gets the rounded sum, column ic its low part.
//! The true position x0 + c0 + d is kept to within ~ulp(d), not ~ulp(x0), per step.
template <class PR>
KOKKOS_INLINE_FUNCTION
void CompensatedDrift(const PR &pr, const int p, const int ix, const int ic, const Real x0,
                      const Real c0, const Real d) {
  const Real y = d + c0;
  const Real t = x0 + y;
  pr(ic,p) = y - (t - x0);
  pr(ix,p) = t;
}

//----------------------------------------------------------------------------------------
//! TriggerCloudCode: the cloud code the density trigger uses with <dust>/cloud_split_max_level =
//! lcap and amr_rho_kernel_above_split_max_level = split_max_level (the default is leaf): a plain
//! cloud above lcap (switched to a finer leaf by the cloud instant switch, the
//! mass of level lcap) as a plain level-lcap cloud; every other code as it is.
KOKKOS_INLINE_FUNCTION
int TriggerCloudCode(const int code, const int lcap) {
  return ((code & ~CloudGeometry::kCloudLevelMask) == 0 && code > lcap) ? lcap : code;
}

//----------------------------------------------------------------------------------------
//! \struct ResampleCapTable
//! The R mass cap of a plain cloud of level L: eta_L m0 / 2^(d L) (d = 3 in 3-D, else 2),
//! eta_L <= 0: no cap.  With <dust>/cloud_split_max_level = Lc the entries above Lc are that of
//! Lc (a cloud above the cap carries the mass of level Lc).  Stored as eta_L / 2^(d L), so Cap()
//! is bit-identical to eta m0 / 2^(d L) for a constant eta.  Small enough to be captured by
//! value in kernels.

struct ResampleCapTable {
  static constexpr int kLevels = CloudGeometry::kCloudLevelMask + 1;
  Real f[kLevels];
  KOKKOS_INLINE_FUNCTION
  Real Cap(const Real m0, const int lev) const {
    const Real g = f[lev & CloudGeometry::kCloudLevelMask];
    return (g > 0.0) ? g*m0 : 1.0e300;
  }
};

//----------------------------------------------------------------------------------------
//! \struct CloudShape1D
//! The shape of a refinable cloud along one direction and its integrals over a cell between two
//! faces (weight and first moment), the integrals of the hat CDF (CloudGeometry::HatCDF, HatMoment)
//! evaluated at arbitrary faces.  Shared by the 2-D LeafTraversal and the 3-D LeafTraversal3D (both
//! reach it as LeafTraversal::MakeShape / FaceAt / Cell, LeafTraversal derives from it); moved out
//! of LeafTraversal unchanged.

struct CloudShape1D {
  // the cloud shape along one direction
  struct Shape {
    Real x = 0.0, ell = 1.0, inv = 1.0, sl = 0.0, lo = 0.0, hi = 0.0;
    int lobe = 0;
    bool both = false, point = false;
  };
  KOKKOS_INLINE_FUNCTION
  static Shape MakeShape(const Real x, const Real ell_in, const Real inv_in, const int lobe_in,
                         const bool point) {
    Shape s;
    s.both = (lobe_in == 3);
    s.ell = s.both ? 2.0*ell_in : ell_in;
    s.lobe = s.both ? 0 : lobe_in;
    s.sl = (s.lobe == 1) ? -s.ell : s.ell;
    s.lo = (s.lobe == 1) ? x - 2.0*s.ell : x - s.ell;
    s.hi = (s.lobe == 2) ? x + 2.0*s.ell : x + s.ell;
    s.x = x;
    s.point = point;
    s.inv = s.both ? 0.5*inv_in : inv_in;   // = 1/ell (powers of two: exact)
    return s;
  }
  // the shape's cumulative values at a face z of one direction: the hat CDF of the plain part
  // and of the lobe, and (kMoments) their first-moment antiderivatives.  A cell takes the
  // differences of its two faces, so a run of cells evaluates each face once.
  struct Face {Real c = 0.0, cl = 0.0, h = 0.0, hl = 0.0;};
  template <bool kMoments>
  KOKKOS_INLINE_FUNCTION
  static Face FaceAt(const Shape &s, const Real z) {
    using T = CloudGeometry;
    Face f;
    const Real sz = (z - s.x)*s.inv;
    f.c = T::HatCDF(sz);
    if constexpr (kMoments) f.h = T::HatMoment(sz);
    if (s.lobe) {
      const Real tz = (z - s.x - s.sl)*s.inv;
      f.cl = T::HatCDF(tz);
      if constexpr (kMoments) f.hl = T::HatMoment(tz);
    }
    return f;
  }
  // weight and (kMoments) first moment (about the particle, length units) over the cell
  // between the faces a and b
  template <bool kMoments>
  KOKKOS_INLINE_FUNCTION
  static void Cell(const Shape &s, const Face &a, const Face &b, Real &w, Real &g) {
    w = b.c - a.c;
    g = 0.0;
    if constexpr (kMoments) g = (s.both && s.point) ? 0.0 : s.ell*(b.h - a.h);
    if (s.lobe) {
      const Real wl = b.cl - a.cl;
      w = (2.0/3.0)*w + (1.0/3.0)*wl;
      if constexpr (kMoments) {
        g = s.point ? 0.0 : (2.0/3.0)*g + (1.0/3.0)*(s.ell*(b.hl - a.hl) + s.sl*wl);
      }
    }
  }

};

//----------------------------------------------------------------------------------------
//! \struct LeafTraversal
//! Block-local traversal of the actual leaves under a
//! refinable cloud, without the global virtual finest grid of CloudGeometry.
//!
//! Each MeshBlock knows its box, its level and its adjacent MeshBlocks (from the AthenaK
//! neighbor table, every distinct neighbor once, with the periodic shift that puts it next
//! to the block).  A cloud owned by block m is integrated exactly over every leaf cell of m
//! and of its neighbors that its support overlaps: per direction the integral of the cloud
//! shape over the leaf interval is a difference of the hat CDF (and of its first moment),
//! the integrals of the hat CDF (CloudGeometry::HatCDF, HatMoment) evaluated at the leaf faces
//! instead of the faces of the virtual finest cells.  The integral over a leaf is the sum of
//! the integrals over its finest sub-cells, so the weights and first moments equal those of
//! the table up to round-off; lobes, gather codes and the point rule are handled as there.
//! The sum of the weights is returned so that a support reaching beyond the neighbors
//! (possible only for clouds much coarser than the leaves) is detected, not truncated.
//!
//! Block slots: [0, nmb) the blocks of this rank (slot = gid - gids), [nmb, nfld)
//! the blocks of other ranks next to them (halo blocks: their leaf fields are exchanged, see
//! DustHalo), [nfld, nall) every other block of the mesh (geometry only, for the eligibility
//! queries that leave the neighborhood and for Locate).  One rank: nfld = nall = nmb.

struct LeafTraversal : CloudShape1D {
  static constexpr int kMaxNb = 16;    // distinct neighbors of a 2-D block (12 at most)
  int nmb = 0, gids = 0;
  int nfld = 0, nall = 0;              // slots with leaf fields (local + halo), all slots
  int nx1 = 0, nx2 = 0, is = 0, js = 0, ncells1 = 0, ncells2 = 0;
  Real lx = 0.0, ly = 0.0, x1min = 0.0, x2min = 0.0, x1max = 0.0, x2max = 0.0;
  Real ilx = 0.0, ily = 0.0;           // 1/lx, 1/ly
  Real root_dx1 = 0.0, root_dx2 = 0.0;
  Real iroot_dx1 = 0.0, iroot_dx2 = 0.0;   // 1/root_dx1, 1/root_dx2
  DvceArray2D<Real> box;               // (b, 0..5): x1min, x2min, dx1, dx2, 1/dx1, 1/dx2 of slot b
  DvceArray1D<int> nnb;                // number of neighbors of local block m
  DvceArray2D<int> nb;                 // (m, k): slot of neighbor k (local or halo)
  DvceArray3D<int> nbs;                // (m, k, 0..1): periodic shift (in domain lengths)
  // Split / merge eligibility on integer coordinates of the finest level (no
  // stored grid).  Block m covers the finest cells [fbox(m,0), fbox(m,1)) x [fbox(m,2),
  // fbox(m,3)); blev(m) is its level above the root.  The region where the (dilated) level
  // map of the table exceeds lev is the union of the blocks of level >= lev + 1, each widened
  // by rdil[lev + 1] finest cells (cloud_split_buffer): a higher level has a
  // smaller region and a smaller widening, so it lies inside.
  static constexpr int kMaxLev = 16;
  int nlev = 0, nfine1 = 0, nfine2 = 0;
  Real fine_dx1 = 0.0, fine_dx2 = 0.0;
  int rdil[kMaxLev + 1] = {0};
  int cloud_max_level = 0;
  bool split_everywhere = false, split_overlap = false;
  DvceArray1D<int> blev;
  DvceArray2D<int> fbox;
  // (m): the finest level among local block m and its neighbors, i.e. among the
  // candidates of a query that needs no global search
  DvceArray1D<int> nbmax;
  // (m, 0..1): width of the ring around block m (finest cells, per direction) that its
  // neighbors certainly hold: the smallest neighbor extent, checked when built (0 if the
  // check fails); a query inside it needs no coverage test
  DvceArray2D<int> safe;
  // sorted logical-location keys of the blocks and their blocks (Locate)
  DvceArray1D<std::int64_t> lockey;
  DvceArray1D<int> locblk;
  int nloc = 0;

  KOKKOS_INLINE_FUNCTION
  static Real Wrap(const Real x, const Real xmin, const Real xmax) {
    const Real l = xmax - xmin;
    Real w = x;
    while (w < xmin) w += l;
    while (w >= xmax) w -= l;
    return w;
  }

  // ---- candidate blocks ----------------------------------------------------------------
  // Every query is answered in the frame of the anchor block m (the periodic image of the
  // position next to m).  Local: m and its distinct neighbors, each with the periodic shift
  // (domain lengths, from the direction of its neighbor slot) that puts it on that side of
  // m, so the two images of a block that is the neighbor on both sides (one or two blocks
  // across the domain) both appear.  Global: every block of the pack in every periodic image
  // that meets the query box [ia, ib] x [ja, jb] (finest cells, inclusive) widened by r, so a
  // query of any width is answered; used when the anchor's neighborhood does not hold the
  // whole query.  f(b, sx, sy): block b shifted by -(sx, sy) domain lengths.
  KOKKOS_INLINE_FUNCTION
  static int FloorDiv(const int a, const int n) {
    const int q = a/n;
    return (a % n != 0 && a < 0) ? q - 1 : q;
  }
  // the images k (shift +k n) of [c0 - r, c1 + r) that meet [a, b]: k0..k1 (none if k0 > k1)
  KOKKOS_INLINE_FUNCTION
  static void ImageRange(const int c0, const int c1, const int r, const int n, const int a,
                         const int b, int &k0, int &k1) {
    k0 = FloorDiv(a - (c1 + r), n) + 1;
    k1 = FloorDiv(b - (c0 - r), n);
  }
  template <typename Function>
  KOKKOS_INLINE_FUNCTION
  void ForCandidates(const int m, const bool global, const int ia, const int ib, const int ja,
                     const int jb, const int r, const Function &f) const {
    if (!global) {
      f(m, 0, 0);
      for (int k=0; k<nnb(m); ++k) f(nb(m, k), nbs(m, k, 0), nbs(m, k, 1));
      return;
    }
    for (int b=0; b<nall; ++b) {
      int kx0, kx1, ky0, ky1;
      ImageRange(fbox(b, 0), fbox(b, 1), r, nfine1, ia, ib, kx0, kx1);
      ImageRange(fbox(b, 2), fbox(b, 3), r, nfine2, ja, jb, ky0, ky1);
      for (int ky=ky0; ky<=ky1; ++ky) {
        for (int kx=kx0; kx<=kx1; ++kx) f(b, -kx, -ky);
      }
    }
  }
  // the periodic image of (x1, x2) next to block m
  KOKKOS_INLINE_FUNCTION
  void Frame(const int m, Real &x1, Real &x2) const {
    const Real cx = box(m, 0) + 0.5*nx1*box(m, 2), cy = box(m, 1) + 0.5*nx2*box(m, 3);
    x1 -= lx*round((x1 - cx)*ilx);
    x2 -= ly*round((x2 - cy)*ily);
  }
  // finest-cell box [x0, x1) x [y0, y1) of block b in the image (sx, sy), widened by r
  KOKKOS_INLINE_FUNCTION
  void ImageRect(const int b, const int sx, const int sy, const int r, int &x0, int &x1, int &y0,
                 int &y1) const {
    x0 = fbox(b, 0) - sx*nfine1 - r; x1 = fbox(b, 1) - sx*nfine1 + r;
    y0 = fbox(b, 2) - sy*nfine2 - r; y1 = fbox(b, 3) - sy*nfine2 + r;
  }
  // does the finest-cell box [ia, ib] x [ja, jb] (inclusive) meet a candidate block of level
  // >= minlev widened by r?
  KOKKOS_INLINE_FUNCTION
  bool Meets(const int m, const int ia, const int ib, const int ja, const int jb,
             const int minlev, const int r, const bool global) const {
    bool hit = false;
    ForCandidates(m, global, ia, ib, ja, jb, r, [&](const int b, const int sx, const int sy) {
      if (hit || blev(b) < minlev) return;
      int x0, x1, y0, y1;
      ImageRect(b, sx, sy, r, x0, x1, y0, y1);
      if (ib < x0 || ia >= x1 || jb < y0 || ja >= y1) return;
      hit = true;
    });
    return hit;
  }
  // is that box entirely covered by them?  A scan by row bands, without a list of boxes (any
  // number of blocks and images): from the first cell (x, y) of a band not yet known to be
  // covered, take the candidate box holding it that reaches furthest in x, continue at its x
  // end; the rows up to the lowest top among the boxes taken are then covered over the whole
  // width, and the next band starts there.  A cell held by no box: not covered.
  KOKKOS_INLINE_FUNCTION
  bool Covered(const int m, const int ia, const int ib, const int ja, const int jb,
               const int minlev, const int r, const bool global) const {
    int y = ja;
    while (y <= jb) {
      int x = ia, top = jb + 1;
      while (x <= ib) {
        int xe = x, ye = y;
        ForCandidates(m, global, x, x, y, y, r, [&](const int b, const int sx, const int sy) {
          if (blev(b) < minlev) return;
          int x0, x1, y0, y1;
          ImageRect(b, sx, sy, r, x0, x1, y0, y1);
          if (x < x0 || x >= x1 || y < y0 || y >= y1) return;
          if (x1 > xe || (x1 == xe && y1 > ye)) {xe = x1; ye = y1;}
        });
        if (xe == x) return false;
        top = (ye < top) ? ye : top;
        x = xe;
      }
      y = top;
    }
    return true;
  }
  // true when the box widened by r is not held by the anchor's neighborhood: blocks further
  // away may matter, so the global candidates are used (a missing block is never read as
  // "no finer leaf there")
  KOKKOS_INLINE_FUNCTION
  bool NeedGlobal(const int m, const int ia, const int ib, const int ja, const int jb,
                  const int r) const {
    int x0, x1, y0, y1;
    ImageRect(m, 0, 0, 0, x0, x1, y0, y1);
    // fast path: inside the ring around m that its neighbors certainly hold (safe)
    const int s1 = safe(m, 0), s2 = safe(m, 1);
    if (x0 - s1 <= ia - r && x1 + s1 > ib + r && y0 - s2 <= ja - r && y1 + s2 > jb + r) {
      return false;
    }
    return !Covered(m, ia - r, ib + r, ja - r, jb + r, 0, 0, false);
  }

  // the candidate blocks (block, image) of a support [lo1, hi1] x [lo2, hi2] (anchor frame) that
  // does not lie inside the anchor block m: those of the anchor's neighborhood (or of all
  // blocks, when the neighborhood does not hold the support) whose image box meets it.  In
  // batches of at most kBatch from cursor (0 at the start); returns the count and sets cursor to
  // the next batch, or -1.  Not inlined: the coverage test and the global
  // enumeration stay out of the hot kernels, which only loop over the batch.
  static constexpr int kBatch = 24;
  // a candidate as one int: block << 8 | (sx + 8) << 4 | (sy + 8), shifts in -8..7
  KOKKOS_INLINE_FUNCTION
  static int Pack(const int b, const int sx, const int sy) {
    return (b << 8) | ((sx + 8) << 4) | (sy + 8);
  }
  KOKKOS_INLINE_FUNCTION
  static int UnpackSx(const int c) {return ((c >> 4) & 15) - 8;}
  KOKKOS_INLINE_FUNCTION
  static int UnpackSy(const int c) {return (c & 15) - 8;}
  KOKKOS_FUNCTION DUST_NOINLINE
  int Candidates(const Real lo1, const Real hi1, const Real lo2, const Real hi2, const int m,
                 int &cursor, bool &global, int *cand) const {
    const int ia = static_cast<int>(floor((lo1 - x1min)/fine_dx1));
    const int ib = static_cast<int>(ceil((hi1 - x1min)/fine_dx1)) - 1;
    const int ja = static_cast<int>(floor((lo2 - x2min)/fine_dx2));
    const int jb = static_cast<int>(ceil((hi2 - x2min)/fine_dx2)) - 1;
    auto meets = [&](const int b, const int sx, const int sy) {
      const Real bx0 = box(b, 0) - sx*lx, by0 = box(b, 1) - sy*ly;
      return !(hi1 <= bx0 || lo1 >= bx0 + nx1*box(b, 2) ||
               hi2 <= by0 || lo2 >= by0 + nx2*box(b, 3));
    };
    int n = 0;
    if (cursor == 0) {
      global = NeedGlobal(m, ia, ib, ja, jb, 0);
      if (!global) {
        ForCandidates(m, false, ia, ib, ja, jb, 0, [&](const int b, const int sx, const int sy) {
          if (!meets(b, sx, sy)) return;
          cand[n++] = Pack(b, sx, sy);   // at most 1 + kMaxNb <= kBatch
        });
        cursor = -1;
        return n;
      }
    }
    // all blocks, every image that meets the support's finest cells (one cell wider against
    // round-off), from block cursor - 1 on; a block's images never straddle two batches
    int b = (cursor > 0) ? cursor - 1 : 0;
    for (; b<nall; ++b) {
      int kx0, kx1, ky0, ky1;
      ImageRange(fbox(b, 0), fbox(b, 1), 0, nfine1, ia - 1, ib + 1, kx0, kx1);
      ImageRange(fbox(b, 2), fbox(b, 3), 0, nfine2, ja - 1, jb + 1, ky0, ky1);
      const int nimg = (kx1 >= kx0 && ky1 >= ky0) ? (kx1 - kx0 + 1)*(ky1 - ky0 + 1) : 0;
      if (nimg > kBatch || kx0 < -7 || kx1 > 8 || ky0 < -7 || ky1 > 8) {
        Kokkos::abort("LeafTraversal::Candidates: a support meets too many periodic images");
      }
      if (n + nimg > kBatch) break;
      for (int ky=ky0; ky<=ky1; ++ky) {
        for (int kx=kx0; kx<=kx1; ++kx) {
          if (!meets(b, -kx, -ky)) continue;
          // a block without leaf fields here (beyond the halo of this rank): the weights would be
          // lost
          if (b >= nfld) Kokkos::abort("LeafTraversal::Candidates: a cloud reaches beyond the halo");
          cand[n++] = Pack(b, -kx, -ky);
        }
      }
    }
    cursor = (b < nall) ? b + 1 : -1;
    return n;
  }

  // every leaf cell under the cloud `code` at (x1, x2), anchor block m: function(target, w,
  // m1x, m1y) with kMoments (moments about the particle), function(target, w) without.
  // Returns the sum of the weights.  The callback appears once, in loops that are not
  // unrolled (the speed of the hot kernels is sensitive to their code size).
  template <bool kMoments, typename Function>
  KOKKOS_INLINE_FUNCTION
  Real ForEach(const Real px1, const Real px2, const int code, const int m,
               const Function &function, bool *reach = nullptr) const {
    using T = CloudGeometry;
    Real x1 = px1, x2 = px2;
    Frame(m, x1, x2);
    const int lev = T::CloudLevel(code);
    const bool point = kMoments && (code & T::kCloudGatherPoint) != 0;
    const int lb1 = T::CloudLobe1(code), lb2 = T::CloudLobe2(code);
    const Shape s1 = MakeShape(x1, ldexp(root_dx1, -lev), ldexp(iroot_dx1, lev), lb1, point);
    const Shape s2 = MakeShape(x2, ldexp(root_dx2, -lev), ldexp(iroot_dx2, lev), lb2, point);
    // a support inside the anchor block meets only its cells (the common case)
    const Real ax0 = box(m, 0), ay0 = box(m, 1);
    const bool inside = (s1.lo >= ax0 && s1.hi <= ax0 + nx1*box(m, 2) &&
                         s2.lo >= ay0 && s2.hi <= ay0 + nx2*box(m, 3));
    int cand[kBatch];
    int ncand = 1, cursor = -1;
    bool global = false;
    cand[0] = Pack(m, 0, 0);
    if (!inside) {
      cursor = 0;
      ncand = Candidates(s1.lo, s1.hi, s2.lo, s2.hi, m, cursor, global, cand);
    }
    if (reach != nullptr) *reach = !global;
    Real wsum = 0.0;
    while (true) {
#pragma unroll 1
      for (int k=0; k<ncand; ++k) {
        const int b = cand[k] >> 8;
        const Real dx = box(b, 2), dy = box(b, 3);
        const Real bx0 = box(b, 0) - UnpackSx(cand[k])*lx, by0 = box(b, 1) - UnpackSy(cand[k])*ly;
        const Real idx = box(b, 4), idy = box(b, 5);   // 1/dx, 1/dy
        int i0 = static_cast<int>(floor((s1.lo - bx0)*idx));
        int i1 = static_cast<int>(ceil((s1.hi - bx0)*idx)) - 1;
        int j0 = static_cast<int>(floor((s2.lo - by0)*idy));
        int j1 = static_cast<int>(ceil((s2.hi - by0)*idy)) - 1;
        i0 = (i0 < 0) ? 0 : i0; i1 = (i1 > nx1 - 1) ? nx1 - 1 : i1;
        j0 = (j0 < 0) ? 0 : j0; j1 = (j1 > nx2 - 1) ? nx2 - 1 : j1;
        // the x1 integrals in runs of kRun cells, in registers across the rows
        constexpr int kRun = 4;
#pragma unroll 1
        for (int ic=i0; ic<=i1; ic+=kRun) {
          const int nr = (i1 - ic + 1 < kRun) ? i1 - ic + 1 : kRun;
          Real w1[kRun], g1[kRun];
          Face f1 = FaceAt<kMoments>(s1, bx0 + ic*dx);
#pragma unroll
          for (int a=0; a<kRun; ++a) {
            w1[a] = 0.0; g1[a] = 0.0;
            if (a < nr) {
              const Face fn = FaceAt<kMoments>(s1, bx0 + (ic + a + 1)*dx);
              Cell<kMoments>(s1, f1, fn, w1[a], g1[a]);
              f1 = fn;
            }
          }
          Face f2 = FaceAt<kMoments>(s2, by0 + j0*dy);
#pragma unroll 1
          for (int j=j0; j<=j1; ++j) {
            const Face fn = FaceAt<kMoments>(s2, by0 + (j + 1)*dy);
            Real w2, g2;
            Cell<kMoments>(s2, f2, fn, w2, g2);
            f2 = fn;
            if (w2 == 0.0 && (!kMoments || g2 == 0.0)) continue;
            const int row = (b*ncells2 + j + js)*ncells1 + ic + is;
#pragma unroll 1
            for (int a=0; a<nr; ++a) {
              // the run's values by selection, so that they stay in registers
              const Real wa = (a == 0) ? w1[0] : ((a == 1) ? w1[1] : ((a == 2) ? w1[2] : w1[3]));
              const Real w = w2*wa;
              wsum += w;
              if constexpr (kMoments) {
                const Real ga = (a == 0) ? g1[0] : ((a == 1) ? g1[1] : ((a == 2) ? g1[2] : g1[3]));
                const Real m1x = w2*ga, m1y = wa*g2;
                if (w == 0.0 && m1x == 0.0 && m1y == 0.0) continue;
                function(row + a, w, m1x, m1y);
              } else {
                if (w == 0.0) continue;
                function(row + a, w);
              }
            }
          }
        }
      }
      if (cursor < 0) break;
      ncand = Candidates(s1.lo, s1.hi, s2.lo, s2.hi, m, cursor, global, cand);
    }
    return wsum;
  }

  // encoded leaf cell that holds (x1, x2), searched from the anchor block m (its own box, its
  // neighbors, then every block); -1 if no block holds it.  *bout: the block.  A position on a
  // block face can round outside both blocks (y = -1.7e-17 against a face at 0: (y - y0)/dy is
  // exactly nx2 below and negative above), so a last pass accepts 1e-9 cells around the blocks
  // and clamps the cell.
  // The index of logical locations.  A block of level l at logical (lx1, lx2)
  // (its finest-cell box over the block width in finest cells) has the key LocKey(l, lx1, lx2);
  // lockey holds the keys of all blocks sorted, locblk the block of each.  The leaf cell with
  // the finest-cell index (ic, jc) (periodic) is found by trying l = 0, 1, ... (the leaves tile
  // the domain, one level matches), each a binary search: no grid, memory O(blocks).
  KOKKOS_INLINE_FUNCTION
  static std::int64_t LocKey(const int l, const int lx1, const int lx2) {
    return (static_cast<std::int64_t>(l) << 56) | (static_cast<std::int64_t>(lx2) << 28) |
           static_cast<std::int64_t>(lx1);
  }
  KOKKOS_INLINE_FUNCTION
  int Locate(const int ic_in, const int jc_in, int *bout = nullptr) const {
    const int ic = ((ic_in % nfine1) + nfine1) % nfine1, jc = ((jc_in % nfine2) + nfine2) % nfine2;
    for (int l=0; l<=nlev; ++l) {
      const int sh = nlev - l, w1 = nx1 << sh, w2 = nx2 << sh;
      const std::int64_t key = LocKey(l, ic/w1, jc/w2);
      int lo = 0, hi = nloc;
      while (lo < hi) {
        const int mid = (lo + hi)/2;
        if (lockey(mid) < key) lo = mid + 1; else hi = mid;
      }
      if (lo < nloc && lockey(lo) == key) {
        const int b = locblk(lo);
        if (bout != nullptr) *bout = b;
        const int i = (ic - fbox(b, 0)) >> sh, j = (jc - fbox(b, 2)) >> sh;
        return (b*ncells2 + j + js)*ncells1 + i + is;
      }
    }
    return -1;
  }
  // The search beyond the neighbors uses the index of logical locations
  // (Locate, O(levels log blocks)); the scan of all blocks remains for a structure without it.
  KOKKOS_INLINE_FUNCTION
  int Owner(const Real px1, const Real px2, const int m, int *bout = nullptr) const {
    Real x1 = px1, x2 = px2;
    Frame(m, x1, x2);
    int res = -1, bb = -1;
    const int ic = static_cast<int>(floor((x1 - x1min)/fine_dx1));
    const int jc = static_cast<int>(floor((x2 - x2min)/fine_dx2));
    for (int pass=0; pass<3 && res < 0; ++pass) {
      if (pass == 1 && nloc > 0) {
        res = Locate(ic, jc, &bb);
        break;
      }
      const Real tol = (pass == 2) ? 1.0e-9 : 0.0;
      ForCandidates(m, pass >= 1, ic - 1, ic + 1, jc - 1, jc + 1, 0,
                    [&](const int b, const int sx, const int sy) {
        if (res >= 0) return;
        const Real fi = (x1 - (box(b, 0) - sx*lx))/box(b, 2);
        const Real fj = (x2 - (box(b, 1) - sy*ly))/box(b, 3);
        if (!(fi >= -tol && fi < nx1 + tol && fj >= -tol && fj < nx2 + tol)) return;
        int i = static_cast<int>(floor(fi)), j = static_cast<int>(floor(fj));
        i = (i < 0) ? 0 : ((i > nx1 - 1) ? nx1 - 1 : i);
        j = (j < 0) ? 0 : ((j > nx2 - 1) ? nx2 - 1 : j);
        res = (b*ncells2 + j + js)*ncells1 + i + is;
        bb = b;
      });
    }
    if (bout != nullptr) *bout = bb;
    return res;
  }

  // ---- split / merge eligibility -------------------------------------------------------
  // the region of the table's level map above lev (see the members), on the anchor's
  // neighborhood or, when that does not hold the box widened by the dilation, on all blocks
  KOKKOS_INLINE_FUNCTION
  bool AnyAbove(const int m, const int ia, const int ib, const int ja, const int jb,
                const int lev, bool *reach = nullptr) const {
    if (lev + 1 > nlev) return false;
    const int r = rdil[lev + 1];
    const bool g = NeedGlobal(m, ia, ib, ja, jb, r);
    if (reach != nullptr) *reach = !g;
    // no candidate as fine as lev + 1: Meets finds nothing
    if (!g && m < nmb && lev + 1 > nbmax(m) && ia <= ib && ja <= jb) return false;
    return Meets(m, ia, ib, ja, jb, lev + 1, r, g);
  }
  KOKKOS_INLINE_FUNCTION
  bool AllAbove(const int m, const int ia, const int ib, const int ja, const int jb,
                const int lev, bool *reach = nullptr) const {
    if (lev + 1 > nlev) return false;
    const int r = rdil[lev + 1];
    const bool g = NeedGlobal(m, ia, ib, ja, jb, r);
    if (reach != nullptr) *reach = !g;
    // no candidate as fine as lev + 1: a non-empty box is not covered
    if (!g && m < nmb && lev + 1 > nbmax(m) && ia <= ib && ja <= jb) return false;
    return Covered(m, ia, ib, ja, jb, lev + 1, r, g);
  }
  // the split's test on the actual leaves (anchor block m): true when the support of a
  // level-lev cloud, shrunk by slack*ell on each side, lies entirely on leaves finer than lev
  // (split_overlap: touches a finer leaf), i.e. the particle may be split
  KOKKOS_INLINE_FUNCTION
  bool InsideFiner(const Real px1, const Real px2, const int code, const Real slack, const int m,
                   bool *reach = nullptr) const {
    using T = CloudGeometry;
    if (reach != nullptr) *reach = true;
    if (T::CloudLobe1(code) || T::CloudLobe2(code)) return false;
    const int lev = code & T::kCloudLevelMask;
    if (lev >= nlev || lev >= cloud_max_level) return false;
    if (split_everywhere) return true;
    Real x1 = px1, x2 = px2;
    Frame(m, x1, x2);
    const Real r1 = (1.0 - slack)*root_dx1/static_cast<Real>(1 << lev);
    const Real r2 = (1.0 - slack)*root_dx2/static_cast<Real>(1 << lev);
    const int ia = static_cast<int>(floor((x1 - r1 - x1min)/fine_dx1));
    const int ib = static_cast<int>(ceil((x1 + r1 - x1min)/fine_dx1)) - 1;
    const int ja = static_cast<int>(floor((x2 - r2 - x2min)/fine_dx2));
    const int jb = static_cast<int>(ceil((x2 + r2 - x2min)/fine_dx2)) - 1;
    return split_overlap ? AnyAbove(m, ia, ib, ja, jb, lev, reach)
                         : AllAbove(m, ia, ib, ja, jb, lev, reach);
  }
  // true if a leaf finer than the cloud's level lies under its support (split or not)
  KOKKOS_INLINE_FUNCTION
  bool OverlapsFiner(const Real px1, const Real px2, const int code, const int m,
                     bool *reach = nullptr) const {
    if (reach != nullptr) *reach = true;
    const int lev = CloudGeometry::CloudLevel(code);
    if (lev >= nlev) return false;
    Real x1 = px1, x2 = px2;
    Frame(m, x1, x2);
    const Real r1 = root_dx1/static_cast<Real>(1 << lev), r2 = root_dx2/static_cast<Real>(1 << lev);
    const int ia = static_cast<int>(floor((x1 - r1 - x1min)/fine_dx1));
    const int ib = static_cast<int>(ceil((x1 + r1 - x1min)/fine_dx1)) - 1;
    const int ja = static_cast<int>(floor((x2 - r2 - x2min)/fine_dx2));
    const int jb = static_cast<int>(ceil((x2 + r2 - x2min)/fine_dx2)) - 1;
    return AnyAbove(m, ia, ib, ja, jb, lev, reach);
  }
  // the merge-cell mask of G (MergeQuantumT): the level-L cell holding (x1, x2) and the B
  // cells around it carry no dilated level above L
  KOKKOS_INLINE_FUNCTION
  bool MergeOK(const Real px1, const Real px2, const int L, const int B, const int m,
               bool *reach = nullptr) const {
    Real x1 = px1, x2 = px2;
    Frame(m, x1, x2);
    const int r = 1 << (nlev - L);
    const int I = static_cast<int>(floor((x1 - x1min)/(root_dx1/static_cast<Real>(1 << L))));
    const int J = static_cast<int>(floor((x2 - x2min)/(root_dx2/static_cast<Real>(1 << L))));
    if (reach != nullptr) *reach = true;
    return !AnyAbove(m, (I - B)*r, (I + B + 1)*r - 1, (J - B)*r, (J + B + 1)*r - 1, L, reach);
  }

  // ---- the cloud interface of CloudGeometry on the actual
  // leaves, with the anchor block m of the cloud (its particle's MeshBlock; a new cloud of a
  // split or merge takes its parent's).  The results do not depend on the anchor; a good
  // anchor only keeps the queries local.
  // the anchor of a particle's MeshBlock id; an id outside the pack (e.g. before the ids are
  // set again after a regrid) gives block 0, and the queries then fall back to all blocks
  KOKKOS_INLINE_FUNCTION
  Real CloudHalfWidth1(const int lev) const {
    return root_dx1/static_cast<Real>(1 << (lev & CloudGeometry::kCloudLevelMask));
  }
  KOKKOS_INLINE_FUNCTION
  Real CloudHalfWidth2(const int lev) const {
    return root_dx2/static_cast<Real>(1 << (lev & CloudGeometry::kCloudLevelMask));
  }
  KOKKOS_INLINE_FUNCTION
  int Anchor(const int pgid) const {
    const int m = pgid - gids;
    return (m >= 0 && m < nmb) ? m : 0;
  }
  template <typename Function>
  KOKKOS_INLINE_FUNCTION
  void ForEachCloudWeight(const Real x1, const Real x2, const int code, const int m,
                          const Function &function) const {
    ForEach<false>(x1, x2, code, m, function);
  }
  template <typename Function>
  KOKKOS_INLINE_FUNCTION
  void ForEachCloudMoment(const Real x1, const Real x2, const int code, const int m,
                          const Function &function) const {
    ForEach<true>(x1, x2, code, m, function);
  }
  KOKKOS_INLINE_FUNCTION
  bool CloudInsideFiner(const Real x1, const Real x2, const int code, const Real slack,
                        const int m) const {
    return InsideFiner(x1, x2, code, slack, m);
  }
  KOKKOS_INLINE_FUNCTION
  bool CloudOverlapsFiner(const Real x1, const Real x2, const int code, const int m) const {
    return OverlapsFiner(x1, x2, code, m);
  }
  KOKKOS_INLINE_FUNCTION
  int LeafOwner(const Real x1, const Real x2, const int m) const {return Owner(x1, x2, m);}
};

// the 3-D leaf traversal (LeafTraversal3D)
#include "dust_leaf3d.hpp"

// the name of a per-rank log file: unchanged on one rank, name.rNNNN.ext on several
inline std::string RankFile(const std::string &name) {
  if (global_variable::nranks == 1) return name;
  char sfx[16];
  std::snprintf(sfx, sizeof(sfx), ".r%04d", global_variable::my_rank);
  const auto dot = name.rfind('.');
  return (dot == std::string::npos) ? name + sfx : name.substr(0, dot) + sfx + name.substr(dot);
}

// an append-mode log file opened once per process and kept open, instead of an open and
// close per line (an open/close can be slow on a parallel file system); callers
// write and fflush
inline std::FILE *AppendLog(const std::string &name) {
  static std::map<std::string, std::FILE*> open;
  auto it = open.find(name);
  if (it != open.end()) return it->second;
  std::FILE *fp = std::fopen(name.c_str(), "a");
  if (fp != nullptr) open[name] = fp;
  return fp;
}

// whether a log kept open by AppendLog is empty (its header still to write), asked once per
// file: on a parallel file system the position query at the end of the file can take far
// longer than writing a line
inline bool LogEmpty(std::FILE *fp) {
  static std::map<std::FILE*, bool> asked;
  if (asked.count(fp) != 0) return false;
  asked[fp] = true;
  std::fseek(fp, 0, SEEK_END);
  return std::ftell(fp) == 0;
}

//----------------------------------------------------------------------------------------
//! \struct DustHalo
//! The exchange lists of the dust halo (dust_halo.cpp), cell by cell.  Per
//! peer rank p (ascending), the cells of this rank's blocks sent to it, scell[soff[p] ..
//! soff[p+1]), and the cells of the halo slots received from it, rcell[roff[p] .. roff[p+1]),
//! as flat leaf indices (block slot, j, i); the blocks in ascending gid, each block's cells
//! row by row over its rectangle (the part that the clouds of the receiving rank can reach).  One rank: no peers.
struct DustHalo {
  int nx1 = 0, nx2 = 0, is = 0, js = 0, ncells1 = 0, ncells2 = 0;
  // 3-D clouds: flat leaf index ((slot ncells3 + k) ncells2 + j) ncells1 + i; 2-D:
  // nx3 = ncells3 = 1, ks = 0 (the flat index has no k)
  bool three = false;
  int nx3 = 1, ks = 0, ncells3 = 1;
  int hslot0 = 0, hslot1 = 0;          // the halo slots [hslot0, hslot1)
  int npeer = 0;
  unsigned long long builds = 0;
  // seconds of the exchanges, forward [0..3] and reverse [4..7]: waiting for the kernels before
  // the exchange, packing, MPI (posting, the receives, the sends), unpacking; and their counts
  double tsec[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  unsigned long long nexch[2] = {0, 0};
  std::vector<int> peer, soff, roff;
  DvceArray1D<int> scell, rcell;
  DvceArray1D<Real> sbuf{"dust_halo_send", 0}, rbuf{"dust_halo_recv", 0};
  bool reuse = false;                  // headroom of sbuf, rbuf (bvals/mpi_buffer.hpp)
  long long nblk_send = 0, nblk_recv = 0;   // blocks in the lists (for the log)
  // the rectangle [i0, i1) x [j0, j1) x [k0, k1) (interior cell indices; 2-D: k0 = 0, k1 = 1) of
  // every halo slot that this rank receives, by halo slot (slot - nmb)
  std::vector<std::array<int, 6>> rect;
#if MPI_PARALLEL_ENABLED
  MPI_Comm comm = MPI_COMM_NULL;
  bool comm_set = false;
#endif
};

//----------------------------------------------------------------------------------------
//! \struct DustGasDragTaskIDs
//  \brief container to hold TaskIDs of all dust+hydro tasks

// the phase profile is on only with <dust>/amr_profile = true; off, the timers neither
// fence nor time (every fence makes the host wait for the device, about eight per cycle)
inline bool &ProfOn() {
  static bool on = false;
  return on;
}
// fenced timer of one phase (the kernels before are finished first; their time is not counted)
struct ProfTimer {
  double &acc;
  long long &cnt;
  std::chrono::steady_clock::time_point t0;
  ProfTimer(double &a, long long &c) : acc(a), cnt(c) {
    if (!ProfOn()) return;
    Kokkos::fence();
    t0 = std::chrono::steady_clock::now();
  }
  ~ProfTimer() {
    if (!ProfOn()) return;
    Kokkos::fence();
    acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++cnt;
  }
};

// fenced laps of one regrid, collected into " name=seconds" text for one log line
// (only with <dust>/amr_profile).  barrier: every lap also waits for all ranks, so that a
// lap is the time of the slowest rank in that phase (several ranks)
struct ProfLaps {
  std::chrono::steady_clock::time_point t;
  std::string text;
  bool barrier;
  explicit ProfLaps(bool barrier_ = true) : barrier(barrier_) {
    if (!ProfOn()) return;
    Sync();
    t = std::chrono::steady_clock::now();
  }
  void Sync() const {
    Kokkos::fence();
#if MPI_PARALLEL_ENABLED
    if (barrier) MPI_Barrier(MPI_COMM_WORLD);
#endif
  }
  void Lap(const char *name) {
    if (!ProfOn()) return;
    Sync();
    const auto now = std::chrono::steady_clock::now();
    char buf[64];
    std::snprintf(buf, sizeof(buf), " %s=%.4f", name,
                  std::chrono::duration<double>(now - t).count());
    text += buf;
    t = now;
  }
};

struct DustGasDragTaskIDs {
  // "before_timeintegrator" tasks
  TaskID gswitch, cloud, x3out;
  // "before_stagen" tasks
  TaskID h_irecv, irecvd;
  // "stagen" tasks
  TaskID first2;
  TaskID h_flux, h_sendf, h_recvf, h_rkupdt, h_srctrms;
  TaskID gatwid, push;
  TaskID p_newgid, p_cnt, p_irecv, p_sendp, p_recvp;
  TaskID scat, sendd, recvd, solve, sendus, recvus, sendus_shr, recvus_shr;
  TaskID gkp, sendbr, recvbr, apply;
  TaskID h_sendu_oa, h_recvu_oa, h_restu, h_sendu, h_recvu, h_sendu_shr, h_recvu_shr;
  TaskID h_bcs, h_prol, h_c2p, h_newdt, newdt;
  // "after_stagen" tasks
  TaskID h_csend, h_crecv, p_csend, p_crecv, cleard;
};

namespace dust {

// The gas response to the IMEX residual r = (D - G)/(rho + Q) of a cell (hidden
// test_imex_residual_gas_cap = K; kmax < 1: off): the gas takes rho r times the return value, 1
// when off, else min(1 + Q/rho, K); the dust takes Q r times ds, so that both add up to (rho + Q) r.
KOKKOS_INLINE_FUNCTION
Real ImexGasGain(const Real rho, const Real q, const Real kmax, Real &ds) {
  ds = 1.0;
  if (kmax < 1.0) return 1.0;
  if (q <= (kmax - 1.0)*rho) {   // the gas takes the whole residual, nothing is left for the dust
    ds = 0.0;
    return 1.0 + q/rho;
  }
  ds = fmax(0.0, 1.0 - (kmax - 1.0)*rho/q);
  return kmax;
}

// a list of numbers "a b c" or "a, b, c" (input keys such as <dust>/cloud_resample_eta_levels): false
// if any token is not a whole finite number (nothing is dropped silently)
bool ParseRealList(const std::string &text, std::vector<Real> &out);
struct GravityPointTransfer;

// Particle deposits need atomic updates on parallel execution spaces because stencil
// footprints overlap.  Kokkos::Serial has only one worker, however, so its generic
// compare-and-swap atomic adds synchronization overhead without providing protection.
// Keep the operation order unchanged while compiling that overhead out of serial CPU
// builds; all genuinely parallel backends retain Kokkos atomics.
KOKKOS_INLINE_FUNCTION
void DepositAdd(Real *destination, const Real value) {
#if defined(KOKKOS_ENABLE_SERIAL)
  constexpr bool serial_exec = std::is_same_v<DevExeSpace, Kokkos::Serial>;
#else
  constexpr bool serial_exec = false;
#endif
  if constexpr (serial_exec) {
    *destination += value;
  } else {
    Kokkos::atomic_add(destination, value);
  }
}

// N components of one leaf cell, dst[c*stride] += v[c].  On a CUDA device the lanes of a warp
// that add to the same cell (key) in the same step first sum their values in registers, a
// tree over the peers (__match_any_sync, __shfl_sync); the lowest of them adds the sums.  In
// the cell order of the cloud kernels (cloud_ord) neighboring lanes often share a cell, and
// atomic adds to one address serialize.  Only the order of the sums changes, as between any
// two runs with atomics; elsewhere (host backends, CUDA devices before compute capability 7.0)
// the plain DepositAdd in the old order.
template <int N>
KOKKOS_FORCEINLINE_FUNCTION
void DepositAddWarp(Real *dst, const std::size_t stride, const int key, Real (&v)[N]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)   // __match_any_sync: compute capability 7.0+
  const unsigned act = __activemask();
  const unsigned peers = __match_any_sync(act, key);
  unsigned lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  const unsigned below = peers & ((1u << lane) - 1u);
  unsigned rest = peers & ~below & ~(1u << lane);   // the peers above this lane
  unsigned rel = __popc(below);                     // its rank among its peers
  // round r: each lane adds the partial sum of the next remaining peer above it; then the
  // lanes whose rank has bit r set leave (their sums are in a lower lane's)
  while (__any_sync(act, rest != 0u)) {
    const int src = (__ffs(rest) - 1) & 31;
#pragma unroll
    for (int c=0; c<N; ++c) {
      const Real t = __shfl_sync(act, v[c], src);
      if (rest != 0u) v[c] += t;
    }
    rest &= ~__ballot_sync(act, rel & 1u);
    rel >>= 1;
  }
  if (below != 0u) return;
#endif
#pragma unroll
  for (int c=0; c<N; ++c) DepositAdd(dst + c*stride, v[c]);
}

// one compile-time interface over the two traversals (LeafApi; after DepositAdd and
// DepositAddWarp, which it calls)
#include "dust_leaf_api.hpp"

// Tried and not adopted: splitting each of the two production cloud kernels into a gather
// kernel and a deposit kernel that forms the leaf weights again (fewer registers per kernel)
// was slower on GPUs; keeping the 25-entry leaf-weight cache in team scratch
// (shared memory) instead of per-thread local arrays changed nothing measurable.  Both gave
// results identical to this kernel on the CPU.  The kernels are bound by L1 data access at
// low occupancy.
// The cloud kernels over particles 0..n-1 with a launch bound: 0 none, 1 <256, 2> (at most
// 128 registers, default), 2 <128, 3> (at most 168), 3 <256, 3> (at most
// 85); occupancy against spills.  A compile-time choice, -DDUST_CLOUD_LAUNCH_BOUNDS=n (a
// run-time choice would compile all four variants of every cloud kernel; the key
// <dust>/cloud_launch_bounds retired)
#ifndef DUST_CLOUD_LAUNCH_BOUNDS
#define DUST_CLOUD_LAUNCH_BOUNDS 1
#endif
#if DUST_CLOUD_LAUNCH_BOUNDS == 1
using CloudPolicy = Kokkos::RangePolicy<DevExeSpace, Kokkos::LaunchBounds<256, 2>>;
#elif DUST_CLOUD_LAUNCH_BOUNDS == 2
using CloudPolicy = Kokkos::RangePolicy<DevExeSpace, Kokkos::LaunchBounds<128, 3>>;
#elif DUST_CLOUD_LAUNCH_BOUNDS == 3
using CloudPolicy = Kokkos::RangePolicy<DevExeSpace, Kokkos::LaunchBounds<256, 3>>;
#elif DUST_CLOUD_LAUNCH_BOUNDS == 0
using CloudPolicy = Kokkos::RangePolicy<DevExeSpace>;
#else
#error "DUST_CLOUD_LAUNCH_BOUNDS must be 0, 1, 2 or 3"
#endif
template <typename Function>
void CloudParFor(const std::string &name, const int n, const Function &f) {
  Kokkos::parallel_for(name, CloudPolicy(0, n), f);
}

// cloud_order_interval: the same kernels over the particles in the order of an
// index (ord(k) for k < nidx, k itself for the particles appended since the index was built).
// The index is a permutation of 0..nidx-1; with nidx > n (the index kept after a migration of
// the stage left fewer particles than the index holds) its slots past the end are skipped, so
// every particle 0..n-1 still runs once.  (static: a header template holding a KOKKOS_LAMBDA, see
// CloudFieldDepositT in dust_leaf_api.hpp)
template <typename Function>
static void CloudParForOrdered(const std::string &name, const int n,
                               const DvceArray1D<int> &ord, const int nidx, const Function &f) {
  auto g = KOKKOS_LAMBDA(const int k) {
    const int p = (k < nidx) ? ord(k) : k;
    if (p < n) f(p);
  };
  CloudParFor(name, (nidx > n) ? nidx : n, g);
}

// Shared NGP/CIC/TSC stencil for deposits, matrix-free gathers, and the final kick.
// One helper is used everywhere so the coupled operator and conservative commit cannot
// silently acquire different particle-mesh weights.
KOKKOS_INLINE_FUNCTION
void PMWeights(const Real x, const Real xmin, const Real xmax, const int nx,
               const int is, const int scheme, int &ip, Real w[3]) {
  // Express the particle position directly in cell coordinates.  Besides being the
  // same uniform-grid geometry as CellCenterX, this uses one division rather than
  // forming dx and then dividing by it twice.
  Real cell = (x - xmin)*(static_cast<Real>(nx)/(xmax - xmin));
  int ig = static_cast<int>(Kokkos::floor(cell + 1.0)) - 1;   // (cell may be negative)
  Real del = cell - (static_cast<Real>(ig) + 0.5);
  ip = ig + is;
  if (scheme == 0) {
    w[0] = 0.0;
    w[1] = 1.0;
    w[2] = 0.0;
  } else if (scheme == 1) {
    w[0] = fmax(0.0, -del);
    w[1] = 1.0 - fabs(del);
    w[2] = fmax(0.0, del);
  } else {
    w[0] = 0.5*SQR(0.5 - del);
    w[1] = 0.75 - SQR(del);
    w[2] = 0.5*SQR(0.5 + del);
  }
}

// Whether the center cell of position x lies more than reach cells beyond the block's active
// cells (or x is not a number).
KOKKOS_INLINE_FUNCTION
bool PMOutsideHalo(const Real x, const Real xmin, const Real xmax, const int nx,
                   const int reach) {
  const Real c = (x - xmin)*(static_cast<Real>(nx)/(xmax - xmin)) + reach;
  return !(c >= 0.0 && c < static_cast<Real>(nx + 2*reach));
}

// The check of a particle's stencil in the IMEX deposit and kick and in the PC2 step (there at the
// predicted midpoint): ys is the x2 position used by the weights (shifted into the frame of the gas
// in a 3-D shearing box).  Stops the run.
// With back-reaction the center may lie one cell beyond the block (reach = 1: the range of the
// ghost deposits).  A gather alone may use every ghost layer that the u* exchange has filled, at
// faces of any kind: reach = nghost less the radius of the stencil.
template <class Box>
KOKKOS_INLINE_FUNCTION
void PMCheckHalo(const int p, const int gid, const Real x, const Real y, const Real ys,
                 const Real z, const Box &b, const int nx1, const int nx2, const int nx3,
                 const bool three_d, const int reach) {
  if (PMOutsideHalo(x, b.x1min, b.x1max, nx1, reach) ||
      PMOutsideHalo(ys, b.x2min, b.x2max, nx2, reach) ||
      (three_d && PMOutsideHalo(z, b.x3min, b.x3max, nx3, reach))) {
    Kokkos::printf("### FATAL ERROR: DustGasDrag halo violation: p=%d gid=%d x=(%.6e %.6e %.6e), "
                   "x2 in the frame of the gas %.6e, block x1=[%.4e,%.4e] x2=[%.4e,%.4e] "
                   "x3=[%.4e,%.4e].  If only x2 in the frame of the gas is outside, the shear "
                   "moves the particle by more than %d cell(s) in a stage: reduce <dust>/dt_cfl "
                   "or <time>/cfl_number, or set <time>/dtmax\n",
                   p, gid, x, y, z, ys, b.x1min, b.x1max, b.x2min, b.x2max, b.x3min, b.x3max,
                   reach);
    Kokkos::abort("DustGasDrag: particle outside deposit halo");
  }
}

//----------------------------------------------------------------------------------------
//! \struct CenterStrips
//! \brief The cells beyond the x2 faces of this rank's blocks that can hold the center of a point
//! particle in the frame of the gas (dust_center.cpp): entries grouped in strips, those in cells
//! of this rank first, then by the rank that owns the cells.

struct CenterStrips {
  bool built = false;            // for the current mesh
  bool reuse = false;            // headroom of the buffers (bvals/mpi_buffer.hpp)
  int nent = 0, nlocal = 0;      // entries, and those in cells of this rank
  int nrecv = 0;                 // entries of other ranks' strips in cells of this rank
  DvceArray3D<int> off;          // (m, face, quarter): first entry of a strip, -1: none
  DvceArray2D<int> dlev;         // (m, face): level of the blocks beyond minus the block's level
  DvceArray1D<int> tgt;          // cells of this rank: of the nlocal entries, then of the nrecv
  DvceArray1D<Real> val, rbuf;   // the values of the entries, and of the received ones (these
                                 // three may be longer than their contents)
  std::vector<int> send_rank, send_off, send_cnt, recv_rank, recv_off, recv_cnt;
#if MPI_PARALLEL_ENABLED
  MPI_Comm comm = MPI_COMM_NULL;
#endif

  // The cell of x along one direction for a particle of the block, counted from the first active
  // cell.  A position just below a face can round to the cell beyond it (x - xmin + dx of a
  // small negative x next to a face at 0): the particle is the block's, so is the cell.
  KOKKOS_INLINE_FUNCTION
  static int OwnCell(const Real x, const Real xmin, const Real xmax, const int nx) {
    const Real cell = (x - xmin)*(static_cast<Real>(nx)/(xmax - xmin));   // (as PMWeights)
    const int i = static_cast<int>(Kokkos::floor(cell + 1.0)) - 1;
    return (i < 0) ? 0 : ((i > nx - 1) ? nx - 1 : i);
  }

  // The x2 face beyond which the shifted position ys lies: 0 inner, 1 outer, -1 none.  The block
  // is the half-open interval of the particle migration, not a rounded cell index.
  KOKKOS_INLINE_FUNCTION
  static int Face(const Real ys, const RegionSize &b) {
    return (ys < b.x2min) ? 0 : ((ys >= b.x2max) ? 1 : -1);
  }

  // The entry of the center at (x, ys, z) beyond face f of block m, in the cells i and k of the
  // block along x1 and x3 (OwnCell).
  KOKKOS_INLINE_FUNCTION
  static int Entry(const DvceArray3D<int> &off, const DvceArray2D<int> &dlev, const int m,
                   const int f, const int i, const int k, const Real x, const Real ys,
                   const Real z, const RegionSize &b, const int nx1, const int nx2,
                   const int nx3) {
    if (dlev(m,f) == 0) return off(m,f,0) + k*nx1 + i;
    if (dlev(m,f) < 0) return off(m,f,0) + (k/2)*(nx1/2) + i/2;
    // finer blocks: the quarter of the face that holds the particle, the cell of that finer block,
    // and the half of the layer of one cell beyond the face (the inner face is the end of the
    // finer blocks: half a cell below it is layer 0)
    const Real xmid = 0.5*(b.x1min + b.x1max), zmid = 0.5*(b.x3min + b.x3max);
    const int a = (x >= xmid) ? 1 : 0, c = (z >= zmid) ? 1 : 0;
    const int fi = OwnCell(x, a ? xmid : b.x1min, a ? b.x1max : xmid, nx1);
    const int fk = OwnCell(z, c ? zmid : b.x3min, c ? b.x3max : zmid, nx3);
    const Real d = ((f == 1) ? ys - b.x2max : b.x2min - ys)*(nx2/(b.x2max - b.x2min));
    const int layer = ((f == 1) ? (d >= 0.5) : (d > 0.5)) ? 1 : 0;
    return off(m,f,a + 2*c) + (layer*nx3 + fk)*nx1 + fi;
  }
};

//----------------------------------------------------------------------------------------
//! \class DustGasDrag

class DustGasDrag {
 public:
  DustGasDrag(MeshBlockPack *ppack, ParameterInput *pin);
  ~DustGasDrag();

  // data
  int nspecies;              // number of dust species (per-species stopping times)
  bool back_reaction;        // dust exerts drag on gas (PMBR); false = test particles
  bool gamma_switch;         // switch gamma to 1/2 when dt > max stopping time (Krapp24)
  bool stopping_times_initialized;  // post-pgen stopping-time contract has been checked
  bool is_shearing_box;      // <shearing_box> block present
  bool is_stratified;        // vertical gravity (3D shearing box only)
  Real qshear, omega0;       // shearing box parameters (0 if no shearing box)
  Real dt_cfl;               // particle CFL number for transport timestep
  Real taus_max;             // largest stopping time over all species
  Real taus_min;             // smallest stopping time over all species
  Real dust_to_gas;          // total dust/gas mass ratio for default mass normalization
  DualArray1D<Real> taus;    // per-species stopping times
  DustDeposit deposit;       // particle-mesh deposit scheme (tsc default)
  DustStoppingTimeMode stopping_time_mode;
  DustDragSolver drag_solver;
  DustCoupling coupling;
  // the PC2 feedback stiffness (after Bai 2010 §2.4 and Athena-C)
  // chi = dt max_cells sum_p w m_p/(t_s,p V rho_g) (= Bai's chi when t_s >= dt), from the stage-1
  // predictor deposit qdep[4], computed when the damping, the dt limit or the particle history
  // (phst: chi_max, dt_stiff_min) needs it; stiff_thresh > 0: dt <= stiff_thresh/max rate (as in Athena-C; < 0 = off, the default);
  // pc2_feedback_damping (default on, as Athena-C): scale each cell's predictor feedback by
  // 1/max(1, chi_cell); the stage-2 correction subtracts the scaled predictor, so momentum stays exact
  Real stiff_thresh = -1.0;
  bool pc2_feedback_damping = true;
  Real stiff_rate_max = 0.0;       // max_cells sum w m/(t_s V rho_g) of the last PC2 predictor (global)
  Real stiff_chi_last = 0.0;       // dt * stiff_rate_max of that cycle
  Real stiff_chi_run_max = 0.0;    // largest chi of this run (since the start or restart)
  bool StiffnessActive() const {
    return stiff_thresh > 0.0 || pc2_feedback_damping || phst_track;
  }
  void UpdateStiffness(const Real dt);
  // stiff_thresh <= 0: chi only feeds diagnostics (the damping uses each cell's own chi), so
  // UpdateStiffness keeps this rank's records on the device, without a host wait or an MPI
  // collective per cycle: stiff_rate_dev = the local max rate of the last predictor,
  // stiff_diag_dev = {dt*rate (last), run maximum, phst interval maximum} of this rank.
  // SyncStiffness (collective) reduces them over the ranks where they are read
  // (ParticleHistory; Driver::Finalize before the DUST_STIFFNESS summary).  The maxima commute
  // with the rank maximum and dt*max = max(dt*...) (rounding is monotonic): bitwise the values
  // of the per-cycle reduction (stiff_thresh > 0 keeps it: the dt limit reads it every cycle)
  Kokkos::View<Real, DevMemSpace> stiff_rate_dev;
  DvceArray1D<Real> stiff_diag_dev;
  void SyncStiffness();
  DustSMRTransfer smr_transfer_mode = DustSMRTransfer::none;
  CloudGeometry cloud_geometry;
  // refinable-cloud controls and counters (SplitAndMergeClouds)
  // the constants of the retired keys: the support test shrinks the cloud by this
  // fraction; the P1 transition clouds at split edges gather with the lobed weights and
  // point-valued reconstructions (the former cloud_transition = 2, the only mode)
  static constexpr Real cloud_split_slack = 0.02;
  // the particle identity: an unsigned 64-bit tag (words PTAG, PTAGH)
  std::uint64_t cloud_next_tag = 0;   // next tag this rank issues (stride: the number of ranks)
  bool cloud_next_tag_set = false;    // ... once set (EnsureNextTag, or a restart file)
  std::uint64_t cloud_tag_floor = 0;  // every tag issued before this run segment is below it
                                      // (the bound of a restart file; 0 without one)
  void EnsureNextTag();               // ... largest tag + 1, once
  std::uint64_t IssueTags(const std::uint64_t n);   // the first of n new tags of this rank
  std::uint64_t LiveTagBound() const; // collective: 1 + the largest live tag (0: no particle)
  std::uint64_t IssuedTagBound() const;   // collective: above every tag issued so far
  // moving-particle P1 split: edge children
                                      // separate only where the neighbor parent splits,
                                      // no merging (with the transition clouds); the
                                      // only split scheme
  bool cloud_merge = false;           // coarsening: far from finer
                                      // leaves, release lobes and merge fine clouds that are
                                      // indistinguishable at the coarser level
  int cloud_merge_buffer = 2;         // merge cells lie at least this many cells (of the
                                      // target level) from any finer leaf
  bool cloud_merge_alpha_leaf = false;   // 3-D G tolerance on the leaf cell size
  Real cloud_merge_alpha = 0.2;       // residual velocity tolerance alpha*H/tau_c,
                                      // tau_c = min(t_s, 1/Omega)
  int cloud_merge_interval = 10;      // cycles between coarsening passes
  static constexpr Real cloud_merge_min_mass = 0.5;   // a merge commits only with >= this
                                                     // fraction of m_ref (constant)
  // merge passes on a physical-time schedule (given or default
  // cloud_merge_dt_omega) instead of every cloud_merge_interval cycles, and a burst of passes
  // every cloud_merge_burst_interval cycles for cloud_merge_burst_dt_omega / omega0 after each
  // regrid that deleted blocks
  bool cloud_merge_by_time = false;
  Real cloud_merge_dt = 0.0;
  static constexpr Real cloud_merge_t0 = 0.0;   // origin of the planned times (constant)
  long long cloud_merge_next = -1;
  Real cloud_merge_burst_dt = 0.0, cloud_merge_burst_until = -1.0;
  int cloud_merge_burst_interval = 50;
  bool cloud_merge_clock_restored = false;
  bool MergeDue();
  // one resampling after every regrid, once the particle work of that regrid
  // is done (the split of the next cycle and, with merging on, the first merge pass of a
  // derefinement); off by default.  An event is a regrid
  // that created (nnew) or deleted (ndel) blocks, whatever the net change of the block count.
  bool cloud_resample_after_regrid = false;
  bool amr_event_pending = false;
  // to limit the cost on many ranks, a regrid event may wait cloud_event_dt (code
  // time; <dust>/cloud_event_dt_omega / omega0) after the first regrid it covers; the regrids in
  // between make one event (counts summed, the blocks of all of them fresh for the local R).  0:
  // the cycle after each regrid.  first_ncycle < 0: none recorded (handle at once).
  Real cloud_event_dt = 0.0;
  Real amr_event_first_time = -1.0e300;
  long long amr_event_first_ncycle = -1;
  int amr_event_max_age = 0;   // the local R's fresh blocks: cycles since their change <= this
  int amr_event_nnew = 0, amr_event_ndel = 0;  // summed if two regrids precede the handling
  int amr_event_regrid = 0;                    // regrid number (amr_regrids) of the last one
  long long amr_event_handled = 0, amr_event_merged = 0;
  int amr_regrid_nnew = 0, amr_regrid_ndel = 0;  // of the regrid in progress (BeforeRegrid)
  void HandleRegridEvent(const bool merge_due, const bool split_r = false);
  std::vector<Real> cloud_merge_mroot; // per species: root-level cloud mass (set on first pass)
  // the quantum pass: stage X exact P1-stencil re-merge, stage G mass-quantum grouping
  // (cross-level)
  bool cloud_merge_stencil = true;    // quantum: stage X on
  Real cloud_merge_stencil_tol = 0.02;  // stage X offset tolerance (units of the piece half-width)
  // stage G group position extent (units of the target cell), open
  // groups per cell walk; merged clouds keep the common ts of their members
  static constexpr Real cloud_merge_smax = 1.0;
  static constexpr int cloud_merge_K = 4;
  Real cloud_merge_budget = -1.0;      // > 0, one budget of leaf mass / momentum
  // > 0, the budget of a leaf is min(beta, kappa s), s the largest dust
  // density difference to its four neighbor leaves relative to its own (structure-relative); 0 = off
  Real cloud_merge_budget_kappa = 0.0;
  // <dust>/refinable_mode (see RefinableMode); refinable_given: the preset keys given in the
  // input or the restart file ("key=value ..."), printed with the resolved preset
  RefinableMode refinable_mode = RefinableMode::standard;
  std::string refinable_given;
  void PrintRefinablePreset() const;
                                       // change for the whole pass (stage G)
  static constexpr Real cloud_absorb_floor = 0.1;  // ... with the leaf mass floored at this
                                       // fraction of a root cloud mass per root-cell volume (the
                                       // name is from the absorption budget; constant)
  static constexpr int cloud_merge_budget_evals = 4;   // ... evaluations per stage before the
                                                       //     rest is rejected (constant)
  bool cloud_resample = false;         // conservative same-level resampling
  int cloud_resample_interval = 625;   // ... cycles between resamplings
  Real cloud_resample_eta = 2.0;       // ... base eta of the mass cap (<= 0: no cap)
  // ... cap eta_L m0 / 2^(d L) of a cloud of level L: eta_L = eta on every level, or by
  // <dust>/cloud_resample_eta_levels: auto gives eta_L = min(eta 2^(L/2), max(4, eta)) in 3-D and
  // min(eta 2^(L/4), max(2, eta)) in 2-D; e0 e1 e2 ... gives eta_L (the last value holds for the
  // deeper levels)
  std::vector<Real> cloud_resample_eta_lev;
  ResampleCapTable cloud_resample_cap{};
  // > 0 keeps cold patches out of the pool: every velocity component
  // spans at most alpha H / tau over the patch (H its cell size, tau = min(ts, 1/omega)); 0 = off
  Real cloud_resample_cold_alpha = 0.0;
  unsigned long long cloud_resample_cold_skips = 0;   // clouds kept out as cold (cumulative)
  static constexpr int cloud_resample_patch = 2;   // ... patches inside one MeshBlock, of
                                       //     this many root cells per side on the root level
  static constexpr int cloud_resample_patch_cells = 4;  // ... at most this many cells of the
                                                        //     block per side
  int cloud_resample_patch_split = 1024;   // ... a patch (or quadrant) with more pool
                                      //     clouds is split into quadrants, down to cells (0: never)
  static constexpr int cloud_resample_patch_max = 4096;   // ... (3-D) a patch with more pool
                                         //     clouds (a crowded cell) is solved as sub-patches of
                                         //     at most this many (constant)
  long long cloud_resample_batch_pairs = 1LL << 28;   // ... (3-D) the patches of a rank in batches of
                                         //     about this many (cloud, leaf) pairs (32-bit tables;
                                         //     a larger patch is a batch of its own)
  int cloud_resample_threads = 1;      // ... host threads of the patch loop
  bool cloud_resample_rank_screen = true;   // ... (3-D only) skip the patches whose
                                      //     clouds do not outnumber their nominal rows (false: all)
  int cloud_resample_xv_rows = 0;     // ... (3-D only) position-velocity cross-moment rows in the
                                      //     flagged patches (dust_resample.hpp): 0 none, 1 angmom
                                      //     (3-D default; 3 rows, 6 in a shearing box), 2 full
                                      //     (9 rows, 12 in a shearing box)
  bool cloud_resample_xv_audit = false;   // ... (3-D) one line per R pass: changes of J about the
                                      //     COM, per-patch moments and leaf mass / momentum
  bool cloud_resample_device = true;   // ... the patch solves on the device (default)
  // (the device QR update shares the rows: matches the host only to round-off; the column-by-
  // column reference is the build with -DDUST_R_QR_COLUMNS=1, dust_resample.hpp)
  int cloud_resample_device_mem_mb = 2048;  // ... workspace limit of the device solves
  int cloud_resample_device_wide_team = 512;  // ... large-bucket team (1024: a 1024-thread kernel)
  bool cloud_resample_tag_order = false;   // ... pool in PTAG order (else array order)
  Real cloud_resample_m0 = -1.0;       // ... root cloud mass (<= 0: the merge pass's value)
  unsigned long long cloud_resample_pass = 0, cloud_resample_removed = 0;
  // resampling at planned physical times t0 + k dt instead of every N cycles
  bool cloud_resample_by_time = false;      // cloud_resample_dt(_omega) given or default
  Real cloud_resample_dt = 0.0;             // ... interval in code time (cloud_resample_dt, or
                                            //     cloud_resample_dt_omega / <shearing_box>/omega0)
  static constexpr Real cloud_resample_t0 = 0.0;   // ... time origin of the planned times
                                                   //     (constant)
  Real cloud_resample_omega = 0.0;          // ... <shearing_box>/omega0 (0 without a shearing box)
  bool cloud_resample_schedule_reset = false;  // ... a restart may change the origin / interval
  long long cloud_resample_next = -1;       // ... number of the next event (-1: set at the first check)
  unsigned long long cloud_resample_events = 0, cloud_resample_skipped = 0;
  bool cloud_resample_restarted = false;    // ... this run continues from a restart file
  bool cloud_resample_clock_restored = false;  // ... which had a time-mode schedule record:
  Real cloud_resample_t0_file = 0.0, cloud_resample_dt_file = 0.0;  // its origin, interval
  long long cloud_resample_next_file = -1;  // ... and next event
  int cloud_merge_g_lag = 2;          // stage G only in level-L cells whose (2 lag + 1)^2
                                      // neighborhood is in the merge zone: the outer band is
                                      // left to stage X
  int cloud_merge_pass = 0;           // pass counter (walk rotation)
  unsigned long long cloud_coarsen_events = 0, cloud_coarsen_in = 0;
  unsigned long long cloud_coarsen_reject = 0, cloud_far_release = 0;
  int cloud_split_buffer = 0;         // refined dust region reaches this many next-coarser
                                      // cells beyond the refined gas
  DvceArray1D<int> split_np, split_off;  // device split work arrays, kept between cycles
  bool cloud_split_enable = true;     // test only: false = no splitting at all
  // <dust>/cloud_split_max_level = L (unset or negative: no limit, -1 here): the clouds split up
  // to level L; above it they keep their mass (that of level L) and their kernel follows the
  // mesh: every plain cloud of level >= L takes the level max(L, level of the leaf that holds its
  // center) at the start of every cycle (CloudInstantSwitch: the instant switch of the cloud
  // framework, the former cloud_instant_switch; not the point particles of amr_pic =
  // instant_switch); R gives them the cap of level L, G never takes them (its levels stop at L)
  int cloud_split_max_level = -1;
  // with cloud_split_max_level the density trigger deposits the switched clouds with their own
  // (leaf) kernel, as the dynamics (the default); false: the kernel of level L
  // (TriggerCloudCode), with <dust>/amr_rho_kernel_above_split_max_level = split_max_level
  // (BuildRefinableCloudTransfer)
  bool trigger_leaf_kernel = true;
  unsigned long long cloud_instant_switch_count = 0;   // level changes made by CloudInstantSwitch
  // The split budget (off by default) and the resampling right after a split (on by default
  // with R); 3-D refinable clouds only.  cloud_split_budget > 0: one rank's
  // split pass takes its events (parent splits and lobe releases) in particle index order while
  // it has created fewer than this many
  // clouds; the rest wait for a later cycle and stay a level coarser than their leaf until then.
  // Several ranks: a held event's pieces can lie several blocks from their parent's block
  // (a root cloud held until the mesh under it is four levels finer), beyond the neighbor step
  // of the particle exchange; with the budget on, the pieces that belong to blocks of other
  // ranks go there by position right after the split (RouteToOwnerBlocks3D from the first
  // new piece, as SplitToLeaves).
  // cloud_split_resample: a local R in the same cycle, right after a split pass that held events
  // back or in which some rank with at least the mean clouds per rank (after the split) created
  // at least cloud_split_resample_frac of its own clouds (per rank: the R's memory transient is
  // per GPU; a rank with few clouds never triggers it), on the blocks of the split events of all
  // ranks:
  // the blocks of the parents and the blocks the pieces landed in (also across a
  // shear-periodic x1 face, and several blocks away after a hold) (not when the scheduled global
  // R falls on that cycle).  Default cloud_dim == 3 && cloud_resample (written to the parameters; off
  // whenever R is off).  It fires on large splits only: a new level opening, a restart of a
  // file with capped cloud levels.
  int cloud_split_budget = 0;
  bool cloud_split_resample = false;
  static constexpr Real cloud_split_resample_frac = 0.05;   // (constant)
  DvceArray1D<int> split_blk;         // block slots of this cycle's split events (local and
                                      // halo slots): bit 0 parent, bit 1 a piece landed there
  bool split_blk_mark = false;        // the split marks split_blk (cloud_split_resample)
  int split_last_before = 0, split_last_new = 0, split_last_held = 0;   // this rank, this cycle
  int split_last_offrank = 0;         // budget, several ranks: new pieces of other ranks' blocks
  int split_last_far = 0;             // (split_blk_mark) pieces outside their parent block's
                                      // MeshBlock neighbors (the R log)
  bool split_route_due = false;       // (SplitResampleWanted) route the new pieces now
  std::vector<int> split_gid_mark;    // (gid, bits) pairs of this rank's split_blk, this cycle
  std::vector<int> split_gid_flag;    // blocks (global ids) of this cycle's split events: bits
                                      // of split_blk, all ranks
  bool r_split_blocks = false;        // the local R takes the blocks of split_gid_flag
  bool r_fresh_blocks = true;         // the local R takes the blocks of the regrid event
  unsigned long long cloud_split_held = 0;     // events held back by the budget (this rank)
  unsigned long long split_resample_calls = 0; // local R passes after a split
  bool SplitResampleWanted();         // collective: the budget log, is the local R due?
  void PrepareSplitBlocks();          // collective: split_gid_flag from split_blk
  int ResampleAfterSplit();           // collective: the local R on the split blocks
  // Diagnostic prescribed gas (set by a problem generator, e.g. <problem>/prescribed_gas
  // of streaming_linear): fills the gas conserved variables of every cell, ghosts
  // included, with a prescribed state at time t.  With PC2 and back_reaction=false the
  // stage-2 midpoint gas velocity seen by the dust is formed from the prescribed states
  // at t and t+dt, and the gas is reset to the prescribed state at the end of each step.
  std::function<void(Real, DvceArray5D<Real>&)> prescribed_gas;
  unsigned long long cloud_split_event = 0;
  // cloud_merge_count: coincident children merged by an older split scheme (removed);
  // stays 0, kept in the restart record and the summary line
  unsigned long long cloud_split_count = 0, cloud_merge_count = 0;
  unsigned long long cloud_lobe_split_count = 0;
  bool UsesRefinableClouds() const {
    return smr_transfer_mode == DustSMRTransfer::refinable_cloud;
  }
  Real drag_rtol, drag_atol;
  int drag_iter_max, drag_diagnostic_interval;

  // deposited fields, dimensioned (nmb, nvar, ncells3, ncells2, ncells1)
  DvceArray5D<Real> qdep;    // [0]=Q, [1-3]=P/predictor impulse, [4]=feedback rate
  DvceArray5D<Real> ustar;   // nvar=3: provisional drag-corrected gas velocity u*
  DvceArray5D<Real> uvel_pred;  // nvar=3: old-state gas velocity of the linear cloud predictor
  DvceArray5D<Real> gpack;      // (m, k, j, i, 9): gas velocity and its central differences in
                                // x1 and x2, side by side, for the linear cloud gather
  DvceArray5D<Real> dmom;    // nvar=3: PMBR momentum deposit; becomes R_g after apply
  DvceArray5D<Real> cdummy;  // 1-element dummy coarse array for ustar copy exchange
  DvceArray5D<Real> solver_r;   // coupled-solver residual
  DvceArray5D<Real> solver_p;   // PCG search direction
  DvceArray5D<Real> solver_ap;  // matrix-free A*x / A*p work field

  // Boundary communication objects
  MeshBoundaryValuesDep *pbval_qp;  // additive exchange of (Q,P) ghost deposits
  MeshBoundaryValuesDep *pbval_dm;  // additive exchange of PMBR ghost deposits
  DepRemapPlan *dep_plan = nullptr;  // general 3-D deposit remap (shared)
  MeshBoundaryValuesCC  *pbval_us;  // copy exchange to fill u* ghost zones
  ShearingBoxCC *psbox_us = nullptr;  // shear-periodic remap of u* x1 ghost zones (3D)
  MeshBoundaryValuesCC *pbval_solver_copy = nullptr;
  MeshBoundaryValuesDep *pbval_solver_add = nullptr;

  // Cumulative rank-local timing and globally consistent iteration diagnostics.
  unsigned long long solver_stage_count = 0;
  unsigned long long solver_applya_count = 0;
  unsigned long long solver_halo_count = 0;
  unsigned long long solver_reduction_count = 0;
  unsigned long long solver_fast_accept_count = 0;
  unsigned long long solver_pcg_stage_count = 0;
  double solver_wall_seconds = 0.0;
  // Exact bounded histogram over [0, drag_iter_max], allocated only on rank 0.
  std::vector<unsigned long long> solver_pcg_iteration_hist;
  Real solver_last_residual = -1.0;  // negative means a true residual was not sampled
  Real solver_last_epsmax = -1.0;  // negative means this mode did not sample epsilon_c
  Real solver_last_error_bound = -1.0;
  Real solver_last_acceptance_target = -1.0;
  Real solver_last_state_scale = -1.0;
  int solver_last_iterations = 0;
  bool solver_last_fast_accept = false;

  // container to hold names of TaskIDs
  DustGasDragTaskIDs id;

  // functions...
  void AssembleDustGasDragTasks(std::map<std::string, std::shared_ptr<TaskList>> tl);
  // dust tasks are dormant on the trivial assembly stage of imex2+ (beta=0, gam0=1)
  bool ActiveStage(Driver *pdrive, int stage) const;
  bool MigrationActive(Driver *pdrive, int stage) const;
  Real DragStep(Driver *pdrive) const;
  // default particle mass/species/stopping-time initialization (pgen may override)
  void SetDefaultMasses(ParameterInput *pin);
  void BuildRefinableCloudTransfer(ParameterInput *pin);
  // dynamic mesh (dust_amr.cpp): rebuild the leaf maps, mark
  // the cached masks stale, set PGID from the positions and the particle time step again
  void BeforeRegrid(int nnew, int ndel);  // particle count and checksum before the mesh changes
  // <dust>/load_balance_cloud_weight w > 0 gives the
  // new blocks of a regrid the cost 1 + w * clouds / (mean clouds per block) in AthenaK's load
  // balance (otherwise every block costs 1).  The clouds of every old block are counted in
  // BeforeRegrid (all ranks); RegridCosts maps them to the new blocks (a refined block passes
  // 3^d/2^d of its clouds to each child (the P1 split; 1/2^d for point
  // particles), a derefined parent takes the sum of its children).
  Real lb_cloud_weight = 4.0;   // default 4
  std::vector<float> lb_old_counts;   // lb_ncount values per old block
  // (always) count the clouds of every old block per octant,
  // separately those finer than the block (they keep their level in a child) and those that split
  // (refinable clouds at the block level or coarser), so a child of a refined block gets the clouds of
  // its own octant, 3^d times those that split, instead of 3^d/2^d of all its parent's clouds (most
  // clouds of a dense block that refines are already finer and do not split)
  int lb_ncount = 1;   // counts per old block in lb_old_counts: 2 * 2^d (the octant counts)
  // <dust>/load_balance_log = K > 0 (diagnostic): after every regrid the blocks, cost and estimated
  // clouds of every rank (LogRegridBalance), and every K cycles the actual clouds and blocks of
  // every rank (LogRankClouds); rank 0 prints
  int lb_log_interval = 0;
  std::vector<double> lb_est_clouds;   // the estimated clouds of every new block (RegridCosts)
  void LogRegridBalance(const int *new_rank, const float *cost, int new_nmb);
  void LogRankClouds();
  // 3-D instant_switch on a dynamic mesh: the new block of every old block (8 entries:
  // the child by octant of the position; one value repeated if not refined) and the old block
  // centers, from RegridCosts (the old mesh), for RouteOO3D after the regrid
  DvceArray2D<int> oo_newgid;
  DvceArray2D<Real> oo_oldctr;
  void RegridCosts(const int *newtoold, const LogicalLocation *new_lloc, const int new_nmb, float *cost);
  int ResetPGIDFromPositions(const char *when);  // refinable clouds
  void RebuildAfterRegrid(Driver *pdrive, ParameterInput *pin);
  // the instant_switch transfer on a dynamic mesh (dust_amr.cpp).  The
  // block boxes (leaf_traversal: boxes only, read by the density trigger), the finest-block table
  // of the block of a position and the ghost-to-leaf remaps of the deposit exchanges, for the
  // current mesh; the block of every particle from its position; the TSC deposit on the owner
  // blocks with its ghost parts added to the leaves they overlap (density, and with moments the
  // momentum and the raw second moments: 7 components), checked against the particle mass
  void BuildOwnerOverlapMesh(const bool remap);
  int ResetPGIDOwnerOverlap(const char *when);
  // species >= 0: the particles of that species (0-based) only
  void OwnerOverlapDeposit(DvceArray5D<Real> &a, const bool moments, const int species = -1);
  DvceArray2D<int> oo_block_map;
  DvceArray5D<Real> oo_rho;
  unsigned long long amr_checksum = 0ULL;
  int amr_npart_before = -1;
  // dynamic-mesh state across a restart.  The driver sets
  // amr_check_after_output while it writes the outputs of a cycle (the mesh check of that
  // cycle follows them); a restart file keeps it and the per-block cooldown ages
  // (MeshRefinement::ncyc_since_ref), and ResumeAmrAfterRestart restores the ages and does
  // the pending check before the first cycle.
  bool amr_check_after_output = false;
  bool amr_restart_state_found = false, amr_restart_pending = false;
  std::vector<int> amr_restart_ages;
  void ResumeAmrAfterRestart(Driver *pdrive, ParameterInput *pin);
  int amr_regrids = 0;                // regrids seen by RebuildAfterRegrid
  bool cloud_map_announced = false;   // the map banner is printed once
  // native restart (dust_restart.cpp): the records of what changes during
  // a run and cannot be rebuilt from the particles
  void PackRestartState(std::vector<char> &b) const;
  // own_section: the records of this rank's own section (same ranks and blocks); false (records
  // of section 0 on another layout): the per-rank cell-order index is not decoded
  void UnpackRestartState(const char *p, std::size_t nbytes, const bool own_section);
  // the cell-order index of the cloud kernels (cloud_ord) in the restart file, optional
  // records after the required ones (dust_restart.cpp, dust_restart_order.hpp): appended while
  // the dust state stays within `limit` bytes, else left out (status omitted); collective,
  // returns whether this rank left it out
  bool PackRestartOrder(std::vector<char> &b, const std::size_t limit);
  // what UnpackRestartState found (pointers into the section buffer, valid until
  // ApplyRestartOrder, which UnpackParticleRestart calls while it holds that buffer)
  bool rst_ord_info = false, rst_ord_info_bad = false;
  int rst_ord_seen[3] = {0, 0, 0};   // times cloud_ord_n, cloud_ord, cloud_ord_tag occurred
  std::int32_t rst_ord_status = 0, rst_ord_n = 0, rst_ord_sort_cycle = -1;
  const char *rst_ord_p = nullptr, *rst_ord_tag_p = nullptr;
  std::size_t rst_ord_bytes = 0, rst_ord_tag_bytes = 0;
  void ApplyRestartOrder(const bool exact);   // collective
  // the resolved species table of the input (record species_table); a restart
  // compares the file's record with it and stops on any difference
  std::string species_record;
  bool species_record_found = false;
  bool species_legacy_noted = false;   // (the NOTE of a legacy species record, once)
  int SplitAndMergeClouds();   // returns the number of clouds split
  int CloudInstantSwitch();    // cloud_split_max_level: returns the clouds whose level changed
  // cloud_split_max_level: the density of the 3-D trigger, every plain cloud above L with the
  // kernel of level L (TriggerCloudCode); f as DepositCloudDensity3D, the density component
  void DepositTriggerDensityCapped3D(DvceArray5D<Real> &f);
  int SplitCloudsP1();         // moving-particle P1 split
  TaskStatus RefineClouds(Driver *pdrive, int stage);
  // remove the particles that left through an outflow x3 face (zero mass), log
  TaskStatus RemoveOutflowParticles(Driver *pdrive, int stage);
  // the end of the u* ghost fill: coarse x3 boundary values, prolongation, fine x3
  // boundary values (physical x3 faces)
  void FinishUstarGhosts();
  void FinishUstarGhosts(DvceArray5D<Real> &f, DvceArray5D<Real> &cf, MeshBoundaryValuesCC *pb);
  void UstarX3BCs(DvceArray5D<Real> &a, const bool coarse);
  double x3_outflow_mass = 0.0;    // cumulative over the run (this rank)
  long long x3_outflow_count = 0;
  int MergeClouds();
  int ResampleClouds(const bool local = false);   // returns the number of clouds removed;
                              // local: only clouds anchored in blocks new since the
                              // regrid and their neighbors
  bool cloud_resample_event_local = true;    // default: the resampling
                                             // after a regrid is local (the scheduled one global)
  bool cloud_resample_after_derefine = false;   // R after a pure derefinement event
  bool ResampleDue();         // is a resampling due at the start of this cycle?
  void PackGatherField(const DvceArray5D<Real> &vel);   // fills gpack from a velocity array
  void PackGasGather(const DvceArray5D<Real> &u);       // ... from a conserved state
  // block-local traversal of the actual leaves (dust_leaf.cpp)
  LeafTraversal leaf_traversal;
  // 3-D refinable clouds: the 3-D leaf traversal, the packed gather field
  // (velocity and its central differences in x1, x2, x3: 12 numbers per cell) and the 3-D paths
  // (dust_cloud3d.cpp)
  LeafTraversal3D leaf_traversal3d;
  DvceArray5D<Real> gpack3;
  // the dimension of the refinable clouds' traversal: 3 for refinable clouds on a 3-D mesh
  // (LeafTraversal3D), 2 for refinable clouds on a 2-D mesh (LeafTraversal), 0 without refinable
  // clouds (point particles; set by the constructor).  The code tests cloud_dim == 3 or != 3 only,
  // so 0 and 2 take the same branches.
  int cloud_dim = 0;
  bool Clouds3D() const {return cloud_dim == 3;}
  // 3-D clouds in a shearing box with shear-periodic x1; the shear
  // neighbors of LeafTraversal3D for the shear
  // offset at a time (UpdateShear3D: rebuilt when the offset changes), from the finest-cell boxes
  // of the slots, the slots near the inner / outer x1 face and the reach of every local block
  bool shear3d = false;
  bool shear3d_route_fix = true;   // !<dust>/test_shear_route_start (true: the start-of-step offset)
  // the same for point particles (instant_switch, uniform / static / AMR) in a 3-D shearing
  // box, <dust>/shear_route_time (default true; false = AthenaK's time).  ShearRouteTime: the time
  // whose shear offset a particle crossing an x1 face at this migration needs (the end of the step
  // for PC2; for imex the stages still to come move it with the sheared x, see dust.cpp);
  // ShiftShearCrossings adds the difference to the offset of pm->time used by the routing
  bool shear_route_point = false;
  Real ShearRouteTime(Driver *pdrive, int stage) const;
  void ShiftShearCrossings(const Real tau);
  bool shear3d_lists_ok_ = false;
  // (always) the cache keeps the shear neighbor
  // lists while ysh / fine_dx2 stays in one unit interval [k, k + 1) (lists built for the whole
  // interval: a superset, the traversal filters by the current ysh); shear3d_key_ = k
  double shear3d_key_ = 0.0;
  unsigned long long shear3d_rebuilds = 0, shear3d_updates = 0;
  std::vector<std::array<int, 6>> shear3d_fbox_;
  std::vector<int> shear3d_face_[2], shear3d_reach_;
  void UpdateShear3D(const Real time);
  void BuildLeafTraversal3D();
  template <class LTT>
  int SplitCloudsP1DeviceT(const LTT &lt);   // (dust_cloud3d.cpp)
  // <dust>/cloud_split_velocity (dust_split_velocity.cpp): the velocities of the pieces of a
  // device P1 split or lobe release.  parent (0, the default): every piece keeps the parent's
  // velocity.  mesh_gradient (1): v_parent + G d, G the mean-flow velocity gradient fitted to the
  // dust moments deposited on the parent's support, d the piece's centroid offset, where the
  // deposit is single-stream (residual dispersion <= cloud_split_dispersion_max times the
  // velocity change of G over the parent's half-width); the parent's velocity otherwise.
  int cloud_split_velocity = 0;
  static constexpr Real cloud_split_dispersion_max = 0.5;   // (constant)
  bool cloud_split_velocity_check = false;   // diagnostic: momentum of every event's pieces
  DvceArray5D<Real> split_mom;        // deposited moments (slot, nc*species, k, j, i)
  DvceArray2D<Real> split_vgrad;      // per event (row tagoff(p)): G (9), v_parent (3), mass
  DvceArray1D<Real> split_vref;       // per species: the reference velocity of the deposit
  unsigned long long split_vel_events = 0, split_vel_applied = 0, split_vel_disp = 0,
                     split_vel_cond = 0, split_vel_uniform = 0, split_vel_deposits = 0;
  double split_vel_dpmax = 0.0;
  long long split_vel_hist[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};   // (check) ratio bins
  int split_vel_samples = 0, split_vel_samples_app = 0;
  double split_vel_blk[3] = {0.0, 0.0, 0.0};   // (check) block fractions with events, + neighbors, calls
  unsigned long long split_vel_halo_rebuilds = 0;   // halo widenings by CheckSplitVelocityReach
  // (check) the fit's retries on the coarser support, and those beyond the halo allowance
  unsigned long long split_vel_retry = 0, split_vel_retry_out = 0;
  DvceArray1D<Real> SplitReferenceVelocity();
  void ReadSplitVelocityKeys(ParameterInput *pin);
  bool SplitVelocityPrepare(const int nrows);   // collective (several ranks); true: offsets
  bool CheckSplitVelocityReach();   // collective: CheckHaloReach incl. the fit's retry support
  // (the moments, the fit and the piece bound's statistics written once)
  template <class LTT>
  void DepositSplitMomentsT(const LTT &lt);
  template <class LTT>
  void SplitVelocityGradientT(const LTT &lt, const int npart);
  template <class LTT>
  void SplitGradientBoundFitT(const LTT &lt, const int npart);
  void SplitVelocityCheck(const int npart, const int nnew);
  void SplitVelocitySummary();
  Kokkos::View<unsigned long long*, DevMemSpace> split_vel_cnt;   // device counters of the fit
  // the bound on the mesh_gradient pieces (dust_split_velocity.cpp / .hpp): 1 range (default with
  // mesh_gradient: no piece leaves the range of its support cells' mean velocities, widened by
  // kSplitGBMargin = 0.5 times its span and extended to the parent's; G scaled uniformly), 0 none
  // (hidden test_split_gradient_bound = none: as before the bound; the count rule, mode 2, and the
  // span form retired); test_split_gradient_diag: per-call statistics
  int split_gb_mode = 0;
  bool split_gb_diag = false;    // test_split_gradient_diag
  bool split_gb_full = false, split_gb_stats = false, split_gb_fill = false;   // (see the keys)
  bool split_gb_counts = false;  // the per-cell cloud counts (diag; periodic x3 only)
  int split_gb_ucol = 14, split_gb_acol = 20;   // row columns: the range, the fit's support
  DvceArray1D<int> split_sep;    // (the bound) the count pass's separation flags per particle
  Real split_gb_rsmp = 3.0;      // test_split_gradient_sample_r: samples of events with R above
  Real split_gb_rdump = 0.0;     // test_split_gradient_dump_r: support dumps (first 4) above
  int split_gb_printed = 0;
  Kokkos::View<unsigned long long*, DevMemSpace> split_gb_cnt;   // per split call
  Kokkos::View<double*, DevMemSpace> split_gb_max;               // per split call
  Kokkos::View<int*, DevMemSpace> split_gb_dump;                 // dumps so far (whole run)
  DvceArray2D<Real> split_gb_smp;
  unsigned long long split_gb_tot[64] = {};   // the counters summed over the calls (kGCNum)
  double split_gb_totmax[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
  void SplitGradientBoundReport();
  void PackGatherField3D(const DvceArray5D<Real> &vel);
  void PackGasGather3D(const DvceArray5D<Real> &u);
  template <class LTT>
  void CloudPredictorT(const LTT &lt, const bool rate_dep);   // (dust_cloud3d.cpp)
  template <class LTT>
  void CloudAdvanceT(const LTT &lt);
  Real CloudImplicitTime3D(Driver *pdrive, int stage) const;
  // consistent gas / dust split of the lumped IMEX solve's residual (3-D clouds)
  void CloudImplicitConsistency3D(Driver *pdrive, int stage);
  bool imex_consistent_gas = true;
  DvceArray5D<Real> imex_resid;
  // hidden key <dust>/test_imex_residual_gas_cap = K >= 1 (points and clouds; default: 5 with
  // drag_solver = dc1 / dc2, off = -1 with local; SetResidualGasCap): the gas takes
  // rho r min(1 + Q/rho, K) of a cell's residual, the dust the rest: the mirror back-reaction
  // where Q/rho <= K - 1, close to the mass share for the dust where Q/rho >> K.  K = 1: the mass
  // share everywhere; test_imex_consistent_gas = false: the mirror everywhere, K is not used.
  // Exception: points give a cell that is no particle's center all of the residual (the clouds'
  // floor and overlap rules return the dust's part there too).
  Real imex_gas_amp = -1.0;
  void SetResidualGasCap(ParameterInput *pin);
  // hidden key <dust>/test_imex_residual_to_center_upto_nominal (default true): for 3-D
  // refinable clouds with coupling = imex, back-reaction and imex_consistent_gas
  // the three parts below, always together (false, or any other set-up: none
  // of them).
  bool imex_res_want = false;    // the key is on and the set-up fits
  // (1) center rule: the dust share of a leaf cell's residual goes to the clouds whose center lies
  // in that cell, in proportion to m_p c_p (the rule of the point path), instead of to every cloud
  // that overlaps the cell with its weight
  bool imex_resid_center = false;
  DvceArray5D<Real> imex_qcen;   // (slot, 0, k, j, i): coupled mass density of the clouds centered there
  // (3) floor on the centered mass: a cell whose centered clouds weigh less than one nominal cloud
  // of its level gives them only that share of its dust residual (the kick of one nominal cloud at
  // most) and the rest to every overlapping cloud by its weight (the default rule), also in a cell
  // that is no cloud's center; any number of species and stopping-time modes (CloudCenterMass3D)
  bool imex_resid_center_floor = false;
  void CloudCenterMass3D(Driver *pdrive, int stage);   // imex_qcen (and imex_leaf, imex_bsingle)
  DvceArray1D<Real> imex_bnom;   // per species: nominal centered mass density m_root/V_root (< 0: none)
  std::vector<Real> imex_mref;   // ... the root cloud masses it was built from (G / R value or own)
  std::vector<Real> imex_mown;   // ... own estimate, made once when the G / R passes have none yet
                                 // (restart record imex_mown)
  bool imex_mown_restored = false;
  std::vector<Real> ImexRootMassEstimate(const int nsp);
  Real imex_rho_nom = -1.0;      // ... of species 0 (set at first use)
  Real imex_bsingle = 0.0;       // c_p rho_nom of the stage (one species, one stopping time)
  bool imex_floor_multi = false; // several species or stopping times: imex_qcen component 1 holds
                                 // the largest c_p rho_nom of the centered clouds
  DvceArray1D<int> imex_leaf;    // per cloud: its center leaf (the center pass of the stage)
  DvceArray1D<int> imex_need;    // per cloud: 1 = it covers a cell with an overlap share (set by
                                 // the blend gather kernel; the others skip the overlap gather)
  // (2) gather blend: the linear (slope) part of the
  // clouds' u* gather fades with the dust share f = Q/(rho + Q) of the cells under the cloud,
  // ubar = sum w u* + (1 - sum w f) (slope terms): the linear-moment gather where the gas dominates,
  // the adjoint of the deposit (weights w only) where the dust dominates the lumped solve
  bool imex_gather_blend = false;
  DvceArray5D<Real> imex_fq;     // (slot, 0, k, j, i): f of the leaf cell (halo slots: owners' values)
  // hidden diagnostic key <dust>/test_dt_diag = dt threshold (default 0 = off): Mesh::NewTimeStep
  // calls DtDiag when the new global dt falls below it (dust_dtdiag.cpp; read-only)
  Real dt_diag_thr = 0.0;
  void DtDiag(const Real dt, const Real dt_hydro, const Real dt_grav, const Real dt_part);
  // IMEX stages see the gas in its t^n orbital-advection frame (the remap runs at the end
  // of the last stage): a particle at the lab stage position (x, y) meets the gas stored at
  // y + ImplicitShearShift*x (0 outside the 3-D shearing box and for PC2)
  Real ImplicitShearShift(Driver *pdrive, int stage) const {
    if (!is_shearing_box || !pmy_pack->pmesh->three_d || coupling != DustCoupling::imex) return 0.0;
    return qshear*omega0*(CloudImplicitTime3D(pdrive, stage) - pmy_pack->pmesh->time);
  }
  // (dust_imex3d.cpp) the IMEX deposit and the plain gather-kick on either traversal
  template <class LTT>
  void CloudDepositImplicitT(const LTT &lt, Driver *pdrive, int stage);
  template <class LTT>
  void CloudGatherKickT(const LTT &lt, const DvceArray5D<Real> &gpk, const Real a_dt, const Real sh,
                        const char *label);
  void CloudGatherImplicit3D(Driver *pdrive, int stage);
  // drag_solver = dc1 / dc2 for 3-D refinable clouds (the default with coupling = imex;
  // dust_imex3d_dc.cpp): with back-reaction they correct the
  // lumped solve's u* once / twice before its exchange and gather: x1 = x0 + (rho + Q)^-1
  // (M + P - rho x0 - D M G x0), with G the clouds' u* gather of the kick and D the deposit
  // of its impulse (the same operators).  The dt-dependent gather blend is off on this path,
  // in A and in the kick; the center rule and its floor stay in the consistent gas split.
  bool cloud_dc1 = false;
  bool solver_given_ = false;   // drag_solver given (input or rst), not the default of this run
  // the origin of a given drag_solver (input, or the default stored in the restart file) and
  // whether dc1 is the default of this configuration (the NOTEs on the solver; dust.cpp)
  std::string solver_src_ = "the default of this run";
  bool solver_default_dc1_ = false;
  void NoteLocalNotDefault() const;
  int cloud_dc_sweeps = 1;       // 1: dc1, 2: dc2 (N with test_dc_nsweeps = N)
  // hidden <dust>/test_dc_nsweeps = N (1..kDcSweepsMax; 0 or absent: off): the number of
  // defect-correction sweeps of drag_solver = dc1 / dc2, clouds and point particles (dust.cpp)
  static constexpr int kDcSweepsMax = 16;
  int dc_nsweeps_test_ = 0;      // the key (0: off)
  std::string dc_nsweeps_key_ = "test_dc_nsweeps";   // the name it was read by
  int point_dc_sweeps = 1;       // point particles, dc1 / dc2: 1 / 2 (N with the key)
  // <dust>/amr_profile: exchange, pack, operator kernel, reverse add,
  double dc_prof_t_[5] = {0.0};
  long long dc_prof_n_[5] = {0};  // correction (fenced seconds and calls, this rank)
  DvceArray5D<Real> dc_cfield;   // coarse buffer of the blocking u* exchange
  MeshBoundaryValuesCC *pbval_dc = nullptr;   // blocking u* exchange (own communicator)
  ShearingBoxCC *psbox_dc = nullptr;          // ... its shear-periodic x1 part
  void EnsureCloudDcField(DvceArray5D<Real> &f, const int nslot_min);
  void ExchangeUstarBlocking(DvceArray5D<Real> &field, DvceArray5D<Real> &cfield);
  // the operator of the correction, D M G field, 2-D and 3-D clouds (dust_imex3d_dc.cpp;
  // one function, CloudCoupledOperatorT; no gather blend; own_weights: 2-D, the
  // deposit with ForEachCloudWeight of the cloud's level instead of the kept gather weights, for
  // the operator check)
  void CloudCoupledOperator(Driver *pdrive, int stage, DvceArray5D<Real> &field,
                            DvceArray5D<Real> &result, DvceArray2D<Real> *gath,
                            const bool own_weights);
  template <class LTT>
  void CloudCoupledOperatorT(Driver *pdrive, int stage, DvceArray5D<Real> &field,
                             DvceArray5D<Real> &result, DvceArray2D<Real> *gath,
                             const bool own_weights);
  void CloudDefectCorrection(Driver *pdrive, int stage);   // 2-D and 3-D clouds
  // the consistent gas / dust split of the IMEX residual by the overlap weights
  // (imex_consistent_gas; 2-D clouds, and 3-D clouds without the center rule; dust_imex3d.cpp)
  template <class LTT>
  void CloudImplicitConsistencyOverlapT(const LTT &lt, Driver *pdrive, int stage);
  // (slot, 3, k, j, i): r of the overlap split, 2-D and 3-D (halo slots forwarded)
  DvceArray5D<Real> cloud_res_ovl;
  // hidden <dust>/test_qrho_diag = N: the Q/rho line every N cycles (dust_dtdiag.cpp)
  int qrho_diag_ = 0;
  void QrhoDiag(Driver *pdrive, int stage);
  // density_only: component 0 alone (the density trigger; components 1-3 stay zero)
  void DepositCloudDensity3D(DvceArray5D<Real> &f, const int species = -1,
                             const bool density_only = false);
  // Gravity uses the physical mass assignment, independently of drag's linear
  // velocity reconstruction. Fields contain owned active leaves; halo exchange
  // is performed internally at the explicitly supplied geometry time.
  bool GravityTransferSupported() const;
  bool PointGravityTransferSupported() const;
  void PreparePointGravity(Real geometry_time);
  void DepositPointGravityDensity(Real geometry_time, DvceArray5D<Real> &owned_density);
  void GatherPointGravityAcceleration(Real geometry_time,
                                     const DvceArray5D<Real> &owned_acceleration,
                                     DvceArray2D<Real> &particle_acceleration);
  void DepositGravityDensity(Real geometry_time, DvceArray5D<Real> &owned_density);
  // record: keep each cloud's gather inputs for RegatherGravityAccelerationChanged
  void GatherGravityAcceleration(Real geometry_time,
                                const DvceArray5D<Real> &owned_acceleration,
                                DvceArray2D<Real> &particle_acceleration, bool record = false);
  void KickGravity(Real dt, const DvceArray2D<Real> &particle_acceleration);
  Real GravityAccelerationTimeStep(const DvceArray2D<Real> &particle_acceleration);
  // Science output (dust_science.cpp).  The representation of the dust
  // mass (an id and "key = value" lines for the pbin header), and the dust mass and momentum
  // densities on the active cells of this rank's MeshBlocks with that representation:
  // out(m, 0..3, k, j, i) = rho_d, rho_d v1, rho_d v2, rho_d v3 (velocities as stored,
  // i.e. shear-relative in a shearing box); ghost cells are zero.  Read-only for the run state;
  // collective (halo / ghost-deposit exchanges).  science_audit: global particle mass,
  // deposited mass, particle momentum (3), deposited momentum (3) of the last call.
  std::string ScienceRepresentationId() const;
  void ScienceRepresentation(std::ostream &os) const;
  // mass_only: component 0 alone (bit for bit the same as with the momenta), 1..3 stay zero.
  // species >= 0: the same deposit of the particles of that species
  // (0-based) alone; species < 0: all species (dust_total)
  void DepositScienceFields(DvceArray5D<Real> &out, const bool audit = true,
                            const bool mass_only = false, const int species = -1);
  void DepositPointScienceFields(Real geometry_time, DvceArray5D<Real> &out,
                                 const bool mass_only = false,
                                 const int species = -1);  // 3-D points
  // every species: out(m, 4 s + c) = component c of species s (0-based), the
  // deposit of DepositScienceFields with that species
  void DepositSpeciesScienceFields(DvceArray5D<Real> &out);
  double science_audit[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  // particle history (file_type = phst): the 16 global quantities of a row
  // after time and dt (all ranks hold them; the file writes the last two only in runs with G/R);
  // phst_track (set by the phst output) keeps the interval records below, which
  // ParticleHistory resets.  Reading only: no effect on the run.
  void ParticleHistory(double row[16]);
  bool PhstGRColumns() const {   // refinable clouds with G or R on a refined mesh
    return smr_transfer_mode == DustSMRTransfer::refinable_cloud &&
           pmy_pack->pmesh->multilevel && (cloud_merge || cloud_resample);
  }
  bool phst_track = false;
  Real phst_chi_max = -1.0;        // largest PC2 stiffness chi of the interval (-1: none)
  Real phst_dt_stiff_min = -1.0;   // smallest stiff_thresh/max_rate of the interval (-1: none)
  unsigned long long phst_g_events = 0;   // coarsening events (G groups, X families), this rank
  unsigned long long phst_r_removed = 0;  // particles removed by resampling, this rank
  // cloud_resample_xv_audit: per-patch and leaf changes of the current R pass, this rank
  // (ResampleClouds3D fills them, ResampleClouds reduces and prints; dust_resample.cpp)
  double rxv_acc[48] = {0.0};
  unsigned long long rxv_events = 0;   // audited R calls (the same on every rank)
  // <gravity>/test_kdk_reuse: after a recording GatherGravityAcceleration into the same
  // array, at the same time and with no other gather since (the exchanged field is still
  // that one), recompute only the clouds whose gather inputs (position, mass, level code,
  // anchor) changed since (split children, released lobes, migrated or reordered clouds);
  // the others keep their bitwise identical values.  Returns the number of clouds gathered
  // again, or -1 (nothing done) when the recorded state does not match: then the caller
  // gathers in full.  Refinable clouds only.
  long long RegatherGravityAccelerationChanged(Real geometry_time,
                                               DvceArray2D<Real> &particle_acceleration);
  void RecordGravityGather(Real time);   // (public for NVCC device lambdas)
  // incremented by every operation that may change the deposited dust mass other
  // than by an exact refinement or reordering (G, R, a regrid)
  std::uint64_t gravity_mass_epoch = 0;
  void CheckClouds3D();   // checks the restrictions of the 3-D clouds
  void WrapParticles3D();
  // (dust_amr.cpp) the block bookkeeping written once on the traversal interface
  // (LeafApi); WrapParticles: every position into the domain (2-D: x1, x2 periodic; 3-D:
  // WrapParticles3D); ResetBlocksT: PGID from the positions on one rank (and, check, the weight
  // sums of the regrid); RouteToOwnerBlocksT: PGID and the particle exchange on several ranks
  void WrapParticles();
  template <class LTT>
  int ResetBlocksT(const LTT &lt, const char *when, const bool check, Real &dwmax, double &msum);
  template <class LTT>
  int RouteToOwnerBlocksT(const LTT &lt, const char *when, const int first);
  template <class LTT>
  void FrameToBlockT(const LTT &lt, const Real tpos);   // (dust_cloud.cpp)
  template <class LTT>
  bool CheckHaloReachT(const LTT &lt, const char *when);   // (dust_cloud.cpp)
  // the merge pass's far-field release written once (dust_cloud_device.cpp; MMT the
  // traversal's merge mask)
  template <class LTT, class MMT>
  int ReleaseFarLobesT(const LTT &lt, const MMT &mm, const int ncell);
  // the quantum merge pass written once, both traversals (dust_cloud_device.cpp;
  // MergeClouds calls it)
  template <class LTT>
  int MergeQuantumT(const LTT &lt);
  int ResampleClouds3D(const bool local);   // (dust_resample.cpp)
  // one resampling pass written once, both traversals (dust_resample.cpp;
  // ResampleClouds and ResampleClouds3D call it)
  template <class LTT>
  int ResampleCloudsT(const LTT &lt, const bool local);
  // timing diagnostic: storage order of the particles
  int cloud_sort_interval = 0;        // reorder every this many cycles (0: never)
  // <dust>/test_point_sort_interval: point particles (no refinable clouds) reordered by
  // (block, k, j, i) every this many cycles (0: never); sorts done and their fenced seconds
  int point_sort_interval = 0;
  // <dust>/compensated_push: the particle drift adds the increment dt*v (built from
  // velocities only) to the stage-start position with compensated (Kahan) summation, the
  // low-order parts kept in IPCX..IPCZ1.  Off: the original update, bitwise.  On, the
  // stage update gam0*x + gam1*x1 + beta*dt*v otherwise rounds by ~ulp(x) every step, a
  // bias that grows linearly in time for steady velocities (grains in the particle density
  // of linear tests at high resolution).  Costs 6 Reals per particle; a restart must use
  // the same setting (nrdata is checked).
  bool compensated_push = false;
  unsigned long long point_sort_count = 0;
  double point_sort_seconds = 0.0;
  bool cloud_sort_random = false;     // diagnostic: a random permutation instead
  DvceArray2D<Real> sort_spare_r;     // the arrays the reordered particles are written to
  DvceArray2D<int> sort_spare_i;
  void SortParticles();
  // an index of the particles in (block, cell) order for the two production cloud
  // kernels, without moving them (test_cloud_order_interval = N: rebuilt every N cycles and whenever
  // the check at the end of RefineClouds fails; 0: off; default 8 on the production PC2 path)
  int cloud_order_interval = 0;
  DvceArray1D<int> cloud_ord;
  DvceArray1D<std::uint64_t> cloud_ord_tag;   // the 64-bit tags of the index
  int cloud_ord_n = 0;
  unsigned long long cloud_ord_builds = 0;
  void UpdateCloudOrder();
  // the kernels keep the index when the migration of the stage left fewer particles than it
  // holds (they skip its slots past the end; always, the former cloud_order_keep)
  // the index length the cloud kernels use for npart particles (0: storage order); counts
  // the launches in and out of the index order
  int CloudOrderLength(const int npart) {
    const bool use = cloud_ord_n > 0;
    ++(use ? cloud_ord_used : cloud_ord_fallback);
    return use ? cloud_ord_n : 0;
  }
  unsigned long long cloud_ord_used = 0, cloud_ord_fallback = 0, cloud_sort_count = 0;
  // the count only, for kernels that always use the index when there is one (PC2)
  void CloudOrderCount(const bool ordered) {++(ordered ? cloud_ord_used : cloud_ord_fallback);}
  // per-rank sums over the cycles (RefineClouds) of the particles and blocks (DUST_CLOUD_ORDER)
  double ord_stat_npart = 0.0, ord_stat_nmb = 0.0;
  long long ord_stat_cycles = 0;
  int cloud_sort_cycle = -1;   // the cycle of the last sort in cell order (index = identity)
  void BuildLeafTraversal();
  // multi-rank refinable clouds: the gid of every block slot of the leaf traversal,
  // the halo lists and the exchanges (dust_halo.cpp)
  // the buffer of the density trigger (amr_rho_map = block), cells of a block's level: part of the
  // reach of the halo, so that the strips hold the buffer cells
  int halo_trigger_cells = 0;
  // the derefinement test of a block of level l >= 1 looks 2 amr_rho_buffer cells of its own
  // level out (= amr_rho_buffer cells of the parent's level), so the siblings together see the
  // region of the parent's refinement test (the default).  Hidden switch <dust>/
  // test_derefine_parent_buffer = false / diag: false the old reach (amr_rho_buffer cells of the block's level), diag the old flags
  // and a count of the derefinements the default test would keep.  0 old, 1 default, 2 diag.  The
  // halo of a refined block holds 2 amr_rho_buffer cells (halo_trigger_deref_cells, HaloReach)
  int trigger_parent_buffer = 1;
  int halo_trigger_deref_cells = 0;
  // profile: fenced wall-clock seconds and calls of the AMR and cloud-management
  // phases, summed over the run (rank 0's), printed as one DUST_AMR_PROFILE line at the end
  enum ProfPhase {kProfTrigger, kProfAmr, kProfRegridMesh, kProfRebuild, kProfRefineClouds, kProfSplit,
                  kProfEvent, kProfSchedR, kProfSchedG, kProfSort, kProfOrder,
                  kProfTrigDeposit, kProfTrigCopy, kProfTrigBlocks, kProfTrigLog,
                  kProfSplitR,
                  kProfN};   // kProfTrig*: parts of the trigger; kProfSplitR: R after a split
  double prof_time[kProfN] = {0.0};
  long long prof_count[kProfN] = {0};
  std::vector<int> leaf_slot_gid;
  DvceArray1D<int> leaf_slot_gid_d, leaf_slot_rank_d;   // gid and rank of every block slot
  DustHalo halo_;
  // work arrays of the density trigger kept between checks (allocating and freeing
  // device arrays in every check synchronizes the device); reallocated when a size changes
  DvceArray2D<Real> trig_f;
  DvceArray5D<Real> trig_f3;          // the 3-D leaf densities of the trigger
  // dust_trigger_log.txt gets the line of a check only when the mesh changes after
  // it (BeforeRegrid writes the pending line) and the first check of the run
  DvceArray1D<Real> trig_q, trig_area;
  DvceArray1D<int> trig_bad, trig_fine;
  DvceArray2D<int> trig_rect;
  void BuildHalo(const std::vector<int> &slot_gid);
  void CheckMultiRank();
  void MigrateClouds();
  void FrameToBlock(const Real tpos = -1.0);   // tpos: the time of the positions
  // the reach of the halo per block of this rank (finest cells): the level rule
  // (HaloReach), the widenings found by CheckHaloReach (kept until the mesh changes), and the
  // furthest a support may extend beyond each block
  int cloud_halo_coarser = -1;         // test: levels a cloud may be coarser than its block (-1: auto)
  // (always) the halo exchanges only the reachable cells of each block
  std::vector<std::int64_t> halo_need_, halo_reach_, halo_allow_;
  int halo_need_seq_ = -1;
  DvceArray1D<std::int64_t> halo_allow_d_;
  unsigned long long halo_widenings_ = 0;
  void HaloReach(const int lev, const std::int64_t need, std::int64_t &reach, std::int64_t &allow) const;
  bool CheckHaloReach(const char *when);
  long long SplitToLeaves();   // the initial split of a problem generator
  int RouteToOwnerBlocks(const char *when);   // after a regrid / restart
  int RouteOO3D();   // 3-D instant_switch: the particles to their new blocks / ranks
  // several ranks: seconds and calls of 0 MigrateClouds, 1 the migration after the
  // push, 2 the kernels these waited for (a fence before each); the halo exchanges keep their
  // own split (DustHalo::tsec)
  double mpi_time[4] = {0.0, 0.0, 0.0, 0.0};
  unsigned long long mpi_count[4] = {0, 0, 0, 0};
  void HaloForwardPack(DvceArray5D<Real> &gp, const int nc = 0);   // nc > 0: the first nc components
  void HaloReverseAdd(DvceArray5D<Real> &f, const int c0, const int nc);
  void HaloReverseMax(DvceArray5D<Real> &f, const int c0, const int nc);   // 3-D clouds: maximum
  void HaloForward5D(DvceArray5D<Real> &f, const int c0, const int nc);   // 3-D clouds
  void HaloForwardFlat(DvceArray2D<Real> &f, const int nc);
  void HaloReverseAddFlat(DvceArray2D<Real> &f, const int nc);
  void HaloForwardFlags(DvceArray1D<int> &f);
  void HaloReverseAddFlags(DvceArray1D<int> &f);
  void EnsureRootCloudMass();          // cloud_merge_mroot once (merge pass, resampling caps)

  // ...in "before_timeintegrator" list
  TaskStatus GammaSwitch(Driver *pdrive, int stage);
  // Must be public because NVCC extended host/device lambdas cannot be enclosed by a
  // private or protected member function.
  void RefreshStoppingTimeMaximum();  // validate IPTS; refresh taus_max when requested
  // ...in "before_stagen" list
  TaskStatus InitRecvDep(Driver *pdrive, int stage);
  // ...in "stagen" list
  TaskStatus FirstTwoImpRK(Driver *pdrive, int stage);     // stage 1 register copies
  TaskStatus ExplicitPush(Driver *pdrive, int stage);      // rotation kick + drift
  TaskStatus UpdateParticleGIDs(Driver *pdrive, int stage);
  TaskStatus CountParticleSends(Driver *pdrive, int stage);
  TaskStatus InitParticleRecv(Driver *pdrive, int stage);
  TaskStatus SendParticles(Driver *pdrive, int stage);
  TaskStatus RecvParticles(Driver *pdrive, int stage);
  TaskStatus AddDragHistoryGas(Driver *pdrive, int stage); // u0 += a_twid*dt*R_g
  TaskStatus DepositDrag(Driver *pdrive, int stage);       // scatter Q,P
  TaskStatus SendDepQP(Driver *pdrive, int stage);
  TaskStatus RecvDepQP(Driver *pdrive, int stage);
  TaskStatus GasImplicitSolve(Driver *pdrive, int stage);  // u* = (rho*u+P)/(rho+Q)
  TaskStatus SolveCoupledStage(Driver *pdrive, int stage);
  void ApplyCoupledOperator(DvceArray5D<Real> &field, DvceArray5D<Real> &result,
                            Real a_dt);
  void ApplyDefectCorrection(DvceArray5D<Real> &field, DvceArray5D<Real> &work,
                             Real a_dt);
  // Internal shared implementation.  This must remain public because it encloses NVCC
  // extended host/device lambdas; callers should use one of the explicit methods above.
  void ApplyCoupledOperatorImpl(DvceArray5D<Real> &field, DvceArray5D<Real> &result,
                                Real a_dt, bool correct_field);
  void CompleteCopyExchange(DvceArray5D<Real> &field);
  void CompleteAddExchange(DvceArray5D<Real> &field);
  // point particles (dc1 / dc2) in 3-D with a shearing box or physical x3 faces, and on a refined
  // mesh (instant_switch): the copy exchange of the operator is the stage's u* exchange
  // (ExchangeUstarBlocking: restriction, shear collection, prolongation, x3 values), the additive
  // one the remap of the deposits (3-D: DepRemapPlan, 2-D: the local leaf map)
  bool point_dc_general = false;
  Real dc_point_sh_ = 0.0;         // the stage's ImplicitShearShift (the point gather / deposit)
  void PointCopyExchange(DvceArray5D<Real> &field);
  void PointOperatorParticles(DvceArray5D<Real> &field, DvceArray5D<Real> &result, Real a_dt,
                              DvceArray2D<Real> *gath);
  // hidden test_drag_diagnostic_interval with dc1 / dc2: the residual of the coupled system after
  // k sweeps (work = A u*), or as the kick leaves it (work = its exchanged impulse deposit)
  bool PointDcDiagActive() const;
  void PointDcResidual(DvceArray5D<Real> &work, const bool kick, const int stage, const int k);
  // ... and the momentum of gas and dust (sum[0..2], sum[3]: of the magnitudes), with the impulse
  // deposit dmom that the gas has not taken yet if impulse = true
  void PointMomentum(const bool impulse, double sum[4]);
  // the center cells beyond the x2 faces of the blocks in a 3-D shearing box (dust_center.cpp)
  CenterStrips center_strips;
  void BuildCenterStrips();
  void CenterMessages(const bool forward, const int nvar);
  void CenterForward(DvceArray5D<Real> &res);
  void CenterBack(DvceArray5D<Real> &res);
  void CenterMassDiag(const DvceArray5D<Real> &res, const Real a_dt, const int stage);
  void GlobalDot(DvceArray5D<Real> &left, DvceArray5D<Real> &right, Real value[3]);
  void GlobalPreconditionedNorm(DvceArray5D<Real> &residual, Real value[3]);
  int StrictPCG(Real a_dt, bool residual_is_current);
  TaskStatus SendUstar(Driver *pdrive, int stage);
  TaskStatus RecvUstar(Driver *pdrive, int stage);
  TaskStatus SendUstarShr(Driver *pdrive, int stage);
  TaskStatus RecvUstarShr(Driver *pdrive, int stage);
  TaskStatus GatherKickPMBR(Driver *pdrive, int stage);    // gather+kick+record+scatter
  TaskStatus SendPMBR(Driver *pdrive, int stage);
  TaskStatus RecvPMBR(Driver *pdrive, int stage);
  TaskStatus ApplyPMBR(Driver *pdrive, int stage);         // u0 += dmom; dmom -> R_g
  TaskStatus NewTimeStep(Driver *pdrive, int stage);
  void FirstTimeStep(Driver *pdrive);
  // ...in "after_stagen" list
  TaskStatus ClearParticleSend(Driver *pdrive, int stage);
  TaskStatus ClearParticleRecv(Driver *pdrive, int stage);
  TaskStatus ClearDep(Driver *pdrive, int stage);

 private:
  DvceArray5D<Real> gravity_density_halo_, gravity_acceleration_halo_;
  // the exchanged force with the components innermost (nfld, nk, nj, ni, 4): one cache sector
  // per cell for the cloud gathers instead of three
  DvceArray5D<Real> gravity_force_pack_;
  DvceArray2D<Real> gravity_gather_rsnap_;   // x, y, z, mass at the last gather
  // the particle accelerations of the recording gathers (the kept field of <gravity>/test_kdk_reuse)
  // live in two persistent buffers used in turn (a selective regather reads the old values
  // while it writes the new ones): no device allocation and free (each a device
  // synchronization) whenever the cloud count of the rank changes.  Each new view is zeroed as
  // the allocation it replaces.
  DvceArray1D<Real> gravity_acc_store_[2];
  int gravity_acc_turn_ = 0;
  DvceArray2D<Real> GravityAccelerationStorage(int npart);
  DvceArray2D<int> gravity_gather_isnap_;    // level code, anchor (PGID)
  int gravity_gather_nsnap_ = -1;
  Real gravity_gather_time_ = 0;
  std::uint64_t gravity_halo_fills_ = 0, gravity_gather_fill_ = 0;
  const Real *gravity_gather_target_ = nullptr;
  std::shared_ptr<GravityPointTransfer> gravity_points_;
  // science output: its own ghost-deposit transfer (3-D points) and work arrays, so that an
  // output never touches the coupling's or gravity's exchange state
  std::shared_ptr<GravityPointTransfer> science_points_;
  DvceArray5D<Real> science_halo_[4], science_work_, science_phst_;
  DvceArray5D<Real> science_mass_;   // work array of the mass-only deposit (no realloc ping-pong)
  DvceArray5D<Real> science_species_;   // one species of DepositSpeciesScienceFields
  MeshBlockPack *pmy_pack;  // ptr to MeshBlockPack containing this DustGasDrag
};

// scheduled refinement request for tests (dust_amr.cpp); the schedule is read from <dust>
int SetupScheduledRefinement(ParameterInput *pin);
void ScheduledRefinement(MeshBlockPack *pmbp);
// dust-density refinement request (dust_amr.cpp)
void SetupDensityTrigger(ParameterInput *pin);
void DensityRefinement(MeshBlockPack *pmbp);
// particles and dust state in the native restart file (dust_restart.cpp)
std::size_t ParticleRestartHeadBytes();
bool ParticleRestartVersionKnown(const std::int32_t version);
std::uint64_t ParticleRestartSectionBytes(const char *head);
void PackParticleRestart(MeshBlockPack *pmbp, std::vector<char> &buf);
int ParticleRestartSections(const char *head);
void UnpackParticleRestart(MeshBlockPack *pmbp, const int nsec,
                           const std::function<void(int, std::vector<char>&)> &read);

// <problem>/cloud_root_random (read by the dust pgens): root parents placed over the whole box.
// Default true with refinable clouds (the production value), else false.
inline bool GetCloudRootRandom(ParameterInput *pin, const DustGasDrag *pd) {
  return pin->GetOrAddBoolean("problem", "cloud_root_random",
                              pd != nullptr && pd->UsesRefinableClouds());
}

} // namespace dust
#endif // DUST_DUST_HPP_
