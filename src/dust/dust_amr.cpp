//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dust_amr.cpp
//! \brief Dynamic mesh for the dust (the particles are kept as
//! they are, only the mesh changes).
//!
//! AthenaK regrids at the end of a cycle, after every stage, the time increment and the
//! outputs (Driver::Execute), so a regrid never falls between the predictor and the
//! corrector of the PC2 drag coupling.  The gas is restricted / prolongated and the
//! MeshBlocks are renumbered by MeshRefinement; nothing there knows about particles.
//! RebuildAfterRegrid() is what the dust module does right afterwards:
//!   - the maps from the virtual finest grid to the active leaves are rebuilt;
//!   - (the merge masks are evaluated on the actual leaves at their use: nothing
//!     cached to mark stale);
//!   - every particle's MeshBlock id (PGID) is set again from its position;
//!   - the particle time step is computed again with the new cell sizes;
//!   - the regrid is marked as an event (blocks created / deleted): the next cycle runs its
//!     split, then a merge pass if one is due or blocks were deleted, then one resampling
//!     (HandleRegridEvent in dust_cloud.cpp).
//! Tag, mass, position, velocity, cloud level and lobes of a particle are not touched: a
//! coarser mesh does not make a cloud wider, a finer mesh does not split it (that is the
//! split's decision at the next cycle, with the new maps).
//!
//! ScheduledRefinement() is a refinement request for tests: rectangles with a time window
//! in which their blocks are wanted at a given level.
//!
//! DensityRefinement() is the minimal dust-density request: at the
//! check (end of the cycle, after the outputs, before the regrid) the dust mass of the
//! particles at their new positions is deposited on the current leaves with the exact cloud
//! integrals (the transfer of the coupling and of the field outputs).  Like the AthenaK
//! refinement criteria, a block is judged on the maximum of
//! rho_d / mean over its own leaf cells, widened by amr_rho_buffer cells of its own level
//! (periodic; the cells of neighboring blocks, from the halo on several ranks).  A block whose value
//! reaches amr_rho_refine is flagged for
//! refinement, one that stays below amr_rho_derefine (< amr_rho_refine, hysteresis) for
//! derefinement.
//! The sibling, 2:1 and refinement_interval rules of MeshRefinement apply as usual.  Each
//! check decides the refinement flags.  The derefinement test of a block of level l >= 1 widens by
//! 2 amr_rho_buffer cells of its level (= amr_rho_buffer cells of the parent's level), so a group
//! of siblings derefines only when the region of the parent's refinement test fell below the
//! threshold (the default; with the reach of the refinement test, amr_rho_buffer
//! cells of the block's level, groups derefined at the first allowed check and refined again at
//! the next).  Hidden <dust>/test_derefine_parent_buffer = false restores that old reach; diag
//! keeps the old flags and counts what the default test would keep (ParentBufferDiag).
//!
//! The old instant_switch transfer (kept for comparison) also runs on the dynamic mesh, one
//! rank.  Point particles, TSC on the block that
//! holds them, ghost deposits added by volume to the leaves they overlap (the remap of
//! MeshBoundaryValuesDep, rebuilt after every regrid); after a regrid the block of every
//! particle is set from its position (BuildOwnerOverlapMesh, ResetPGIDOwnerOverlap).  The
//! density trigger uses that deposit (OwnerOverlapDeposit) with the same block values.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock.hpp"
#include "mesh/mesh_refinement.hpp"
#include "driver/driver.hpp"
#include "particles/particles.hpp"
#include "particles/particle_counts.hpp"
#include "hydro/hydro.hpp"
#include "shearing_box/shearing_box.hpp"
#include "dust.hpp"

namespace dust {

namespace {
// the refinement hook of the problem generator is a plain function pointer, so the
// schedule is kept here (set once from the input by SetupScheduledRefinement)
struct SchedPatch {
  Real t0, t1;                          // wanted for t0 <= t < t1
  Real x1min, x1max, x2min, x2max;      // blocks whose center lies inside
  Real x3min = -1.0e300, x3max = 1.0e300;   // 3-D: also in x3 (default: all)
  int level;                            // levels above the root
};
std::vector<SchedPatch> sched_;

// the dust-density request (SetupDensityTrigger)
struct DensityTrigger {
  Real rho_refine = 0.0, rho_derefine = 0.0;   // in units of the mean dust density (or code units)
  // <dust>/amr_rho_units = code (default), mean (the 2-D trigger:
  // rho_d over the box mean), or roche (thresholds in 9 Omega^2/(4 pi G)).
  // Roche thresholds are converted once to code density; the traversal is shared.
  bool code_units = false;
  int buffer = 0;                               // cells of the block's level
  // the thresholds grow by level_factor per level (amr_rho_level_factor): a
  // block of level l is refined at rho_refine f^l and derefined below rho_derefine f^(l - 1); 4 is
  // a fixed dust mass per cell (2-D, the old amr_rho_level_scaling = mass), 1 the same thresholds
  // on every level
  Real level_factor = 1.0;
  // <dust>/amr_rho_refine_levels = r0 r1 r2 ... sets the refinement
  // threshold of each level explicitly (level l refines at r_l); a block of level l >= 1 derefines
  // below (amr_rho_derefine / amr_rho_refine) r_(l-1).  Empty: amr_rho_refine level_factor^l
  std::vector<Real> refine_levels;
  Real RefineAt(int l) const {
    if (refine_levels.empty()) return rho_refine*std::pow(level_factor, l);
    return (l < static_cast<int>(refine_levels.size())) ? refine_levels[l] :
                                                           std::numeric_limits<Real>::max();
  }
  Real DerefineAt(int l) const {   // for a block of level l >= 1
    if (refine_levels.empty()) return rho_derefine*std::pow(level_factor, l - 1);
    return rho_derefine/rho_refine*refine_levels[std::max(0, l - 1)];
  }
  // the block values on the device (default) or on the host
  bool device = true;
};
DensityTrigger trig_;
// per-block audit of the trigger

// Order-independent 64-bit sum over the particles of a hash of every real column and of every
// integer column except PGID: equal before and after a regrid exactly when no particle was
// lost, duplicated or changed in any bit (up to hash collisions).
unsigned long long ParticleChecksum(particles::Particles *ppar) {
  static_assert(sizeof(Real) == sizeof(unsigned long long), "checksum assumes 64-bit Real");
  const int npart = ppar->nprtcl_thispack;
  if (npart == 0) return 0ULL;
  auto pr = ppar->prtcl_rdata;
  auto pi = ppar->prtcl_idata;
  const int nrdata = ppar->nrdata, nidata = ppar->nidata;
  unsigned long long sum = 0ULL;
  Kokkos::parallel_reduce("dust_amr_checksum", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
  KOKKOS_LAMBDA(const int p, unsigned long long &s) {
    union {Real r; unsigned long long u;} bits;
    unsigned long long h = 1469598103934665603ULL;          // FNV-1a over 64-bit words
    for (int q=0; q<nrdata; ++q) {
      bits.r = pr(q,p);
      h = (h ^ bits.u)*1099511628211ULL;
    }
    for (int q=0; q<nidata; ++q) {
      if (q == PGID) continue;
      // the high tag word only when it is not 0, so that the sum of a run with tags
      // below 2^32 is the one of the int32 tags before (any change of the word still shows)
      if (q == PTAGH && pi(q,p) == 0) continue;
      h = (h ^ static_cast<unsigned long long>(static_cast<unsigned int>(pi(q,p))))*1099511628211ULL;
    }
    s += h;
  }, Kokkos::Sum<unsigned long long>(sum));
  return sum;
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn dust::SetupScheduledRefinement
//! \brief Read <dust>/amr_sched_n and, for k = 1..n, amr_schedK_t0, _t1, _x1min, _x1max,
//! _x2min, _x2max, _level (default 1).  Returns the number of patches.

int SetupScheduledRefinement(ParameterInput *pin) {
  sched_.clear();
  const int n = pin->GetOrAddInteger("dust", "amr_sched_n", 0);
  for (int k=1; k<=n; ++k) {
    const std::string b = "amr_sched" + std::to_string(k) + "_";
    SchedPatch s;
    s.t0 = pin->GetReal("dust", b + "t0");
    s.t1 = pin->GetReal("dust", b + "t1");
    s.x1min = pin->GetReal("dust", b + "x1min");
    s.x1max = pin->GetReal("dust", b + "x1max");
    s.x2min = pin->GetReal("dust", b + "x2min");
    s.x2max = pin->GetReal("dust", b + "x2max");
    s.level = pin->GetOrAddInteger("dust", b + "level", 1);
    if (pin->DoesParameterExist("dust", b + "x3min")) s.x3min = pin->GetReal("dust", b + "x3min");
    if (pin->DoesParameterExist("dust", b + "x3max")) s.x3max = pin->GetReal("dust", b + "x3max");
    sched_.push_back(s);
  }
  return n;
}

//----------------------------------------------------------------------------------------
//! \fn dust::ScheduledRefinement
//! \brief Refinement request (<amr_criterionN>/method = user): a block is flagged for
//! refinement when a patch that is active at the current time and contains its center
//! wants a finer level, for derefinement when every such patch (or none) wants a coarser
//! one.  The request is a function of time and place only, so it is repeated every check
//! until the mesh has it; MeshRefinement applies its own 2:1 and sibling rules.

void ScheduledRefinement(MeshBlockPack *pmbp) {
  if (sched_.empty()) return;   // no request: the flags stay zero
  Mesh *pm = pmbp->pmesh;
  auto &refine_flag = pm->pmr->refine_flag;
  auto &indcs = pm->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  const int nmb = pmbp->nmb_thispack;
  const int mbs = pm->gids_eachrank[global_variable::my_rank];
  for (int m=0; m<nmb; ++m) {
    const auto &sz = size.h_view(m);
    const Real xc = sz.x1min + 0.5*indcs.nx1*sz.dx1;
    const Real yc = sz.x2min + 0.5*indcs.nx2*sz.dx2;
    const Real zc = sz.x3min + 0.5*indcs.nx3*sz.dx3;
    int want = 0;
    for (const auto &s : sched_) {
      if (pm->time >= s.t0 && pm->time < s.t1 && xc > s.x1min && xc < s.x1max &&
          yc > s.x2min && yc < s.x2max && zc > s.x3min && zc < s.x3max) {
        want = std::max(want, s.level);
      }
    }
    const int lev = pm->lloc_eachmb[m + mbs].level - pm->root_level;
    refine_flag.h_view(m + mbs) = (want > lev) ? 1 : ((want < lev) ? -1 : 0);
  }
  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();
}

//----------------------------------------------------------------------------------------
//! \fn dust::SetupDensityTrigger
//! \brief Read <dust>/amr_rho_refine, amr_rho_derefine (< amr_rho_refine) and
//! amr_rho_buffer (root cells, default 2) for DensityRefinement.

void SetupDensityTrigger(ParameterInput *pin) {
  auto fatal = [](const std::string &msg) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << msg << std::endl;
    std::exit(EXIT_FAILURE);
  };
  if (!sched_.empty()) fatal("<dust>/amr_density_trigger and amr_sched_n > 0 exclude each other");
  trig_.rho_refine = pin->GetReal("dust", "amr_rho_refine");
  trig_.rho_derefine = pin->GetReal("dust", "amr_rho_derefine");
  trig_.buffer = pin->GetOrAddInteger("dust", "amr_rho_buffer", 2);
  Real unit_scale = 1.0;   // roche: the thresholds (also amr_rho_refine_levels) in Roche densities
  {
    const std::string un = pin->GetOrAddString("dust", "amr_rho_units", "code");
    if (un != "mean" && un != "code" && un != "roche")
      fatal("<dust>/amr_rho_units must be mean, code or roche");
    trig_.code_units = (un != "mean");
    if (un == "roche") {
      if (!pin->DoesBlockExist("shearing_box") || !pin->DoesParameterExist("gravity","four_pi_G"))
        fatal("Roche-density refinement requires shearing_box and gravity/four_pi_G");
      const Real omega=pin->GetReal("shearing_box","omega0");
      const Real fourpig=pin->GetReal("gravity","four_pi_G");
      if (!std::isfinite(omega) || omega<=0 || !std::isfinite(fourpig) || fourpig<=0)
        fatal("Roche-density refinement requires finite positive Omega and four_pi_G");
      const Real roche=9*omega*omega/fourpig;
      if (!std::isfinite(roche) || roche<=0) fatal("nonfinite Roche density");
      unit_scale = roche;
      trig_.rho_refine*=roche;
      trig_.rho_derefine*=roche;
      if (!std::isfinite(trig_.rho_refine) || !std::isfinite(trig_.rho_derefine))
        fatal("Roche-scaled refinement thresholds overflow code density");
      if (global_variable::my_rank==0)
        std::cout<<"# DUST_ROCHE_REFINEMENT rho_roche="<<roche
                 <<" reference_four_pi_G="<<fourpig<<" omega="<<omega
                 <<"; level_factor=1 tags every above-threshold clump to user max level\n";
    }
  }
  {
    // the thresholds grow by amr_rho_level_factor per level (1:
    // the same on every level; 4: a fixed dust mass per cell in 2-D; 2 follows the growth of the
    // peak density with resolution in a 2048^2 test)
    trig_.level_factor = pin->GetOrAddReal("dust", "amr_rho_level_factor", 1.0);
    if (!(trig_.level_factor >= 1.0)) fatal("<dust>/amr_rho_level_factor must be >= 1");
    if (pin->DoesParameterExist("dust", "amr_rho_refine_levels")) {
      const std::string lv = pin->GetString("dust", "amr_rho_refine_levels");
      if (!ParseRealList(lv, trig_.refine_levels)) {
        fatal("<dust>/amr_rho_refine_levels = '" + lv + "' must be a list of numbers");
      }
      // in the units of amr_rho_refine (amr_rho_units = roche: scaled as it is)
      for (auto &x : trig_.refine_levels) {
        x *= unit_scale;
        if (!std::isfinite(x)) fatal("Roche-scaled amr_rho_refine_levels overflow code density");
      }
      const int nl = pin->GetOrAddInteger("mesh_refinement", "num_levels", 1) - 1;
      if (static_cast<int>(trig_.refine_levels.size()) < nl) {
        fatal("<dust>/amr_rho_refine_levels needs one threshold per refinement level (num_levels - 1)");
      }
      for (std::size_t i=0; i<trig_.refine_levels.size(); ++i) {
        if (!(trig_.refine_levels[i] > 0.0) || (i > 0 && !(trig_.refine_levels[i] > trig_.refine_levels[i-1]))) {
          fatal("<dust>/amr_rho_refine_levels must be positive and increasing");
        }
      }
      if (std::fabs(trig_.refine_levels[0] - trig_.rho_refine) > 1.0e-12*trig_.rho_refine) {
        fatal("<dust>/amr_rho_refine_levels must start with amr_rho_refine");
      }
    }
  }
  // (hidden test_amr_rho_device = false: the host path of the trigger, 2-D)
  trig_.device = TestKeyBool(pin, "dust", "test_amr_rho_device", true);
  // (the shear-periodic x1 faces follow the 2:1 rule of all other neighbors: the mesh
  // refinement's MeshRefinement::ShearFaceLevelLimit, always on)
  if (!(trig_.rho_derefine >= 0.0 && trig_.rho_derefine < trig_.rho_refine) || trig_.buffer < 0) {
    fatal("amr_density_trigger needs 0 <= amr_rho_derefine < amr_rho_refine and amr_rho_buffer >= 0");
  }
  // several ranks: the buffer is part of the reach of the halo (DustGasDrag::HaloReach), so the
  // strips hold the buffer cells; BlockValue checks that the received cells cover it
  if (global_variable::my_rank == 0) {
    std::cout << "# dust density trigger: refine at "
              << (trig_.code_units ? "rho_d (code units)" : "rho_d/mean") << " >= " << trig_.rho_refine
              << ", derefine below " << trig_.rho_derefine << ", buffer " << trig_.buffer
              << " cells of the block's level, each block on its own leaf cells";
    // the growth factor applies only without a per-level list (amr_rho_refine_levels, next line)
    if (trig_.refine_levels.empty()) std::cout << "; thresholds x" << trig_.level_factor << " per level";
    std::cout << std::endl;
    if (!trig_.refine_levels.empty()) {
      std::cout << "# dust density trigger: per-level thresholds (amr_rho_refine_levels)";
      for (std::size_t i=0; i<trig_.refine_levels.size(); ++i)
        std::cout << " L" << i << "->L" << i + 1 << " " << trig_.refine_levels[i];
      std::cout << "; derefine at " << trig_.rho_derefine/trig_.rho_refine << " of the level below" << std::endl;
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn dust::ParentBufferDiag
//! \brief test_derefine_parent_buffer = diag, at every check of the density trigger: code[m]
//! of a block of this rank is 0 unless the old test flags it for derefinement, then 1 if the
//! test over 2 amr_rho_buffer cells keeps it, else 2; q2[m] is its value over 2 amr_rho_buffer
//! cells.  Rank 0 prints one line: the flagged blocks, those past refinement_interval, those kept;
//! the groups of siblings (8 in 3-D, 4 in 2-D) all flagged and past refinement_interval (what the
//! default derefines, unless the 2:1 or shear-face rules keep them), those the test over 2
//! amr_rho_buffer cells keeps (one sibling kept), and of these the ones whose parent would refine
//! again at its next check (the largest q2 of the siblings, on their current leaves, >= the
//! parent's refinement threshold): the flip-flops; per level of the siblings.  Then the follow-up
//! (totals / of these kept by the test over 2 amr_rho_buffer cells): derefined_now = groups of the
//! previous check whose parent is a leaf now (derefined by that regrid), derefined = their sum since
//! the start, refined_again = derefined parents found refined again at a later check (within 1000
//! cycles), mean_lag = cycles from the derefining regrid to that check (not kept / kept).

namespace {
void ParentBufferDiag(Mesh *pm, const int pmode, const std::vector<int> &code,
                      const std::vector<Real> &q2) {
  const int nmb = static_cast<int>(code.size());
  const int mbs = pm->gids_eachrank[global_variable::my_rank];
  const int ntot = pm->nmb_total;
  std::vector<int> gc(ntot, 0);
  std::vector<Real> gq(ntot, 0.0);
  for (int m=0; m<nmb; ++m) {gc[m + mbs] = code[m]; gq[m + mbs] = q2[m];}
#if MPI_PARALLEL_ENABLED
  if (global_variable::nranks > 1) {
    MPI_Allreduce(MPI_IN_PLACE, gc.data(), ntot, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, gq.data(), ntot, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  }
#endif
  if (global_variable::my_rank != 0) return;
  const int nleaf = pm->three_d ? 8 : (pm->two_d ? 4 : 2);
  const MeshRefinement *pmr = pm->pmr;
  struct Sib {int lev; std::int32_t x, y, z; int g;};
  std::vector<Sib> v;
  int nflag = 0, nelig = 0, nkeep = 0;
  for (int g=0; g<ntot; ++g) {
    if (gc[g] == 0) continue;
    ++nflag;
    const LogicalLocation &ll = pm->lloc_eachmb[g];
    if (pmr->ncyc_since_ref(g) < pmr->refinement_interval) continue;
    ++nelig;
    if (gc[g] == 1) ++nkeep;
    v.push_back({ll.level, ll.lx1 >> 1, ll.lx2 >> 1, ll.lx3 >> 1, g});
  }
  std::sort(v.begin(), v.end(), [](const Sib &a, const Sib &b) {
    if (a.lev != b.lev) return a.lev < b.lev;
    if (a.z != b.z) return a.z < b.z;
    if (a.y != b.y) return a.y < b.y;
    return a.x < b.x;
  });
  const int nl = pm->max_level - pm->root_level + 1;
  std::vector<std::array<int, 3>> bylev(nl, {0, 0, 0});   // groups, kept, kept and refined again
  std::array<int, 3> tot = {0, 0, 0};
  // the follow-up of the groups of the previous check (rank 0, kept across calls): a group whose
  // parent is a leaf now was derefined by the regrid of that check; a derefined parent that is
  // an inner node of the tree at a later check was refined again (within 'watch' cycles).  Counted
  // separately for the groups the test over 2 amr_rho_buffer cells keeps and the others.
  using Key = std::array<long long, 4>;   // level, lx1, lx2, lx3 of a parent
  struct Rec {Key k; bool kept; long long cyc;};
  static std::vector<Rec> prev, watch;
  static long long ndr[2] = {0, 0}, nag[2] = {0, 0}, lagsum[2] = {0, 0};   // [not kept, kept]
  std::set<Key> leaf, inner;
  for (int g=0; g<ntot; ++g) {
    const LogicalLocation &ll = pm->lloc_eachmb[g];
    leaf.insert({ll.level, ll.lx1, ll.lx2, ll.lx3});
    for (int lv=ll.level - 1, sh=1; lv >= pm->root_level; --lv, ++sh) {
      inner.insert({lv, ll.lx1 >> sh, ll.lx2 >> sh, ll.lx3 >> sh});
    }
  }
  int ndr_now[2] = {0, 0};
  {
    // (cyc: the cycle of the check whose regrid derefined the group; lag = cycles from that regrid
    // to the check that finds the parent refined again)
    std::vector<Rec> keep;
    for (const Rec &r : watch) {
      if (inner.count(r.k)) {++nag[r.kept]; lagsum[r.kept] += pm->ncycle - r.cyc; continue;}
      if (leaf.count(r.k) && pm->ncycle - r.cyc <= 1000) keep.push_back(r);
    }
    for (const Rec &r : prev) {
      if (leaf.count(r.k)) {++ndr[r.kept]; ++ndr_now[r.kept]; keep.push_back(r);}
    }
    watch.swap(keep);
  }
  prev.clear();
  for (std::size_t a=0; a<v.size(); ) {
    std::size_t b = a;
    while (b < v.size() && v[b].lev == v[a].lev && v[b].x == v[a].x && v[b].y == v[a].y &&
           v[b].z == v[a].z) ++b;
    if (static_cast<int>(b - a) == nleaf) {
      const int l = v[a].lev - pm->root_level;
      bool kept = false;
      Real qm = 0.0;
      for (std::size_t c=a; c<b; ++c) {
        kept = kept || (gc[v[c].g] == 1);
        qm = std::max(qm, gq[v[c].g]);
      }
      const bool again = kept && qm >= trig_.RefineAt(l - 1);
      prev.push_back({{v[a].lev - 1, v[a].x, v[a].y, v[a].z}, kept, pm->ncycle});
      ++bylev[l][0]; ++tot[0];
      if (kept) {++bylev[l][1]; ++tot[1];}
      if (again) {++bylev[l][2]; ++tot[2];}
    }
    a = b;
  }
  std::ostringstream tt;
  tt << std::setprecision(10) << pm->time;
  std::cout << "# dust trigger diag cycle=" << pm->ncycle << " time=" << tt.str() << " mode="
            << (pmode == 1 ? "on" : "diag") << " flagged=" << nflag << " eligible=" << nelig
            << " kept_blocks=" << nkeep << " groups=" << tot[0] << " kept_groups=" << tot[1]
            << " rerefine_groups=" << tot[2] << " levels=";
  bool any = false;
  for (int l=1; l<nl; ++l) {
    if (bylev[l][0] == 0) continue;
    std::cout << (any ? "," : "") << "L" << l << ":" << bylev[l][0] << "/" << bylev[l][1] << "/"
              << bylev[l][2];
    any = true;
  }
  std::cout << (any ? "" : "-") << " derefined_now=" << ndr_now[0] + ndr_now[1] << "/" << ndr_now[1]
            << " derefined=" << ndr[0] + ndr[1] << "/" << ndr[1] << " refined_again=" << nag[0] + nag[1]
            << "/" << nag[1] << " mean_lag=" << (nag[0] ? lagsum[0]/nag[0] : 0) << "/"
            << (nag[1] ? lagsum[1]/nag[1] : 0) << std::endl;
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn dust::DensityRefinementT
//! \brief The density trigger of the refinable clouds on either traversal (the 2-D
//! part of DensityRefinement and DensityRefinement3D written once): the reach of the halo, the
//! dust density on the actual leaves, the clouds' total mass, the per-block value (the largest
//! rho_d/mean over the leaf cells that overlap the block widened by amr_rho_buffer cells of its
//! level: the slots with leaf fields, every periodic image; the widened box must be covered; a
//! second value over 2 amr_rho_buffer cells for the derefinement test, test_derefine_parent_buffer)
//! and the per-block decision.  The deposit and the block values stay in each dimension's own code
//! and layout (TriggerDeposit2D / 3D, TriggerBlocks2D / 3D): 2-D the flat leaf field trig_f, the
//! instant_switch deposit, the host or device block values and the profile of its sub-phases;
//! 3-D the 5-D field trig_f3, the sheared x1 images and the cut at physical x3 faces.  Several
//! ranks: the halo slots, each with the cells it receives.

namespace {

// (2-D, <dust>/amr_profile) the fenced sub-phases of the trigger: no fence and no time unless on
struct TrigLaps {
  using PClock = std::chrono::steady_clock;
  DustGasDrag *pd;
  bool on;
  PClock::time_point t;
  TrigLaps(DustGasDrag *p, const bool enable) : pd(p), on(enable && ProfOn()) {
    if (on) Kokkos::fence();
    t = PClock::now();
  }
  void operator()(const int k) {
    if (!on) return;
    Kokkos::fence();
    const auto now = PClock::now();
    pd->prof_time[k] += std::chrono::duration<double>(now - t).count();
    ++pd->prof_count[k];
    t = now;
  }
};

// 3-D: the dust density on the leaves into trig_f3 (component 0); with a buffer the owners' sums
// on the halo slots
void TriggerDeposit3D(MeshBlockPack *pmbp) {
  DustGasDrag *pd = pmbp->pdust;
  if (pd->cloud_split_max_level < 0 || pd->trigger_leaf_kernel) {
    // (the trigger reads the density alone; with cloud_split_max_level, by default, every cloud
    // with its own kernel too)
    pd->DepositCloudDensity3D(pd->trig_f3, -1, true);
  } else {
    // cloud_split_max_level = L and amr_rho_kernel_above_split_max_level = split_max_level: the
    // clouds above L with the kernel of their mass level L
    pd->DepositTriggerDensityCapped3D(pd->trig_f3);
  }
  if (trig_.buffer > 0) pd->HaloForward5D(pd->trig_f3, 0, 1);
}

// 2-D: the dust density on the current leaves into trig_f (flat leaf index), from the particles at
// their new positions; several ranks: the leaves of the halo blocks too, added back to their
// owners, and with a buffer the owners' sums on the halo slots.  oo: the old instant_switch
// transfer's own deposit (one rank)
void TriggerDeposit2D(MeshBlockPack *pmbp, const bool oo) {
  DustGasDrag *pdust = pmbp->pdust;
  auto &ind = pmbp->pmesh->mb_indcs;
  const int nmb = pmbp->nmb_thispack;
  const int ncells1 = ind.nx1 + 2*ind.ng, ncells2 = ind.nx2 + 2*ind.ng;
  particles::Particles *ppar = pmbp->ppart;
  const int npart = ppar->nprtcl_thispack;
  auto pr = ppar->prtcl_rdata;
  auto pi = ppar->prtcl_idata;
  auto lt = pdust->leaf_traversal;   // the actual leaves
  {
    const int nf = std::max(1, lt.nfld*ncells2*ncells1);
    if (pdust->trig_f.extent_int(1) != nf) {
      pdust->trig_f = DvceArray2D<Real>("amr_rho", 1, nf);   // zero on allocation
    } else {
      Kokkos::deep_copy(pdust->trig_f, 0.0);
    }
  }
  auto f = pdust->trig_f;
  if (oo) {   // one rank, no halo (nfld = nmb): the leaf densities in the same flat layout
    pdust->OwnerOverlapDeposit(pdust->oo_rho, false);
    auto rho = pdust->oo_rho;
    const int ks = ind.ks;
    par_for("amr_rho_oo_copy", DevExeSpace(), 0, nmb*ncells2*ncells1 - 1, KOKKOS_LAMBDA(const int k) {
      const int m = k/(ncells2*ncells1), r = k % (ncells2*ncells1);
      f(0,k) = rho(m,0,ks,r/ncells1,r % ncells1);
    });
    return;
  }
  // (with cloud_split_max_level, by default, every cloud with its own kernel too;
  // written once, CloudFieldDepositT, zero weights skipped as before)
  if (pdust->cloud_split_max_level < 0 || pdust->trigger_leaf_kernel) {
    CloudFieldDepositT<LeafTraversal, true>("amr_rho_deposit", lt, pr, pi, npart, -1, false, 1, f,
                                            CloudCodeSame());
  } else {
    // <dust>/cloud_split_max_level = L and amr_rho_kernel_above_split_max_level = split_max_level
    // (the former default): a plain cloud above L is deposited with the kernel of its mass level L
    // (TriggerCloudCode), so the refinement does not follow the sampling noise of the switched
    // kernels (the dynamics keep the switched kernel)
    CloudFieldDepositT<LeafTraversal, true>("amr_rho_deposit_cap", lt, pr, pi, npart, -1, false, 1,
                                            f, CloudCodeCapped{pdust->cloud_split_max_level});
  }
  pdust->HaloReverseAddFlat(f, 1);
  // map = block: the buffer cells of a block may lie on a halo block; the owners' sums there
  // (the strips hold every cell within the reach of the local blocks, at least 3 cells of the
  // root level and 6 of any finer level, checked below)
  if (trig_.buffer > 0) pdust->HaloForwardFlat(f, 1);
}

// 3-D: the block values q (amr_rho_buffer cells) and q2 (2 amr_rho_buffer cells, npass = 2, blocks
// above the root; else 0) on the device, the covered volumes checked block by block
void TriggerBlocks3D(MeshBlockPack *pmbp, const Real mtot, const int npass, std::vector<Real> &qv,
                     std::vector<Real> &q2v) {
  Mesh *pm = pmbp->pmesh;
  DustGasDrag *pd = pmbp->pdust;
  auto f = pd->trig_f3;
  const auto &ms = pm->mesh_size;
  const Real lx = ms.x1max - ms.x1min, ly = ms.x2max - ms.x2min, lz = ms.x3max - ms.x3min;
  const Real vbox = lx*ly*lz;
  const Real mean = trig_.code_units ? 1.0 : mtot/vbox;   // (amr_rho_units)
  const auto &ind = pm->mb_indcs;
  const int nmb = pmbp->nmb_thispack, mbs = pm->gids_eachrank[global_variable::my_rank];
  const int is = ind.is, js = ind.js, ks = ind.ks, nx1 = ind.nx1, nx2 = ind.nx2, nx3 = ind.nx3;
  auto mbsz = pmbp->pmb->mb_size;
  DvceArray1D<Real> qd("amr_rho3d_q", std::max(1, nmb)), ad("amr_rho3d_vol", std::max(1, nmb));
  DvceArray1D<int> bd("amr_rho3d_bad", std::max(1, nmb));
  const int bb = trig_.buffer;
  // the slots with leaf fields (this rank's blocks and the halo blocks; one rank: the blocks) and
  // the box of cells each holds (a halo slot: what it receives, its strip or the whole block)
  const auto lt3 = pd->leaf_traversal3d;
  const int nslot = lt3.nfld;
  DvceArray2D<int> srect("amr_rho3d_rect", std::max(1, nslot), 6);
  {
    auto rh = Kokkos::create_mirror_view(srect);
    for (int b=0; b<nslot; ++b) {
      const std::array<int, 6> full = {0, nx1, 0, nx2, 0, nx3};
      const auto &c = (b < nmb) ? full : pd->halo_.rect[b - nmb];
      for (int q=0; q<6; ++q) rh(b, q) = c[q];
    }
    Kokkos::deep_copy(srect, rh);
  }
  // a second pass with 2 bb cells (default and diag; not with test_derefine_parent_buffer = false),
  // the region of the derefinement test (bb cells of the parent's level: the siblings together see
  // the parent's region)
  DvceArray1D<Real> q2d, a2d;
  DvceArray1D<int> b2d;
  if (npass > 1) {
    q2d = DvceArray1D<Real>("amr_rho3d_q2", std::max(1, nmb));
    a2d = DvceArray1D<Real>("amr_rho3d_vol2", std::max(1, nmb));
    b2d = DvceArray1D<int>("amr_rho3d_bad2", std::max(1, nmb));
  }
  for (int pass=0; pass<npass; ++pass) {
  const int bw = (pass == 0) ? bb : 2*bb;
  auto qo = (pass == 0) ? qd : q2d, ao = (pass == 0) ? ad : a2d;
  auto bo = (pass == 0) ? bd : b2d;
  Kokkos::parallel_for("amr_rho3d_blocks",
  Kokkos::MDRangePolicy<DevExeSpace, Kokkos::Rank<2>>({0, 0}, {nmb, nslot}),
  KOKKOS_LAMBDA(const int m, const int s) {
    const auto &bm = mbsz.d_view(m);
    const Real ex0 = bm.x1min - bw*bm.dx1, ex1 = bm.x1max + bw*bm.dx1;
    const Real ey0 = bm.x2min - bw*bm.dx2, ey1 = bm.x2max + bw*bm.dx2;
    // (physical x3 faces: the buffer stops at the face)
    const Real ez0 = lt3.x3per ? bm.x3min - bw*bm.dx3 : Kokkos::fmax(bm.x3min - bw*bm.dx3, lt3.x3min);
    const Real ez1 = lt3.x3per ? bm.x3max + bw*bm.dx3 : Kokkos::fmin(bm.x3max + bw*bm.dx3, lt3.x3max);
    const Real tol = 1.0e-9*Kokkos::fmin(bm.dx1, Kokkos::fmin(bm.dx2, bm.dx3));
    // the received box of slot s
    const Real sdx1 = lt3.box(s,3), sdx2 = lt3.box(s,4), sdx3 = lt3.box(s,5);
    const Real sx0 = lt3.box(s,0) + srect(s,0)*sdx1, sx1 = lt3.box(s,0) + srect(s,1)*sdx1;
    const Real sy0 = lt3.box(s,1) + srect(s,2)*sdx2, sy1 = lt3.box(s,1) + srect(s,3)*sdx2;
    const Real sz0 = lt3.box(s,2) + srect(s,4)*sdx3, sz1 = lt3.box(s,2) + srect(s,5)*sdx3;
    Real q = 0.0, vol = 0.0;
    int nbad = 0;
    const int oym = lt3.shear ? 2 : 1;   // (sheared images of x1: two more in x2)
    const int ozm = lt3.x3per ? 1 : 0;   // (physical x3 faces: no image in x3)
    for (int oz=-ozm; oz<=ozm; ++oz) {
      for (int oy=-oym; oy<=oym; ++oy) {
        for (int ox=-1; ox<=1; ++ox) {
          // (shear-periodic x1: an image shifted in x1 moves by -ox ysh in x2)
          const Real ysx = lt3.shear ? -ox*lt3.ysh : 0.0;
          const Real a0 = sx0 + ox*lx, a1 = sx1 + ox*lx;
          const Real c0 = sy0 + oy*ly + ysx, c1 = sy1 + oy*ly + ysx;
          const Real e0 = sz0 + oz*lz, e1 = sz1 + oz*lz;
          if (a1 <= ex0 + tol || a0 >= ex1 - tol || c1 <= ey0 + tol || c0 >= ey1 - tol ||
              e1 <= ez0 + tol || e0 >= ez1 - tol) continue;
          vol += (Kokkos::fmin(a1, ex1) - Kokkos::fmax(a0, ex0))*
                 (Kokkos::fmin(c1, ey1) - Kokkos::fmax(c0, ey0))*
                 (Kokkos::fmin(e1, ez1) - Kokkos::fmax(e0, ez0));
          // the cells of slot s (indices from its left face) in the widened box
          const Real b0 = lt3.box(s,0) + ox*lx, d0 = lt3.box(s,1) + oy*ly + ysx;
          const Real f0 = lt3.box(s,2) + oz*lz;
          const int i0 = Kokkos::max(srect(s,0),
                                     static_cast<int>(Kokkos::floor((ex0 - b0)/sdx1 + 1.0e-9)));
          const int i1 = Kokkos::min(srect(s,1),
                                     static_cast<int>(Kokkos::ceil((ex1 - b0)/sdx1 - 1.0e-9)));
          const int j0 = Kokkos::max(srect(s,2),
                                     static_cast<int>(Kokkos::floor((ey0 - d0)/sdx2 + 1.0e-9)));
          const int j1 = Kokkos::min(srect(s,3),
                                     static_cast<int>(Kokkos::ceil((ey1 - d0)/sdx2 - 1.0e-9)));
          const int k0 = Kokkos::max(srect(s,4),
                                     static_cast<int>(Kokkos::floor((ez0 - f0)/sdx3 + 1.0e-9)));
          const int k1 = Kokkos::min(srect(s,5),
                                     static_cast<int>(Kokkos::ceil((ez1 - f0)/sdx3 - 1.0e-9)));
          for (int k=k0; k<k1; ++k) {
            for (int j=j0; j<j1; ++j) {
              for (int i=i0; i<i1; ++i) {
                const Real v = f(s,0,ks+k,js+j,is+i);
                if (!Kokkos::isfinite(v)) {++nbad; continue;}
                q = Kokkos::fmax(q, v/mean);
              }
            }
          }
        }
      }
    }
    if (vol > 0.0) Kokkos::atomic_add(&ao(m), vol);
    if (q > 0.0) Kokkos::atomic_max(&qo(m), q);
    if (nbad > 0) Kokkos::atomic_add(&bo(m), nbad);
  });
  }
  auto qh = Kokkos::create_mirror_view_and_copy(HostMemSpace(), qd);
  auto ah = Kokkos::create_mirror_view_and_copy(HostMemSpace(), ad);
  auto bh = Kokkos::create_mirror_view_and_copy(HostMemSpace(), bd);
  decltype(Kokkos::create_mirror_view(DvceArray1D<Real>())) q2h, a2h;
  decltype(Kokkos::create_mirror_view(DvceArray1D<int>())) b2h;
  if (npass > 1) {
    q2h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), q2d);
    a2h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), a2d);
    b2h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), b2d);
  }
  // the largest value and the share of the dust mass and volume on finer blocks
  Real qmax = 0.0, mfine = 0.0, vfine = 0.0;
  {
    DvceArray1D<int> fine_d("amr_rho3d_fine", std::max(1, nmb));
    auto fine_h = Kokkos::create_mirror_view(fine_d);
    for (int m=0; m<nmb; ++m) fine_h(m) = (pm->lloc_eachmb[m + mbs].level > pm->root_level) ? 1 : 0;
    Kokkos::deep_copy(fine_d, fine_h);
    Real qm = 0.0, mf = 0.0;
    const int ncell = nmb*nx3*nx2*nx1;
    Kokkos::parallel_reduce("amr_rho3d_qmax", Kokkos::RangePolicy<>(DevExeSpace(), 0, ncell),
    KOKKOS_LAMBDA(const int c, Real &qq, Real &mm) {
      const int i = c % nx1, j = (c/nx1) % nx2, k = (c/(nx1*nx2)) % nx3, m = c/(nx1*nx2*nx3);
      const Real v = f(m,0,ks+k,js+j,is+i);
      qq = Kokkos::fmax(qq, v/mean);
      if (fine_d(m)) mm += v*mbsz.d_view(m).dx1*mbsz.d_view(m).dx2*mbsz.d_view(m).dx3;
    }, Kokkos::Max<Real>(qm), mf);
    qmax = qm; mfine = mf;
  }
  for (int m=0; m<nmb; ++m) {
    const auto &sz = mbsz.h_view(m);
    if (pm->lloc_eachmb[m + mbs].level > pm->root_level) vfine += nx1*sz.dx1*nx2*sz.dx2*nx3*sz.dx3;
  }
#if MPI_PARALLEL_ENABLED
  if (global_variable::nranks > 1) {   // the totals over all ranks
    MPI_Allreduce(MPI_IN_PLACE, &qmax, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
    Real fv[2] = {mfine, vfine};
    MPI_Allreduce(MPI_IN_PLACE, fv, 2, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    mfine = fv[0]; vfine = fv[1];
  }
#endif
  for (int m=0; m<nmb; ++m) {
    const auto &sz = mbsz.h_view(m);
    Real wz = (nx3 + 2*bb)*sz.dx3;   // (cut at physical x3 faces)
    if (!pd->leaf_traversal3d.x3per) {
      const Real lo = std::max(sz.x3min - bb*sz.dx3, pm->mesh_size.x3min);
      const Real hi = std::min(sz.x3max + bb*sz.dx3, pm->mesh_size.x3max);
      wz = hi - lo;
    }
    const Real want = (nx1 + 2*bb)*sz.dx1*(nx2 + 2*bb)*sz.dx2*wz;
    if (std::fabs(ah(m) - want) > 1.0e-9*want || bh(m) > 0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "3-D density trigger: the buffer of block " << m + mbs << " is not covered "
                << "(volume " << ah(m) << " of " << want << ", " << bh(m) << " non-finite cells)"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    qv[m] = qh(m);
    q2v[m] = 0.0;
    // the derefinement test over 2 bb cells (not for root blocks: they never derefine, and on
    // several ranks their halo holds only bb cells)
    if (npass > 1 && pm->lloc_eachmb[m + mbs].level > pm->root_level) {
      Real wz2 = (nx3 + 4*bb)*sz.dx3;
      if (!pd->leaf_traversal3d.x3per) {
        const Real lo = std::max(sz.x3min - 2*bb*sz.dx3, pm->mesh_size.x3min);
        const Real hi = std::min(sz.x3max + 2*bb*sz.dx3, pm->mesh_size.x3max);
        wz2 = hi - lo;
      }
      const Real want2 = (nx1 + 4*bb)*sz.dx1*(nx2 + 4*bb)*sz.dx2*wz2;
      if (std::fabs(a2h(m) - want2) > 1.0e-9*want2 || b2h(m) > 0) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                  << "3-D density trigger: the derefinement region (2 amr_rho_buffer cells) of "
                  << "block " << m + mbs << " is not covered (volume " << a2h(m) << " of " << want2
                  << ", " << b2h(m) << " non-finite cells)" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      q2v[m] = q2h(m);
    }
  }
}

// 2-D: the block values q (amr_rho_buffer cells) and q2 (2 amr_rho_buffer cells, npass = 2, blocks
// above the root; else 0), on the device (default) or on the host (test_amr_rho_device = false, and
// with instant_switch), the covered areas checked block by block
void TriggerBlocks2D(MeshBlockPack *pmbp, const Real mtot, const int npass, TrigLaps &lap,
                     std::vector<Real> &qv, std::vector<Real> &q2v) {
  Mesh *pm = pmbp->pmesh;
  DustGasDrag *pdust = pmbp->pdust;
  auto &ind = pm->mb_indcs;
  const int nmb = pmbp->nmb_thispack, mbs = pm->gids_eachrank[global_variable::my_rank];
  const int is = ind.is, js = ind.js, nx1 = ind.nx1, nx2 = ind.nx2;
  const int ncells1 = nx1 + 2*ind.ng, ncells2 = nx2 + 2*ind.ng;
  auto &mbsize = pmbp->pmb->mb_size;
  auto lt = pdust->leaf_traversal;
  auto f = pdust->trig_f;
  // on the device the field stays there (the host copy only for the host path and
  // the comparison)
  const bool dev_blocks = trig_.device;
  const bool host_f = !dev_blocks;
  decltype(Kokkos::create_mirror_view_and_copy(HostMemSpace(), f)) fhf;
  if (host_f) fhf = Kokkos::create_mirror_view_and_copy(HostMemSpace(), f);
  lap(DustGasDrag::kProfTrigCopy);
  auto fh = [&](const int m, const int j, const int i) {return fhf(0, (m*ncells2 + j)*ncells1 + i);};
  const int nr1 = pm->mesh_indcs.nx1, nr2 = pm->mesh_indcs.nx2;
  const Real x0 = pm->mesh_size.x1min, y0 = pm->mesh_size.x2min;
  const Real hx = (pm->mesh_size.x1max - x0)/nr1, hy = (pm->mesh_size.x2max - y0)/nr2;
  const Real mean = trig_.code_units ? 1.0   // (amr_rho_units)
                  : mtot/((pm->mesh_size.x1max - x0)*(pm->mesh_size.x2max - y0));
  Real qmax = 0.0, mfine = 0.0, vfine = 0.0;
  if (!host_f && nmb > 0) {   // the largest value and the mass on finer blocks, on the device
    if (pdust->trig_fine.extent_int(0) != nmb) pdust->trig_fine = DvceArray1D<int>("amr_rho_fine", nmb);
    auto fine_d = pdust->trig_fine;
    auto fine_h = Kokkos::create_mirror_view(fine_d);
    for (int m=0; m<nmb; ++m) fine_h(m) = (pm->lloc_eachmb[m + mbs].level > pm->root_level) ? 1 : 0;
    Kokkos::deep_copy(fine_d, fine_h);
    auto mbsz = mbsize;
    Real qm = 0.0, mf = 0.0;
    Kokkos::parallel_reduce("amr_rho_qmax", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nx2*nx1),
    KOKKOS_LAMBDA(const int k, Real &qq, Real &mm) {
      const int m = k/(nx1*nx2), r = k % (nx1*nx2), j = r/nx1, i = r % nx1;
      const Real v = f(0, (m*ncells2 + js + j)*ncells1 + is + i);
      qq = Kokkos::fmax(qq, v/mean);
      if (fine_d(m)) mm += v*mbsz.d_view(m).dx1*mbsz.d_view(m).dx2;
    }, Kokkos::Max<Real>(qm), mf);
    qmax = std::max(0.0, qm); mfine = mf;
  }
  for (int m=0; m<nmb; ++m) {
    const auto &sz = mbsize.h_view(m);
    const bool fine = pm->lloc_eachmb[m + mbs].level > pm->root_level;
    if (!host_f) {
      if (fine) vfine += nx1*sz.dx1*nx2*sz.dx2;
      continue;
    }
    for (int j=0; j<nx2; ++j) {
      for (int i=0; i<nx1; ++i) {
        const Real q = fh(m, js+j, is+i)/mean;
        const int ri = std::min(nr1-1, static_cast<int>((sz.x1min + (i + 0.5)*sz.dx1 - x0)/hx));
        const int rj = std::min(nr2-1, static_cast<int>((sz.x2min + (j + 0.5)*sz.dx2 - y0)/hy));
        qmax = std::max(qmax, q);
        if (fine) mfine += fh(m, js+j, is+i)*sz.dx1*sz.dx2;
      }
    }
    if (fine) vfine += nx1*sz.dx1*nx2*sz.dx2;
  }
#if MPI_PARALLEL_ENABLED
  // the totals over all ranks
  if (global_variable::nranks > 1) {
    MPI_Allreduce(MPI_IN_PLACE, &qmax, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
    Real fv[2] = {mfine, vfine};
    MPI_Allreduce(MPI_IN_PLACE, fv, 2, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    mfine = fv[0]; vfine = fv[1];
  }
#endif
  // the maximum of rho_d / mean over the leaf cells (local and halo slots) that
  // overlap the block widened by the buffer, periodic images included; the widened box must be
  // covered by those slots (a buffer cell outside the halo would make the result depend on the
  // ranks)
  const Real lx = pm->mesh_size.x1max - x0, ly = pm->mesh_size.x2max - y0;
  const int nslot = lt.nfld;   // local and halo slots: the deposit f covers these
  decltype(Kokkos::create_mirror_view_and_copy(HostMemSpace(), lt.box)) boxh;
  if (host_f) boxh = Kokkos::create_mirror_view_and_copy(HostMemSpace(), lt.box);
  // a halo slot holds only the cells it receives (its strip, or the whole block)
  auto SlotRect = [&](const int s, int r[4]) {
    r[0] = 0; r[1] = nx1; r[2] = 0; r[3] = nx2;
    if (s >= nmb) {
      const auto &rc = pdust->halo_.rect[s - nmb];
      r[0] = rc[0]; r[1] = rc[1]; r[2] = rc[2]; r[3] = rc[3];
    }
  };
  // the slots binned by the root cells their received cells touch (generous ranges,
  // wrapped), so that a block looks only at the slots near its widened box instead of all of
  // them (blocks x slots x 9 images was most of the trigger's time); every slot that overlaps the
  // widened box through some periodic image is in one of the bins the box touches
  std::vector<int> bptr, bslot, stamp, cand;
  auto RootRange = [&](const Real a, const Real c, const Real org, const Real h, const int n,
                       int &k0, int &k1) {   // root cells [k0, k1] touched by [a, c], unwrapped
    k0 = static_cast<int>(std::floor((a - org)/h - 1.0e-9));
    k1 = static_cast<int>(std::ceil((c - org)/h + 1.0e-9)) - 1;
    if (k1 - k0 >= n) k1 = k0 + n - 1;   // wider than the domain: every cell once
  };
  if (host_f) {
    std::vector<int> cnt(nr1*nr2 + 1, 0);
    for (int pass=0; pass<2; ++pass) {
      if (pass == 1) {
        bptr.assign(nr1*nr2 + 1, 0);
        for (int c=0; c<nr1*nr2; ++c) bptr[c + 1] = bptr[c] + cnt[c];
        bslot.assign(bptr[nr1*nr2], 0);
        std::fill(cnt.begin(), cnt.end(), 0);
      }
      for (int s=0; s<nslot; ++s) {
        int r[4]; SlotRect(s, r);
        if (r[1] <= r[0] || r[3] <= r[2]) continue;
        int i0, i1, j0, j1;
        RootRange(boxh(s,0) + r[0]*boxh(s,2), boxh(s,0) + r[1]*boxh(s,2), x0, hx, nr1, i0, i1);
        RootRange(boxh(s,1) + r[2]*boxh(s,3), boxh(s,1) + r[3]*boxh(s,3), y0, hy, nr2, j0, j1);
        for (int j=j0; j<=j1; ++j) {
          for (int i=i0; i<=i1; ++i) {
            const int c = ((j % nr2 + nr2) % nr2)*nr1 + (i % nr1 + nr1) % nr1;
            if (pass == 1) bslot[bptr[c] + cnt[c]] = s;
            ++cnt[c];
          }
        }
      }
    }
    stamp.assign(nslot, -1);
  }
  // (bw: the buffer in cells, trig_.buffer, or 2 trig_.buffer for the derefinement test; scall
  // numbers the calls, so a block may be measured twice)
  int scall = -1;
  auto BlockValue = [&](const int m, const Real bx0, const Real bx1, const Real by0, const Real by1,
                        const Real bdx, const Real bdy, const int bw) {
    const Real ex0 = bx0 - bw*bdx, ex1 = bx1 + bw*bdx;
    const Real ey0 = by0 - bw*bdy, ey1 = by1 + bw*bdy;
    const Real tol = 1.0e-9*std::min(bdx, bdy);
    Real q = 0.0, area = 0.0;
    int nbad = 0;
    ++scall;
    // the candidate slots: those binned in the root cells the widened box touches, each once
    cand.clear();
    {
      int i0, i1, j0, j1;
      RootRange(ex0, ex1, x0, hx, nr1, i0, i1);
      RootRange(ey0, ey1, y0, hy, nr2, j0, j1);
      for (int j=j0; j<=j1; ++j) {
        for (int i=i0; i<=i1; ++i) {
          const int c = ((j % nr2 + nr2) % nr2)*nr1 + (i % nr1 + nr1) % nr1;
          for (int e=bptr[c]; e<bptr[c + 1]; ++e) {
            const int s = bslot[e];
            if (stamp[s] != scall) {stamp[s] = scall; cand.push_back(s);}
          }
        }
      }
    }
    for (const int s : cand) {
      const Real sdx = boxh(s,2), sdy = boxh(s,3);
      int rr[4]; SlotRect(s, rr);
      const int r0 = rr[0], r1 = rr[1], r2 = rr[2], r3 = rr[3];
      for (int oy=-1; oy<=1; ++oy) {
        for (int ox=-1; ox<=1; ++ox) {
          const Real b0 = boxh(s,0) + ox*lx, d0 = boxh(s,1) + oy*ly;
          const Real a0 = b0 + r0*sdx, a1 = b0 + r1*sdx;   // the received cells
          const Real c0 = d0 + r2*sdy, c1 = d0 + r3*sdy;
          if (a1 <= ex0 + tol || a0 >= ex1 - tol || c1 <= ey0 + tol || c0 >= ey1 - tol) continue;
          area += (std::min(a1, ex1) - std::max(a0, ex0))*(std::min(c1, ey1) - std::max(c0, ey0));
          const int i0 = std::max(r0, static_cast<int>(std::floor((ex0 - b0)/sdx + 1.0e-9)));
          const int i1 = std::min(r1, static_cast<int>(std::ceil((ex1 - b0)/sdx - 1.0e-9)));
          const int j0 = std::max(r2, static_cast<int>(std::floor((ey0 - d0)/sdy + 1.0e-9)));
          const int j1 = std::min(r3, static_cast<int>(std::ceil((ey1 - d0)/sdy - 1.0e-9)));
          for (int j=j0; j<j1; ++j) {
            for (int i=i0; i<i1; ++i) {
              const Real v = fh(s, js+j, is+i);
              if (!std::isfinite(v)) {++nbad; continue;}   // std::max would drop a NaN
              q = std::max(q, v/mean);
            }
          }
        }
      }
    }
    const Real want = (ex1 - ex0)*(ey1 - ey0);
    if (std::fabs(area - want) > 1.0e-9*want || nbad > 0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "density trigger: the buffer of block " << m + mbs << " (" << bw
                << " cells) is not covered by the local and halo blocks (covered area "
                << area << " of " << want << ", " << nbad << " non-finite cells)" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    return q;
  };
  // the block values on the device: one thread per (block, slot) pair, the same
  // tests and cells as BlockValue; per block the largest value (atomic max), the covered area and
  // the non-finite cells, then only these three numbers per block go to the host
  decltype(Kokkos::create_mirror_view(DvceArray1D<Real>())) qd_h, ad_h;
  decltype(Kokkos::create_mirror_view(DvceArray1D<int>())) bd_h;
  decltype(Kokkos::create_mirror_view(DvceArray1D<Real>())) q2d_h, a2d_h;
  decltype(Kokkos::create_mirror_view(DvceArray1D<int>())) b2d_h;
  if (dev_blocks) {
    const int nh = nslot - nmb;
    if (pdust->trig_rect.extent_int(0) != std::max(1, nh)) {
      pdust->trig_rect = DvceArray2D<int>("amr_rho_rect", std::max(1, nh), 4);
    }
    auto rect_d = pdust->trig_rect;
    auto rect_h = Kokkos::create_mirror_view(rect_d);
    for (int h=0; h<nh; ++h) {
      for (int c=0; c<4; ++c) rect_h(h, c) = pdust->halo_.rect[h][c];
    }
    Kokkos::deep_copy(rect_d, rect_h);
    if (pdust->trig_q.extent_int(0) != std::max(1, nmb)) {
      pdust->trig_q = DvceArray1D<Real>("amr_rho_q", std::max(1, nmb));
      pdust->trig_area = DvceArray1D<Real>("amr_rho_area", std::max(1, nmb));
      pdust->trig_bad = DvceArray1D<int>("amr_rho_bad", std::max(1, nmb));
    } else {
      Kokkos::deep_copy(pdust->trig_q, 0.0);
      Kokkos::deep_copy(pdust->trig_area, 0.0);
      Kokkos::deep_copy(pdust->trig_bad, 0);
    }
    DvceArray1D<Real> q2v, a2v;
    DvceArray1D<int> b2v;
    if (npass > 1) {
      q2v = DvceArray1D<Real>("amr_rho_q2", std::max(1, nmb));
      a2v = DvceArray1D<Real>("amr_rho_area2", std::max(1, nmb));
      b2v = DvceArray1D<int>("amr_rho_bad2", std::max(1, nmb));
    }
    for (int pass=0; pass<npass; ++pass) {
    auto qd = (pass == 0) ? pdust->trig_q : q2v, ad = (pass == 0) ? pdust->trig_area : a2v;
    auto bd = (pass == 0) ? pdust->trig_bad : b2v;
    auto box = lt.box;
    auto mbsz = mbsize;
    const int bb = (pass == 0) ? trig_.buffer : 2*trig_.buffer;
    // (block, slot) as a 2-D range: nmb*nslot overflows an int on large meshes
    Kokkos::parallel_for("amr_rho_blocks",
    Kokkos::MDRangePolicy<DevExeSpace, Kokkos::Rank<2>>({0, 0}, {nmb, nslot}),
    KOKKOS_LAMBDA(const int m, const int s) {
      const Real bdx = mbsz.d_view(m).dx1, bdy = mbsz.d_view(m).dx2;
      const Real ex0 = mbsz.d_view(m).x1min - bb*bdx, ex1 = mbsz.d_view(m).x1max + bb*bdx;
      const Real ey0 = mbsz.d_view(m).x2min - bb*bdy, ey1 = mbsz.d_view(m).x2max + bb*bdy;
      const Real tol = 1.0e-9*Kokkos::fmin(bdx, bdy);
      const Real sdx = box(s,2), sdy = box(s,3);
      int r0 = 0, r1 = nx1, r2 = 0, r3 = nx2;   // a halo slot: the cells it receives
      if (s >= nmb) {r0 = rect_d(s-nmb,0); r1 = rect_d(s-nmb,1); r2 = rect_d(s-nmb,2); r3 = rect_d(s-nmb,3);}
      Real q = 0.0, area = 0.0;
      int nbad = 0;
      for (int oy=-1; oy<=1; ++oy) {
        for (int ox=-1; ox<=1; ++ox) {
          const Real b0 = box(s,0) + ox*lx, d0 = box(s,1) + oy*ly;
          const Real a0 = b0 + r0*sdx, a1 = b0 + r1*sdx;
          const Real c0 = d0 + r2*sdy, c1 = d0 + r3*sdy;
          if (a1 <= ex0 + tol || a0 >= ex1 - tol || c1 <= ey0 + tol || c0 >= ey1 - tol) continue;
          area += (Kokkos::fmin(a1, ex1) - Kokkos::fmax(a0, ex0))*
                  (Kokkos::fmin(c1, ey1) - Kokkos::fmax(c0, ey0));
          const int i0 = Kokkos::max(r0, static_cast<int>(Kokkos::floor((ex0 - b0)/sdx + 1.0e-9)));
          const int i1 = Kokkos::min(r1, static_cast<int>(Kokkos::ceil((ex1 - b0)/sdx - 1.0e-9)));
          const int j0 = Kokkos::max(r2, static_cast<int>(Kokkos::floor((ey0 - d0)/sdy + 1.0e-9)));
          const int j1 = Kokkos::min(r3, static_cast<int>(Kokkos::ceil((ey1 - d0)/sdy - 1.0e-9)));
          for (int j=j0; j<j1; ++j) {
            for (int i=i0; i<i1; ++i) {
              const Real v = f(0, (s*ncells2 + js + j)*ncells1 + is + i);
              if (!Kokkos::isfinite(v)) {++nbad; continue;}
              q = Kokkos::fmax(q, v/mean);
            }
          }
        }
      }
      if (area > 0.0) Kokkos::atomic_add(&ad(m), area);
      if (q > 0.0) Kokkos::atomic_max(&qd(m), q);
      if (nbad > 0) Kokkos::atomic_add(&bd(m), nbad);
    });
    if (pass == 0) {
      qd_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), qd);
      ad_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), ad);
      bd_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), bd);
    } else {
      q2d_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), qd);
      a2d_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), ad);
      b2d_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), bd);
    }
    }
  }
  for (int m=0; m<nmb; ++m) {
    const auto &sz = mbsize.h_view(m);
    Real q = 0.0, q2 = 0.0;
    // the value over 2 trig_.buffer cells (not for root blocks: they never derefine, and on several
    // ranks their halo holds only trig_.buffer cells)
    if (npass > 1 && pm->lloc_eachmb[m + mbs].level > pm->root_level) {
      if (dev_blocks) {
        const int b2 = 2*trig_.buffer;
        const Real ex0 = sz.x1min - b2*sz.dx1, ex1 = sz.x1max + b2*sz.dx1;
        const Real ey0 = sz.x2min - b2*sz.dx2, ey1 = sz.x2max + b2*sz.dx2;
        const Real want = (ex1 - ex0)*(ey1 - ey0);
        if (std::fabs(a2d_h(m) - want) > 1.0e-9*want || b2d_h(m) > 0) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                    << "density trigger: the derefinement region (2 amr_rho_buffer cells) of "
                    << "block " << m + mbs << " (" << b2 << " cells) is not covered by the local "
                    << "and halo blocks (covered area " << a2d_h(m) << " of " << want << ", "
                    << b2d_h(m) << " non-finite cells)" << std::endl;
          std::exit(EXIT_FAILURE);
        }
        q2 = q2d_h(m);
      } else {
        q2 = BlockValue(m, sz.x1min, sz.x1max, sz.x2min, sz.x2max, sz.dx1, sz.dx2, 2*trig_.buffer);
      }
    }
    if (dev_blocks) {
      const Real ex0 = sz.x1min - trig_.buffer*sz.dx1, ex1 = sz.x1max + trig_.buffer*sz.dx1;
      const Real ey0 = sz.x2min - trig_.buffer*sz.dx2, ey1 = sz.x2max + trig_.buffer*sz.dx2;
      const Real want = (ex1 - ex0)*(ey1 - ey0);   // as in BlockValue
      if (std::fabs(ad_h(m) - want) > 1.0e-9*want || bd_h(m) > 0) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                  << "density trigger: the buffer of block " << m + mbs << " (" << trig_.buffer
                  << " cells) is not covered by the local and halo blocks (covered area "
                  << ad_h(m) << " of " << want << ", " << bd_h(m) << " non-finite cells)" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      q = qd_h(m);
    } else {
      q = BlockValue(m, sz.x1min, sz.x1max, sz.x2min, sz.x2max, sz.dx1, sz.dx2, trig_.buffer);
    }
    qv[m] = q;
    q2v[m] = q2;
  }
}

}  // namespace

template <class LTT>
void DensityRefinementT(MeshBlockPack *pmbp, const bool oo) {
  constexpr bool k3 = (LeafApi<LTT>::kDim == 3);
  Mesh *pm = pmbp->pmesh;
  DustGasDrag *pd = pmbp->pdust;
  // several ranks: the deposit traverses the supports, so the reach of the halo is checked first,
  // before the leaf traversal is copied: after the push (particles moved and may have changed
  // owner) and after a restart whose pending mesh check runs before any cycle
  pd->CheckHaloReach("density trigger");
  // (2-D, amr_profile: the fenced sub-phases, the deposit with the halo sums and totals, the copy
  // to the host, the per-block decisions on the host)
  TrigLaps lap(pd, !k3);
  if constexpr (k3) {
    TriggerDeposit3D(pmbp);
  } else {
    TriggerDeposit2D(pmbp, oo);
  }
  particles::Particles *ppar = pmbp->ppart;
  const int npart = ppar->nprtcl_thispack;
  auto pr = ppar->prtcl_rdata;
  auto pi = ppar->prtcl_idata;
  Real mtot = 0.0;
  int nlev[3] = {0, 0, 0};   // clouds at the root level, finer plain, lobed
  Kokkos::parallel_reduce(k3 ? "amr_rho3d_totals" : "amr_rho_totals",
                          Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
  KOKKOS_LAMBDA(const int p, Real &m, int &n0, int &n1, int &nl) {
    m += pr(IPM,p);
    const int code = pi(PLEV,p);
    if (code > 15) ++nl; else if ((code & 15) == 0) ++n0; else ++n1;
  }, mtot, nlev[0], nlev[1], nlev[2]);
#if MPI_PARALLEL_ENABLED
  if (global_variable::nranks > 1) {
    // (nlev, the clouds of this rank by level, is not summed: nothing reads it since the
    // trigger log was removed, and an int sum over the ranks could overflow)
    MPI_Allreduce(MPI_IN_PLACE, &mtot, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  }
#endif
  lap(DustGasDrag::kProfTrigDeposit);
  // a second pass with 2 amr_rho_buffer cells (default and diag; not with
  // test_derefine_parent_buffer = false), the region of the derefinement test (amr_rho_buffer
  // cells of the parent's level: the siblings together see the parent's region)
  const int pmode = pd->trigger_parent_buffer;
  const int npass = (pmode > 0 && trig_.buffer > 0) ? 2 : 1;
  const int nmb = pmbp->nmb_thispack, mbs = pm->gids_eachrank[global_variable::my_rank];
  std::vector<Real> qv(nmb, 0.0), q2v(nmb, 0.0);
  if constexpr (k3) {
    TriggerBlocks3D(pmbp, mtot, npass, qv, q2v);
  } else {
    TriggerBlocks2D(pmbp, mtot, npass, lap, qv, q2v);
  }
  // the decision of every block: refine at RefineAt(l) (below the finest level), derefine below
  // DerefineAt(l), l the block's level above the root; with the second pass a block flagged for
  // derefinement whose value over 2 amr_rho_buffer cells reaches DerefineAt(l) is kept (default)
  std::vector<int> dcode(npass > 1 ? nmb : 0, 0);   // 1 kept by the second pass, 2 derefined
  std::vector<Real> dq2(npass > 1 ? nmb : 0, 0.0);
  auto &refine_flag = pm->pmr->refine_flag;
  for (int m=0; m<nmb; ++m) {
    const int lev = pm->lloc_eachmb[m + mbs].level;
    const int l = lev - pm->root_level;
    const Real q = qv[m];
    int flag = 0;
    if (q >= trig_.RefineAt(l) && lev < pm->max_level) flag = 1;
    else if (lev > pm->root_level && q < trig_.DerefineAt(l)) flag = -1;
    if (npass > 1) {
      dq2[m] = q2v[m];
      if (flag < 0) {
        dcode[m] = (q2v[m] < trig_.DerefineAt(l)) ? 2 : 1;
        if (dcode[m] == 1 && pmode == 1) flag = 0;   // default: kept
      }
    }
    refine_flag.h_view(m + mbs) = flag;
  }
  if (npass > 1 && pmode == 2) ParentBufferDiag(pm, pmode, dcode, dq2);
  lap(DustGasDrag::kProfTrigBlocks);
  // (3-D: the levels across the shear-periodic x1 faces, MeshRefinement::ShearFaceLevelLimit after
  // all criteria)
  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();
  lap(DustGasDrag::kProfTrigLog);
}


//----------------------------------------------------------------------------------------
//! \fn dust::DensityRefinement
//! \brief Refinement request from the deposited dust density (see the file header).

//----------------------------------------------------------------------------------------
//! \fn dust::DensityRefinement3DPoint
//! \brief The dust-density request in 3-D (point particles, instant_switch or a
//! uniform root): the particle mass of every block on its own cells (NGP), the largest rho_d /
//! mean of the block (mean over the whole mesh) against amr_rho_refine / amr_rho_derefine, times
//! amr_rho_level_factor^level as in 2-D.  No buffer: the 2:1 rule and the shear-face columns of
//! the mesh refinement do the rest.

void DensityRefinement3DPoint(MeshBlockPack *pmbp) {
  Mesh *pm = pmbp->pmesh;
  particles::Particles *ppar = pmbp->ppart;
  auto &refine_flag = pm->pmr->refine_flag;
  auto &ind = pm->mb_indcs;
  const int nmb = pmbp->nmb_thispack, mbs = pm->gids_eachrank[global_variable::my_rank];
  const int nx1 = ind.nx1, nx2 = ind.nx2, nx3 = ind.nx3;
  const int npart = ppar->nprtcl_thispack, gids = pmbp->gids;
  auto pr = ppar->prtcl_rdata;
  auto pi = ppar->prtcl_idata;
  auto &mbsize = pmbp->pmb->mb_size;
  DvceArray4D<Real> rho("amr_rho3d", std::max(1, nmb), nx3, nx2, nx1);
  Real mtot = 0.0;
  if (npart > 0) {
    Kokkos::parallel_reduce("amr_rho3d_dep", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
    KOKKOS_LAMBDA(const int p, Real &ms) {
      const int m = pi(PGID,p) - gids;
      const auto &sz = mbsize.d_view(m);
      int i = static_cast<int>(Kokkos::floor((pr(IPX,p) - sz.x1min)/sz.dx1));
      int j = static_cast<int>(Kokkos::floor((pr(IPY,p) - sz.x2min)/sz.dx2));
      int k = static_cast<int>(Kokkos::floor((pr(IPZ,p) - sz.x3min)/sz.dx3));
      i = Kokkos::min(nx1 - 1, Kokkos::max(0, i));
      j = Kokkos::min(nx2 - 1, Kokkos::max(0, j));
      k = Kokkos::min(nx3 - 1, Kokkos::max(0, k));
      Kokkos::atomic_add(&rho(m,k,j,i), pr(IPM,p)/(sz.dx1*sz.dx2*sz.dx3));
      ms += pr(IPM,p);
    }, Kokkos::Sum<Real>(mtot));
  }
  DvceArray1D<Real> bmax("amr_rho3d_bmax", std::max(1, nmb));
  const int ncell = nx1*nx2*nx3;
  Kokkos::parallel_for("amr_rho3d_max", Kokkos::TeamPolicy<>(DevExeSpace(), std::max(1, nmb),
                                                            Kokkos::AUTO),
  KOKKOS_LAMBDA(const TeamMember_t &tm) {
    const int m = tm.league_rank();
    if (m >= nmb) return;
    Real mx = 0.0;
    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, ncell), [&](const int c, Real &q) {
      const int k = c/(nx2*nx1), r = c - k*nx2*nx1, j = r/nx1, i = r - j*nx1;
      q = Kokkos::fmax(q, rho(m,k,j,i));
    }, Kokkos::Max<Real>(mx));
    Kokkos::single(Kokkos::PerTeam(tm), [&]() {bmax(m) = mx;});
  });
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &mtot, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  const auto &ms = pm->mesh_size;
  const Real mean = trig_.code_units ? 1.0   // (amr_rho_units)
                  : mtot/((ms.x1max - ms.x1min)*(ms.x2max - ms.x2min)*(ms.x3max - ms.x3min));
  auto bh = Kokkos::create_mirror_view_and_copy(HostMemSpace(), bmax);
  int nflag[2] = {0, 0};   // (counts, for a log)
  for (int m=0; m<nmb; ++m) {
    const int l = pm->lloc_eachmb[m + mbs].level - pm->root_level;
    const Real q = (mean > 0.0) ? bh(m)/mean : 0.0;
    const Real thr_r = trig_.RefineAt(l);
    const Real thr_d = (l > 0) ? trig_.DerefineAt(l) : 0.0;
    int flag = 0;
    if (q >= thr_r) flag = 1;
    else if (l > 0 && q < thr_d) flag = -1;
    refine_flag.h_view(m + mbs) = flag;
    if (flag > 0) ++nflag[0];
    if (flag < 0) ++nflag[1];
  }
  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();
  (void) nflag;
}

void DensityRefinement(MeshBlockPack *pmbp) {
  Mesh *pm = pmbp->pmesh;
  DustGasDrag *pdust = pmbp->pdust;
  // 3-D point particles; 3-D refinable clouds below
  if (pm->three_d && !(pdust != nullptr && pdust->Clouds3D())) {
    DensityRefinement3DPoint(pmbp);
    return;
  }
  double dummy_t = 0.0; long long dummy_c = 0;   // profile timer
  ProfTimer prof_timer(pdust ? pdust->prof_time[DustGasDrag::kProfTrigger] : dummy_t,
                       pdust ? pdust->prof_count[DustGasDrag::kProfTrigger] : dummy_c);
  // the old instant_switch transfer has its own deposit (TSC on the owner blocks, the
  // ghost parts added to the leaves they overlap); the block values below are the same
  const bool oo = (pdust != nullptr) &&
                  pdust->smr_transfer_mode == DustSMRTransfer::instant_switch;
  // 3-D refinable clouds have their own (exact leaf deposit, halo on several ranks)
  if (pdust != nullptr && pdust->Clouds3D()) {
    DensityRefinementT<LeafTraversal3D>(pmbp, false);
    return;
  }
  if (pdust == nullptr || !(pdust->UsesRefinableClouds() || oo) || pm->three_d) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "amr_density_trigger needs 2-D refinable-cloud or instant_switch dust" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // 2-D refinable clouds (and the old instant_switch transfer): written once with 3-D
  DensityRefinementT<LeafTraversal>(pmbp, oo);
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::ResumeAmrAfterRestart
//! \brief Called by Driver::Initialize of a restarted run before the
//! first time step.  Restores the cooldown age of every block and, when the file was written
//! among the outputs of a cycle, carries out the mesh check that followed those outputs in
//! the run that wrote it.  A file without the record (older code) keeps the old behavior:
//! ages start at zero and no check is repeated.  First, on any mesh, the MeshBlock id of
//! every refinable cloud is set from its position (files written by older versions can name
//! a wrong block; the composite weights never read it).

void DustGasDrag::ResumeAmrAfterRestart(Driver *pdrive, ParameterInput *pin) {
  Mesh *pm = pmy_pack->pmesh;
  if (smr_transfer_mode == DustSMRTransfer::refinable_cloud) ResetPGIDFromPositions("restart");
  if (!pm->adaptive || pm->pmr == nullptr) return;
  if (!amr_restart_state_found) {
    if (global_variable::my_rank == 0) {
      std::cout << "# dust AMR restart: the file has no amr_state record: cooldown ages "
                << "start at zero, the mesh check of the restart cycle is not repeated" << std::endl;
    }
    return;
  }
  if (static_cast<int>(amr_restart_ages.size()) != pm->nmb_total) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "amr_state of the restart file has " << amr_restart_ages.size()
              << " blocks, the mesh " << pm->nmb_total << std::endl;
    std::exit(EXIT_FAILURE);
  }
  for (int m=0; m<pm->nmb_total; ++m) pm->pmr->ncyc_since_ref(m) = amr_restart_ages[m];
  if (global_variable::my_rank == 0) {
    std::cout << "# dust AMR restart: cooldown ages of " << pm->nmb_total
              << " blocks restored; pending mesh check of cycle " << pm->ncycle << ": "
              << (amr_restart_pending ? "done now" : "none") << std::endl;
  }
  if (amr_restart_pending) pm->pmr->AdaptiveMeshRefinement(pdrive, pin);
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::ResetPGIDFromPositions
//! \brief The MeshBlock id of every particle from the leaf that holds
//! its position (refinable clouds: the leaf maps).  Returns how many ids changed and prints
//! it; stops if a position has no owning block of this pack.

int DustGasDrag::ResetPGIDFromPositions(const char *when) {
  if (global_variable::nranks > 1) return RouteToOwnerBlocks(when);   // several ranks
  Real dw = 0.0;
  double ms = 0.0;
  const int n = cloud_dim == 3 ? ResetBlocksT(leaf_traversal3d, when, false, dw, ms)
                         : ResetBlocksT(leaf_traversal, when, false, dw, ms);
  if (global_variable::my_rank == 0) {
    std::cout << "# dust: MeshBlock ids set from the positions at the " << when << ": "
              << n << " of " << pmy_pack->ppart->nprtcl_thispack << " changed" << std::endl;
  }
  return n;
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::WrapParticles
//! \brief Every particle position (with its RK register) into the domain: 2-D the periodic x1, x2
//! (CloudGeometry::WrapParticle), 3-D WrapParticles3D (shear-periodic x1, periodic or
//! physical x3).

void DustGasDrag::WrapParticles() {
  if (cloud_dim == 3) {WrapParticles3D(); return;}
  const int npart = pmy_pack->ppart->nprtcl_thispack;
  if (npart == 0) return;
  auto pr = pmy_pack->ppart->prtcl_rdata;
  const auto &ms = pmy_pack->pmesh->mesh_size;
  const Real x1a = ms.x1min, x1b = ms.x1max, x2a = ms.x2min, x2b = ms.x2max;
  Kokkos::parallel_for("dust_wrap2d", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
  KOKKOS_LAMBDA(const int p) {
    CloudGeometry::WrapParticle(pr, p, x1a, x1b, x2a, x2b);
  });
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::ResetBlocksT
//! \brief One rank: the positions into the domain, then PGID of every particle from the leaf that
//! holds its position (the old id only as the search anchor).  check (after a regrid): every cloud's
//! weights lie on blocks with leaf fields and sum to one; dwmax is the largest |sum - 1|, msum the
//! particle mass.  A particle without a block of this pack, or a failed check, stops the run
//! (with the first offenders listed).  Returns the ids that changed.  The 2-D path before
//! (ResetPGIDFromPositions, the 2-D branch of RebuildAfterRegrid) and ResetBlocks3D, written once
//! (same per-particle operations, no change in results).

template <class LTT>
int DustGasDrag::ResetBlocksT(const LTT &lt, const char *when, const bool check, Real &dwmax,
                              double &msum) {
  using A = LeafApi<LTT>;
  particles::Particles *ppar = pmy_pack->ppart;
  const int npart = ppar->nprtcl_thispack;
  dwmax = 0.0; msum = 0.0;
  if (npart == 0) return 0;
  WrapParticles();
  auto pr = ppar->prtcl_rdata;
  auto pi = ppar->prtcl_idata;
  const int nmb = pmy_pack->nmb_thispack, gids = pmy_pack->gids;
  int nchanged = 0, nbad = 0;
  Kokkos::parallel_reduce(A::kDim == 3 ? "dust_reset_blocks3d" : "dust_reset_blocks2d",
                          Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
  KOKKOS_LAMBDA(const int p, int &changed, int &bad, Real &dw, double &ms) {
    Real x[3];
    A::Load(pr, p, x);
    const int leaf = A::Owner(lt, x, lt.Anchor(pi(PGID,p)));   // the old id: a guess
    const int owner = (leaf < 0) ? -1 : A::Slot(lt, leaf);
    if (owner < 0 || owner >= nmb) {++bad; return;}
    if (pi(PGID,p) != gids + owner) {pi(PGID,p) = gids + owner; ++changed;}
    ms += static_cast<double>(pr(IPM,p));
    if (!check) return;
    int out = 0;
    const Real sw = A::WeightSum(lt, x, pi(PLEV,p), owner, [&](const int t, const Real) {
      if (t < 0 || A::Slot(lt, t) >= lt.nfld) ++out;
    });
    dw = Kokkos::fmax(dw, Kokkos::fabs(sw - 1.0));
    bad += out;
  }, Kokkos::Sum<int>(nchanged), Kokkos::Sum<int>(nbad), Kokkos::Max<Real>(dwmax),
     Kokkos::Sum<double>(msum));
  if (nbad > 0 || dwmax > 1.0e-10) {
    // the first particles without an owning block or with a weight outside the blocks
    DvceArray2D<Real> ex("dust_reset_bad", 8, 7);
    DvceArray1D<int> nex("dust_reset_nbad", 1);
    Kokkos::parallel_for("dust_reset_bad", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
    KOKKOS_LAMBDA(const int p) {
      Real x[3];
      A::Load(pr, p, x);
      const int leaf = A::Owner(lt, x, lt.Anchor(pi(PGID,p)));
      const int owner = (leaf < 0) ? -1 : A::Slot(lt, leaf);
      int nout = 0;
      if (owner >= 0 && owner < nmb) {
        A::WeightSum(lt, x, pi(PLEV,p), owner, [&](const int t, const Real) {
          if (t < 0 || A::Slot(lt, t) >= lt.nfld) ++nout;
        });
      }
      if (owner >= 0 && owner < nmb && nout == 0) return;
      const int k = Kokkos::atomic_fetch_add(&nex(0), 1);
      if (k >= 8) return;
      ex(k, 0) = x[0]; ex(k, 1) = x[1]; ex(k, 2) = x[2]; ex(k, 3) = pi(PGID,p) - gids;
      ex(k, 4) = leaf; ex(k, 5) = nout; ex(k, 6) = pi(PLEV,p);
    });
    auto exh = Kokkos::create_mirror_view_and_copy(HostMemSpace(), ex);
    auto nexh = Kokkos::create_mirror_view_and_copy(HostMemSpace(), nex);
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl;
    if (A::kDim == 2) {   // (the text of the former 2-D path first)
      std::cout << nbad << " particles have no owning MeshBlock (" << when << ")" << std::endl;
    }
    std::cout << A::kDim << "-D clouds (" << when << "): " << nbad << " particles without a block "
              << "or with weights outside the blocks, largest |sum of weights - 1| = " << dwmax
              << "; first of " << nexh(0) << " (x1, x2, x3, block, owner leaf, weights outside, "
              << "code):" << std::endl;
    for (int k=0; k<std::min(8, nexh(0)); ++k) {
      std::cout << "  " << exh(k, 0) << " " << exh(k, 1) << " " << exh(k, 2) << " " << exh(k, 3)
                << " " << exh(k, 4) << " " << exh(k, 5) << " " << exh(k, 6) << std::endl;
    }
    std::exit(EXIT_FAILURE);
  }
  return nchanged;
}
template int DustGasDrag::ResetBlocksT<LeafTraversal>(const LeafTraversal &, const char *,
                                                      const bool, Real &, double &);
template int DustGasDrag::ResetBlocksT<LeafTraversal3D>(const LeafTraversal3D &, const char *,
                                                        const bool, Real &, double &);

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::RouteToOwnerBlocks, RouteToOwnerBlocksT
//! \brief Several ranks: PGID of every particle from the leaf that holds its position (the
//! positions first wrapped into the domain unless first > 0: then only the particles first.. are
//! routed, the pieces of a split, already wrapped), and the particles whose leaf is on another
//! rank sent there (the halo's slot table gives the block and the rank).  The 2-D and the 3-D
//! routing (RouteToOwnerBlocks3D) written once (same per-particle operations).

int DustGasDrag::RouteToOwnerBlocks(const char *when) {
  return cloud_dim == 3 ? RouteToOwnerBlocksT(leaf_traversal3d, when, 0)
                  : RouteToOwnerBlocksT(leaf_traversal, when, 0);
}

template <class LTT>
int DustGasDrag::RouteToOwnerBlocksT(const LTT &lt, const char *when, const int first) {
  using A = LeafApi<LTT>;
  particles::Particles *ppar = pmy_pack->ppart;
  auto *pb = ppar->pbval_part;
  int nchanged = 0, nbad = 0;
#if MPI_PARALLEL_ENABLED
  ProfLaps laps(false);   // this rank's phases (only with <dust>/amr_profile)
  // (first > 0: the pieces of this cycle's split, already wrapped into the domain)
  if (first == 0) WrapParticles();
  laps.Lap("wrap");
  const int npart = ppar->nprtcl_thispack;
  auto pr = ppar->prtcl_rdata;
  auto pi = ppar->prtcl_idata;
  const int nmb = pmy_pack->nmb_thispack, gids = pmy_pack->gids;
  auto sgid = leaf_slot_gid_d;
  auto srank = leaf_slot_rank_d;
  pb->ReserveSendlist(npart);
  Kokkos::deep_copy(pb->send_count.d_view, 0);
  auto psendl = pb->sendlist.d_view;
  int *pcounter = pb->send_count.d_view.data();
  if (npart > first) {
    Kokkos::parallel_reduce(A::kDim == 3 ? "dust_route_owner3d" : "dust_route_owner",
                            Kokkos::RangePolicy<>(DevExeSpace(), first, npart),
    KOKKOS_LAMBDA(const int p, int &changed, int &bad) {
      Real x[3];
      A::Load(pr, p, x);
      const int leaf = A::Owner(lt, x, lt.Anchor(pi(PGID,p)));
      const int slot = (leaf < 0) ? -1 : A::Slot(lt, leaf);
      if (slot < 0) {++bad; return;}
      const int g = (slot < nmb) ? gids + slot : sgid(slot);
      if (pi(PGID,p) != g) {pi(PGID,p) = g; ++changed;}
      if (slot >= nmb) {
        const int k = Kokkos::atomic_fetch_add(pcounter, 1);
        psendl(k).prtcl_indx = p;
        psendl(k).dest_gid = g;
        psendl(k).dest_rank = srank(slot);
      }
    }, Kokkos::Sum<int>(nchanged), Kokkos::Sum<int>(nbad));
  }
  if (nbad > 0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << nbad << " particles have no owning MeshBlock (" << (when ? when : "split")
              << (A::kDim == 3 ? ", 3-D)" : ")") << std::endl;
    std::exit(EXIT_FAILURE);
  }
  Kokkos::deep_copy(pb->send_count.h_view, pb->send_count.d_view);
  pb->nprtcl_send = pb->send_count.h_view(0);
  if (pb->nprtcl_send > 0) {
    auto d = Kokkos::subview(pb->sendlist.d_view, std::make_pair(0, pb->nprtcl_send));
    auto h = Kokkos::subview(pb->sendlist.h_view, std::make_pair(0, pb->nprtcl_send));
    Kokkos::deep_copy(h, d);
  }
  const int nsent = pb->nprtcl_send;
  laps.Lap("owner");
  pb->CountSendsAndRecvs();
  laps.Lap("count");
  pb->InitPrtclRecv();
  pb->PackAndSendPrtcls();
  laps.Lap("post");
  while (pb->RecvAndUnpackPrtcls() != TaskStatus::complete) {}
  laps.Lap("recv");
  pb->ClearPrtclSend();
  pb->ClearPrtclRecv();
  laps.Lap("clear");
  Mesh *pm = pmy_pack->pmesh;
  const long long tot = particles::TotalCount(pm->nprtcl_eachrank, global_variable::nranks);
  pm->nprtcl_total = tot;
  long long sums[2] = {nchanged, nsent};
  MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  laps.Lap("sums");
  if (ProfOn() && when != nullptr) {
    std::cout << "# regrid laps route rank=" << global_variable::my_rank << " sent=" << nsent
              << laps.text << std::endl;
  }
  if (global_variable::my_rank == 0 && when != nullptr) {   // nullptr: quiet (SplitToLeaves)
    std::cout << (A::kDim == 3 ? "# dust (3-D): " : "# dust: ")
              << "MeshBlock ids set from the positions at the " << when
              << ": " << sums[0] << " of " << tot << " changed, " << sums[1]
              << " sent to other ranks" << std::endl;
  }
#else
  (void)pb; (void)nbad; (void)when; (void)first; (void)lt;
#endif
  return nchanged;
}
template int DustGasDrag::RouteToOwnerBlocksT<LeafTraversal>(const LeafTraversal &, const char *,
                                                             const int);
template int DustGasDrag::RouteToOwnerBlocksT<LeafTraversal3D>(const LeafTraversal3D &,
                                                               const char *, const int);

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::RouteOO3D
//! \brief 3-D instant_switch after a regrid: every particle's new block from its old
//! block (PGID still holds the old id) and the octant of its position in the old block
//! (RegridCosts), and the particles of blocks now on other ranks through the AthenaK particle
//! exchange.  Returns how many particles were sent.

int DustGasDrag::RouteOO3D() {
  particles::Particles *ppar = pmy_pack->ppart;
  auto *pb = ppar->pbval_part;
  Mesh *pm = pmy_pack->pmesh;
  const int npart = ppar->nprtcl_thispack;
  auto pr = ppar->prtcl_rdata;
  auto pi = ppar->prtcl_idata;
  auto ngid = oo_newgid;
  auto ctr = oo_oldctr;
  const int me = global_variable::my_rank;
  DvceArray1D<int> rank_d("dust_oo_ranks", std::max(1, pm->nmb_total));
  {
    auto rh = Kokkos::create_mirror_view(rank_d);
    for (int g=0; g<pm->nmb_total; ++g) rh(g) = pm->rank_eachmb[g];
    Kokkos::deep_copy(rank_d, rh);
  }
  int nbad = 0;
#if MPI_PARALLEL_ENABLED
  pb->ReserveSendlist(npart);
  Kokkos::deep_copy(pb->send_count.d_view, 0);
  auto psendl = pb->sendlist.d_view;
  int *pcounter = pb->send_count.d_view.data();
#endif
  if (npart > 0) {
    Kokkos::parallel_reduce("dust_oo_route3d", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
    KOKKOS_LAMBDA(const int p, int &bad) {
      const int o = pi(PGID,p);
      if (o < 0 || o >= ngid.extent_int(0)) {++bad; return;}
      const int b = ((pr(IPZ,p) >= ctr(o,2)) ? 4 : 0) | ((pr(IPY,p) >= ctr(o,1)) ? 2 : 0) |
                    ((pr(IPX,p) >= ctr(o,0)) ? 1 : 0);
      const int n = ngid(o,b);
      if (n < 0) {++bad; return;}
      pi(PGID,p) = n;
#if MPI_PARALLEL_ENABLED
      if (rank_d(n) != me) {
        const int k = Kokkos::atomic_fetch_add(pcounter, 1);
        psendl(k).prtcl_indx = p;
        psendl(k).dest_gid = n;
        psendl(k).dest_rank = rank_d(n);
      }
#endif
    }, Kokkos::Sum<int>(nbad));
  }
  if (nbad > 0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << nbad << " particles without a new MeshBlock after the regrid" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  int nsent = 0;
#if MPI_PARALLEL_ENABLED
  Kokkos::deep_copy(pb->send_count.h_view, pb->send_count.d_view);
  pb->nprtcl_send = pb->send_count.h_view(0);
  if (pb->nprtcl_send > 0) {
    auto d = Kokkos::subview(pb->sendlist.d_view, std::make_pair(0, pb->nprtcl_send));
    auto h = Kokkos::subview(pb->sendlist.h_view, std::make_pair(0, pb->nprtcl_send));
    Kokkos::deep_copy(h, d);
  }
  nsent = pb->nprtcl_send;
  if (global_variable::nranks > 1) {
    pb->CountSendsAndRecvs();
    pb->InitPrtclRecv();
    pb->PackAndSendPrtcls();
    while (pb->RecvAndUnpackPrtcls() != TaskStatus::complete) {}
    pb->ClearPrtclSend();
    pb->ClearPrtclRecv();
    pm->nprtcl_total = particles::TotalCount(pm->nprtcl_eachrank, global_variable::nranks);
  }
#endif
  return nsent;
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::BeforeRegrid
//! \brief Called by MeshRefinement::AdaptiveMeshRefinement before the mesh changes: the
//! particle count and checksum that RebuildAfterRegrid must find again.

void DustGasDrag::BeforeRegrid(int nnew, int ndel) {
  amr_npart_before = pmy_pack->ppart->nprtcl_thispack;
  amr_regrid_nnew = nnew;
  amr_regrid_ndel = ndel;
  // positions into the box before the checksum (the rebuild sets the blocks from
  // the wrapped positions and must find the same particles)
  if (smr_transfer_mode == DustSMRTransfer::refinable_cloud) WrapParticles();
  amr_checksum = ParticleChecksum(pmy_pack->ppart);
  lb_old_counts.clear();
#if MPI_PARALLEL_ENABLED
  // the clouds of every block of the old mesh for the cost-weighted load balance (RegridCosts):
  // 2 * 2^d counts per block (lb_ncount; the octant counts, always)
  if (lb_cloud_weight > 0.0 && global_variable::nranks > 1) {
    Mesh *pm = pmy_pack->pmesh;
    const int nmb = pmy_pack->nmb_thispack, gids = pmy_pack->gids;
    const int npart = pmy_pack->ppart->nprtcl_thispack;
    const int nleaf = pm->three_d ? 8 : (pm->two_d ? 4 : 2);
    const int nc = 2*nleaf;
    lb_ncount = nc;
    DvceArray2D<int> cnt("dust_lb_counts", std::max(1, nmb), nc);
    auto pi = pmy_pack->ppart->prtcl_idata;
    if (npart > 0) {
      // per octant of the block (bit 0 x1, bit 1 x2, bit 2 x3 upper half, as the children of a
      // refinement) the clouds finer than the block, which keep their level in a child, and
      // (refinable clouds) those at the block level or coarser, which split into 3^d children
      auto pr = pmy_pack->ppart->prtcl_rdata;
      auto msz = pmy_pack->pmb->mb_size.d_view;
      auto mlev = pmy_pack->pmb->mb_lev.d_view;
      const int root = pm->root_level;
      const bool split = (smr_transfer_mode == DustSMRTransfer::refinable_cloud);
      const int lcap = cloud_split_max_level;   // clouds of level >= it never split
      const bool d2 = pm->multi_d, d3 = pm->three_d;
      par_for("dust_lb_count_oct", DevExeSpace(), 0, npart - 1, KOKKOS_LAMBDA(const int p) {
        const int m = pi(PGID,p) - gids;
        if (m < 0 || m >= nmb) return;
        int b = (pr(IPX,p) >= 0.5*(msz(m).x1min + msz(m).x1max)) ? 1 : 0;
        if (d2 && pr(IPY,p) >= 0.5*(msz(m).x2min + msz(m).x2max)) b |= 2;
        if (d3 && pr(IPZ,p) >= 0.5*(msz(m).x3min + msz(m).x3max)) b |= 4;
        const int cl = CloudGeometry::CloudLevel(pi(PLEV,p));
        const bool sp = split && cl <= mlev(m) - root && (lcap < 0 || cl < lcap);
        Kokkos::atomic_add(&cnt(m, sp ? nleaf + b : b), 1);
      });
    }
    auto ch = Kokkos::create_mirror_view_and_copy(HostMemSpace(), cnt);
    std::vector<float> mine(static_cast<size_t>(nmb)*nc);
    for (int m=0; m<nmb; ++m) {
      for (int k=0; k<nc; ++k) mine[static_cast<size_t>(m)*nc + k] = static_cast<float>(ch(m,k));
    }
    const int nr = global_variable::nranks;
    std::vector<int> rc(nr), rd(nr);
    for (int r=0; r<nr; ++r) {rc[r] = pm->nmb_eachrank[r]*nc; rd[r] = pm->gids_eachrank[r]*nc;}
    lb_old_counts.assign(static_cast<size_t>(pm->nmb_total)*nc, 0.0f);
    MPI_Allgatherv(mine.data(), nmb*nc, MPI_FLOAT, lb_old_counts.data(), rc.data(), rd.data(),
                   MPI_FLOAT, MPI_COMM_WORLD);
  }
#endif
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::RegridCosts
//! \brief Called by MeshRefinement::RedistAndRefineMeshBlocks before the load balance of a
//! regrid (several ranks, <dust>/load_balance_cloud_weight > 0): the cost of every new block,
//! 1 + w * clouds / mean, with the clouds of the old blocks (BeforeRegrid): an unchanged block
//! keeps its count, a refined block gives each child 1/2^d of its clouds times the 3^d children
//! of the split of refinable clouds (1/2^d for point particles), a derefined
//! parent takes the sum of its children.  A child gets the
//! clouds of its own octant of the parent, 3^d times those at the parent's level or coarser
//! (they split) and once those already finer (they keep their level).  The old mesh (lloc_eachmb) is still in place when it is called.

void DustGasDrag::RegridCosts(const int *newtoold, const LogicalLocation *new_lloc,
                              const int new_nmb, float *cost) {
  Mesh *pm = pmy_pack->pmesh;
  // 3-D instant_switch: the new block of every old block by the octant of a position
  if (smr_transfer_mode == DustSMRTransfer::instant_switch && pm->three_d) {
    const int old_nmb = pm->nmb_total;
    oo_newgid = DvceArray2D<int>("dust_oo_newgid", std::max(1, old_nmb), 8);
    oo_oldctr = DvceArray2D<Real>("dust_oo_oldctr", std::max(1, old_nmb), 3);
    auto ng = Kokkos::create_mirror_view(oo_newgid);
    auto ct = Kokkos::create_mirror_view(oo_oldctr);
    Kokkos::deep_copy(ng, -1);
    const auto &ms = pm->mesh_size;
    for (int o=0; o<old_nmb; ++o) {
      const LogicalLocation &ll = pm->lloc_eachmb[o];
      const int sh = ll.level - pm->root_level;
      ct(o,0) = ms.x1min + (ll.lx1 + 0.5)*(ms.x1max - ms.x1min)/(pm->nmb_rootx1 << sh);
      ct(o,1) = ms.x2min + (ll.lx2 + 0.5)*(ms.x2max - ms.x2min)/(pm->nmb_rootx2 << sh);
      ct(o,2) = ms.x3min + (ll.lx3 + 0.5)*(ms.x3max - ms.x3min)/(pm->nmb_rootx3 << sh);
    }
    for (int n=0; n<new_nmb; ++n) {
      const int o = newtoold[n];
      const LogicalLocation &lo = pm->lloc_eachmb[o], &ln = new_lloc[n];
      if (ln.level > lo.level) {        // a child of the refined block o
        const int b = ((ln.lx3 & 1) << 2) | ((ln.lx2 & 1) << 1) | (ln.lx1 & 1);
        ng(o,b) = n;
      } else if (ln.level == lo.level) {
        for (int b=0; b<8; ++b) ng(o,b) = n;
      } else {                          // the parent of the derefined blocks o .. o+7
        for (int c=0; c<8 && o + c < old_nmb; ++c) {
          if (pm->lloc_eachmb[o + c].level != lo.level) break;
          for (int b=0; b<8; ++b) ng(o + c,b) = n;
        }
      }
    }
    Kokkos::deep_copy(oo_newgid, ng);
    Kokkos::deep_copy(oo_oldctr, ct);
  }
  if (lb_cloud_weight <= 0.0 || lb_old_counts.empty()) return;
  const int nleaf = pm->three_d ? 8 : (pm->two_d ? 4 : 2);
  // refinable clouds split right after the regrid
  // into 3 children per direction (P1 split: 27 in 3-D, 9 in 2-D), so a refined block gets
  // 3^d / 2^d of its parent's clouds, not 1 / 2^d (other transfer modes keep the particles)
  const double nsplit = (smr_transfer_mode == DustSMRTransfer::refinable_cloud) ?
                        (pm->three_d ? 27.0 : (pm->two_d ? 9.0 : 3.0)) : 1.0;
  std::vector<double> c(new_nmb, 0.0);
  double tot = 0.0;
  const int nc = lb_ncount;
  // all clouds of old block o (with octant counts: the sum of its 2 * 2^d counts)
  auto all = [&](const int o) {
    double a = 0.0;
    for (int k=0; k<nc; ++k) a += lb_old_counts[static_cast<size_t>(o)*nc + k];
    return a;
  };
  for (int n=0; n<new_nmb; ++n) {
    const int o = newtoold[n];
    const int lo = pm->lloc_eachmb[o].level, ln = new_lloc[n].level;
    if (ln == lo) {
      c[n] = all(o);
    } else if (ln > lo) {
      // the clouds of the child's octant (the octant counts)
      const LogicalLocation &l = new_lloc[n];
      const int b = (pm->three_d ? ((l.lx3 & 1) << 2) : 0) | (pm->multi_d ? ((l.lx2 & 1) << 1) : 0) |
                    (l.lx1 & 1);
      c[n] = lb_old_counts[static_cast<size_t>(o)*nc + b] +
             nsplit*lb_old_counts[static_cast<size_t>(o)*nc + nleaf + b];
    } else {
      for (int k=0; k<nleaf && o + k < pm->nmb_total; ++k) c[n] += all(o + k);
    }
    tot += c[n];
  }
  const double mean = tot/std::max(1, new_nmb);
  if (lb_log_interval > 0) {   // (<dust>/load_balance_log only)
    lb_est_clouds.assign(c.begin(), c.end());
  } else {
    lb_est_clouds.clear();
  }
  if (mean <= 0.0) return;
  for (int n=0; n<new_nmb; ++n) cost[n] = static_cast<float>(1.0 + lb_cloud_weight*c[n]/mean);
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::LogRegridBalance
//! \brief <dust>/load_balance_log > 0: after the load balance of a regrid, per rank the new
//! blocks, their summed cost and their estimated clouds (RegridCosts: counts of the old blocks,
//! 3^d/2^d of the parent for a refined block); rank 0 prints one line.

void DustGasDrag::LogRegridBalance(const int *new_rank, const float *cost, const int new_nmb) {
  if (lb_log_interval <= 0 || global_variable::my_rank != 0) return;
  const int nr = global_variable::nranks;
  std::vector<double> nb(nr, 0.0), cs(nr, 0.0), ec(nr, 0.0);
  const bool est = (static_cast<int>(lb_est_clouds.size()) == new_nmb);
  for (int n=0; n<new_nmb; ++n) {
    const int r = new_rank[n];
    if (r < 0 || r >= nr) continue;
    nb[r] += 1.0;
    cs[r] += cost[n];
    if (est) ec[r] += lb_est_clouds[n];
  }
  auto row = [&](const char *name, const std::vector<double> &v) {
    double mx = 0.0, sum = 0.0;
    for (const double x : v) {mx = std::max(mx, x); sum += x;}
    std::cout << " | " << name;
    for (const double x : v) std::cout << " " << x;
    std::cout << " (max/mean " << ((sum > 0.0) ? mx*nr/sum : 0.0) << ")";
  };
  std::cout << "# LB regrid cycle " << pmy_pack->pmesh->ncycle << " time " << pmy_pack->pmesh->time;
  row("blocks", nb);
  row("cost", cs);
  if (est) row("est_clouds", ec);
  std::cout << std::endl;
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::LogRankClouds
//! \brief <dust>/load_balance_log = K: every K cycles the actual clouds and blocks of every rank
//! (collective; rank 0 prints one line).

void DustGasDrag::LogRankClouds() {
  const int nr = global_variable::nranks;
  long long mine[2] = {static_cast<long long>(pmy_pack->ppart->nprtcl_thispack),
                       static_cast<long long>(pmy_pack->nmb_thispack)};
  std::vector<long long> all(2*nr, 0);
#if MPI_PARALLEL_ENABLED
  MPI_Gather(mine, 2, MPI_LONG_LONG, all.data(), 2, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
#else
  all[0] = mine[0]; all[1] = mine[1];
#endif
  if (global_variable::my_rank != 0) return;
  double mx = 0.0, sum = 0.0;
  for (int r=0; r<nr; ++r) {mx = std::max(mx, static_cast<double>(all[2*r])); sum += all[2*r];}
  std::cout << "# LB cycle " << pmy_pack->pmesh->ncycle << " time " << pmy_pack->pmesh->time
            << " | clouds";
  for (int r=0; r<nr; ++r) std::cout << " " << all[2*r];
  std::cout << " (max/mean " << ((sum > 0.0) ? mx*nr/sum : 0.0) << ") | blocks";
  for (int r=0; r<nr; ++r) std::cout << " " << all[2*r + 1];
  std::cout << std::endl;
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::RebuildAfterRegrid
//! \brief Called by MeshRefinement::AdaptiveMeshRefinement right after the mesh changed
//! and the gas ghost cells were filled again.  See the file header.  The particle arrays
//! are only read, except PGID.  Self-check on the new maps: the weights of every cloud
//! over the leaves add up to one and point into existing blocks.

void DustGasDrag::RebuildAfterRegrid(Driver *pdrive, ParameterInput *pin) {
  ProfLaps laps;   // fenced phases (only with <dust>/amr_profile)
  ++gravity_mass_epoch;   // a new mesh (the gravity field is rebuilt anyway)
  center_strips.built = false;   // (built again when the next stage needs them)
  const bool oo = (smr_transfer_mode == DustSMRTransfer::instant_switch);
  if (smr_transfer_mode != DustSMRTransfer::refinable_cloud && !oo) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "dust on a dynamic mesh needs <dust>/amr_pic = refinable_cloud "
              << "(or instant_switch)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  Mesh *pmesh = pmy_pack->pmesh;
  particles::Particles *ppar = pmy_pack->ppart;
  Real dwmax = 0.0;
  double msum = 0.0;
  const int nmb = pmy_pack->nmb_thispack;
  int npart = ppar->nprtcl_thispack;
  if (oo && pmesh->three_d) {
    // 3-D: the particles to their new blocks and ranks; the deposit remap, the shear
    // maps of the particles and the u* shear lists of the new mesh
    RouteOO3D();
    npart = ppar->nprtcl_thispack;
    if (dep_plan != nullptr) dep_plan->BuildStatic();
    if (ppar->pbval_part->shear_periodic_x1) ppar->pbval_part->BuildShearMaps();
    if (psbox_us != nullptr) {
      psbox_us->BuildBoundaryLists();
      psbox_us->AllocateBuffers();
    }
    if (psbox_dc != nullptr) {   // (dc1: the same topology)
      psbox_dc->BuildBoundaryLists();
      psbox_dc->AllocateBuffers();
    }
    auto pr = ppar->prtcl_rdata;
    if (npart > 0) {
      Kokkos::parallel_reduce("dust_oo_regrid_mass", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
      KOKKOS_LAMBDA(const int p, double &ms) {ms += static_cast<double>(pr(IPM,p));},
      Kokkos::Sum<double>(msum));
    }
  } else if (oo) {
    // the old instant_switch path: point particles, nothing to split or merge; the boxes,
    // the block table, the deposit remaps and the block of every particle on the new mesh
    BuildOwnerOverlapMesh(true);
    ResetPGIDOwnerOverlap(nullptr);
    auto pr = ppar->prtcl_rdata;
    if (npart > 0) {
      Kokkos::parallel_reduce("dust_oo_regrid_mass", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
      KOKKOS_LAMBDA(const int p, double &ms) {ms += static_cast<double>(pr(IPM,p));},
      Kokkos::Sum<double>(msum));
    }
  } else {
  laps.Lap("start");
  BuildRefinableCloudTransfer(pin);
  laps.Lap("cloud_transfer");
  // Cloud IMEX exchanges u* at each working stage. PC2 did not read this shear
  // object, whose topology must follow the same regrid as the cloud/gas lists.
  if (psbox_us != nullptr) {
    psbox_us->BuildBoundaryLists();
    psbox_us->AllocateBuffers();
  }
  if (psbox_dc != nullptr) {   // (dc1: the same topology)
    psbox_dc->BuildBoundaryLists();
    psbox_dc->AllocateBuffers();
  }
  // shear-periodic x1: the particle routing across the radial faces on the new mesh
  if (ppar->pbval_part->shear_periodic_x1) ppar->pbval_part->BuildShearMaps();
  laps.Lap("shear_lists");
  // several ranks: the particles follow their blocks to the ranks that hold
  // them on the new mesh (load balancing may move blocks anywhere)
  if (global_variable::nranks > 1) {
    RouteToOwnerBlocks("regrid");
    laps.Lap("route");
    CheckHaloReach("regrid");   // clouds one level behind the new mesh
    laps.Lap("halo_reach");
  }
  npart = ppar->nprtcl_thispack;
  // every regrid is an event, handled at the start of the next cycle after
  // its split (HandleRegridEvent); refine / derefine from the blocks actually created and
  // deleted, not from the net change of the block count.  A regrid that deleted blocks also
  // starts a burst of merge passes.  Two regrids before one handling (possible
  // only around a restart) make one event with the summed counts.
  if (!amr_event_pending) {   // the first regrid of the event (cloud_event_dt)
    amr_event_first_time = pmesh->time;
    amr_event_first_ncycle = pmesh->ncycle;
  }
  amr_event_pending = true;
  amr_event_nnew += amr_regrid_nnew;
  amr_event_ndel += amr_regrid_ndel;
  amr_event_regrid = amr_regrids + 1;   // the number this regrid gets below
  if (amr_regrid_ndel > 0 && cloud_merge_burst_dt > 0.0) {
    cloud_merge_burst_until = pmesh->time + cloud_merge_burst_dt;
  }

  // the blocks and the weight check on the leaves (one path, ResetBlocksT)
  if (cloud_dim == 3) {
    ResetBlocksT(leaf_traversal3d, "regrid", true, dwmax, msum);
  } else {
    ResetBlocksT(leaf_traversal, "regrid", true, dwmax, msum);
  }
  laps.Lap("reset_blocks");
  }   // refinable clouds

  // nothing but PGID may have changed since BeforeRegrid (several ranks: over all ranks; the
  // checksum is a sum over the particles)
  unsigned long long check = ParticleChecksum(ppar);
  long long nb4 = amr_npart_before, naft = npart;
  unsigned long long ck4 = amr_checksum;
#if MPI_PARALLEL_ENABLED
  if (global_variable::nranks > 1) {
    MPI_Allreduce(MPI_IN_PLACE, &nb4, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &naft, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &ck4, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &check, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  }
#endif
  if (nb4 != naft || check != ck4) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "dust after a regrid: particles " << amr_npart_before << " -> " << npart
              << ", checksum " << amr_checksum << " -> " << check << std::endl;
    std::exit(EXIT_FAILURE);
  }

  laps.Lap("checksum");
  // the particle time step with the new cell sizes (the gas step is set by the caller)
  (void) NewTimeStep(pdrive, pdrive->nexp_stages);
  laps.Lap("dt");

  ++amr_regrids;
  int nlev1 = 0;
  {
    auto &mblev = pmy_pack->pmb->mb_lev;
    for (int m=0; m<nmb; ++m) {
      if (mblev.h_view(m) > pmesh->root_level) ++nlev1;
    }
  }
  // several ranks: the log holds totals over the ranks (sums;
  // the largest weight error; the smallest particle step)
  int nblk = nmb;
  long long nprt = npart;
  Real dtp = ppar->dtnew;
#if MPI_PARALLEL_ENABLED
  if (global_variable::nranks > 1) {
    nblk = pmesh->nmb_total;
    MPI_Allreduce(MPI_IN_PLACE, &nlev1, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &nprt, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &msum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &dwmax, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &dtp, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
  }
#endif
  if (global_variable::my_rank == 0) {
    std::cout << "# dust regrid " << amr_regrids << " cycle=" << pmesh->ncycle << " time="
              << pmesh->time << " blocks=" << nblk << " (above root " << nlev1 << ", created "
              << amr_regrid_nnew << ", deleted " << amr_regrid_ndel << ") particles="
              << nprt << " max|sum w - 1|=" << dwmax << std::endl;
    if (ProfOn()) std::cout << "# dust rebuild profile" << laps.text << std::endl;
  }
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::BuildOwnerOverlapMesh
//! \brief The old instant_switch transfer on a dynamic mesh, one rank.
//! For the current mesh (after the constructor and after every regrid): the block boxes in
//! leaf_traversal (boxes only: nfld = nall = nmb; the density trigger reads them), the table of
//! the block of every finest-level block cell (the block of a position), and, with remap, the
//! ghost-to-leaf maps of the deposit exchanges again (MeshBoundaryValuesDep::BuildLocalSMRMap).

void DustGasDrag::BuildOwnerOverlapMesh(const bool remap) {
  Mesh *pm = pmy_pack->pmesh;
  auto &indcs = pm->mb_indcs;
  const int nmb = pmy_pack->nmb_thispack;
  const int gids = pmy_pack->gids;
  auto &mbsize = pmy_pack->pmb->mb_size;
  if (global_variable::nranks != 1) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "instant_switch on a dynamic mesh: one MPI rank only" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto &lt = leaf_traversal;
  lt.nmb = nmb; lt.gids = gids; lt.nfld = nmb; lt.nall = nmb;
  lt.nx1 = indcs.nx1; lt.nx2 = indcs.nx2; lt.is = indcs.is; lt.js = indcs.js;
  lt.ncells1 = indcs.nx1 + 2*indcs.ng; lt.ncells2 = indcs.nx2 + 2*indcs.ng;
  lt.box = DvceArray2D<Real>("dust_oo_box", std::max(1, nmb), 6);
  auto box = Kokkos::create_mirror_view(lt.box);
  for (int m=0; m<nmb; ++m) {
    const auto &sz = mbsize.h_view(m);
    box(m,0) = sz.x1min; box(m,1) = sz.x2min; box(m,2) = sz.dx1; box(m,3) = sz.dx2;
    box(m,4) = 1.0/sz.dx1; box(m,5) = 1.0/sz.dx2;
  }
  Kokkos::deep_copy(lt.box, box);
  halo_.rect.clear();
  // the finest-level block grid: every block covers 2^(nl - its level) cells per direction
  const int nl = pm->max_level - pm->root_level;
  const int nbx = pm->nmb_rootx1 << nl, nby = pm->nmb_rootx2 << nl;
  if (oo_block_map.extent_int(0) != nby || oo_block_map.extent_int(1) != nbx) {
    oo_block_map = DvceArray2D<int>("dust_oo_block_map", nby, nbx);
  }
  auto map = Kokkos::create_mirror_view(oo_block_map);
  Kokkos::deep_copy(map, -1);
  int nbad = 0;
  for (int m=0; m<nmb; ++m) {
    const LogicalLocation &ll = pm->lloc_eachmb[gids + m];
    const int sh = nl - (ll.level - pm->root_level);
    if (sh < 0) {++nbad; continue;}
    const int a0 = static_cast<int>(ll.lx1) << sh, b0 = static_cast<int>(ll.lx2) << sh;
    for (int b=b0; b<b0 + (1 << sh); ++b) {
      for (int a=a0; a<a0 + (1 << sh); ++a) {
        if (a < 0 || a >= nbx || b < 0 || b >= nby || map(b,a) >= 0) {++nbad; continue;}
        map(b,a) = m;
      }
    }
  }
  for (int b=0; b<nby; ++b) for (int a=0; a<nbx; ++a) if (map(b,a) < 0) ++nbad;
  if (nbad > 0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "instant_switch block table: " << nbad << " cells without exactly one block"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  Kokkos::deep_copy(oo_block_map, map);
  if (remap) {
    pbval_qp->BuildLocalSMRMap();
    pbval_dm->BuildLocalSMRMap();
    if (pbval_solver_add != nullptr) pbval_solver_add->BuildLocalSMRMap();
  }
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::ResetPGIDOwnerOverlap
//! \brief The MeshBlock id of every particle from the block table (BuildOwnerOverlapMesh)
//! at its position (the position is not changed, nor wrapped).  Returns how many ids changed;
//! prints it unless when is nullptr.

int DustGasDrag::ResetPGIDOwnerOverlap(const char *when) {
  Mesh *pm = pmy_pack->pmesh;
  particles::Particles *ppar = pmy_pack->ppart;
  const int npart = ppar->nprtcl_thispack;
  auto pr = ppar->prtcl_rdata;
  auto pi = ppar->prtcl_idata;
  auto map = oo_block_map;
  const int nbx = map.extent_int(1), nby = map.extent_int(0);
  const Real x1min = pm->mesh_size.x1min, x2min = pm->mesh_size.x2min;
  const Real lx = pm->mesh_size.x1max - x1min, ly = pm->mesh_size.x2max - x2min;
  const int gids = pmy_pack->gids, nmb = pmy_pack->nmb_thispack;
  int nchanged = 0, nbad = 0;
  if (npart > 0) {
    Kokkos::parallel_reduce("dust_oo_pgid", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
    KOKKOS_LAMBDA(const int p, int &changed, int &bad) {
      // the image of the position itself: a point in the box is never
      // wrapped (x - x1min can round to lx at the upper face, which a wrap would send to the other
      // side of the box); the rounded table index is clamped instead, so the block is the one
      // next to the point.  A point more than a table cell outside the box is an error.
      int ix = static_cast<int>(Kokkos::floor((pr(IPX,p) - x1min)*(nbx/lx)));
      int iy = static_cast<int>(Kokkos::floor((pr(IPY,p) - x2min)*(nby/ly)));
      if (ix < -1 || ix > nbx || iy < -1 || iy > nby) {++bad; return;}
      ix = Kokkos::min(nbx - 1, Kokkos::max(0, ix));
      iy = Kokkos::min(nby - 1, Kokkos::max(0, iy));
      const int m = map(iy, ix);
      if (m < 0 || m >= nmb) {++bad; return;}
      if (pi(PGID,p) != gids + m) {pi(PGID,p) = gids + m; ++changed;}
    }, Kokkos::Sum<int>(nchanged), Kokkos::Sum<int>(nbad));
  }
  if (nbad > 0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << nbad << " particles have no owning MeshBlock (instant_switch)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (when != nullptr && global_variable::my_rank == 0) {
    std::cout << "# dust: MeshBlock ids set from the positions at the " << when << ": "
              << nchanged << " of " << npart << " changed" << std::endl;
  }
  return nchanged;
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::OwnerOverlapDeposit
//! \brief The leaf fields of the old instant_switch transfer.  Every particle deposits
//! with the coupling's stencil (PMWeights, <dust>/deposit) on its own block, ghost cells
//! included; the ghost parts are then added to the leaf cells they overlap, by volume, with the
//! remap of the coupling's deposit exchange (MeshBoundaryValuesDep::RemapLocalSMRDeposit).
//! Component 0: the dust density; with moments also 1-3 the momentum density and 4-6 the raw
//! second moments sum(rho v_c^2) (the central moments are formed by the caller).  The ghost
//! cells keep their own deposits (not read).  Stops if the dust mass on the leaves differs from
//! the particle mass (relative 1e-9): checks the remap of the current mesh at every use.
//! species >= 0: the particles of that species (0-based) alone.

void DustGasDrag::OwnerOverlapDeposit(DvceArray5D<Real> &a, const bool moments,
                                      const int species) {
  Mesh *pm = pmy_pack->pmesh;
  auto &indcs = pm->mb_indcs;
  const int nmb = pmy_pack->nmb_thispack;
  const int nvar = moments ? 7 : 1;
  const int ncells1 = indcs.nx1 + 2*indcs.ng, ncells2 = indcs.nx2 + 2*indcs.ng;
  if (!pbval_dm->LocalSMRRemap()) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "instant_switch leaf deposit needs the static/dynamic SMR remap" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (a.extent_int(0) != nmb || a.extent_int(1) != nvar || a.extent_int(3) != ncells2 ||
      a.extent_int(4) != ncells1) {
    a = DvceArray5D<Real>("dust_oo_deposit", nmb, nvar, 1, ncells2, ncells1);   // zero
  } else {
    Kokkos::deep_copy(DevExeSpace(), a, 0.0);
  }
  particles::Particles *ppar = pmy_pack->ppart;
  const int npart = ppar->nprtcl_thispack;
  auto pr = ppar->prtcl_rdata;
  auto pi = ppar->prtcl_idata;
  auto &mbsize = pmy_pack->pmb->mb_size;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks, nx1 = indcs.nx1, nx2 = indcs.nx2;
  const int gids = pmy_pack->gids;
  const int scheme = static_cast<int>(deposit);
  auto a_ = a;
  int nbad = 0;
  double mpart = 0.0;
  if (npart > 0) {
    Kokkos::parallel_reduce("dust_oo_deposit", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
    KOKKOS_LAMBDA(const int p, int &bad, double &mp) {
      if (species >= 0 && pi(PSP,p) != species) return;
      const int m = pi(PGID,p) - gids;
      if (m < 0 || m >= nmb) {++bad; return;}
      int ip, jp;
      Real wx[3], wy[3];
      PMWeights(pr(IPX,p), mbsize.d_view(m).x1min, mbsize.d_view(m).x1max, nx1, is, scheme, ip, wx);
      PMWeights(pr(IPY,p), mbsize.d_view(m).x2min, mbsize.d_view(m).x2max, nx2, js, scheme, jp, wy);
      if (ip < 1 || ip > ncells1 - 2 || jp < 1 || jp > ncells2 - 2) {++bad; return;}
      const Real d = pr(IPM,p)/(mbsize.d_view(m).dx1*mbsize.d_view(m).dx2);
      const Real v[3] = {pr(IPVX,p), pr(IPVY,p), pr(IPVZ,p)};
      mp += static_cast<double>(pr(IPM,p));
      for (int b=0; b<3; ++b) {
        for (int c=0; c<3; ++c) {
          const Real w = wy[b]*wx[c];
          if (w == 0.0) continue;
          const int jj = jp + b - 1, ii = ip + c - 1;
          DepositAdd(&a_(m,0,ks,jj,ii), w*d);
          if (moments) {
            for (int q=0; q<3; ++q) {
              DepositAdd(&a_(m,1+q,ks,jj,ii), w*d*v[q]);
              DepositAdd(&a_(m,4+q,ks,jj,ii), w*d*v[q]*v[q]);
            }
          }
        }
      }
    }, Kokkos::Sum<int>(nbad), Kokkos::Sum<double>(mpart));
  }
  if (nbad > 0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "instant_switch leaf deposit: " << nbad << " particles outside their block's "
              << "stencil" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  pbval_dm->RemapLocalSMRDeposit(a);
  double mleaf = 0.0;
  Kokkos::parallel_reduce("dust_oo_deposit_mass",
  Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nx2*nx1),
  KOKKOS_LAMBDA(const int k, double &ml) {
    const int m = k/(nx1*nx2), r = k % (nx1*nx2);
    ml += static_cast<double>(a_(m,0,ks,js + r/nx1,is + r % nx1))*
          mbsize.d_view(m).dx1*mbsize.d_view(m).dx2;
  }, Kokkos::Sum<double>(mleaf));
  if (!(std::fabs(mleaf - mpart) <= 1.0e-9*mpart)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "instant_switch leaf deposit: dust mass on the leaves " << mleaf
              << " != particle mass " << mpart << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

}  // namespace dust
