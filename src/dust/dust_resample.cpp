//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dust_resample.cpp
//! \brief Conservative same-level resampling of refinable clouds.
//! Positions, velocities, shapes and stopping times are kept; only the masses of the plain
//! clouds change, a cloud whose mass reaches zero is removed.  Per patch (kc x kc cells of one
//! MeshBlock, so that a patch holds about the same number of leaves on every level)
//! the new masses keep, to round-off, every leaf's deposited mass and momentum, the three
//! components of the frozen-gas drag feedback of every leaf (AuditFeedback), the center of
//! mass and the six velocity second moments of the patch (3-D: by default also the angular
//! momentum, <dust>/cloud_resample_xv_rows, in the patches where the rows above do not already fix
//! it, dust_resample.hpp); a mass never exceeds its cap
//! eta_L m0 / 2^(d level) (DustGasDrag::cloud_resample_cap).  Clouds above the cap are left alone, and so are the clouds already at
//! the cap.
//!
//! Device: selection of the pool, production gather of the gas velocity, cloud weights as a
//! CSR list.  Host (std::thread over patches): constraint rows, null-space end-point
//! reduction with deterministic end points.  The null vectors come from a Householder QR with
//! column pivoting.  Device: new masses, compaction.
//!
//! By default (<dust>/test_cloud_resample_device = true) the pool is put in patch order and every
//! patch is solved on the device (dust_resample_device.cpp, same algorithm; false keeps the host
//! solves).
//!
//! Schedule: every cloud_resample_interval cycles (default), or with
//! cloud_resample_dt / cloud_resample_dt_omega at the planned times t0 + k dt; see ResampleDue.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock.hpp"
#include "particles/particles.hpp"
#include "hydro/hydro.hpp"
#include "dust.hpp"
#include "dust_resample.hpp"
#include <Kokkos_Sort.hpp>

namespace dust {

namespace {

constexpr double kRankTol = 1.0e-13;   // relative size of a pivot column that counts as zero
constexpr double kResMax = 1.0e-10;    // largest accepted relative row residual of a patch
constexpr double kCapTol = 1.0e-12;
constexpr double kPoolTol = 1.0e-9;    // clouds with m <= cap (1 + kPoolTol) are in the pool
constexpr int kNCand = 8;              // null vectors looked at per step
constexpr double kInf = std::numeric_limits<double>::infinity();

struct PatchInfo {
  int n = 0, kept = 0, ncap = 0, fallback = 0, steps_zero = 0, steps_cap = 0, scans = 0;
  double res = 0.0;
  // seconds spent in the stages of this patch
  double t_rows = 0.0, t_scale = 0.0, t_qr = 0.0, t_null = 0.0, t_red = 0.0, t_check = 0.0;
  int nrow = 0, nb = 0;   // rows of the patch and the non-empty ones (sizes for the device port)
};

using StageClock = std::chrono::steady_clock;
inline double Since(const StageClock::time_point &a) {
  return std::chrono::duration<double>(StageClock::now() - a).count();
}

struct Work {
  std::vector<double> a, b, qr, z, d, wa, ua, vn1, vn2, x, w, den, r0;
  std::vector<int> perm, act, left, leaves;
  std::vector<char> fixed;
};

// Householder QR with column pivoting of the m x n matrix a (column major, overwritten):
// a P = Q R.  Returns the numerical rank (pivot column norm > kRankTol x the first one).
int PivotedQR(double *a, const int m, const int n, int *perm, double *vn1, double *vn2) {
  for (int j=0; j<n; ++j) {
    perm[j] = j;
    double s = 0.0;
    const double *c = a + static_cast<std::size_t>(j)*m;
    for (int i=0; i<m; ++i) s += c[i]*c[i];
    vn1[j] = vn2[j] = std::sqrt(s);
  }
  const int kmax = std::min(m, n);
  const double tol3z = std::sqrt(std::numeric_limits<double>::epsilon());
  double first = 0.0;
  for (int k=0; k<kmax; ++k) {
    int p = k;
    for (int j=k+1; j<n; ++j) if (vn1[j] > vn1[p]) p = j;
    if (k == 0) first = vn1[p];
    if (!(vn1[p] > kRankTol*first) || first == 0.0) return k;
    if (p != k) {
      double *cp = a + static_cast<std::size_t>(p)*m, *ck = a + static_cast<std::size_t>(k)*m;
      for (int i=0; i<m; ++i) std::swap(cp[i], ck[i]);
      std::swap(perm[p], perm[k]); std::swap(vn1[p], vn1[k]); std::swap(vn2[p], vn2[k]);
    }
    double *v = a + static_cast<std::size_t>(k)*m;
    double xnorm = 0.0;
    for (int i=k+1; i<m; ++i) xnorm += v[i]*v[i];
    xnorm = std::sqrt(xnorm);
    double tau = 0.0;
    if (xnorm > 0.0) {
      const double alpha = v[k];
      const double beta = -std::copysign(std::hypot(alpha, xnorm), alpha);
      tau = (beta - alpha)/beta;
      const double sc = 1.0/(alpha - beta);
      for (int i=k+1; i<m; ++i) v[i] *= sc;
      v[k] = beta;
    }
    for (int j=k+1; j<n; ++j) {
      double *c = a + static_cast<std::size_t>(j)*m;
      if (tau != 0.0) {
        double s = c[k];
        for (int i=k+1; i<m; ++i) s += v[i]*c[i];
        s *= tau;
        c[k] -= s;
        for (int i=k+1; i<m; ++i) c[i] -= s*v[i];
      }
      if (vn1[j] != 0.0) {
        double t = std::fabs(c[k])/vn1[j];
        t = std::max(0.0, (1.0 + t)*(1.0 - t));
        const double r = vn1[j]/vn2[j];
        if (t*r*r <= tol3z) {
          double s = 0.0;
          for (int i=k+1; i<m; ++i) s += c[i]*c[i];
          vn1[j] = vn2[j] = std::sqrt(s);
        } else {
          vn1[j] *= std::sqrt(t);
        }
      }
    }
  }
  return kmax;
}

// largest step t >= 0 along sign*d with 0 <= w + sign t d <= u, the cloud that stops it and
// whether it stops at zero (rs2_lib._steps)
inline void Step(const double *d, const double *w, const double *u, const int n,
                 const double sign, double &t, int &k, bool &zero) {
  double a0 = kInf, a1 = kInf;
  int k0 = 0, k1 = 0;
  for (int i=0; i<n; ++i) {
    const double s = sign*d[i];
    if (s < 0.0) {
      const double v = w[i]/std::fabs(d[i]);
      if (v < a0) {a0 = v; k0 = i;}
    } else if (s > 0.0) {
      const double v = (u[i] - w[i])/std::fabs(d[i]);
      if (v < a1) {a1 = v; k1 = i;}
    }
  }
  zero = a0 <= a1;
  t = zero ? a0 : a1;
  k = zero ? k0 : k1;
}

// end-point reduction of the columns b (m x n, rows scaled) with masses 0 < w <= u until the
// moving clouds are independent (rs2_lib._reduce_cap, deterministic end points)
void ReduceCap(const double *b, const int m, const int n, double *w, const double *u,
               char *fixed, PatchInfo &info, Work &ws) {
  for (int i=0; i<n; ++i) fixed[i] = 0;
  const auto tq = StageClock::now();
  ws.qr.assign(b, b + static_cast<std::size_t>(m)*n);
  ws.perm.resize(n); ws.vn1.resize(n); ws.vn2.resize(n);
  const int r = PivotedQR(ws.qr.data(), m, n, ws.perm.data(), ws.vn1.data(), ws.vn2.data());
  info.t_qr += Since(tq);
  if (r >= n) return;
  const auto tn = StageClock::now();
  int ncol = n - r;
  ws.z.assign(static_cast<std::size_t>(n)*ncol, 0.0);
  ws.x.resize(r);
  const double *q = ws.qr.data();
  for (int c=0; c<ncol; ++c) {       // null vector c: P [-R11^-1 R12 e_c; e_c]
    const double *rhs = q + static_cast<std::size_t>(r + c)*m;
    for (int i=r-1; i>=0; --i) {
      double s = rhs[i];
      for (int j=i+1; j<r; ++j) s -= q[static_cast<std::size_t>(j)*m + i]*ws.x[j];
      ws.x[i] = s/q[static_cast<std::size_t>(i)*m + i];
    }
    double *zc = ws.z.data() + static_cast<std::size_t>(c)*n;
    for (int i=0; i<r; ++i) zc[ws.perm[i]] = -ws.x[i];
    zc[ws.perm[r + c]] = 1.0;
  }
  info.t_null += Since(tn);
  const auto tr = StageClock::now();
  ws.d.resize(n);
  std::vector<double> t(2*static_cast<std::size_t>(ncol));
  std::vector<int> kk(2*static_cast<std::size_t>(ncol));
  std::vector<char> zr(2*static_cast<std::size_t>(ncol));
  while (ncol > 0) {
    int nc = std::min(kNCand, ncol);
    bool anyzero = false;
    auto steps = [&](const int c0, const int c1) {
      for (int c=c0; c<c1; ++c) {
        const double *zc = ws.z.data() + static_cast<std::size_t>(c)*n;
        for (int sg=0; sg<2; ++sg) {
          bool zero;
          Step(zc, w, u, n, sg ? 1.0 : -1.0, t[2*c + sg], kk[2*c + sg], zero);
          zr[2*c + sg] = zero ? 1 : 0;
          anyzero = anyzero || zero;
        }
      }
    };
    steps(0, nc);
    if (!anyzero && ncol > nc) {steps(nc, ncol); nc = ncol; ++info.scans;}
    double best = -1.0;
    int bj = -1, bs = 0;
    for (int sg=0; sg<2; ++sg) {      // minus first: argmax over (sign, column), ties to the first
      for (int c=0; c<nc; ++c) {
        if (!std::isfinite(t[2*c + sg])) continue;
        const double *zc = ws.z.data() + static_cast<std::size_t>(c)*n;
        double zmax = 0.0;
        for (int i=0; i<n; ++i) zmax = std::max(zmax, std::fabs(zc[i]));
        const double score = std::fabs(zc[kk[2*c + sg]])/zmax + 2.0*zr[2*c + sg];
        if (score > best) {best = score; bj = c; bs = sg;}
      }
    }
    if (bj < 0) break;
    const double *zj = ws.z.data() + static_cast<std::size_t>(bj)*n;
    for (int i=0; i<n; ++i) ws.d[i] = zj[i];
    const int k = kk[2*bj + bs];
    const double step = t[2*bj + bs]*(bs ? 1.0 : -1.0);
    for (int i=0; i<n; ++i) w[i] = std::min(std::max(w[i] + step*ws.d[i], 0.0), u[i]);
    if (zr[2*bj + bs]) {
      w[k] = 0.0; ++info.steps_zero;
    } else {
      w[k] = u[k]; fixed[k] = 1; ++info.steps_cap;
    }
    // drop column bj and remove cloud k from the remaining null vectors
    if (bj != ncol - 1) {
      double *zl = ws.z.data() + static_cast<std::size_t>(ncol - 1)*n;
      double *zd = ws.z.data() + static_cast<std::size_t>(bj)*n;
      for (int i=0; i<n; ++i) zd[i] = zl[i];
    }
    --ncol;
    const double dk = ws.d[k];
    for (int c=0; c<ncol; ++c) {
      double *zc = ws.z.data() + static_cast<std::size_t>(c)*n;
      const double f = zc[k]/dk;
      if (f != 0.0) for (int i=0; i<n; ++i) zc[i] -= f*ws.d[i];
      zc[k] = 0.0;
    }
  }
  info.t_red += Since(tr);
}

// the clouds of one patch (indices a0..a1-1 of the patch-sorted pool): rows, bounded
// end-point reduction as a stream (rs2_lib.prune_cap), row check; new masses in mnew
PatchInfo ResamplePatch(const int a0, const int a1, const double *pd, const int npd,
                        const int *cptr, const int *ctgt, const double *cwgt, const double xc,
                        const double yc, const double lx, const double ly, const double rdx,
                        const double rdy, double *mnew, Work &ws) {
  enum {JX=0, JY=1, JM=2, JVX=3, JVY=4, JVZ=5, JTS=6, JUX=7, JUY=8, JUZ=9, JCAP=10};
  PatchInfo info;
  const int n = a1 - a0;
  info.n = n; info.kept = n;
  auto P = [&](const int c, const int a) {return pd[static_cast<std::size_t>(a)*npd + c];};
  for (int a=a0; a<a1; ++a) mnew[a] = P(JM, a);
  if (n < 2) return info;
  auto ts = StageClock::now();
  // leaves under the clouds of the patch
  ws.leaves.clear();
  for (int e=cptr[a0]; e<cptr[a1]; ++e) ws.leaves.push_back(ctgt[e]);
  std::sort(ws.leaves.begin(), ws.leaves.end());
  ws.leaves.erase(std::unique(ws.leaves.begin(), ws.leaves.end()), ws.leaves.end());
  const int nl = static_cast<int>(ws.leaves.size());
  const int nrow = 7*nl + 8;
  info.nrow = nrow;
  double mt = 0.0, vb[3] = {0.0, 0.0, 0.0};
  for (int a=a0; a<a1; ++a) {
    mt += P(JM, a);
    for (int k=0; k<3; ++k) vb[k] += P(JM, a)*P(JVX + k, a);
  }
  for (int k=0; k<3; ++k) vb[k] /= mt;
  // rows: leaf mass, leaf momentum about the patch mean, center of
  // mass, velocity second moments, leaf feedback (the leaf volume is a row factor: left out)
  ws.a.assign(static_cast<std::size_t>(nrow)*n, 0.0);
  for (int a=a0; a<a1; ++a) {
    double *col = ws.a.data() + static_cast<std::size_t>(a - a0)*nrow;
    const double c[3] = {P(JVX, a) - vb[0], P(JVY, a) - vb[1], P(JVZ, a) - vb[2]};
    const double f[3] = {(P(JUX, a) - P(JVX, a))/P(JTS, a), (P(JUY, a) - P(JVY, a))/P(JTS, a),
                         (P(JUZ, a) - P(JVZ, a))/P(JTS, a)};
    for (int e=cptr[a]; e<cptr[a+1]; ++e) {
      const int l = static_cast<int>(std::lower_bound(ws.leaves.begin(), ws.leaves.end(), ctgt[e]) -
                                     ws.leaves.begin());
      const double w = cwgt[e];
      col[l] += w;
      for (int k=0; k<3; ++k) {col[(1 + k)*nl + l] += w*c[k]; col[4*nl + 8 + k*nl + l] += w*f[k];}
    }
    double dx = P(JX, a) - xc, dy = P(JY, a) - yc;
    dx -= lx*std::floor(dx/lx + 0.5); dy -= ly*std::floor(dy/ly + 0.5);
    double *g = col + 4*nl;
    g[0] = dx/rdx; g[1] = dy/rdy;
    g[2] = c[0]*c[0]; g[3] = c[0]*c[1]; g[4] = c[0]*c[2]; g[5] = c[1]*c[1]; g[6] = c[1]*c[2];
    g[7] = c[2]*c[2];
  }
  info.t_rows += Since(ts);
  ts = StageClock::now();
  // scaled rows without the empty ones
  ws.r0.assign(nrow, 0.0);
  for (int j=0; j<n; ++j) {
    const double *col = ws.a.data() + static_cast<std::size_t>(j)*nrow;
    for (int i=0; i<nrow; ++i) ws.r0[i] = std::max(ws.r0[i], std::fabs(col[i]));
  }
  int nb = 0;
  for (int i=0; i<nrow; ++i) if (ws.r0[i] > 0.0) ++nb;
  info.nb = nb;
  ws.b.resize(static_cast<std::size_t>(nb)*n);
  for (int j=0; j<n; ++j) {
    const double *col = ws.a.data() + static_cast<std::size_t>(j)*nrow;
    double *bc = ws.b.data() + static_cast<std::size_t>(j)*nb;
    int s = 0;
    for (int i=0; i<nrow; ++i) if (ws.r0[i] > 0.0) bc[s++] = col[i]/ws.r0[i];
  }
  ws.w.resize(n);
  for (int j=0; j<n; ++j) ws.w[j] = P(JM, a0 + j);
  const int rb = std::min(nb, n);
  const int cap = std::max(2*rb, rb + 32);
  ws.act.clear();
  int nxt = 0;
  std::vector<double> bact;
  info.t_scale += Since(ts);
  while (true) {
    const int take = std::min(n - nxt, cap - static_cast<int>(ws.act.size()));
    for (int i=0; i<take; ++i) ws.act.push_back(nxt + i);
    nxt += take;
    const int na = static_cast<int>(ws.act.size());
    if (na < 2) break;
    bact.resize(static_cast<std::size_t>(nb)*na);
    ws.wa.resize(na); ws.ua.resize(na); ws.fixed.resize(na);
    for (int i=0; i<na; ++i) {
      const int j = ws.act[i];
      std::copy(ws.b.data() + static_cast<std::size_t>(j)*nb, ws.b.data() + static_cast<std::size_t>(j + 1)*nb,
                bact.data() + static_cast<std::size_t>(i)*nb);
      ws.wa[i] = ws.w[j]; ws.ua[i] = P(JCAP, a0 + j);
    }
    ReduceCap(bact.data(), nb, na, ws.wa.data(), ws.ua.data(), ws.fixed.data(), info, ws);
    ws.left.clear();
    for (int i=0; i<na; ++i) {
      ws.w[ws.act[i]] = ws.wa[i];
      if (ws.wa[i] > 0.0 && !ws.fixed[i]) ws.left.push_back(ws.act[i]);
    }
    if (nxt >= n) break;      // the moving clouds left by the last call are independent
    if (ws.left.size() == ws.act.size()) break;   // no room was made: the rest keeps its masses
    ws.act.swap(ws.left);
  }
  ts = StageClock::now();
  // row check on the unscaled rows: |A w - A m| / (|A| m)
  bool bad = false;
  double res = 0.0;
  ws.den.assign(nrow, 0.0);
  std::vector<double> dif(nrow, 0.0);
  for (int j=0; j<n; ++j) {
    const double *col = ws.a.data() + static_cast<std::size_t>(j)*nrow;
    const double m = P(JM, a0 + j), u = P(JCAP, a0 + j), dw = ws.w[j] - m;
    if (!(ws.w[j] >= 0.0) || ws.w[j] > u*(1.0 + kCapTol)) bad = true;
    for (int i=0; i<nrow; ++i) {ws.den[i] += std::fabs(col[i])*m; dif[i] += col[i]*dw;}
  }
  for (int i=0; i<nrow; ++i) res = std::max(res, std::fabs(dif[i])/std::max(ws.den[i], 1.0e-300));
  info.res = res;
  info.t_check += Since(ts);
  if (bad || !(res <= kResMax)) {
    info.fallback = 2;
    return info;      // the patch keeps its masses
  }
  info.kept = 0;
  for (int j=0; j<n; ++j) {
    mnew[a0 + j] = ws.w[j];
    if (ws.w[j] > 0.0) {
      ++info.kept;
      if (ws.w[j] >= P(JCAP, a0 + j)*(1.0 - kCapTol)) ++info.ncap;
    }
  }
  return info;
}

}  // namespace

namespace resample {
//----------------------------------------------------------------------------------------
//! \fn resample::AuditXVPatches
//! \brief <dust>/cloud_resample_xv_audit (3-D): the changes one batch of patch solves makes,
//! from the sorted pool (pb), the new masses mn and the pair tables, before the masses are
//! written.  Extra kernels only; the solve is not touched.  Per patch (one thread, pool order):
//! with d = new - old mass, x the position about the patch center (unwrapped as in the
//! center-of-mass rows) and c = v - u (u the old mass-weighted mean velocity of the patch):
//! |sum d| / sum m, |sum d v| / sum m |v|, |sum d x| / sum m |x|, |sum d c c^T| / sum m |c|^2,
//! |sum d x c^T| / sum m |x||c| (Frobenius), |sum d x x c| / sum m |x||c|; J_q = sum m x x c and
//! dJ_q = sum d x x c.  Per leaf (atomics over the (cloud, leaf) pairs): |sum_e w d| / sum_e w m
//! and max_a |sum_e w d v_a| / sum_e w m |v_a|.  acc (this rank, summed / maximized over the
//! batches): [0] patches of >= 2 clouds, [1..6] maxima of the six patch ratios, [7] sum |J_q|,
//! [8] sum |dJ_q|, [9..11] sum dJ_q, [12] largest leaf mass ratio, [13] leaf momentum ratio,
//! [14] leaves with mass.  The patch part is reduced on the device.  The leaf table has 8
//! doubles per cell of every block slot of the traversal, so it runs only up to 2^24 cells
//! (acc[14] = -1 marks it skipped; the solver's own row check, resmax, still covers the leaves).
//! Shearing box (omega > 0; stored v2 is shear-relative, v2_rot = v2 - q omega x1): the inertial
//! J about the patch also holds the spatial second moments S = sum m x x^T,
//! J_in = sum m x x c + omega ((q - 1) S_xz, -S_yz, (1 - q) S_xx + S_yy):  [24] max over patches
//! of |dS| / sum m |x|^2, [25] sum |J_in,q|, [26] sum |dJ_in,q|, [27..29] sum dJ_in,q (with
//! omega = 0 these are the J of the stored velocities again).  xflag (the patches of the
//! cross-moment rows): [30] flagged patches, [31] flagged patches whose masses changed, over the
//! unflagged patches [32] max |dJ| / sum m |x||c|, [33] max |dS| / sum m |x|^2, [34] sum |dJ_in,q|;
//! the patches flagged for several cloud levels only (xflag 2): [35] count, [36] changed, [37] max
//! |dJ| / sum m |x||c|; the flagged patches: [38] max |dJ_in| / (sum m |x||c| + |omega| sum m |x|^2),
//! [39] sum |dJ_in,q|; the patches flagged only for the boundary (xflag 4: a physical x3 fold or
//! an ambiguous unwrapping): [40] count, [41] changed, [42] max |dJ| / sum m |x||c|.
void AuditXVPatches(const DevicePatchProblem &pb, const DvceArray1D<double> &mn,
                    const LeafTraversal3D &lt, const double omega, const double qsh,
                    const DvceArray1D<int> &xflag, double acc[48]) {
  const int npatch = pb.npatch, npool = pb.npool;
  auto spd = pb.spd;
  auto pptr = pb.pptr;
  auto pgeo = pb.pgeo;
  auto mnew = mn;
  const double lx = pb.lx, ly = pb.ly, lz = pb.lz;
  double cnt = 0.0, r1 = 0.0, r2 = 0.0, r3 = 0.0, r4 = 0.0, r5 = 0.0, r6 = 0.0;
  double sj = 0.0, sdj = 0.0, djx = 0.0, djy = 0.0, djz = 0.0;
  Kokkos::parallel_reduce("rxv_audit_patch", Kokkos::RangePolicy<>(DevExeSpace(), 0, npatch),
  KOKKOS_LAMBDA(const int q, double &vc, double &v1, double &v2, double &v3, double &v4,
                double &v5, double &v6, double &vj, double &vdj, double &vx, double &vy,
                double &vz) {
    const int a0 = pptr(q), a1 = pptr(q + 1);
    if (a1 - a0 < 2) return;
    double mt = 0.0, vb[3] = {0.0, 0.0, 0.0};
    for (int a=a0; a<a1; ++a) {
      mt += spd(a, JM);
      for (int k=0; k<3; ++k) vb[k] += spd(a, JM)*spd(a, JVX + k);
    }
    for (int k=0; k<3; ++k) vb[k] /= mt;
    double sd = 0.0, sp = 0.0, sx = 0.0, s2 = 0.0, sk = 0.0;
    double dp[3] = {0.0, 0.0, 0.0}, dx[3] = {0.0, 0.0, 0.0}, jp[3] = {0.0, 0.0, 0.0};
    double dj[3] = {0.0, 0.0, 0.0}, d2[9], dk[9];
    for (int c=0; c<9; ++c) {d2[c] = 0.0; dk[c] = 0.0;}
    for (int a=a0; a<a1; ++a) {
      const double m = spd(a, JM), d = mnew(a) - m;
      double x[3] = {spd(a, JX) - pgeo(q,0), spd(a, JY) - pgeo(q,1), spd(a, JZ) - pgeo(q,4)};
      x[0] -= lx*Kokkos::floor(x[0]/lx + 0.5);
      x[1] -= ly*Kokkos::floor(x[1]/ly + 0.5);
      x[2] -= lz*Kokkos::floor(x[2]/lz + 0.5);
      const double v[3] = {spd(a, JVX), spd(a, JVY), spd(a, JVZ)};
      const double c[3] = {v[0] - vb[0], v[1] - vb[1], v[2] - vb[2]};
      const double xn = Kokkos::sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2]);
      const double cn = Kokkos::sqrt(c[0]*c[0] + c[1]*c[1] + c[2]*c[2]);
      sd += d;
      sp += m*Kokkos::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
      sx += m*xn; s2 += m*cn*cn; sk += m*xn*cn;
      for (int k=0; k<3; ++k) {dp[k] += d*v[k]; dx[k] += d*x[k];}
      for (int s=0; s<3; ++s) {
        for (int t=0; t<3; ++t) {d2[3*s + t] += d*c[s]*c[t]; dk[3*s + t] += d*x[s]*c[t];}
      }
      const double j[3] = {x[1]*c[2] - x[2]*c[1], x[2]*c[0] - x[0]*c[2], x[0]*c[1] - x[1]*c[0]};
      for (int k=0; k<3; ++k) {jp[k] += m*j[k]; dj[k] += d*j[k];}
    }
    auto nrm = [](const double *v, const int n) {
      double s = 0.0;
      for (int i=0; i<n; ++i) s += v[i]*v[i];
      return Kokkos::sqrt(s);
    };
    auto ratio = [](const double a, const double b) {return (b > 0.0) ? a/b : 0.0;};
    vc += 1.0;
    v1 = Kokkos::fmax(v1, ratio(Kokkos::fabs(sd), mt));
    v2 = Kokkos::fmax(v2, ratio(nrm(dp, 3), sp));
    v3 = Kokkos::fmax(v3, ratio(nrm(dx, 3), sx));
    v4 = Kokkos::fmax(v4, ratio(nrm(d2, 9), s2));
    v5 = Kokkos::fmax(v5, ratio(nrm(dk, 9), sk));
    v6 = Kokkos::fmax(v6, ratio(nrm(dj, 3), sk));
    vj += nrm(jp, 3); vdj += nrm(dj, 3);
    vx += dj[0]; vy += dj[1]; vz += dj[2];
  }, cnt, Kokkos::Max<double>(r1), Kokkos::Max<double>(r2), Kokkos::Max<double>(r3),
     Kokkos::Max<double>(r4), Kokkos::Max<double>(r5), Kokkos::Max<double>(r6), sj, sdj, djx, djy,
     djz);
  acc[0] += cnt;
  const double rr[6] = {r1, r2, r3, r4, r5, r6};
  for (int c=0; c<6; ++c) acc[1 + c] = std::max(acc[1 + c], rr[c]);
  acc[7] += sj; acc[8] += sdj; acc[9] += djx; acc[10] += djy; acc[11] += djz;
  // spatial second moments and the inertial J (second pass over the patches)
  double rs = 0.0, ji = 0.0, dji = 0.0, dix = 0.0, diy = 0.0, diz = 0.0;
  double nfl = 0.0, nflr = 0.0, ujm = 0.0, uxm = 0.0, udji = 0.0, nmx = 0.0, nmxr = 0.0, mjm = 0.0;
  double fjm = 0.0, fdji = 0.0, nbd = 0.0, nbdr = 0.0, bjm = 0.0;
  const bool hasf = xflag.extent_int(0) >= npatch;
  const DvceArray1D<int> xf = xflag;
  Kokkos::parallel_reduce("rxv_audit_patch_in", Kokkos::RangePolicy<>(DevExeSpace(), 0, npatch),
  KOKKOS_LAMBDA(const int q, double &v1, double &vj, double &vdj, double &vx, double &vy,
                double &vz, double &wf, double &wfr, double &wj, double &wx, double &wd, double &mf,
                double &mfr, double &mj, double &fj, double &fd, double &bf, double &bfr,
                double &bj) {
    const int a0 = pptr(q), a1 = pptr(q + 1);
    if (a1 - a0 < 2) return;
    const bool fl = hasf && xf(q) != 0;
    double mt = 0.0, vb[3] = {0.0, 0.0, 0.0};
    for (int a=a0; a<a1; ++a) {
      mt += spd(a, JM);
      for (int k=0; k<3; ++k) vb[k] += spd(a, JM)*spd(a, JVX + k);
    }
    for (int k=0; k<3; ++k) vb[k] /= mt;
    double sx2 = 0.0, sk = 0.0, jp[3] = {0.0, 0.0, 0.0}, dj[3] = {0.0, 0.0, 0.0};
    double sp[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, ds[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    bool chg = false;
    for (int a=a0; a<a1; ++a) {
      const double m = spd(a, JM), d = mnew(a) - m;
      if (d != 0.0) chg = true;
      double x[3] = {spd(a, JX) - pgeo(q,0), spd(a, JY) - pgeo(q,1), spd(a, JZ) - pgeo(q,4)};
      x[0] -= lx*Kokkos::floor(x[0]/lx + 0.5);
      x[1] -= ly*Kokkos::floor(x[1]/ly + 0.5);
      x[2] -= lz*Kokkos::floor(x[2]/lz + 0.5);
      const double c[3] = {spd(a, JVX) - vb[0], spd(a, JVY) - vb[1], spd(a, JVZ) - vb[2]};
      const double xx[6] = {x[0]*x[0], x[1]*x[1], x[2]*x[2], x[0]*x[1], x[0]*x[2], x[1]*x[2]};
      sx2 += m*(xx[0] + xx[1] + xx[2]);
      sk += m*Kokkos::sqrt(xx[0] + xx[1] + xx[2])*Kokkos::sqrt(c[0]*c[0] + c[1]*c[1] + c[2]*c[2]);
      for (int k=0; k<6; ++k) {sp[k] += m*xx[k]; ds[k] += d*xx[k];}
      const double j[3] = {x[1]*c[2] - x[2]*c[1], x[2]*c[0] - x[0]*c[2], x[0]*c[1] - x[1]*c[0]};
      for (int k=0; k<3; ++k) {jp[k] += m*j[k]; dj[k] += d*j[k];}
    }
    // + omega ((q - 1) S_xz, -S_yz, (1 - q) S_xx + S_yy)
    const double jin[3] = {jp[0] + omega*(qsh - 1.0)*sp[4], jp[1] - omega*sp[5],
                           jp[2] + omega*((1.0 - qsh)*sp[0] + sp[1])};
    const double djin[3] = {dj[0] + omega*(qsh - 1.0)*ds[4], dj[1] - omega*ds[5],
                            dj[2] + omega*((1.0 - qsh)*ds[0] + ds[1])};
    double nds = 0.0;
    for (int k=0; k<6; ++k) nds += ((k < 3) ? 1.0 : 2.0)*ds[k]*ds[k];
    const double rxx = (sx2 > 0.0) ? Kokkos::sqrt(nds)/sx2 : 0.0;
    const double ndjin = Kokkos::sqrt(djin[0]*djin[0] + djin[1]*djin[1] + djin[2]*djin[2]);
    v1 = Kokkos::fmax(v1, rxx);
    vj += Kokkos::sqrt(jin[0]*jin[0] + jin[1]*jin[1] + jin[2]*jin[2]);
    vdj += ndjin;
    vx += djin[0]; vy += djin[1]; vz += djin[2];
    if (fl) {
      wf += 1.0;
      if (chg) wfr += 1.0;
      // flagged patches: the inertial change against sum m |x||c| + |omega| sum m |x|^2
      fj = Kokkos::fmax(fj, (sk + Kokkos::fabs(omega)*sx2 > 0.0)
                            ? ndjin/(sk + Kokkos::fabs(omega)*sx2) : 0.0);
      fd += ndjin;
      if (xf(q) == 4) {   // flagged only for a physical x3 fold or an ambiguous unwrapping
        bf += 1.0;
        if (chg) bfr += 1.0;
        const double ndjb = Kokkos::sqrt(dj[0]*dj[0] + dj[1]*dj[1] + dj[2]*dj[2]);
        bj = Kokkos::fmax(bj, (sk > 0.0) ? ndjb/sk : 0.0);
      }
      if (xf(q) == 2) {   // flagged for several cloud levels only
        mf += 1.0;
        if (chg) mfr += 1.0;
        const double ndj = Kokkos::sqrt(dj[0]*dj[0] + dj[1]*dj[1] + dj[2]*dj[2]);
        mj = Kokkos::fmax(mj, (sk > 0.0) ? ndj/sk : 0.0);
      }
    } else {
      const double ndj = Kokkos::sqrt(dj[0]*dj[0] + dj[1]*dj[1] + dj[2]*dj[2]);
      wj = Kokkos::fmax(wj, (sk > 0.0) ? ndj/sk : 0.0);
      wx = Kokkos::fmax(wx, rxx);
      wd += ndjin;
    }
  }, Kokkos::Max<double>(rs), ji, dji, dix, diy, diz, nfl, nflr, Kokkos::Max<double>(ujm),
     Kokkos::Max<double>(uxm), udji, nmx, nmxr, Kokkos::Max<double>(mjm), Kokkos::Max<double>(fjm),
     fdji, nbd, nbdr, Kokkos::Max<double>(bjm));
  acc[24] = std::max(acc[24], rs);
  acc[25] += ji; acc[26] += dji; acc[27] += dix; acc[28] += diy; acc[29] += diz;
  acc[30] += nfl; acc[31] += nflr; acc[32] = std::max(acc[32], ujm);
  acc[33] = std::max(acc[33], uxm); acc[34] += udji;
  acc[35] += nmx; acc[36] += nmxr; acc[37] = std::max(acc[37], mjm);
  acc[38] = std::max(acc[38], fjm); acc[39] += fdji;
  acc[40] += nbd; acc[41] += nbdr; acc[42] = std::max(acc[42], bjm);
  // leaves: a table of 8 doubles per cell of every block slot, so only on small meshes (at
  // most 2^24 cells: 1 GiB); larger ones mark the leaf part as skipped (acc[14] = -1)
  const std::size_t ncell = static_cast<std::size_t>(lt.ncells1)*lt.ncells2*lt.ncells3;
  const std::size_t nleaf = static_cast<std::size_t>(std::max(lt.nall, 1))*ncell;
  if (nleaf > (static_cast<std::size_t>(1) << 24)) {
    acc[14] = -1.0;
    return;
  }
  DvceArray1D<double> lf("rxv_leaf", 8*nleaf);
  auto sptr = pb.sptr;
  auto stgt = pb.stgt;
  auto swgt = pb.swgt;
  Kokkos::parallel_for("rxv_audit_leaf", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
  KOKKOS_LAMBDA(const int k) {
    const double m = spd(k, JM), d = mnew(k) - m;
    const double v[3] = {spd(k, JVX), spd(k, JVY), spd(k, JVZ)};
    for (int e=sptr(k); e<sptr(k + 1); ++e) {
      const std::size_t t = static_cast<std::size_t>(stgt(e));
      const double w = swgt(e);
      Kokkos::atomic_add(&lf(8*t), w*d);
      Kokkos::atomic_add(&lf(8*t + 4), w*m);
      for (int c=0; c<3; ++c) {
        Kokkos::atomic_add(&lf(8*t + 1 + c), w*d*v[c]);
        Kokkos::atomic_add(&lf(8*t + 5 + c), w*m*Kokkos::fabs(v[c]));
      }
    }
  });
  double lm = 0.0, lp = 0.0, nl = 0.0;
  Kokkos::parallel_reduce("rxv_audit_leafmax",
  Kokkos::RangePolicy<>(DevExeSpace(), 0, static_cast<int64_t>(nleaf)),
  KOKKOS_LAMBDA(const int64_t t, double &rm, double &rp, double &cnt) {
    if (!(lf(8*t + 4) > 0.0)) return;
    cnt += 1.0;
    rm = Kokkos::fmax(rm, Kokkos::fabs(lf(8*t))/lf(8*t + 4));
    for (int c=0; c<3; ++c) {
      if (lf(8*t + 5 + c) > 0.0) rp = Kokkos::fmax(rp, Kokkos::fabs(lf(8*t + 1 + c))/lf(8*t + 5 + c));
    }
  }, Kokkos::Max<double>(lm), Kokkos::Max<double>(lp), nl);
  acc[12] = std::max(acc[12], lm);
  acc[13] = std::max(acc[13], lp);
  if (acc[14] >= 0.0) acc[14] += nl;
}

//----------------------------------------------------------------------------------------
//! \fn resample::AuditXVTotals
//! \brief cloud_resample_xv_audit: totals over every cloud of this rank (m > 0), positions about
//! the domain center (not wrapped: a clump must not straddle a periodic face): [0] mass,
//! [1..3] sum m x, [4..6] sum m v, [7..9] sum m x x v, [10] clouds, [11..16] sum m x_a x_b
//! (xx, yy, zz, xy, xz, yz).
void AuditXVTotals(particles::Particles *ppar, const RegionSize &ms, double g[17]) {
  const int np = ppar->nprtcl_thispack;
  auto pr = ppar->prtcl_rdata;
  const double xc = 0.5*(ms.x1min + ms.x1max), yc = 0.5*(ms.x2min + ms.x2max);
  const double zc = 0.5*(ms.x3min + ms.x3max);
  for (int c=0; c<17; ++c) g[c] = 0.0;
  Kokkos::parallel_reduce("rxv_audit_totals", Kokkos::RangePolicy<>(DevExeSpace(), 0, np),
  KOKKOS_LAMBDA(const int p, double &m, double &mx, double &my, double &mz, double &px,
                double &py, double &pz, double &jx, double &jy, double &jz, double &n) {
    const double mp = pr(IPM,p);
    if (!(mp > 0.0)) return;
    const double x = pr(IPX,p) - xc, y = pr(IPY,p) - yc, z = pr(IPZ,p) - zc;
    const double vx = pr(IPVX,p), vy = pr(IPVY,p), vz = pr(IPVZ,p);
    m += mp; mx += mp*x; my += mp*y; mz += mp*z;
    px += mp*vx; py += mp*vy; pz += mp*vz;
    jx += mp*(y*vz - z*vy); jy += mp*(z*vx - x*vz); jz += mp*(x*vy - y*vx);
    n += 1.0;
  }, g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9], g[10]);
  Kokkos::parallel_reduce("rxv_audit_totals2", Kokkos::RangePolicy<>(DevExeSpace(), 0, np),
  KOKKOS_LAMBDA(const int p, double &sxx, double &syy, double &szz, double &sxy, double &sxz,
                double &syz) {
    const double mp = pr(IPM,p);
    if (!(mp > 0.0)) return;
    const double x = pr(IPX,p) - xc, y = pr(IPY,p) - yc, z = pr(IPZ,p) - zc;
    sxx += mp*x*x; syy += mp*y*y; szz += mp*z*z; sxy += mp*x*y; sxz += mp*x*z; syz += mp*y*z;
  }, g[11], g[12], g[13], g[14], g[15], g[16]);
}
}  // namespace resample

//----------------------------------------------------------------------------------------
//! \fn dust::PoolInTagOrder
//! \brief cloud_resample_order = tag with 64-bit particle tags: the pool
//! (the particles p with slot(p) >= 0, npool of them) in (tag, p) order; on return slot(p) is
//! the rank of p and pofs(k) the particle of rank k.  While tag*npart + p fits into an int64
//! (every tag below 2^63/npart) one int64 key per particle is sorted, which gives the order
//! of the int32 key (tag + 2^31)*npart + p used before; above, a (tag, p) pair is sorted with
//! a comparator.  Both are the same strict order, so the result does not depend on the path.

struct PoolTagKey {std::uint64_t tag; int p;};
struct PoolTagKeyLess {
  KOKKOS_INLINE_FUNCTION
  bool operator()(const PoolTagKey &a, const PoolTagKey &b) const {
    return (a.tag < b.tag) || (a.tag == b.tag && a.p < b.p);
  }
};

void PoolInTagOrder(const DvceArray2D<int> &pi, const DvceArray1D<int> &slot, const int npart,
                    const int npool, const DvceArray1D<int> &pofs) {
  std::uint64_t tmax = 0;
  Kokkos::parallel_reduce("rs_tagmax", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
  KOKKOS_LAMBDA(const int p, std::uint64_t &m) {
    if (slot(p) >= 0 && GetTag(pi,p) > m) m = GetTag(pi,p);
  }, Kokkos::Max<std::uint64_t>(tmax));
  const std::int64_t np64 = npart;
  const std::uint64_t fit = static_cast<std::uint64_t>(
      (std::numeric_limits<std::int64_t>::max() - (np64 - 1))/np64);
  if (tmax <= fit) {
    DvceArray1D<std::int64_t> tk(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs_tagkey"), npool);
    Kokkos::parallel_for("rs_tagkey", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
    KOKKOS_LAMBDA(const int p) {
      if (slot(p) < 0) return;
      tk(slot(p)) = static_cast<std::int64_t>(GetTag(pi,p))*np64 + p;
    });
    Kokkos::sort(tk);
    Kokkos::parallel_for("rs_tagslot", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
    KOKKOS_LAMBDA(const int k) {
      const int p = static_cast<int>(tk(k) % np64);
      slot(p) = k; pofs(k) = p;
    });
  } else {
    Kokkos::View<PoolTagKey*, DevMemSpace> tk(Kokkos::view_alloc(Kokkos::WithoutInitializing,
                                                                 "rs_tagpair"), npool);
    Kokkos::parallel_for("rs_tagpair", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
    KOKKOS_LAMBDA(const int p) {
      if (slot(p) < 0) return;
      tk(slot(p)).tag = GetTag(pi,p);
      tk(slot(p)).p = p;
    });
    Kokkos::sort(tk, PoolTagKeyLess());
    Kokkos::parallel_for("rs_tagpslot", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
    KOKKOS_LAMBDA(const int k) {
      const int p = tk(k).p;
      slot(p) = k; pofs(k) = p;
    });
  }
}

namespace {

// the per-dimension steps of the resampling's shared kernels, each dimension's own
// code: a plain (unlobed) cloud code, the leaf of a cloud's position (from its anchor block)
template <class LTT> struct RDim;
template <>
struct RDim<LeafTraversal> {
  KOKKOS_INLINE_FUNCTION static bool Lobed(const int code) {
    return CloudGeometry::CloudLobe1(code) || CloudGeometry::CloudLobe2(code);
  }
  template <class PR>
  KOKKOS_INLINE_FUNCTION
  static int Leaf(const LeafTraversal &lt, const PR &pr, const int p, const int am) {
    return lt.LeafOwner(pr(IPX,p), pr(IPY,p), am);
  }
};
template <>
struct RDim<LeafTraversal3D> {
  KOKKOS_INLINE_FUNCTION static bool Lobed(const int code) {
    using T = CloudGeometry;
    return T::CloudLobe1(code) || T::CloudLobe2(code) || T::CloudLobe3(code);
  }
  template <class PR>
  KOKKOS_INLINE_FUNCTION
  static int Leaf(const LeafTraversal3D &lt, const PR &pr, const int p, const int am) {
    return lt.LeafOwner(pr(IPX,p), pr(IPY,p), pr(IPZ,p), am);
  }
};

// the cold gate of R written once (cloud_resample_cold_alpha > 0): a block patch (one
// species) is cold when every velocity component of its candidate clouds spans at most alpha H /
// tau (H the cell size of its block, tau = min(ts, 1/omega), the velocity tolerance of stage X).
// Resampling keeps the leaf masses at the moment of the pass but replaces a lattice (or intact P1
// families) by unequal masses, whose deposit is no longer uniform once the clouds move (aliasing):
// a quiet state is left alone.  patch(t, b, q): the block b and block patch q of leaf t, false
// beyond this rank's blocks.  kGuard (2-D): an anchor outside this rank's blocks is no candidate
// under the event mask.
template <bool kGuard, class LTT, class PF>
void ResampleColdGateT(const LTT &lt, const DvceArray2D<Real> &pr, const DvceArray2D<int> &pi,
                       const int npart, const int nqs, const int nsp, const int ncell,
                       const int nmbp, const bool use_mask, const DvceArray1D<int> &rmask,
                       const ResampleCapTable &rcap, const DvceArray1D<Real> &m0sp,
                       const Real calpha, const Real comega, const PF &patch,
                       const DvceArray2D<Real> &crange, const DvceArray1D<int> &ccold,
                       const DvceArray1D<int> &cq) {
  using RD = RDim<LTT>;
  using A = LeafApi<LTT>;
  constexpr bool k3 = (A::kDim == 3);
  Kokkos::parallel_for(k3 ? "rs3_cold_init" : "rs_cold_init", Kokkos::RangePolicy<>(DevExeSpace(), 0, nqs),
  KOKKOS_LAMBDA(const int q) {
    for (int c=0; c<3; ++c) {crange(q,c) = 1.0e300; crange(q,3+c) = -1.0e300;}
    ccold(q) = 1;
  });
  // the candidates (the pool tests of the flag kernel) and their block patch
  Kokkos::parallel_for(k3 ? "rs3_cold_q" : "rs_cold_q", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
  KOKKOS_LAMBDA(const int p) {
    cq(p) = -1;
    if (pr(IPM,p) <= 0.0) return;
    const int code = pi(PLEV,p);
    if (RD::Lobed(code)) return;
    const int am = lt.Anchor(pi(PGID,p));
    if (use_mask && ((kGuard && (am < 0 || am >= nmbp)) || rmask(am) == 0)) return;
    const int lev = CloudGeometry::CloudLevel(code);
    const int sp = (pi(PSP,p) >= 0 && pi(PSP,p) < nsp) ? pi(PSP,p) : 0;
    const Real cap = rcap.Cap(m0sp(sp), lev);
    if (!(pr(IPM,p) <= cap*(1.0 + kPoolTol)) || pr(IPM,p) >= cap*(1.0 - kCapTol)) return;
    const int t = RD::Leaf(lt, pr, p, am);
    if (t < 0) return;
    int b, q;
    if (!patch(t, b, q)) return;
    const int qs = q*nsp + sp;
    cq(p) = qs;
    const Real v[3] = {pr(IPVX,p), pr(IPVY,p), pr(IPVZ,p)};
    for (int c=0; c<3; ++c) {
      Kokkos::atomic_min(&crange(qs,c), v[c]);
      Kokkos::atomic_max(&crange(qs,3+c), v[c]);
    }
  });
  Kokkos::parallel_for(k3 ? "rs3_cold_flag" : "rs_cold_flag", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
  KOKKOS_LAMBDA(const int p) {
    const int qs = cq(p);
    if (qs < 0) return;
    const Real ts = pr(IPTS,p);
    const Real tau = (comega > 0.0) ? Kokkos::fmin(ts, 1.0/comega) : ts;
    const int b = RD::Leaf(lt, pr, p, lt.Anchor(pi(PGID,p)))/ncell;
    const Real tolv = calpha*A::Dx(lt, b, 0)/tau;
    for (int c=0; c<3; ++c) {
      if (crange(qs,3+c) - crange(qs,c) > tolv) {Kokkos::atomic_store(&ccold(qs), 0); return;}
    }
  });
}

// R's pool flags written once: cnt(p) the number of (leaf, weight) entries of a pool
// cloud (plain, below its cap eta_L m0 / 2^(d L) and not at it, not in a cold patch, anchored in a
// marked block under the event mask), -1 for the others; the totals before (mass, x momentum) and
// the counts of lobed clouds, plain clouds above the cap, zero-mass slots and cold skips.  Several
// ranks: a cloud whose leaf is on a block of another rank stays out (a position within round-off of
// a periodic face can be routed to this rank's block while its leaf lookup takes the periodic image
// on the other side, owned elsewhere).  kGuard (2-D): an anchor outside this rank's blocks is
// no candidate under the event mask.
template <bool kGuard, class LTT>
void ResamplePoolFlagsT(const LTT &lt, const DvceArray2D<Real> &pr, const DvceArray2D<int> &pi,
                        const int npart, const DvceArray1D<int> &cnt, const bool use_mask,
                        const DvceArray1D<int> &rmask, const int nmbp, const int nsp,
                        const ResampleCapTable &rcap, const DvceArray1D<Real> &m0sp,
                        const Real calpha, const DvceArray1D<int> &cq,
                        const DvceArray1D<int> &ccold, const int ncell, double tot_b[2],
                        double cnt_b[3], double &cnt_cold) {
  using RD = RDim<LTT>;
  using A = LeafApi<LTT>;
  constexpr bool k3 = (A::kDim == 3);
  const bool multirank = (global_variable::nranks > 1);
  Kokkos::parallel_reduce(k3 ? "rs3_flag" : "rs_flag", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
  KOKKOS_LAMBDA(const int p, double &mt, double &px, double &nl, double &nf, double &nz,
                double &ncold) {
    cnt(p) = -1;
    if (pr(IPM,p) <= 0.0) {nz += 1.0; return;}
    mt += pr(IPM,p); px += pr(IPM,p)*pr(IPVX,p);
    const int code = pi(PLEV,p);
    const int lev = CloudGeometry::CloudLevel(code);
    if (RD::Lobed(code)) {nl += 1.0; return;}
    if (use_mask) {   // local resampling: only clouds anchored in the marked blocks
      const int am = lt.Anchor(pi(PGID,p));
      if ((kGuard && (am < 0 || am >= nmbp)) || rmask(am) == 0) return;
    }
    const int sp = (pi(PSP,p) >= 0 && pi(PSP,p) < nsp) ? pi(PSP,p) : 0;
    const Real cap = rcap.Cap(m0sp(sp), lev);
    if (!(pr(IPM,p) <= cap*(1.0 + kPoolTol))) {nf += 1.0; return;}
    if (pr(IPM,p) >= cap*(1.0 - kCapTol)) {nf += 1.0; return;}   // at the cap: left alone
    if (calpha > 0.0 && cq(p) >= 0 && ccold(cq(p)) == 1) {ncold += 1.0; return;}   // cold patch
    if (multirank) {
      const int tl = RD::Leaf(lt, pr, p, lt.Anchor(pi(PGID,p)));
      if (tl < 0 || tl/ncell >= nmbp) return;
    }
    int c = 0;
    Real x[3];
    A::Load(pr, p, x);
    A::ForEachWeight(lt, x, code, lt.Anchor(pi(PGID,p)), [&](const int, const Real) {++c;});
    cnt(p) = c;
  }, tot_b[0], tot_b[1], cnt_b[0], cnt_b[1], cnt_b[2], cnt_cold);
}

// R's compaction, both traversals: the clouds with mass kept in order, with 25%
// headroom as the in-place split keeps it; the mesh's particle counts updated.  Returns the count.
template <bool k3>
int CompactResampledT(particles::Particles *ppar, Mesh *pmesh, const int npart) {
  auto pr = ppar->prtcl_rdata;
  auto pi = ppar->prtcl_idata;
  const int nrd = ppar->nrdata, nid = ppar->nidata;
  DvceArray1D<int> koff(Kokkos::view_alloc(Kokkos::WithoutInitializing,
                                          std::string(k3 ? "rs3_koff" : "rs_koff")), npart);
  int nkeep = 0;
  Kokkos::parallel_scan(k3 ? "rs3_kscan" : "rs_kscan", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
  KOKKOS_LAMBDA(const int p, int &upd, const bool final) {
    if (final) koff(p) = upd;
    upd += (pr(IPM,p) > 0.0) ? 1 : 0;
  }, nkeep);
  DvceArray2D<Real> prn(Kokkos::view_alloc(Kokkos::WithoutInitializing, "prtcl_rdata"), nrd,
                        nkeep + nkeep/4);
  DvceArray2D<int> pin(Kokkos::view_alloc(Kokkos::WithoutInitializing, "prtcl_idata"), nid,
                       nkeep + nkeep/4);
  Kokkos::parallel_for(k3 ? "rs3_keep" : "rs_keep", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
  KOKKOS_LAMBDA(const int p) {
    if (pr(IPM,p) <= 0.0) return;
    const int k = koff(p);
    for (int c=0; c<nrd; ++c) prn(c,k) = pr(c,p);
    for (int c=0; c<nid; ++c) pin(c,k) = pi(c,p);
  });
  ppar->prtcl_rdata = prn;
  ppar->prtcl_idata = pin;
  ppar->nprtcl_thispack = nkeep;
  pmesh->nprtcl_thisrank = nkeep;
  pmesh->nprtcl_eachrank[global_variable::my_rank] = nkeep;
  pmesh->nprtcl_total = nkeep;
  return nkeep;
}


// the per-dimension kernels of the resampling pass written once
// (DustGasDrag::ResampleCloudsT), each dimension's own straight-line code: the block patch of a
// leaf, the cold gate's patch, the fill of the pool table (position, mass, velocity, stopping
// time, the gas velocity gathered with the linear moments, the cap; the patch and cell slot of a
// pool cloud), the split of a crowded patch (quadrants in 2-D, octants in 3-D) and the patch
// geometry of the center-of-mass rows.  2-D: the anchor guard of the event mask, a cloud without
// a leaf goes to its anchor's (0, 0) cell; 3-D: a pool cloud without a leaf aborts.
template <class LTT> struct RKern;

template <>
struct RKern<LeafTraversal> {
  using LT = LeafTraversal;
  static constexpr int kNpd = 11;      // pool table columns (resample::NPD)
  static constexpr int kNgeo = 4;      // patch geometry columns (x, y, half x, half y)
  static constexpr bool kGuard = true;
  static int Ncell(const DustGasDrag *dg, const LT &) {
    return dg->qdep.extent_int(4)*dg->qdep.extent_int(3);
  }
  static void ColdGate(const DustGasDrag *pd, const Mesh *pmesh, const LT &lt,
                       const DvceArray2D<Real> &pr, const DvceArray2D<int> &pi, const int npart,
                       const int nqs, const int nsp, const int nmbp, const bool use_mask,
                       const DvceArray1D<int> &rmask, const ResampleCapTable &rcap,
                       const DvceArray1D<Real> &m0sp, const Real calpha, const Real comega,
                       const DvceArray1D<int> &kblk, const DvceArray1D<int> &poff, const int bnx1,
                       const int, const DvceArray2D<Real> &crange, const DvceArray1D<int> &ccold,
                       const DvceArray1D<int> &cq) {
    const int js_ = pmesh->mb_indcs.js, is_ = pmesh->mb_indcs.is;
    const int nc1 = pd->qdep.extent_int(4), nc2 = pd->qdep.extent_int(3);
    auto patch2 = [=] KOKKOS_FUNCTION (const int t, int &b, int &q) -> bool {
      b = t/(nc1*nc2);
      if (b >= nmbp) return false;
      const int r = t % (nc1*nc2);
      const int tj = r/nc1 - js_, ti = r % nc1 - is_;
      const int k = kblk(b);
      q = poff(b) + (tj/k)*(bnx1/k) + ti/k;
      return true;
    };
    ResampleColdGateT<true>(lt, pr, pi, npart, nqs, nsp, nc1*nc2, nmbp, use_mask, rmask, rcap,
                            m0sp, calpha, comega, patch2, crange, ccold, cq);
  }
  // the pool table, ids and CSR weights of the pool clouds (slot >= 0)
  static void Fill(const DustGasDrag *dg, const Mesh *pmesh, const LT &lt,
                   const DvceArray2D<Real> &pr, const DvceArray2D<int> &pi, const int npart,
                   const int npool, const int nnz, const int nsp, const int nmbp_,
                   const DvceArray1D<int> &slot, const DvceArray1D<int> &coff,
                   const DvceArray1D<int> &kblk, const DvceArray1D<int> &poff, const int psub,
                   const int bnx1, const int, const ResampleCapTable &rcap,
                   const DvceArray1D<Real> &m0sp, DvceArray2D<Real> &pd_, DvceArray2D<int> &pid_,
                   DvceArray1D<int> &cptr_, DvceArray1D<int> &ctgt_, DvceArray1D<Real> &cwgt_) {
    const int npd = kNpd;
    DvceArray2D<Real> pd(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs_pd"), npool, npd);
    DvceArray2D<int> pid(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs_pid"), npool, 2);
    DvceArray1D<int> cptr(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs_cptr"), npool + 1);
    DvceArray1D<int> ctgt(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs_ctgt"), nnz);
    DvceArray1D<Real> cwgt(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs_cwgt"), nnz);
    const auto transfer = dg->cloud_geometry;
    auto &indcs = pmesh->mb_indcs;
    const int is = indcs.is, js = indcs.js, ks = indcs.ks;
    auto gp = dg->gpack;   // PackGasGather (at the start of the pass)
    const int ncells1 = dg->qdep.extent_int(4), ncells2 = dg->qdep.extent_int(3);
    const int nnz_ = nnz;
    Kokkos::parallel_for("rs_fill", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
    KOKKOS_LAMBDA(const int p) {
      const int a = slot(p);
      if (p == npart - 1) cptr(npool) = nnz_;
      if (a < 0) return;
      const Real xp = pr(IPX,p), yp = pr(IPY,p);
      const int code = pi(PLEV,p);
      const int lev = CloudGeometry::CloudLevel(code);
      Real ugx = 0.0, ugy = 0.0, ugz = 0.0;
      lt.ForEachCloudMoment(xp, yp, CloudGeometry::GatherCode(code),
                            lt.Anchor(pi(PGID,p)),
      [&](const int target, const Real w, const Real m1x, const Real m1y) {
        const int ti = target % ncells1;
        const int remainder = target/ncells1;
        const int tj = remainder % ncells2;
        const int tm = remainder/ncells2;
        // the leaf's block slot may be a halo block: its box from lt, the gas from
        // the packed field (the predictor's gather)
        const Real dx1 = lt.box(tm,2), dx2 = lt.box(tm,3);
        const Real xc = lt.box(tm,0) + (ti - is + 0.5)*dx1;
        const Real yc = lt.box(tm,1) + (tj - js + 0.5)*dx2;
        const Real cx = 0.5*(m1x + transfer.MinImage1(xp - xc)*w)/dx1;
        const Real cy = 0.5*(m1y + transfer.MinImage2(yp - yc)*w)/dx2;
        ugx += w*gp(tm,ks,tj,ti,0) + cx*gp(tm,ks,tj,ti,3) + cy*gp(tm,ks,tj,ti,6);
        ugy += w*gp(tm,ks,tj,ti,1) + cx*gp(tm,ks,tj,ti,4) + cy*gp(tm,ks,tj,ti,7);
        ugz += w*gp(tm,ks,tj,ti,2) + cx*gp(tm,ks,tj,ti,5) + cy*gp(tm,ks,tj,ti,8);
      });
      pd(a,0) = xp; pd(a,1) = yp; pd(a,2) = pr(IPM,p);
      pd(a,3) = pr(IPVX,p); pd(a,4) = pr(IPVY,p); pd(a,5) = pr(IPVZ,p); pd(a,6) = pr(IPTS,p);
      pd(a,7) = ugx; pd(a,8) = ugy; pd(a,9) = ugz;
      const int sp = (pi(PSP,p) >= 0 && pi(PSP,p) < nsp) ? pi(PSP,p) : 0;
      pd(a,10) = rcap.Cap(m0sp(sp), lev);
      {
        // the leaf that holds the particle: its block and cell
        const int am = lt.Anchor(pi(PGID,p));
        const int t = lt.LeafOwner(xp, yp, am);
        int b = am, ti = 0, tj = 0;
        if (t >= 0) {
          b = t/(ncells1*ncells2);
          const int r = t % (ncells1*ncells2);
          tj = r/ncells1 - js; ti = r % ncells1 - is;
        }
        // the clouds were moved to the rank of their block before (MigrateClouds)
        if (b >= nmbp_) {
          Kokkos::printf("resampling: cloud p=%d tag=%llu x=%.17g y=%.17g PGID=%d anchor=%d leaf=%d "
                         "block=%d of %d (code %d, m=%.6e)\n", p,
                         static_cast<unsigned long long>(GetTag(pi,p)), xp, yp, pi(PGID,p), am,
                         t, b, nmbp_, code, pr(IPM,p));
          Kokkos::abort("resampling: a cloud in a block of another rank");
        }
        const int k = kblk(b);
        int q = poff(b) + (tj/k)*(bnx1/k) + ti/k;
        if (psub > 1) q = q*psub + (tj % k)*k + (ti % k);   // its cell in the patch
        pid(a,0) = q;
      }
      pid(a,0) = pid(a,0)*nsp + sp;   // one species per patch
      pid(a,1) = p;
      cptr(a) = coff(p);
      int e = coff(p);
      lt.ForEachCloudWeight(xp, yp, code, lt.Anchor(pi(PGID,p)), [&](const int target, const Real w) {
        ctgt(e) = target; cwgt(e) = w; ++e;
      });
    });
    pd_ = pd; pid_ = pid; cptr_ = cptr; ctgt_ = ctgt; cwgt_ = cwgt;
  }
  // count the pool of every cell slot; per block patch and species one thread splits the
  // squares holding more than psplit clouds into quadrants (down to single cells) and maps every
  // slot to the lower-left slot of its final square (own) with the square's width there (nsz)
  static DvceArray1D<int> SplitTree(const DvceArray2D<int> &pid, const int npool, const int nbase,
                                    const int psub, const int nsp, const int nmbp,
                                    const DvceArray1D<int> &poff, const DvceArray1D<int> &kblk,
                                    const int psplit) {
    const int nslot = nbase*psub;
    DvceArray1D<int> nsz("rs_split_size", (psub > 1) ? nslot : 1);
    int nsplit = 0;
    if (psub > 1) {
      DvceArray1D<int> pc("rs_split_count", nslot), own("rs_split_owner", nslot);
      Kokkos::deep_copy(own, -1);   // every slot that holds a cloud must be given a patch below
      Kokkos::parallel_for("rs_split_count", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
      KOKKOS_LAMBDA(const int a) {Kokkos::atomic_increment(&pc(pid(a,0)));});
      const int ps = psub;
      Kokkos::parallel_reduce("rs_split_tree", Kokkos::RangePolicy<>(DevExeSpace(), 0, nbase),
      KOKKOS_LAMBDA(const int i, int &ns) {
        const int q = i/nsp, sp = i % nsp;
        int lo = 0, hi = nmbp;   // the block of patch q
        while (hi - lo > 1) {
          const int mid = (lo + hi)/2;
          if (poff(mid) <= q) lo = mid; else hi = mid;
        }
        const int k = kblk(lo);
        auto idx = [&](const int x, const int y) {return (q*ps + y*k + x)*nsp + sp;};
        int st[64][3], top = 0;   // squares to look at: lower-left cell and width
        st[top][0] = 0; st[top][1] = 0; st[top][2] = k; ++top;
        while (top > 0) {
          --top;
          const int x0 = st[top][0], y0 = st[top][1], w = st[top][2];
          int tot = 0;
          for (int y=y0; y<y0+w; ++y) for (int x=x0; x<x0+w; ++x) tot += pc(idx(x, y));
          if (tot > psplit && w >= 2 && top + 4 <= 64) {
            const int h = w/2;
            if (w == k) ns += 1;
            for (int c=0; c<4; ++c) {
              st[top][0] = x0 + (c & 1)*h; st[top][1] = y0 + (c >> 1)*h; st[top][2] = h; ++top;
            }
          } else {
            for (int y=y0; y<y0+w; ++y) for (int x=x0; x<x0+w; ++x) own(idx(x, y)) = idx(x0, y0);
            nsz(idx(x0, y0)) = w;
          }
        }
      }, nsplit);
      Kokkos::parallel_for("rs_split_ids", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
      KOKKOS_LAMBDA(const int a) {
        const int o = own(pid(a,0));
        if (o < 0) Kokkos::abort("resampling: a cell slot without a patch");
        pid(a,0) = o;
      });
    }
    return nsz;
  }
  // per patch: center and length scale of the center-of-mass rows (half the patch width)
  static DvceArray2D<Real> Pgeo(const LT &lt, const int npatch, const int nsp, const int psub,
                                const int nmbp, const DvceArray1D<int> &poff,
                                const DvceArray1D<int> &kblk, const DvceArray1D<int> &nsz,
                                const int bnx1, const int) {
    DvceArray2D<Real> pgeo(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs_pgeo"), npatch, 4);
    Kokkos::parallel_for("rs_pgeo", Kokkos::RangePolicy<>(DevExeSpace(), 0, npatch),
    KOKKOS_LAMBDA(const int qs) {
      const int g = qs/nsp, q = g/psub, c = g % psub;   // the geometric patch, cell slot
      int lo = 0, hi = nmbp;   // the block of patch q: poff(b) <= q < poff(b + 1)
      while (hi - lo > 1) {
        const int mid = (lo + hi)/2;
        if (poff(mid) <= q) lo = mid; else hi = mid;
      }
      const int b = lo, k = kblk(b), r = q - poff(b), nbx = bnx1/k, ip = r % nbx, jp = r/nbx;
      const Real d1 = lt.box(b,2), d2 = lt.box(b,3);   // = mb_size of local block b
      pgeo(qs,0) = lt.box(b,0) + (ip + 0.5)*k*d1;
      pgeo(qs,1) = lt.box(b,1) + (jp + 0.5)*k*d2;
      pgeo(qs,2) = 0.5*k*d1; pgeo(qs,3) = 0.5*k*d2;
      if (psub > 1 && nsz(qs) > 0) {   // a final square of w cells
        const int w = nsz(qs), x0 = c % k, y0 = c/k;
        pgeo(qs,0) = lt.box(b,0) + (ip*k + x0 + 0.5*w)*d1;
        pgeo(qs,1) = lt.box(b,1) + (jp*k + y0 + 0.5*w)*d2;
        pgeo(qs,2) = 0.5*w*d1; pgeo(qs,3) = 0.5*w*d2;
      }
    });
    return pgeo;
  }
};

template <>
struct RKern<LeafTraversal3D> {
  using LT = LeafTraversal3D;
  using T = CloudGeometry;
  static constexpr int kNpd = resample::NPD3;
  static constexpr int kNgeo = 6;      // (x, y, half x, half y, z, half z)
  static constexpr bool kGuard = false;
  static int Ncell(const DustGasDrag *, const LT &lt) {return lt.ncells1*lt.ncells2*lt.ncells3;}
  static void ColdGate(const DustGasDrag *, const Mesh *, const LT &lt,
                       const DvceArray2D<Real> &pr, const DvceArray2D<int> &pi, const int npart,
                       const int nqs, const int nsp, const int nmbp, const bool use_mask,
                       const DvceArray1D<int> &rmask, const ResampleCapTable &rcap,
                       const DvceArray1D<Real> &m0sp, const Real calpha, const Real comega,
                       const DvceArray1D<int> &kblk, const DvceArray1D<int> &poff, const int bnx1,
                       const int bnx2, const DvceArray2D<Real> &crange,
                       const DvceArray1D<int> &ccold, const DvceArray1D<int> &cq) {
    const int is = lt.is, js = lt.js, ks = lt.ks;
    const int ncell123 = lt.ncells1*lt.ncells2*lt.ncells3;
    // the block patch (geometric) of a leaf
    auto patch_of = [=] KOKKOS_FUNCTION (const int t, int &b, int &q, int &cell) -> bool {
      int kk, jj, ii;
      lt.Decode(t, b, kk, jj, ii);
      if (b >= nmbp) return false;   // a halo leaf (kblk / poff hold this rank's blocks only)
      const int ti = ii - is, tj = jj - js, tk = kk - ks;
      const int k = kblk(b), nbx = bnx1/k, nby = bnx2/k;
      q = poff(b) + ((tk/k)*nby + tj/k)*nbx + ti/k;
      cell = ((tk % k)*k + (tj % k))*k + (ti % k);
      return true;
    };
    auto patch3 = [=] KOKKOS_FUNCTION (const int t, int &b, int &q) -> bool {
      int cell;
      return patch_of(t, b, q, cell);   // false: a center on another rank's block (skipped)
    };
    ResampleColdGateT<false>(lt, pr, pi, npart, nqs, nsp, ncell123, nmbp, use_mask, rmask, rcap,
                             m0sp, calpha, comega, patch3, crange, ccold, cq);
  }
  // the base patch of every pool cloud (cnt >= 0) and the (cloud, leaf cell) pairs per base patch
  // (the batches of cloud_resample_batch_pairs); returns the pool size
  static int Ppat(const LT &lt, const DvceArray2D<Real> &pr, const DvceArray2D<int> &pi,
                  const int npart, const int nsp, const int nmbp, const DvceArray1D<int> &cnt,
                  const DvceArray1D<int> &kblk, const DvceArray1D<int> &poff, const int bnx1,
                  const int bnx2, const DvceArray1D<int> &ppat, const DvceArray1D<long long> &pent) {
    const int is = lt.is, js = lt.js, ks = lt.ks;
    auto patch_of = [=] KOKKOS_FUNCTION (const int t, int &b, int &q, int &cell) -> bool {
      int kk, jj, ii;
      lt.Decode(t, b, kk, jj, ii);
      if (b >= nmbp) return false;   // a halo leaf (kblk / poff hold this rank's blocks only)
      const int ti = ii - is, tj = jj - js, tk = kk - ks;
      const int k = kblk(b), nbx = bnx1/k, nby = bnx2/k;
      q = poff(b) + ((tk/k)*nby + tj/k)*nbx + ti/k;
      cell = ((tk % k)*k + (tj % k))*k + (ti % k);
      return true;
    };
    int npool_all = 0;
    Kokkos::parallel_reduce("rs3_ppat", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
    KOKKOS_LAMBDA(const int p, int &np_) {
      ppat(p) = -1;
      if (cnt(p) < 0) return;
      ++np_;
      // (a pool cloud without a leaf or on another rank's block: batch 0, where rs3_fill aborts)
      int qs = 0;
      const int t = lt.LeafOwner(pr(IPX,p), pr(IPY,p), pr(IPZ,p), lt.Anchor(pi(PGID,p)));
      if (t >= 0) {
        int b, q, cell;
        if (patch_of(t, b, q, cell)) {
          const int sp = (pi(PSP,p) >= 0 && pi(PSP,p) < nsp) ? pi(PSP,p) : 0;
          qs = q*nsp + sp;
        }
      }
      ppat(p) = qs;
      Kokkos::atomic_add(&pent(qs), static_cast<long long>(cnt(p) > 0 ? cnt(p) : 0));
    }, npool_all);
    return npool_all;
  }
  static void Fill(const DustGasDrag *dg, const Mesh *, const LT &lt,
                   const DvceArray2D<Real> &pr, const DvceArray2D<int> &pi, const int npart,
                   const int npool, const int nnz, const int nsp, const int nmbp,
                   const DvceArray1D<int> &slot, const DvceArray1D<int> &coff,
                   const DvceArray1D<int> &kblk, const DvceArray1D<int> &poff, const int psub,
                   const int bnx1, const int bnx2, const ResampleCapTable &rcap,
                   const DvceArray1D<Real> &m0sp, DvceArray2D<Real> &pd_, DvceArray2D<int> &pid_,
                   DvceArray1D<int> &cptr_, DvceArray1D<int> &ctgt_, DvceArray1D<Real> &cwgt_) {
    const int is = lt.is, js = lt.js, ks = lt.ks;
    auto patch_of = [=] KOKKOS_FUNCTION (const int t, int &b, int &q, int &cell) -> bool {
      int kk, jj, ii;
      lt.Decode(t, b, kk, jj, ii);
      if (b >= nmbp) return false;   // a halo leaf (kblk / poff hold this rank's blocks only)
      const int ti = ii - is, tj = jj - js, tk = kk - ks;
      const int k = kblk(b), nbx = bnx1/k, nby = bnx2/k;
      q = poff(b) + ((tk/k)*nby + tj/k)*nbx + ti/k;
      cell = ((tk % k)*k + (tj % k))*k + (ti % k);
      return true;
    };
    const int npd = kNpd;
    DvceArray2D<Real> pd(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_pd"), npool, npd);
    DvceArray2D<int> pid(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_pid"), npool, 2);
    DvceArray1D<int> cptr(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_cptr"), npool + 1);
    DvceArray1D<int> ctgt(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_ctgt"), nnz);
    DvceArray1D<Real> cwgt(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_cwgt"), nnz);
    auto gp = dg->gpack3;   // PackGasGather3D (once the pool is known)
    const int nnz_ = nnz;
    Kokkos::parallel_for("rs3_fill", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
    KOKKOS_LAMBDA(const int p) {
      const int a = slot(p);
      if (p == npart - 1) cptr(npool) = nnz_;
      if (a < 0) return;
      const Real xp = pr(IPX,p), yp = pr(IPY,p), zp = pr(IPZ,p);
      const int code = pi(PLEV,p);
      const int lev = T::CloudLevel(code);
      const int am = lt.Anchor(pi(PGID,p));
      Real ugx = 0.0, ugy = 0.0, ugz = 0.0;
      lt.ForEachCloudMoment(xp, yp, zp, T::GatherCode(code), am,
      [&](const int target, const Real w, const Real m1x, const Real m1y, const Real m1z) {
        int tb, tk, tj, ti;
        lt.Decode(target, tb, tk, tj, ti);
        const Real dx1 = lt.box(tb,3), dx2 = lt.box(tb,4), dx3 = lt.box(tb,5);
        const Real xc = lt.box(tb,0) + (ti - is + 0.5)*dx1;
        const Real yc = lt.box(tb,1) + (tj - js + 0.5)*dx2;
        const Real zc = lt.box(tb,2) + (tk - ks + 0.5)*dx3;
        const Real cx = 0.5*(m1x + T::MinImage(xp - xc, lt.lx)*w)/dx1;
        const Real cy = 0.5*(m1y + T::MinImage(yp - yc, lt.ly)*w)/dx2;
        const Real cz = 0.5*(m1z + T::MinImage(zp - zc, lt.lz)*w)/dx3;
        ugx += w*gp(tb,tk,tj,ti,0) + cx*gp(tb,tk,tj,ti,3) + cy*gp(tb,tk,tj,ti,6) + cz*gp(tb,tk,tj,ti,9);
        ugy += w*gp(tb,tk,tj,ti,1) + cx*gp(tb,tk,tj,ti,4) + cy*gp(tb,tk,tj,ti,7) + cz*gp(tb,tk,tj,ti,10);
        ugz += w*gp(tb,tk,tj,ti,2) + cx*gp(tb,tk,tj,ti,5) + cy*gp(tb,tk,tj,ti,8) + cz*gp(tb,tk,tj,ti,11);
      });
      pd(a,resample::JX) = xp; pd(a,resample::JY) = yp; pd(a,resample::JZ) = zp;
      pd(a,resample::JM) = pr(IPM,p);
      pd(a,resample::JVX) = pr(IPVX,p); pd(a,resample::JVY) = pr(IPVY,p);
      pd(a,resample::JVZ) = pr(IPVZ,p); pd(a,resample::JTS) = pr(IPTS,p);
      pd(a,resample::JUX) = ugx; pd(a,resample::JUY) = ugy; pd(a,resample::JUZ) = ugz;
      const int sp = (pi(PSP,p) >= 0 && pi(PSP,p) < nsp) ? pi(PSP,p) : 0;
      pd(a,resample::JCAP) = rcap.Cap(m0sp(sp), lev);
      const int t = lt.LeafOwner(xp, yp, zp, am);
      if (t < 0) Kokkos::abort("3-D resampling: a pool cloud without a leaf");
      int b, q, cell;
      if (!patch_of(t, b, q, cell)) {
        Kokkos::abort("3-D resampling: a cloud in a block of another rank");
      }
      if (psub > 1) q = q*psub + cell;   // its cell in the patch
      pid(a,0) = q*nsp + sp;
      pid(a,1) = p;
      cptr(a) = coff(p);
      int e = coff(p);
      lt.ForEachCloudWeight(xp, yp, zp, code, am, [&](const int target, const Real w) {
        ctgt(e) = target; cwgt(e) = w; ++e;
      });
    });
    pd_ = pd; pid_ = pid; cptr_ = cptr; ctgt_ = ctgt; cwgt_ = cwgt;
  }
  // octant split of the crowded patches: every slot to the lowest-corner slot of its final cube
  // (own), with the cube's width there (nsz)
  static DvceArray1D<int> SplitTree(const DvceArray2D<int> &pid, const int npool, const int nbase,
                                    const int psub, const int nsp, const int nmbp,
                                    const DvceArray1D<int> &poff, const DvceArray1D<int> &kblk,
                                    const int psplit) {
    const int nslot = nbase*psub;
    DvceArray1D<int> nsz("rs3_split_size", (psub > 1) ? nslot : 1);
    int nsplit = 0;
    if (psub > 1) {
      DvceArray1D<int> pc("rs3_split_count", nslot), own("rs3_split_owner", nslot);
      Kokkos::deep_copy(own, -1);
      Kokkos::parallel_for("rs3_split_count", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
      KOKKOS_LAMBDA(const int a) {Kokkos::atomic_increment(&pc(pid(a,0)));});
      const int ps = psub;
      Kokkos::parallel_reduce("rs3_split_tree", Kokkos::RangePolicy<>(DevExeSpace(), 0, nbase),
      KOKKOS_LAMBDA(const int i, int &ns) {
        const int q = i/nsp, sp = i % nsp;
        int lo = 0, hi = nmbp;
        while (hi - lo > 1) {
          const int mid = (lo + hi)/2;
          if (poff(mid) <= q) lo = mid; else hi = mid;
        }
        const int k = kblk(lo);
        auto idx = [&](const int x, const int y, const int z) {
          return (q*ps + (z*k + y)*k + x)*nsp + sp;
        };
        int st[64][4], top = 0;
        st[top][0] = 0; st[top][1] = 0; st[top][2] = 0; st[top][3] = k; ++top;
        while (top > 0) {
          --top;
          const int x0 = st[top][0], y0 = st[top][1], z0 = st[top][2], w = st[top][3];
          int tot = 0;
          for (int z=z0; z<z0+w; ++z) {
            for (int y=y0; y<y0+w; ++y) for (int x=x0; x<x0+w; ++x) tot += pc(idx(x, y, z));
          }
          if (tot > psplit && w >= 2 && top + 8 <= 64) {
            const int h = w/2;
            if (w == k) ns += 1;
            for (int c=0; c<8; ++c) {
              st[top][0] = x0 + (c & 1)*h; st[top][1] = y0 + ((c >> 1) & 1)*h;
              st[top][2] = z0 + (c >> 2)*h; st[top][3] = h; ++top;
            }
          } else {
            for (int z=z0; z<z0+w; ++z) {
              for (int y=y0; y<y0+w; ++y) {
                for (int x=x0; x<x0+w; ++x) own(idx(x, y, z)) = idx(x0, y0, z0);
              }
            }
            nsz(idx(x0, y0, z0)) = w;
          }
        }
      }, nsplit);
      Kokkos::parallel_for("rs3_split_ids", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
      KOKKOS_LAMBDA(const int a) {
        const int o = own(pid(a,0));
        if (o < 0) Kokkos::abort("3-D resampling: a cell slot without a patch");
        pid(a,0) = o;
      });
    }
    return nsz;
  }
  // per patch: center and half widths of the center-of-mass rows (x, y, half x, half y, z, half z)
  static DvceArray2D<Real> Pgeo(const LT &lt, const int npatch, const int nsp, const int psub,
                                const int nmbp, const DvceArray1D<int> &poff,
                                const DvceArray1D<int> &kblk, const DvceArray1D<int> &nsz,
                                const int bnx1, const int bnx2) {
    DvceArray2D<Real> pgeo(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_pgeo"), npatch, 6);
    Kokkos::parallel_for("rs3_pgeo", Kokkos::RangePolicy<>(DevExeSpace(), 0, npatch),
    KOKKOS_LAMBDA(const int qs) {
      const int g = qs/nsp, q = g/psub, c = g % psub;
      int lo = 0, hi = nmbp;
      while (hi - lo > 1) {
        const int mid = (lo + hi)/2;
        if (poff(mid) <= q) lo = mid; else hi = mid;
      }
      const int b = lo, k = kblk(b), r = q - poff(b), nbx = bnx1/k, nby = bnx2/k;
      const int ip = r % nbx, jp = (r/nbx) % nby, kp = r/(nbx*nby);
      const Real d1 = lt.box(b,3), d2 = lt.box(b,4), d3 = lt.box(b,5);
      Real x0 = 0.0, y0 = 0.0, z0 = 0.0, w = k;
      if (psub > 1 && nsz(qs) > 0) {
        w = nsz(qs); x0 = c % k; y0 = (c/k) % k; z0 = c/(k*k);
      }
      pgeo(qs,0) = lt.box(b,0) + (ip*k + x0 + 0.5*w)*d1;
      pgeo(qs,1) = lt.box(b,1) + (jp*k + y0 + 0.5*w)*d2;
      pgeo(qs,2) = 0.5*w*d1; pgeo(qs,3) = 0.5*w*d2;
      pgeo(qs,4) = lt.box(b,2) + (kp*k + z0 + 0.5*w)*d3;
      pgeo(qs,5) = 0.5*w*d3;
    });
    return pgeo;
  }
};

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::ResampleCloudsT
//! \brief One resampling of the plain clouds, both traversals (the former
//! ResampleClouds 2-D body and ResampleClouds3D).  The pool (plain clouds below their cap
//! eta_L m0 / 2^(d level), the cold gate, the local event mask), patches of k^d cells inside one
//! MeshBlock with k = min(s 2^level, kc), split into 2^d sub-squares down to single cells while a
//! patch holds more than cloud_resample_patch_split clouds, and the rows of every patch: leaf
//! mass, momentum and feedback, the d center-of-mass rows and the six velocity second moments.
//! Per dimension (RKern; traits of each instance): 2-D packs the gas gather field at the start
//! (collective) and keeps the host solve (test_cloud_resample_device = false, the CPU default); 3-D packs it once the pool is
//! known (collective decision), resamples in batches of block patches
//! (cloud_resample_batch_pairs), splits a crowded patch into sub-patches (cloud_resample_patch_max),
//! screens the rank (cloud_resample_rank_screen) and adds the cross-moment rows
//! (cloud_resample_xv_rows).  Old 2-D restart files carry patch_max, rank_screen and batch_pairs,
//! which 2-D never applied: not applied.  Returns the number of clouds removed.

template <class LTT>
int DustGasDrag::ResampleCloudsT(const LTT &lt_in, const bool local) {
  using RK = RKern<LTT>;
  using T = CloudGeometry;
  constexpr bool k3 = (LeafApi<LTT>::kDim == 3);
  using Clock = std::chrono::steady_clock;
  particles::Particles *ppar = pmy_pack->ppart;
  Mesh *pmesh = pmy_pack->pmesh;
  const int npart = ppar->nprtcl_thispack;
  const auto lt = lt_in;
  // 3-D: the gas gather field is packed below, once the pool is known; the decision is
  // collective and the pack has a forward halo exchange, so every rank takes part, also one
  // without particles (a rank that returned early made the others fail in the MPI_Allreduce)
  auto gas_if_needed = [&](const int npool_mine) {
    int npool_max = npool_mine;
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &npool_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    if (npool_max >= 2) PackGasGather3D(pmy_pack->phydro->u0);
  };
  // 2-D: the gas velocity and its differences of every leaf of the current state, the owners'
  // values on the halo blocks, for the gather of the pool (the predictor's packed field).  Before
  // any return: the halo exchange is collective.
  if constexpr (!k3) PackGasGather(pmy_pack->phydro->u0);
  // the root cloud mass (reduced over the ranks): also before any return
  if (cloud_resample_m0 <= 0.0) EnsureRootCloudMass();
  if (npart == 0) {
    if constexpr (k3) gas_if_needed(0);
    return 0;
  }
  // the root cloud mass of every species (cap eta_L m0 / 2^(d level)): cloud_resample_m0 for all
  // of them, else the merge pass's per-species value.  The patches are also split by species, so
  // every species keeps its own leaf masses.  A species without such a value (no plain
  // level-0/1 cloud) has a cap of zero: its clouds stay out of the pool.
  const int nsp = std::max(1, nspecies);
  DvceArray1D<Real> m0sp(std::string(k3 ? "rs3_m0" : "rs_m0"), nsp);
  {
    auto mh = Kokkos::create_mirror_view(m0sp);
    bool any = false;
    for (int sp=0; sp<nsp; ++sp) {
      mh(sp) = (cloud_resample_m0 > 0.0) ? cloud_resample_m0
             : ((static_cast<int>(cloud_merge_mroot.size()) > sp) ? cloud_merge_mroot[sp] : 0.0);
      if (mh(sp) > 0.0) any = true;
    }
    if (!any) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl;
      if constexpr (k3) {
        std::cout << "cloud_resample needs the root cloud mass: set <dust>/test_cloud_resample_m0"
                  << std::endl;
      } else {
        std::cout << "cloud_resample needs the root cloud mass: no species has a plain level-0 or "
                  << "level-1 cloud; set <dust>/test_cloud_resample_m0" << std::endl;
      }
      std::exit(EXIT_FAILURE);
    }
    if constexpr (!k3) {
      static bool told = false;
      if (!told && global_variable::my_rank == 0) {
        for (int sp=0; sp<nsp; ++sp) {
          if (!(mh(sp) > 0.0)) {
            std::cout << "# NOTE (dust): species " << sp << " has no root cloud mass (no plain "
                      << "level-0 or level-1 cloud of positive mass): its clouds stay out of the "
                      << "resampling" << std::endl;
          }
        }
        told = true;
      }
    }
    Kokkos::deep_copy(m0sp, mh);
  }
  // the patches: inside one MeshBlock, k^d of its cells with k = min(s 2^l, kc) (s^d root cells on
  // the root level, up to the level where they reach kc^d cells, never more)
  const int s = cloud_resample_patch, kc = cloud_resample_patch_cells;
  const int nmbp = pmy_pack->nmb_thispack;
  const int bnx1 = k3 ? lt.nx1 : pmesh->mb_indcs.nx1, bnx2 = k3 ? lt.nx2 : pmesh->mb_indcs.nx2;
  const int bnx3 = k3 ? LeafApi<LTT>::Nx(lt, 2) : 1;
  std::vector<int> kblk_h(nmbp), poff_h(nmbp + 1, 0);   // block patches: k per block, offsets
  bool bad = (kc < 1);
  for (int b=0; b<nmbp && !bad; ++b) {
    const int lev = pmy_pack->pmb->mb_lev.h_view(b) - pmesh->root_level;
    int k = s;
    for (int l=0; l<lev && k < kc; ++l) k *= 2;
    k = std::min(k, kc);
    if (bnx1 % k != 0 || bnx2 % k != 0 || (k3 && bnx3 % k != 0)) bad = true;
    // the split halves the width down to one cell, so k must be a power of two
    if (cloud_resample_patch_split > 0 && (k & (k - 1)) != 0) bad = true;
    kblk_h[b] = k;
    poff_h[b + 1] = poff_h[b] + (k3 ? (bnx1/k)*(bnx2/k)*(bnx3/k) : (bnx1/k)*(bnx2/k));
  }
  if (bad) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << (k3 ? "3-D " : "") << "block patches of min(2 * 2^level, 4) cells must divide the "
                 "MeshBlock (and be "
                 "powers of two with test_cloud_resample_patch_split > 0)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  DvceArray1D<int> kblk(std::string(k3 ? "rs3_kblk" : "rs_kblk"), nmbp), poff(std::string(k3 ? "rs3_poff" : "rs_poff"), nmbp + 1);
  {
    auto kb = Kokkos::create_mirror_view(kblk);
    auto po = Kokkos::create_mirror_view(poff);
    for (int b=0; b<nmbp; ++b) kb(b) = kblk_h[b];
    for (int b=0; b<=nmbp; ++b) po(b) = poff_h[b];
    Kokkos::deep_copy(kblk, kb);
    Kokkos::deep_copy(poff, po);
  }
  // local resampling: the blocks of this rank made by the last regrid (no cycle since their
  // refinement) and every block of this rank whose box touches one of them (any rank, corners
  // and periodic images included); clouds anchored elsewhere stay out of the pool.  3-D also:
  // the blocks of this cycle's split events (cloud_split_resample)
  DvceArray1D<int> rmask(std::string(k3 ? "rs3_mask" : "rs_mask"), std::max(1, nmbp));
  if (local) {
    auto pmr = pmesh->pmr;
    const int ntot = pmesh->nmb_total;
    const auto &ms = pmesh->mesh_size;
    const Real lx = ms.x1max - ms.x1min, ly = ms.x2max - ms.x2min;
    const Real lz = k3 ? ms.x3max - ms.x3min : 0.0;
    auto box = [&](const int g, Real b[6]) {
      const auto &ll = pmesh->lloc_eachmb[g];
      const int lev = ll.level - pmesh->root_level;
      const Real w1 = lx/(pmesh->nmb_rootx1 << lev), w2 = ly/(pmesh->nmb_rootx2 << lev);
      b[0] = ms.x1min + ll.lx1*w1; b[1] = b[0] + w1;
      b[2] = ms.x2min + ll.lx2*w2; b[3] = b[2] + w2;
      if (k3) {
        const Real w3 = lz/(pmesh->nmb_rootx3 << lev);
        b[4] = ms.x3min + ll.lx3*w3; b[5] = b[4] + w3;
      } else {
        b[4] = b[5] = 0.0;
      }
    };
    const bool fresh_on = k3 ? r_fresh_blocks : true;
    std::vector<std::array<Real, 6>> fresh;
    for (int g=0; g<ntot && fresh_on; ++g) {
      // (every regrid of the event, cloud_event_dt; 0 for one regrid)
      if (pmr->ncyc_since_ref(g) <= amr_event_max_age) {
        Real b[6]; box(g, b); fresh.push_back({b[0], b[1], b[2], b[3], b[4], b[5]});
      }
    }
    const int oz0 = k3 ? -1 : 0, oz1 = k3 ? 1 : 0;
    auto mh = Kokkos::create_mirror_view(rmask);
    for (int m=0; m<nmbp; ++m) {
      Real b[6]; box(pmy_pack->gids + m, b);
      const Real e1 = 1.0e-9*(b[1] - b[0]), e2 = 1.0e-9*(b[3] - b[2]), e3 = 1.0e-9*(b[5] - b[4]);
      int on = 0;
      for (const auto &f : fresh) {
        for (int oz=oz0; oz<=oz1 && !on; ++oz) {
          for (int oy=-1; oy<=1 && !on; ++oy) {
            for (int ox=-1; ox<=1 && !on; ++ox) {
              const Real a0 = f[0] + ox*lx, a1 = f[1] + ox*lx, c0 = f[2] + oy*ly, c1 = f[3] + oy*ly;
              const Real d0 = f[4] + oz*lz, d1 = f[5] + oz*lz;
              if (a0 <= b[1] + e1 && b[0] <= a1 + e1 && c0 <= b[3] + e2 && b[2] <= c1 + e2 &&
                  (!k3 || (d0 <= b[5] + e3 && b[4] <= d1 + e3))) on = 1;   // touch
            }
          }
        }
        if (on) break;
      }
      // (3-D) the blocks of this cycle's split events (cloud_split_resample): the blocks of the
      // parents and the blocks the pieces landed in (PrepareSplitBlocks; not the static
      // neighbors: across a shear-periodic x1 face the pieces land in blocks shifted along x2,
      // and after a hold by the split budget several blocks away)
      if (k3 && !on && r_split_blocks && static_cast<int>(split_gid_flag.size()) == ntot) {
        on = (split_gid_flag[pmy_pack->gids + m] != 0) ? 1 : 0;
      }
      mh(m) = on;
    }
    Kokkos::deep_copy(rmask, mh);
  }
  const bool use_mask = local;
  // with cloud_resample_patch_split = N > 0 every block patch of k^d cells has one slot per cell
  // (kc^d slots); a patch, or a part of it, whose pool (one species) holds more than N clouds is
  // solved as its 2^d parts, recursively down to single cells; each final square (cube) is one
  // patch in the slot of its lowest cell
  const int psplit = cloud_resample_patch_split;
  const int psub = (psplit > 0) ? (k3 ? kc*kc*kc : kc*kc) : 1;
  const ResampleCapTable rcap = cloud_resample_cap;   // eta_L m0 / 2^(d L) per level
  auto pr = ppar->prtcl_rdata;
  auto pi = ppar->prtcl_idata;
  const int ncellb = RK::Ncell(this, lt);   // leaf cells of a block slot
  DvceArray1D<int> cnt(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(std::string(k3 ? "rs3_cnt" : "rs_cnt"))), npart);
  DvceArray1D<int> slot(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(std::string(k3 ? "rs3_slot" : "rs_slot"))), npart);
  DvceArray1D<int> coff(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(std::string(k3 ? "rs3_coff" : "rs_coff"))), npart);
  int npool = 0, nnz = 0;
  long long nnz64 = 0;
  double tot_b[2] = {0.0, 0.0}, cnt_b[3] = {0.0, 0.0, 0.0};
  // cold gate (cloud_resample_cold_alpha > 0): a block patch (one species) is cold when every
  // velocity component of its candidate clouds spans at most alpha H / tau (H the cell size of
  // its block, tau = min(ts, 1/omega), the velocity tolerance of stage X); a quiet state is left
  // alone (ResampleColdGateT)
  const Real calpha = cloud_resample_cold_alpha, comega = cloud_resample_omega;
  const int nqs = (calpha > 0.0) ? std::max(1, poff_h[nmbp]*nsp) : 1;
  DvceArray2D<Real> crange(std::string(k3 ? "rs3_cold_range" : "rs_cold_range"), nqs, 6);
  DvceArray1D<int> ccold(std::string(k3 ? "rs3_cold" : "rs_cold"), nqs);
  DvceArray1D<int> cq(std::string(k3 ? "rs3_cold_q" : "rs_cold_q"), (calpha > 0.0) ? std::max(1, npart) : 1);
  double cnt_cold = 0.0;
  if (calpha > 0.0) {
    RK::ColdGate(this, pmesh, lt, pr, pi, npart, nqs, nsp, nmbp, use_mask, rmask, rcap, m0sp,
                 calpha, comega, kblk, poff, bnx1, bnx2, crange, ccold, cq);
  }
  // cnt: number of (leaf, weight) entries of a pool cloud, -1 for the others; totals before;
  // lobed clouds, plain clouds above the cap, zero-mass slots (ResamplePoolFlagsT)
  ResamplePoolFlagsT<RK::kGuard>(lt, pr, pi, npart, cnt, use_mask, rmask, nmbp, nsp, rcap, m0sp,
                                 calpha, cq, ccold, ncellb, tot_b, cnt_b, cnt_cold);
  cloud_resample_cold_skips += static_cast<unsigned long long>(cnt_cold);
  // 3-D: batches of block patches (cloud_resample_batch_pairs): the (cloud, leaf cell) pairs of
  // the pool are held in tables with 32-bit offsets; a rank with more pairs resamples
  // consecutive ranges of its block patches (and species) one after the other.  Patches are
  // independent and the pool order within a patch is the same, so the result is that of one
  // pass (2.2-2.5e9 pairs per rank at L3 when clouds capped at L2 split at once).  ppat: the base
  // patch of a pool cloud.  2-D: one batch.
  const int nbase0 = std::max(1, poff_h[nmbp]*nsp);
  std::vector<std::array<int, 2>> batches;
  DvceArray1D<int> cntb = cnt;
  DvceArray1D<int> ppat;
  if constexpr (k3) {
    ppat = DvceArray1D<int>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_ppat"), npart);
    DvceArray1D<long long> pent("rs3_pent", nbase0);
    const int npool_all = RK::Ppat(lt, pr, pi, npart, nsp, nmbp, cnt, kblk, poff, bnx1, bnx2,
                                   ppat, pent);
    // the gas gather field (u0 velocities, with a forward halo exchange on several ranks) is only
    // needed when some rank resamples; the decision is collective because the halo exchange is
    gas_if_needed(npool_all);
    if (npool_all < 2) {
      ++cloud_resample_pass;
      return 0;
    }
    {
      auto ph = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pent);
      const long long cap = cloud_resample_batch_pairs;
      long long acc = 0, largest = 0;
      int q0 = 0;
      for (int q=0; q<nbase0; ++q) {
        if (ph(q) > static_cast<long long>(std::numeric_limits<int>::max())) {
          // where and how many, for the message: the pool clouds of the patch and their mean
          // position, the block and the level of the patch
          long long nq = 0;
          double sx = 0.0, sy = 0.0, sz = 0.0;
          Kokkos::parallel_reduce("rs3_bigpatch", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
          KOKKOS_LAMBDA(const int p, long long &n_, double &x_, double &y_, double &z_) {
            if (ppat(p) != q) return;
            ++n_;
            x_ += pr(IPX,p); y_ += pr(IPY,p); z_ += pr(IPZ,p);
          }, nq, sx, sy, sz);
          int mb = 0;
          while (mb + 1 < nmbp && poff_h[mb + 1] <= q/nsp) ++mb;
          const double rn = 1.0/static_cast<double>(std::max(nq, 1LL));
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                    << "resampling: one patch holds " << nq << " clouds of the resampling pool "
                    << "(below their mass cap and past the other gates) with " << ph(q)
                    << " (cloud, leaf cell) pairs: more than the 32-bit range of the weight tables ("
                    << std::numeric_limits<int>::max() << ")" << std::endl
                    << "  where: rank " << global_variable::my_rank << ", MeshBlock "
                    << pmy_pack->gids + mb << " (level "
                    << pmy_pack->pmb->mb_lev.h_view(mb) - pmesh->root_level << " above the root), "
                    << "species " << q % nsp << " (counted from 0), mean position of these clouds ("
                    << sx*rn << ", " << sy*rn << ", " << sz*rn << ")" << std::endl
                    << "  A patch is " << kblk_h[mb] << " x " << kblk_h[mb] << " x " << kblk_h[mb]
                    << " cells here and is not divided among the batches: a smaller "
                    << "<dust>/test_cloud_resample_batch_pairs does not help." << std::endl
                    << "  The pairs grow with the number of pool clouds in the patch and with their "
                    << "footprint on finer leaves.  One possible cause: a region that is already "
                    << "dense is refined abruptly (a restart that adds a refinement level or lowers "
                    << "a threshold of <dust>/amr_rho_refine_levels), so that its clouds split all "
                    << "at once." << std::endl
                    << "  Possible changes of the setup (none is certain to help): a restart from "
                    << "an earlier time, before the region is this dense; a higher threshold for the "
                    << "new level (the split may then only come later, at a higher density); "
                    << "<dust>/cloud_split_max_level, which stops the splitting at a coarser level "
                    << "(above it the clouds keep their mass and take the kernel of their leaf)."
                    << std::endl;
          std::exit(EXIT_FAILURE);
        }
        if (acc > 0 && acc + ph(q) > cap) {
          batches.push_back({q0, q});
          largest = std::max(largest, acc);
          q0 = q;
          acc = 0;
        }
        acc += ph(q);
      }
      batches.push_back({q0, nbase0});
      largest = std::max(largest, acc);
      // (cap is a target: a patch with more pairs than cap is a batch of its own; the hard limit is
      // the 32-bit range per batch, checked below)
      if (batches.size() > 1 || largest > cap) {
        std::cout << "# resampling (rank " << global_variable::my_rank << "): " << batches.size()
                  << " batches of block patches (target " << cap << " (cloud, leaf) pairs each, "
                  << "largest " << largest << ((largest > cap) ? ": one patch alone" : "") << ")"
                  << std::endl;
      }
    }
    cntb = DvceArray1D<int>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_cntb"), npart);
  } else {
    batches.push_back({0, nbase0});
  }
  int nremoved = 0;
  for (const auto &bt : batches) {
    if constexpr (k3) {
      const int bq0 = bt[0], bq1 = bt[1];
      Kokkos::parallel_for("rs3_cntb", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
      KOKKOS_LAMBDA(const int p) {
        cntb(p) = (cnt(p) >= 0 && ppat(p) >= bq0 && ppat(p) < bq1) ? cnt(p) : -1;
      });
    }
    Kokkos::parallel_scan(k3 ? "rs3_slot" : "rs_slot", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
    KOKKOS_LAMBDA(const int p, int &upd, const bool final) {
      if (final) slot(p) = (cntb(p) >= 0) ? upd : -1;
      upd += (cntb(p) >= 0) ? 1 : 0;
    }, npool);
    if (cloud_resample_tag_order && npool > 1) {
      // cloud_resample_order = tag: the pool in PTAG order, so that the streaming order inside a
      // patch does not depend on where the particles sit in the arrays (storage sorting, several
      // ranks); the CSR offsets follow the slots
      DvceArray1D<int> pofs(Kokkos::view_alloc(Kokkos::WithoutInitializing,
                                               std::string(k3 ? "rs3_pofs" : "rs_pofs")), npool);
      PoolInTagOrder(pi, slot, npart, npool, pofs);   // 64-bit tags
      Kokkos::parallel_scan(k3 ? "rs3_coff" : "rs_coff", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
      KOKKOS_LAMBDA(const int a, long long &upd, const bool final) {
        const int p = pofs(a);
        if (final) coff(p) = static_cast<int>(upd);
        upd += (cntb(p) > 0) ? cntb(p) : 0;
      }, nnz64);
    } else {
      Kokkos::parallel_scan(k3 ? "rs3_coff" : "rs_coff", Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
      KOKKOS_LAMBDA(const int p, long long &upd, const bool final) {
        if (final) coff(p) = static_cast<int>(upd);
        upd += (cntb(p) > 0) ? cntb(p) : 0;
      }, nnz64);
    }
    // the (cloud, leaf cell) pairs of the pool in 64 bits: above the 32-bit range the CSR offsets
    // would wrap (clouds capped at L2 on L5 leaves once asked for 1.7e7 TiB)
    if (nnz64 > static_cast<long long>(std::numeric_limits<int>::max())) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "resampling: " << nnz64 << " (cloud, leaf cell) pairs on this rank exceed the "
                << "32-bit range of the weight tables" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    nnz = static_cast<int>(nnz64);
    if (npool < 2) continue;   // (this batch; nothing to resample)
    // the pool table (x, y, m, v, ts, gathered gas velocity, cap (, z)), ids, CSR weights
    DvceArray2D<Real> pd;
    DvceArray2D<int> pid;
    DvceArray1D<int> cptr, ctgt;
    DvceArray1D<Real> cwgt;
    RK::Fill(this, pmesh, lt, pr, pi, npart, npool, nnz, nsp, nmbp, slot, coff, kblk, poff, psub,
             bnx1, bnx2, rcap, m0sp, pd, pid, cptr, ctgt, cwgt);
    const int nbase = poff_h[nmbp]*nsp;   // geometric patch x species
    const DvceArray1D<int> nsz = RK::SplitTree(pid, npool, nbase, psub, nsp, nmbp, poff, kblk,
                                               psplit);
    const int npatch = nbase*psub;   // (geometric patch x cell slot) x species
    const DvceArray2D<Real> pgeo = RK::Pgeo(lt, npatch, nsp, psub, nmbp, poff, kblk, nsz, bnx1,
                                            bnx2);
    if constexpr (k3) {
      const int ncell123 = ncellb;
      // the device solve, the pool in patch order
      DvceArray1D<std::int64_t> key(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_key"), npool);
      const std::int64_t npl = npool;
      Kokkos::parallel_for("rs3_key", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
      KOKKOS_LAMBDA(const int a) {key(a) = static_cast<std::int64_t>(pid(a,0))*npl + a;});
      Kokkos::sort(key);
      // sub-patches of the crowded patches (cloud_resample_patch_max): a patch of n > pmax pool
      // clouds becomes ns = ceil(n / pmax) sub-patches of consecutive clouds in the sorted order
      // (balanced sizes).  Every sub-patch keeps its own contributions to every row (leaf mass,
      // momentum and feedback, center of mass, second moments) and takes the geometry of its
      // patch, so the sum keeps all of them; the solves stay small and run in parallel.  (A single
      // cell of a dense core held 5e5 clouds at L3: one team solved it for 40 min.)
      const int pmax = cloud_resample_patch_max;
      DvceArray1D<int> pcnt("rs3_pcnt", npatch), pstart("rs3_pstart", npatch);
      DvceArray1D<int> qbase("rs3_qbase", npatch);
      Kokkos::parallel_for("rs3_pcnt", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
      KOKKOS_LAMBDA(const int k) {Kokkos::atomic_inc(&pcnt(static_cast<int>(key(k)/npl)));});
      auto nsub_of = [=] KOKKOS_FUNCTION (const int n) {
        return (pmax > 0 && n > pmax) ? (n + pmax - 1)/pmax : 1;
      };
      int npatch2 = 0;
      Kokkos::parallel_scan("rs3_qbase", Kokkos::RangePolicy<>(DevExeSpace(), 0, npatch),
      KOKKOS_LAMBDA(const int q, int &upd, const bool final) {
        if (final) qbase(q) = upd;
        upd += nsub_of(pcnt(q));
      }, npatch2);
      Kokkos::parallel_scan("rs3_pstart", Kokkos::RangePolicy<>(DevExeSpace(), 0, npatch),
      KOKKOS_LAMBDA(const int q, int &upd, const bool final) {
        if (final) pstart(q) = upd;
        upd += pcnt(q);
      });
      if (npatch2 != npatch) {
        int ncrowd = 0;
        Kokkos::parallel_reduce("rs3_ncrowd", Kokkos::RangePolicy<>(DevExeSpace(), 0, npatch),
        KOKKOS_LAMBDA(const int q, int &c) {if (nsub_of(pcnt(q)) > 1) ++c;}, ncrowd);
        std::cout << "# resampling (rank " << global_variable::my_rank << "): " << ncrowd
                  << " patches of more than " << pmax << " pool clouds solved as "
                  << ncrowd + npatch2 - npatch << " sub-patches" << std::endl;
      }
      DvceArray2D<Real> pgeo2 = pgeo;
      if (npatch2 != npatch) {
        pgeo2 = DvceArray2D<Real>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_pgeo2"),
                                  npatch2, 6);
        Kokkos::parallel_for("rs3_pgeo2", Kokkos::RangePolicy<>(DevExeSpace(), 0, npatch),
        KOKKOS_LAMBDA(const int q) {
          const int ns = nsub_of(pcnt(q));
          for (int j=0; j<ns; ++j) {
            for (int c=0; c<6; ++c) pgeo2(qbase(q) + j, c) = pgeo(q, c);
          }
        });
      }
      resample::DevicePatchProblem pb;
      pb.npool = npool; pb.npatch = npatch2;
      pb.qr_rows = (DUST_R_QR_COLUMNS == 0);
      pb.lx = lt.lx; pb.ly = lt.ly; pb.lz = lt.lz; pb.three = true; pb.pgeo = pgeo2;
      pb.rank_screen = cloud_resample_rank_screen;
      pb.pptr = DvceArray1D<int>("rs3_pptr", npatch2 + 1);
      DvceArray1D<int> sorder(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_sorder"), npool);
      DvceArray1D<int> scnt(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_scnt"), npool);
      auto pptr_d = pb.pptr;
      Kokkos::parallel_for("rs3_order", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
      KOKKOS_LAMBDA(const int k) {
        const int a = static_cast<int>(key(k) % npl), q = static_cast<int>(key(k)/npl);
        sorder(k) = a;
        scnt(k) = cptr(a + 1) - cptr(a);
        const int n = pcnt(q), ns = nsub_of(n);
        const int sub = (ns > 1) ? static_cast<int>(static_cast<std::int64_t>(k - pstart(q))*ns/n) : 0;
        Kokkos::atomic_inc(&pptr_d(qbase(q) + sub + 1));
      });
      Kokkos::parallel_scan("rs3_pptr", Kokkos::RangePolicy<>(DevExeSpace(), 0, npatch2 + 1),
      KOKKOS_LAMBDA(const int q, int &upd, const bool final) {
        upd += pptr_d(q);
        if (final) pptr_d(q) = upd;
      });
      pb.sptr = DvceArray1D<int>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_sptr"), npool + 1);
      auto sptr_d = pb.sptr;
      Kokkos::parallel_scan("rs3_sptr", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
      KOKKOS_LAMBDA(const int k, int &upd, const bool final) {
        if (final) sptr_d(k) = upd;
        upd += scnt(k);
        if (final && k == npl - 1) sptr_d(k + 1) = upd;
      });
      const int npd = RK::kNpd;
      pb.spd = DvceArray2D<Real>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_spd"), npool, npd);
      pb.stgt = DvceArray1D<int>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_stgt"), nnz);
      pb.swgt = DvceArray1D<Real>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_swgt"), nnz);
      auto spd_d = pb.spd; auto stgt_d = pb.stgt; auto swgt_d = pb.swgt;
      Kokkos::parallel_for("rs3_sfill", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
      KOKKOS_LAMBDA(const int k) {
        const int a = sorder(k);
        for (int c=0; c<npd; ++c) spd_d(k,c) = pd(a,c);
        int e = sptr_d(k);
        for (int j=cptr(a); j<cptr(a + 1); ++j) {stgt_d(e) = ctgt(j); swgt_d(e) = cwgt(j); ++e;}
      });
      // the patches for the cross-moment rows (cloud_resample_xv_rows, and for the audit's counts)
      DvceArray1D<int> xfl;
      if (cloud_resample_xv_rows != 0 || cloud_resample_xv_audit) {
        DvceArray1D<int> klev(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_xvlev"), npool);
        auto blev = lt.blev;
        const bool z3per = lt.x3per;
        const Real rdz = lt.root_dx3, z3min = lt.x3min, z3max = lt.x3max, ztol = 1.0e-12*lt.lz;
        Kokkos::parallel_for("rs3_xvlev", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
        KOKKOS_LAMBDA(const int k) {
          int lmin = 255;
          for (int e=sptr_d(k); e<sptr_d(k + 1); ++e) lmin = Kokkos::min(lmin, blev(stgt_d(e)/ncell123));
          const int cl = T::CloudLevel(pi(PLEV, pid(sorder(k), 1)));
          // bit 17: the support [z - ell, z + ell] crosses a physical x3 face (folded deposit)
          int fold = 0;
          if (!z3per) {
            const Real z = spd_d(k, resample::JZ), ell = rdz/static_cast<Real>(1 << cl);
            fold = (z - ell < z3min + ztol || z + ell > z3max - ztol) ? 1 : 0;
          }
          // bit 16: finer than one of its leaves
          klev(k) = (fold << 17) | ((cl > lmin) ? (1 << 16) : 0) | (cl << 8) | lmin;
        });
        xfl = DvceArray1D<int>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs3_xvflag"),
                               npatch2);
        auto pg = pb.pgeo;
        const Real plx = lt.lx, ply = lt.ly, plz = lt.lz;
        const Real rdx1 = lt.root_dx1, rdx2 = lt.root_dx2;
        Kokkos::parallel_for("rs3_xvflag", Kokkos::RangePolicy<>(DevExeSpace(), 0, npatch2),
        KOKKOS_LAMBDA(const int q) {
          int cmin = 255, cmax = -1, lmin = 255, own = 0, fold = 0;
          // the footprint about the patch center, unwrapped as in the rows: [lo, hi] per direction
          Real lo[3] = {1.0e300, 1.0e300, 1.0e300}, hi[3] = {-1.0e300, -1.0e300, -1.0e300};
          const Real per[3] = {plx, ply, plz}, cen[3] = {pg(q,0), pg(q,1), pg(q,4)};
          const Real rd[3] = {rdx1, rdx2, rdz};
          for (int k=pptr_d(q); k<pptr_d(q + 1); ++k) {
            const int cl = (klev(k) >> 8) & 255;
            cmin = Kokkos::min(cmin, cl);
            cmax = Kokkos::max(cmax, cl);
            lmin = Kokkos::min(lmin, klev(k) & 255);
            own |= (klev(k) >> 16) & 1;
            fold |= (klev(k) >> 17) & 1;
            for (int a=0; a<3; ++a) {
              Real d = spd_d(k, (a == 0) ? resample::JX : ((a == 1) ? resample::JY : resample::JZ)) - cen[a];
              if (a < 2 || z3per) d -= per[a]*Kokkos::floor(d/per[a] + 0.5);
              const Real ell = rd[a]/static_cast<Real>(1 << cl);
              lo[a] = Kokkos::fmin(lo[a], d - ell);
              hi[a] = Kokkos::fmax(hi[a], d + ell);
            }
          }
          // a footprint spanning a whole period (x1, x2; x3 when periodic): ambiguous unwrapping
          const bool amb = (hi[0] - lo[0] >= per[0]*(1.0 - 1.0e-12)) ||
                           (hi[1] - lo[1] >= per[1]*(1.0 - 1.0e-12)) ||
                           (z3per && hi[2] - lo[2] >= per[2]*(1.0 - 1.0e-12));
          const bool widths = (cmin == cmax && cmax <= lmin);
          // 0 unflagged (one cloud level L, every footprint leaf at level >= L, no x3 fold, an
          // unambiguous unwrapping); 3 a cloud finer than one of its own leaves; 2 several cloud
          // levels (otherwise); 4 only the boundary (an x3 fold or an ambiguous unwrapping).  The
          // solve uses != 0, the audit counts 2 ("mixed") and 4 ("boundary") separately
          xfl(q) = (widths && !fold && !amb) ? 0 : (own ? 3 : (!widths ? 2 : 4));
        });
      }
      DvceArray1D<double> mn("rs3_dev_mnew", npool);
      DvceArray2D<int> outi("rs3_dev_outi", npatch2, resample::NPC);
      DvceArray1D<double> outr("rs3_dev_outr", npatch2);
      double tim[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
      long long scr[2] = {0, 0};
      resample::SolvePatchesDevice(pb, mn, outi, outr, cloud_resample_device_mem_mb,
                                   cloud_resample_device_wide_team, tim, scr,
                                   cloud_resample_xv_rows, xfl, omega0 != 0.0, qshear);
      resample::PatchSummary dsum;
      resample::SummarizePatchesDevice(outi, outr, dsum);
      if (cloud_resample_xv_audit) {
        resample::AuditXVPatches(pb, mn, lt, omega0, qshear, xfl, rxv_acc);
        rxv_acc[20] = std::max(rxv_acc[20], dsum.resmax);
        rxv_acc[21] += static_cast<double>(dsum.nfall);
        rxv_acc[22] += static_cast<double>(dsum.npat);
        rxv_acc[23] += static_cast<double>(dsum.nred);
      }
      const int nremoved_b = static_cast<int>(dsum.pool - dsum.kept);
      nremoved += nremoved_b;
      if (nremoved_b > 0 || dsum.csteps > 0) {
        Kokkos::parallel_for("rs3_mass", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
        KOKKOS_LAMBDA(const int k) {pr(IPM, pid(sorder(k),1)) = mn(k);});
      }
    } else {
      // 2-D: the patch solves on the host (test_cloud_resample_device = false, the CPU default) or on
      // the device
      const int npd = RK::kNpd;
      const double lx = cloud_geometry.x1max - cloud_geometry.x1min;
      const double ly = cloud_geometry.x2max - cloud_geometry.x2min;
      std::vector<PatchInfo> infos;
      std::vector<int> order;
      std::vector<double> mnew;
      long long pool = 0, kept = 0, csteps = 0;
      DvceArray1D<Real> mdev;
      if (!cloud_resample_device) {
        infos.resize(npatch);
        auto pd_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pd);
        auto pgeo_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pgeo);
        auto pid_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pid);
        auto cptr_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), cptr);
        auto ctgt_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), ctgt);
        auto cwgt_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), cwgt);
        // host: clouds in patch order (counting sort), CSR in the same order
        std::vector<int> pptr(npatch + 1, 0);
        order.assign(npool, 0);
        for (int a=0; a<npool; ++a) ++pptr[pid_h(a,0) + 1];
        for (int q=0; q<npatch; ++q) pptr[q+1] += pptr[q];
        {
          std::vector<int> fill(pptr.begin(), pptr.end() - 1);
          for (int a=0; a<npool; ++a) order[fill[pid_h(a,0)]++] = a;
        }
        std::vector<double> spd(static_cast<std::size_t>(npool)*npd), swgt(nnz);
        mnew.assign(npool, 0.0);
        std::vector<int> sptr(npool + 1), stgt(nnz);
        sptr[0] = 0;
        for (int k=0; k<npool; ++k) {
          const int a = order[k];
          for (int c=0; c<npd; ++c) spd[static_cast<std::size_t>(k)*npd + c] = pd_h(a,c);
          int e = sptr[k];
          for (int j=cptr_h(a); j<cptr_h(a+1); ++j) {stgt[e] = ctgt_h(j); swgt[e] = cwgt_h(j); ++e;}
          sptr[k+1] = e;
        }
        std::atomic<int> next(0);
        const int nthread = std::max(1, std::min(cloud_resample_threads, npatch));
        auto worker = [&](const int) {
          Work ws;
          while (true) {
            const int q = next.fetch_add(1);
            if (q >= npatch) break;
            if (pptr[q+1] - pptr[q] < 1) continue;
            infos[q] = ResamplePatch(pptr[q], pptr[q+1], spd.data(), npd, sptr.data(), stgt.data(),
                                     swgt.data(), pgeo_h(q,0), pgeo_h(q,1), lx, ly, pgeo_h(q,2),
                                     pgeo_h(q,3), mnew.data(), ws);
          }
        };
        if (nthread == 1) {
          worker(0);
        } else {
          std::vector<std::thread> th;
          for (int t=0; t<nthread; ++t) th.emplace_back(worker, t);
          for (auto &t : th) t.join();
        }
        for (const auto &f : infos) {
          if (f.n == 0) continue;
          pool += f.n; kept += f.kept; csteps += f.steps_cap;
        }
      } else {
        // the pool in patch order on the device: the unique keys patch * npool + a, sorted (the
        // host's counting sort keeps the pool order inside a patch, so does this)
        DvceArray1D<std::int64_t> key(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs_key"), npool);
        const std::int64_t npl = npool;
        Kokkos::parallel_for("rs_key", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
        KOKKOS_LAMBDA(const int a) {key(a) = static_cast<std::int64_t>(pid(a,0))*npl + a;});
        Kokkos::sort(key);
        resample::DevicePatchProblem pb;
        pb.npool = npool; pb.npatch = npatch;
        if (DUST_R_DIAG && ProfOn()) pb.stage = DvceArray1D<unsigned long long>("rs_stage", resample::kNStage);
        pb.qr_rows = (DUST_R_QR_COLUMNS == 0);
        pb.lx = lx; pb.ly = ly; pb.pgeo = pgeo;
        pb.pptr = DvceArray1D<int>("rs_pptr", npatch + 1);
        DvceArray1D<int> sorder(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs_sorder"), npool);
        DvceArray1D<int> scnt(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs_scnt"), npool);
        auto pptr_d = pb.pptr;
        Kokkos::parallel_for("rs_order", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
        KOKKOS_LAMBDA(const int k) {
          const int a = static_cast<int>(key(k) % npl), q = static_cast<int>(key(k)/npl);
          sorder(k) = a;
          scnt(k) = cptr(a + 1) - cptr(a);
          Kokkos::atomic_inc(&pptr_d(q + 1));
        });
        Kokkos::parallel_scan("rs_pptr", Kokkos::RangePolicy<>(DevExeSpace(), 0, npatch + 1),
        KOKKOS_LAMBDA(const int q, int &upd, const bool final) {
          upd += pptr_d(q);
          if (final) pptr_d(q) = upd;
        });
        pb.sptr = DvceArray1D<int>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs_sptr"), npool + 1);
        auto sptr_d = pb.sptr;
        Kokkos::parallel_scan("rs_sptr", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
        KOKKOS_LAMBDA(const int k, int &upd, const bool final) {
          if (final) sptr_d(k) = upd;
          upd += scnt(k);
          if (final && k == npl - 1) sptr_d(k + 1) = upd;
        });
        pb.spd = DvceArray2D<Real>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs_spd"), npool, npd);
        pb.stgt = DvceArray1D<int>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs_stgt"), nnz);
        pb.swgt = DvceArray1D<Real>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rs_swgt"), nnz);
        auto spd_d = pb.spd; auto stgt_d = pb.stgt; auto swgt_d = pb.swgt;
        Kokkos::parallel_for("rs_sfill", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
        KOKKOS_LAMBDA(const int k) {
          const int a = sorder(k);
          for (int c=0; c<npd; ++c) spd_d(k,c) = pd(a,c);
          int e = sptr_d(k);
          for (int j=cptr(a); j<cptr(a + 1); ++j) {stgt_d(e) = ctgt(j); swgt_d(e) = cwgt(j); ++e;}
        });
        DvceArray1D<double> mn("rs_dev_mnew", npool);
        DvceArray2D<int> outi("rs_dev_outi", npatch, resample::NPC);
        DvceArray1D<double> outr("rs_dev_outr", npatch);
        double tim[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        resample::SolvePatchesDevice(pb, mn, outi, outr, cloud_resample_device_mem_mb,
                                     cloud_resample_device_wide_team, tim);
        if (pb.stage.extent(0) > 0) {   // stage clock (amr_profile)
          auto sh = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pb.stage);
          for (int c=0; c<resample::kNStage; ++c) resample::StageTotals()[c] += sh(c);
        }
        mdev = DvceArray1D<Real>("rs_mnew_dev", npool);
        auto mdv = mdev;
        Kokkos::parallel_for("rs_unsort", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
        KOKKOS_LAMBDA(const int k) {mdv(sorder(k)) = mn(k);});
        // the totals reduced on the device
        resample::PatchSummary dsum;
        resample::SummarizePatchesDevice(outi, outr, dsum);
        pool = dsum.pool; kept = dsum.kept; csteps = dsum.csteps;
      }
      const int nremoved_b = static_cast<int>(pool - kept);
      nremoved += nremoved_b;
      // device: new masses
      if (nremoved_b > 0 || csteps > 0) {
        if (cloud_resample_device) {
          auto mdv = mdev;
          Kokkos::parallel_for("rs_mass", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
          KOKKOS_LAMBDA(const int a) {pr(IPM, pid(a,1)) = mdv(a);});
        } else {
          Kokkos::View<double*, HostMemSpace> mh("rs_mnew_h", npool);
          for (int k=0; k<npool; ++k) mh(order[k]) = mnew[k];
          DvceArray1D<Real> md("rs_mnew", npool);
          Kokkos::deep_copy(md, mh);
          Kokkos::parallel_for("rs_mass", Kokkos::RangePolicy<>(DevExeSpace(), 0, npool),
          KOKKOS_LAMBDA(const int a) {pr(IPM, pid(a,1)) = md(a);});
        }
      }
    }
  }
  if (nremoved > 0) CompactResampledT<k3>(ppar, pmesh, npart);
  ++cloud_resample_pass;
  cloud_resample_removed += static_cast<unsigned long long>(nremoved);
  if (phst_track) phst_r_removed += static_cast<unsigned long long>(nremoved);
  return nremoved;
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::ResampleDue
//! \brief Is a resampling due at the start of this cycle?  Cycle mode:
//! every cloud_resample_interval cycles, as before.  Time mode: event k is planned at
//! t0 + k dt and runs at the first cycle that starts at or after that time (the mesh time at
//! the start of the cycle; the hydro time step is never changed for it).  A cycle that has
//! passed several planned times runs once; the others count as skipped, and the next event
//! is the first one planned after the time of this cycle.  The first event of a run is the
//! first planned time not earlier than its start; a restart continues from the schedule
//! record of the file when the origin and interval are unchanged, stops with an error when
//! they changed (unless cloud_resample_schedule_reset), and derives the next event from the
//! restart time when the file has no time-mode record.

bool DustGasDrag::ResampleDue() {
  Mesh *pmesh = pmy_pack->pmesh;
  if (!cloud_resample_by_time) return pmesh->ncycle % cloud_resample_interval == 0;
  const double t = pmesh->time, dt = cloud_resample_dt, t0 = cloud_resample_t0;
  // slack only against round-off of a step that ends exactly on a planned time
  auto eps = [](const double tk) { return 1.0e-12*std::fmax(1.0, std::fabs(tk)); };
  auto planned = [&](const long long k) { return t0 + static_cast<double>(k)*dt; };
  // number of the first planned time not earlier than tt
  auto first_at_or_after = [&](const double tt) {
    long long k = static_cast<long long>(std::ceil((tt - t0)/dt));
    if (k < 0) k = 0;
    while (k > 0 && planned(k - 1) >= tt - eps(planned(k - 1))) --k;
    while (planned(k) < tt - eps(planned(k))) ++k;
    return k;
  };
  if (cloud_resample_next < 0) {
    std::string how;
    if (cloud_resample_clock_restored && cloud_resample_t0_file == t0 &&
        cloud_resample_dt_file == dt) {
      cloud_resample_next = cloud_resample_next_file;
      how = "continued from the schedule record of the restart file";
    } else if (cloud_resample_clock_restored && !cloud_resample_schedule_reset) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "the restart file plans the resampling at t0 = " << cloud_resample_t0_file
                << " + k " << cloud_resample_dt_file << ", the input at t0 = " << t0 << " + k "
                << dt << "; set <dust>/cloud_resample_schedule_reset = true to change it"
                << std::endl;
      std::exit(EXIT_FAILURE);
    } else {
      cloud_resample_next = first_at_or_after(t);
      how = cloud_resample_clock_restored ? "reset at the restart: first planned time not earlier "
                                            "than the restart time"
          : cloud_resample_restarted ? "the restart file has no time-mode schedule record: first "
                                       "planned time not earlier than the restart time"
          : "first planned time not earlier than the start time";
    }
    if (global_variable::my_rank == 0) {
      std::cout << "# resampling schedule: time mode, omega0 = " << cloud_resample_omega
                << ", interval " << dt << " (code time), origin " << t0 << "; next event "
                << cloud_resample_next << " planned at " << planned(cloud_resample_next) << " ("
                << how << ")" << std::endl;
    }
  }
  const double tk = planned(cloud_resample_next);
  if (t < tk - eps(tk)) return false;
  // every planned time up to t (within the slack) is done with this one execution
  long long nxt = static_cast<long long>(std::floor((t - t0)/dt)) + 1;
  if (nxt < cloud_resample_next + 1) nxt = cloud_resample_next + 1;
  while (planned(nxt) <= t + eps(planned(nxt))) ++nxt;
  while (nxt > cloud_resample_next + 1 && planned(nxt - 1) > t + eps(planned(nxt - 1))) --nxt;
  const long long skipped = nxt - cloud_resample_next - 1;
  ++cloud_resample_events;
  cloud_resample_skipped += static_cast<unsigned long long>(skipped);
  cloud_resample_next = nxt;
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::MergeDue
//! \brief Is a merge pass due at the start of this cycle?  Cycle mode:
//! every cloud_merge_interval cycles (unchanged).  Time mode: at the planned times
//! t0 + k dt, by the rules of ResampleDue (first cycle that starts at or after the time; one
//! pass however many planned times a cycle passed).  Either way, during a burst (after a
//! regrid that removed blocks) also every cloud_merge_burst_interval cycles.

bool DustGasDrag::MergeDue() {
  Mesh *pmesh = pmy_pack->pmesh;
  bool due = false;
  if (!cloud_merge_by_time) {
    due = (pmesh->ncycle % cloud_merge_interval == 0);
  } else {
    const double t = pmesh->time, dt = cloud_merge_dt, t0 = cloud_merge_t0;
    auto eps = [](const double tk) { return 1.0e-12*std::fmax(1.0, std::fabs(tk)); };
    auto planned = [&](const long long k) { return t0 + static_cast<double>(k)*dt; };
    if (cloud_merge_next < 0) {
      long long k = static_cast<long long>(std::ceil((t - t0)/dt));
      if (k < 0) k = 0;
      while (k > 0 && planned(k - 1) >= t - eps(planned(k - 1))) --k;
      while (planned(k) < t - eps(planned(k))) ++k;
      cloud_merge_next = k;
    }
    if (t >= planned(cloud_merge_next) - eps(planned(cloud_merge_next))) {
      due = true;
      long long nxt = static_cast<long long>(std::floor((t - t0)/dt)) + 1;
      if (nxt < cloud_merge_next + 1) nxt = cloud_merge_next + 1;
      while (planned(nxt) <= t + eps(planned(nxt))) ++nxt;
      cloud_merge_next = nxt;
    }
  }
  if (pmesh->time < cloud_merge_burst_until && pmesh->ncycle % cloud_merge_burst_interval == 0) due = true;
  return due;
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::ResampleClouds
//! \brief One resampling of the plain clouds (see the file header).  Returns the number of
//! clouds removed.

int DustGasDrag::ResampleClouds(const bool local) {
  ++gravity_mass_epoch;   // R changes the deposited mass (gravity field reuse)
  if (cloud_dim == 3 && !cloud_resample_xv_audit) return ResampleClouds3D(local);
  if (cloud_dim == 3) {
    // cloud_resample_xv_audit: the totals before and after, the patch and leaf changes of the
    // solves (resample::AuditXVPatches), one line per pass (rank 0, reduced over the ranks)
    Mesh *pm = pmy_pack->pmesh;
    constexpr int NG = 17;
    double g0[NG], g1[NG];
    resample::AuditXVTotals(pmy_pack->ppart, pm->mesh_size, g0);
    for (double &a : rxv_acc) a = 0.0;
    const int removed = ResampleClouds3D(local);
    resample::AuditXVTotals(pmy_pack->ppart, pm->mesh_size, g1);
    double sum[2*NG];
    for (int c=0; c<NG; ++c) {sum[c] = g0[c]; sum[NG + c] = g1[c];}
    constexpr int NS = 23, NM = 15;
    const int isum[NS] = {0, 7, 8, 9, 10, 11, 14, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31, 34, 35,
                          36, 39, 40, 41};
    const int imax[NM] = {1, 2, 3, 4, 5, 6, 12, 13, 20, 24, 32, 33, 37, 38, 42};
    // the audit event: every rank calls ResampleClouds together, so this count agrees on all
    // ranks (cloud_resample_pass does not advance on a rank that returns early without clouds)
    ++rxv_events;
    double as[NS], mx[NM];
    for (int c=0; c<NS; ++c) as[c] = rxv_acc[isum[c]];
    for (int c=0; c<NM; ++c) mx[c] = rxv_acc[imax[c]];
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, sum, 2*NG, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, as, NS, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, mx, NM, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
    if (global_variable::my_rank == 0) {
      // J about the center of mass of the stored velocities (jcom) and the inertial J (jin: +
      // omega ((q - 1) S_xz, -S_yz, (1 - q) S_xx + S_yy) of the second moments about the COM;
      // = jcom without a shearing box), before (a) and after (b)
      const double om = omega0, qs = qshear;
      auto jcom = [](const double *g, double j[3]) {
        const double m = g[0];
        if (!(m > 0.0)) {j[0] = j[1] = j[2] = 0.0; return;}   // no clouds at all
        const double x[3] = {g[1]/m, g[2]/m, g[3]/m}, p[3] = {g[4], g[5], g[6]};
        j[0] = g[7] - (x[1]*p[2] - x[2]*p[1]);
        j[1] = g[8] - (x[2]*p[0] - x[0]*p[2]);
        j[2] = g[9] - (x[0]*p[1] - x[1]*p[0]);
      };
      auto jin = [&](const double *g, double j[3]) {
        jcom(g, j);
        if (!(g[0] > 0.0)) return;
        const double m = g[0], x = g[1]/m, y = g[2]/m, z = g[3]/m;
        const double sxx = g[11] - m*x*x, syy = g[12] - m*y*y, sxz = g[15] - m*x*z;
        const double syz = g[16] - m*y*z;
        j[0] += om*(qs - 1.0)*sxz; j[1] -= om*syz; j[2] += om*((1.0 - qs)*sxx + syy);
      };
      auto nrm3 = [](const double *v) {return std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);};
      double ja[3], jb[3], ia[3], ib[3];
      jcom(sum, ja); jcom(sum + NG, jb); jin(sum, ia); jin(sum + NG, ib);
      const double dj[3] = {jb[0] - ja[0], jb[1] - ja[1], jb[2] - ja[2]};
      const double di[3] = {ib[0] - ia[0], ib[1] - ia[1], ib[2] - ia[2]};
      const double dp[3] = {sum[NG + 4] - sum[4], sum[NG + 5] - sum[5], sum[NG + 6] - sum[6]};
      auto rel = [](const double a, const double b) {return (b > 0.0) ? a/b : 0.0;};
      char line[4096];
      std::snprintf(line, sizeof(line),
          "# R_XV_AUDIT event=%llu cycle=%d time=%.10e xv=%d n_pre=%.0f n_post=%.0f "
          "M=%.10e dM_rel=%.3e P=%.6e,%.6e,%.6e dP_abs=%.3e "
          "Jcom_pre=%.10e,%.10e,%.10e dJcom=%.6e,%.6e,%.6e dJcom_rel=%.3e "
          "Jin_pre=%.10e,%.10e,%.10e dJin=%.6e,%.6e,%.6e dJin_rel=%.3e "
          "patches=%.0f reduced=%.0f fallbacks=%.0f resmax=%.3e "
          "pmax_m=%.3e pmax_P=%.3e pmax_X=%.3e pmax_vv=%.3e pmax_xv=%.3e pmax_J=%.3e pmax_xx=%.3e "
          "sumJq=%.6e sum_absdJq=%.6e sum_dJq=%.6e,%.6e,%.6e "
          "sumJinq=%.6e sum_absdJinq=%.6e sum_dJinq=%.6e,%.6e,%.6e "
          "leaves=%.0f lmax_m=%.3e lmax_P=%.3e "
          "flagged=%.0f flagged_changed=%.0f umax_J=%.3e umax_xx=%.3e u_sum_absdJinq=%.6e "
          "mixed=%.0f mixed_changed=%.0f mmax_J=%.3e fmax_Jin=%.3e f_sum_absdJinq=%.6e "
          "boundary=%.0f boundary_changed=%.0f bmax_J=%.3e",
          static_cast<unsigned long long>(rxv_events), pm->ncycle, pm->time,
          cloud_resample_xv_rows, sum[10], sum[NG + 10], sum[0],
          rel(std::fabs(sum[NG] - sum[0]), sum[0]), sum[4], sum[5], sum[6], nrm3(dp),
          ja[0], ja[1], ja[2], dj[0], dj[1], dj[2], rel(nrm3(dj), nrm3(ja)),
          ia[0], ia[1], ia[2], di[0], di[1], di[2], rel(nrm3(di), nrm3(ia)),
          as[0], as[9], as[7], mx[8], mx[0], mx[1], mx[2], mx[3], mx[4], mx[5], mx[9],
          as[1], as[2], as[3], as[4], as[5], as[10], as[11], as[12], as[13], as[14],
          as[6], mx[6], mx[7], as[15], as[16], mx[10], mx[11], as[17], as[18], as[19], mx[12],
          mx[13], as[20], as[21], as[22], mx[14]);
      std::cout << line << std::endl;
    }
    return removed;
  }
  return ResampleCloudsT(leaf_traversal, local);
}

//----------------------------------------------------------------------------------------
//! \fn DustGasDrag::ResampleClouds3D
//! \brief ResampleClouds for 3-D refinable clouds: ResampleCloudsT on the 3-D traversal.

int DustGasDrag::ResampleClouds3D(const bool local) {return ResampleCloudsT(leaf_traversal3d, local);}

}  // namespace dust
