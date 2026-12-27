//========================================================================================
// AthenaK astrophysical fluid dynamics & numerical relativity code
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file sg_coarse_grid.cpp
//! \brief Unit test (<problem>/pgen_name = sg_coarse_grid): the self-gravity multigrid
//! with a vacuum above and below the box (mean gravity of a sheet, shear phases, root counts
//! that are not powers of two), and the guards of its coarsest direct solve.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"
#include "gravity/geometric_mg.hpp"
#include "gravity/vacuum_mesh.hpp"

#if SINGLE_PRECISION_ENABLED
void ProblemGenerator::SGCoarseGridUnit(ParameterInput *pin, const bool restart) {
  UnitTestNeedsDouble("sg_coarse_grid");
}
#else
namespace {
using namespace gravity;
using Vector = DvceArray1D<Real>;
void Check(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}
Real Sum(Real value) {
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE,&value,1,MPI_ATHENA_REAL,MPI_SUM,MPI_COMM_WORLD);
#endif
  return value;
}
HostCsr Dense(const std::vector<std::vector<Real>> &values, Real scale = 1) {
  HostCsr a;
  a.rows = a.cols = values.size(); a.rowptr.push_back(0);
  for (const auto &row : values) {
    for (int j = 0; j < a.cols; ++j) {
      a.colidx.push_back(j); a.values.push_back(scale*row[j]);
    }
    a.rowptr.push_back(a.values.size());
  }
  return a;
}
void RankChecks(int rank) {
  const std::vector<std::vector<Real>> connected{{2,-1,0,-1},{-1,2,-1,0},
                                               {0,-1,2,-1},{-1,0,-1,2}};
  for (Real scale : {Real(1.e-14),Real(1),Real(1.e14)}) {
    HostHierarchy h; h.constant_nullspace = true; h.matrices = {Dense(connected,scale)};
    SparseMultigrid solver(h);
    Vector phi("expected",solver.LocalSize()),rhs("rhs",solver.LocalSize()),
           x("solution",solver.LocalSize());
    auto host = Kokkos::create_mirror_view(phi);
    for (int i = 0; i < solver.LocalSize(); ++i) host(i) = solver.LocalBegin()+i-1.5;
    Kokkos::deep_copy(phi,host); Kokkos::deep_copy(x,0.);
    solver.ApplyMatrix(0,phi,rhs);
    const auto stats = solver.Solve(rhs,x,1.e-10,20,8);
    auto actual = Kokkos::create_mirror_view_and_copy(HostMemSpace(),x);
    Real error = 0;
    for (int i = 0; i < solver.LocalSize(); ++i) error += std::pow(actual(i)-host(i),2);
    Check(stats.converged && !stats.preconditioner_breakdown && Sum(error) < 1.e-20,
          "coarse rank guard depends on the physical matrix scale");
  }
  // Both invalid matrices have left/right constant nullspaces, but A+11^T/n
  // remains singular. The second has no zero columns: the pivot test is needed.
  const std::vector<std::vector<std::vector<Real>>> invalid{
      {{1,-1,0},{-1,1,0},{0,0,0}},
      {{1,-1,0,0},{-1,1,0,0},{0,0,1,-1},{0,0,-1,1}},
      {{1,-1,0,0},{-1,1+1.e-15,-1.e-15,0},
       {0,-1.e-15,1+1.e-15,-1},{0,0,-1,1}}};
  for (const auto &matrix : invalid) {
    bool refused = false;
    try {
      HostHierarchy h; h.constant_nullspace = true; h.matrices = {Dense(matrix)};
      SparseMultigrid solver(h);
    } catch (const std::runtime_error &error) {
      refused = std::string(error.what()).find("terminal") != std::string::npos;
    }
    Check(refused,"invalid coarse geometry did not fail collectively at setup");
  }
  // A single periodic cell has exactly the legitimate constant nullspace.
  HostHierarchy singleton; singleton.constant_nullspace = true;
  singleton.matrices = {Dense({{0}})};
  SparseMultigrid solver(singleton);
  if (rank == 0) std::cout << "terminal scale/nullspace guards PASS\n";
}
void VacuumMean(int rank, int ranks, bool shear, Real xlength,
                std::array<int,3> roots = {16,16,16}, std::array<int,3> block = {8,8,8}) {
  CompositeDomain domain;
  domain.ndim = 3; domain.root_counts = roots;
  domain.hi = {xlength,1,1}; domain.isolated_z = true;
  domain.shear_phase_updates = shear;
  std::vector<GravityPatch> patches;
  const std::array<int,3> count{roots[0]/block[0],roots[1]/block[1],roots[2]/block[2]};
  const std::array<Real,3> width{xlength/count[0],Real(1)/count[1],Real(1)/count[2]};
  for (int z = 0; z < count[2]; ++z) for (int y = 0; y < count[1]; ++y)
    for (int x = 0; x < count[0]; ++x) {
      const int refine = x == 0 && y == 0 && z == 0 ? 2 : 1;
      for (int k = 0; k < refine; ++k) for (int j = 0; j < refine; ++j)
        for (int i = 0; i < refine; ++i) {
          GravityPatch p;
          p.lo = {(x+Real(i)/refine)*width[0],(y+Real(j)/refine)*width[1],
                  (z+Real(k)/refine)*width[2]};
          for (int d = 0; d < 3; ++d) p.hi[d] = p.lo[d]+width[d]/refine;
          p.cells = block; p.gid = patches.size(); p.owner = p.gid%ranks;
          patches.push_back(p);
        }
    }
  auto extended = BuildVacuumMesh(patches,domain,ranks);
  domain = extended.domain;
  auto system = BuildGeometricHierarchy(extended.patches,domain,rank,ranks,true,true);
  Check(system.hierarchy.matrices.back().global_rows <= 128,"the coarsening stopped early");
  SparseMultigrid solver(system.hierarchy);
  std::vector<std::vector<int>> rows{system.fine_geometry->PhaseRows()};
  for (auto &g : system.coarse_geometry) rows.push_back(g->PhaseRows());
  solver.ConfigureHierarchyPhaseRows(rows,system.prolongation_phase_rows);
  for (Real phase : {Real(0),Real(-.0625+1.e-9),Real(-.0625),
                     Real(-.0625-1.e-9),Real(-1.02)}) {
    if (!shear && phase != 0) continue;
    domain.shear_offset = phase;
    std::vector<CsrRowUpdate> a,p;
    auto fine = system.fine_geometry->BuildPhaseUpdate(phase,true);
    a.push_back(fine.matrix);
    for (auto &g : system.coarse_geometry) a.push_back(g->BuildPhaseUpdate(phase,false).matrix);
    for (size_t l = 0; l < system.coarse_geometry.size(); ++l) {
      auto &f = l == 0 ? *system.fine_geometry : *system.coarse_geometry[l-1];
      p.push_back(BuildProlongationPhaseUpdate(f,*system.coarse_geometry[l],domain,rank,
                                               system.prolongation_phase_rows[l]));
    }
    solver.UpdateHierarchyPhaseRows(a,p);
    // Construct the actual physical mean-sheet RHS independently of A*phi:
    // rho=1 in the source domain, rho=0 outside, outward flux 0.05 at both walls.
    // Rebuild only the fine metadata/BC rows so this check uses the current phase.
    auto source = system.fine_geometry->BuildSystem(true);
    Vector rhs("mean_rhs",solver.LocalSize()),x("mean_phi",solver.LocalSize()),
           product("Aphi",solver.LocalSize());
    auto host = Kokkos::create_mirror_view(rhs);
    for (int i = 0; i < solver.LocalSize(); ++i) {
      const Real z = source.cells[i].center[2];
      host(i) = z > 0 && z < 1 ? -.1*source.volume[i] : 0.;
      for (int k = source.boundary_rhs.rowptr[i]; k < source.boundary_rhs.rowptr[i+1]; ++k)
        host(i) += .05*source.boundary_rhs.values[k];
    }
    Kokkos::deep_copy(rhs,host); Kokkos::deep_copy(x,0.);
    const auto stats = solver.Solve(rhs,x,1.e-10,150,24);
    solver.ApplyMatrix(0,x,product);
    auto actual = Kokkos::create_mirror_view_and_copy(HostMemSpace(),product);
    Real e2 = 0, b2 = 0;
    for (int i = 0; i < solver.LocalSize(); ++i) {
      e2 += std::pow(actual(i)-host(i),2); b2 += host(i)*host(i);
    }
    const Real residual = std::sqrt(Sum(e2)/Sum(b2));
    Check(stats.converged && !stats.preconditioner_breakdown && residual <= 1.e-10,
          "C1/vacuum mean solve failed or true residual disagrees");
    if (rank == 0) std::cout << "C1 mean shear=" << shear << " Lx=" << xlength
        << " roots=" << roots[0] << 'x' << roots[1] << 'x' << roots[2]
        << " phase=" << phase << " iterations=" << stats.iterations
        << " true_residual=" << residual << '\n';
  }
}
// Flat patches of 16x8x8 cells on 80x56x8 root cells: with 5 and 7 patches per axis the merging
// of the one-cell patches must not stop early (it did at more than 128 rows).
void OddRoots(int rank, int ranks) {
  CompositeDomain domain;
  domain.ndim = 3; domain.root_counts = {80,56,8}; domain.isolated_z = true;
  std::vector<GravityPatch> patches;
  for (int y = 0; y < 7; ++y) for (int x = 0; x < 5; ++x) {
    GravityPatch p;
    p.lo = {Real(x)/5,Real(y)/7,0}; p.hi = {Real(x+1)/5,Real(y+1)/7,1};
    p.cells = {16,8,8}; p.gid = patches.size(); p.owner = p.gid%ranks;
    patches.push_back(p);
  }
  auto extended = BuildVacuumMesh(patches,domain,ranks);
  auto system = BuildGeometricHierarchy(extended.patches,extended.domain,rank,ranks,true,true);
  const auto rows = system.hierarchy.matrices.back().global_rows;
  Check(rows <= 128,"the coarsening of odd root counts stopped early");
  if (rank == 0) std::cout << "odd roots 80x56x8: " << system.hierarchy.matrices.size()
                           << " levels, " << rows << " rows on the last\n";
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::SGCoarseGridUnit()

void ProblemGenerator::SGCoarseGridUnit(ParameterInput *pin, const bool restart) {
  RunUnitTest("sg_coarse_grid", [] {
    const int rank = global_variable::my_rank, ranks = global_variable::nranks;
    RankChecks(rank);
    VacuumMean(rank,ranks,false,1);
    VacuumMean(rank,ranks,true,1);
    VacuumMean(rank,ranks,true,.25);
    // 3 and 5 root patches per axis, a tall patch next to 8-cell exterior tiles
    VacuumMean(rank,ranks,true,1,{24,40,16});
    VacuumMean(rank,ranks,true,1,{40,24,32},{8,8,32});
    OddRoots(rank,ranks);
  });
}
#endif  // SINGLE_PRECISION_ENABLED
