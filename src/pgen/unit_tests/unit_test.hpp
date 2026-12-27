#ifndef PGEN_UNIT_TESTS_UNIT_TEST_HPP_
#define PGEN_UNIT_TESTS_UNIT_TEST_HPP_
//========================================================================================
// AthenaK astrophysical fluid dynamics & numerical relativity code
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file unit_test.hpp
//! \brief Runs the body of a unit-test problem generator: a check that throws ends the
//! program (all ranks) with an error, so that tst/run_test_suite.py reports it.

#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>

#include "athena.hpp"
#include "globals.hpp"

template <class Body>
void RunUnitTest(const char *name, Body &&body) {
  const auto precision = std::cout.precision(17);
  try {
    body();
  } catch (const std::exception &e) {
    std::cout << "### FATAL ERROR in unit test " << name << " (rank "
              << global_variable::my_rank << "): " << e.what() << std::endl;
#if MPI_PARALLEL_ENABLED
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);   // the other ranks may wait in a collective call
#endif
    std::exit(EXIT_FAILURE);
  }
  std::cout.precision(precision);
  if (global_variable::my_rank == 0) std::cout << "unit test " << name << ": PASS" << std::endl;
}

// the body of a test that is compiled only in double precision
inline void UnitTestNeedsDouble(const char *name) {
  std::cout << "### FATAL ERROR in unit test " << name
            << ": it needs a double-precision build" << std::endl;
  std::exit(EXIT_FAILURE);
}

#endif  // PGEN_UNIT_TESTS_UNIT_TEST_HPP_
