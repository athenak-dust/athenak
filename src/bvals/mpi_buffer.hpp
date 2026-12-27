#ifndef BVALS_MPI_BUFFER_HPP_
#define BVALS_MPI_BUFFER_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file mpi_buffer.hpp
//! \brief Size of device message buffers that follow the mesh.
//!
//! A CUDA-aware MPI may keep mappings of the message buffers of other GPUs on the node, and a
//! buffer that was freed can stay allocated on the device while a peer still maps it.  With
//! an adaptive mesh the buffers are therefore kept while they are large enough and grow with
//! a quarter of headroom.  Messages use offsets and lengths of their own, never the extent of
//! a buffer.

#include <cstddef>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"

// Keep the buffers: on with an adaptive mesh.  The hidden key
// <mesh_refinement>/test_mpi_buf_reuse = false restores the exact sizes (for comparisons):
// the rank-packed and orbital-advection buffers follow every mesh change, the cloud halo and
// shear buffers grow to each new maximum without headroom.
inline bool ReuseMPIBuffers(ParameterInput *pin, const Mesh *pm) {
  if (pin->DoesParameterExist("mesh_refinement", "test_mpi_buf_reuse")) {
    return pin->GetBoolean("mesh_refinement", "test_mpi_buf_reuse");
  }
  return pm->adaptive;
}

// Capacity of a buffer for need entries
inline std::size_t MPIBufferCapacity(const std::size_t need, const bool headroom) {
  return headroom ? need + need/4 : need;
}

// Reallocate a flat buffer that is too small for need entries (the contents are lost)
template <typename T>
void GrowMPIBuffer(DvceArray1D<T> &buf, const std::size_t need, const bool headroom) {
  if (buf.extent(0) >= need) return;
  Kokkos::realloc(buf, MPIBufferCapacity(need, headroom));
}

#endif  // BVALS_MPI_BUFFER_HPP_
