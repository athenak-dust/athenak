#ifndef DUST_DUST_SPECIES_HPP_
#define DUST_DUST_SPECIES_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dust_species.hpp
//! \brief The resolved dust species table: one parse of
//! the species keys of <dust> before the particles are allocated, shared by the particle
//! module, DustGasDrag, the problem generators and the outputs.
//!
//! Two groups of keys:
//!   stopping times   tau_s_N | stokes_N (Omega: <shearing_box>/omega0 or
//!                    <dust>/stokes_omega_ref) | species_distribution = powerlaw with
//!                    tau_s_min/max (or stokes_min/max) | species_distribution = continuous
//!                    (the same keys; see below)
//!   abundance and    epsilon_N | Z_N (with column_normalization = full_profile | domain)
//!   sampling         and ppc_N, or (powerlaw, continuous) epsilon | Z and ppc_per_species
//! The input index N is 1-based; species_id = N - 1.  (The legacy keys taus_N,
//! <problem>/eps_N, <dust>/dust_to_gas, <particles>/ppc and <problem>/dust_hp are no
//! longer read; a restart file written with them keeps its species record, see
//! CompareSpeciesRecords.)
//!
//! species_distribution = continuous: a continuous size distribution sampled by Monte Carlo,
//! dM/dln(tau_s) proportional to tau_s^mass_slope on [tau_min, tau_max] (mass_slope = 4 - p for
//! dN/ds ~ s^-p and tau_s ~ s, Epstein).  The range is cut into nspecies bins of equal width in
//! ln(tau_s) (the strata): bin N holds the mass of the distribution between its edges and
//! ppc_per_species particles per root cell, every particle with its own stopping time drawn
//! uniformly in ln(tau_s) inside the bin and the mass weight tau_s^mass_slope/<tau^mass_slope>_bin
//! (equal numbers of particles per ln(tau_s); the bin masses made exact after placement).  The
//! species id is the bin, so the per-species outputs are per bin; tau_s_N is the geometric bin
//! centre (the table entry only: the drag uses the particle's own value, <dust>/
//! stopping_time_mode = particle_static).
//! <dust>/continuous_sampling = equal_mass instead: the bins at the mass quantiles (every bin the
//! same mass), tau_s drawn from dM/dln(tau_s) ~ tau_s^mass_slope inside the bin (inverse CDF:
//! tau^a uniform), no weights, so every particle of the run has the same mass (equal H_p and
//! ppc); the number of particles per ln(tau_s) then follows tau_s^mass_slope.

#include <string>
#include <vector>

class ParameterInput;

namespace dust {

struct SpeciesTable {
  int nspecies = 1;
  // stopping times
  std::string tau_source;            // tau_s_N | stokes_N | powerlaw (...) | continuous (...)
  std::vector<double> tau_s;         // code time
  double omega_ref = 0.0;            // Omega of the Stokes numbers (0: none known)
  // abundance and sampling
  std::string abundance;             // epsilon | Z
  std::string column_normalization;  // Z: redraw | full_profile | domain
  std::vector<double> value;         // epsilon_N or Z_N
  std::vector<int> ppc;              // root ppc per species
  int ppc_total = 0;                 // sum of ppc
  bool powerlaw = false;
  bool continuous = false;           // species_distribution = continuous: the bins are strata
  bool equal_mass = false;           // continuous_sampling = equal_mass (else log_uniform)
  std::vector<double> tau_lo, tau_hi;   // continuous: the bin edges (code time)
  std::vector<double> wmean;         // continuous: <tau^mass_slope> over ln(tau) in each bin
  double mass_slope = 0.0, total = 0.0;   // power law / continuous: the slope and the total
  bool equal_ppc = false;            // every ppc_N the same (the interleaved layout)
  std::vector<double> hp;            // initial H_p per species (<problem>/H_p_N | H_p |
                                     // H_p_min+H_p_max); empty: none given

  bool Generated() const {return powerlaw || continuous;}
  // slot k (0 <= k < ppc_total) of a root cell: species and the index within the species.
  // Equal ppc: interleaved (k % nspecies); otherwise consecutive blocks.
  void SlotSpecies(const int k, int &s, int &kk) const;
  std::vector<int> Offsets() const;  // nspecies + 1 cumulative ppc (blocks layout)
  // "key = value" lines of the resolved table (pbin header, logs; prefix e.g. "# ")
  std::string Describe(const std::string &prefix) const;
  // the restart record species_table: ASCII, values with 17 digits
  std::string Record() const;
};

// the differences of two species_table records, one line per quantity ("" if they agree;
// numbers to a relative 1e-12, the rest exactly).  A record written with the legacy species
// keys (abundance legacy: no abundances, ppc or H_p stored) is compared in nspecies,
// omega_ref and the stopping times only.
std::string CompareSpeciesRecords(const std::string &file, const std::string &input);
// the record was written with the legacy species keys (abundance legacy)
bool LegacySpeciesRecord(const std::string &file);
// the root ppc of the run: with a <dust> block the sum of ppc_N, else <particles>/ppc (default 1,
// as the particle module reads it for other particle types)
double RootPpc(ParameterInput *pin);

// the table of this run (parsed on the first call; the particles' allocation calls it first)
const SpeciesTable &Species(ParameterInput *pin);
// a problem generator that gives every particle of a species the table's stopping time stops on
// species_distribution = continuous (per-particle stopping times)
void RequireDiscreteSpecies(ParameterInput *pin, const char *pgen);
// <problem>/H_p_N | H_p | H_p_min + H_p_max (required by a stratified set-up); per species
std::vector<double> SpeciesHp(ParameterInput *pin, const SpeciesTable &t);

}  // namespace dust
#endif  // DUST_DUST_SPECIES_HPP_
