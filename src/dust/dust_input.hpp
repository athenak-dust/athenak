#ifndef DUST_DUST_INPUT_HPP_
#define DUST_DUST_INPUT_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dust_input.hpp
//! \brief Input keys of the dust module that the mesh and boundary classes read before the
//! dust module exists: <dust>/amr_pic (how the dust particles live on a refined mesh), the
//! hidden test_ keys, and the keys renamed in this release (RenamedKeys: a restart file of an
//! earlier code keeps its stored values under the new names).

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <list>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "globals.hpp"
#include "parameter_input.hpp"

namespace dust {

// <dust>/amr_pic: refinable_cloud (default on a refined mesh) or instant_switch (point particles,
// TSC on the block that owns them, ghost deposits remapped to the leaves).  On a uniform mesh the
// point particles deposit by TSC (none); amr_pic = refinable_cloud selects the cloud path there
// too (exact TSC clouds, a reference with the coupling of the mixed-resolution runs).
enum class AmrPic {none, refinable_cloud, instant_switch};

// The method of <dust>/amr_pic on this mesh, without printing (the dust module prints the
// notes).
inline AmrPic ResolveAmrPic(ParameterInput *pin, const bool multilevel) {
  auto fatal = [](const std::string &msg) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << msg << std::endl;
    std::exit(EXIT_FAILURE);
  };
  const bool given = pin->DoesParameterExist("dust", "amr_pic");
  std::string v = given ? pin->GetString("dust", "amr_pic") : "";
  // (older input and restart files name instant_switch owner_overlap)
  if (v == "owner_overlap") v = "instant_switch";
  if (given && v != "refinable_cloud" && v != "instant_switch") {
    fatal("<dust>/amr_pic = '" + v + "' not recognized (refinable_cloud or instant_switch)");
  }
  if (v == "refinable_cloud") return AmrPic::refinable_cloud;
  if (v == "instant_switch") return multilevel ? AmrPic::instant_switch : AmrPic::none;
  if (v == "none") return AmrPic::none;
  return multilevel ? AmrPic::refinable_cloud : AmrPic::none;
}

// <dust>/amr_density_trigger: the dust-density refinement trigger.  Default:
// on when amr_rho_refine or amr_rho_refine_levels is given; false turns it off.  The value is
// added to the parameters, so a restart keeps the value of the run that wrote the file.
inline bool GetAmrDensityTrigger(ParameterInput *pin) {
  return pin->GetOrAddBoolean("dust", "amr_density_trigger",
                              pin->DoesParameterExist("dust", "amr_rho_refine") ||
                              pin->DoesParameterExist("dust", "amr_rho_refine_levels"));
}

// A hidden test_ key: read only when given, never added to the parameters (nor to the restart
// header), so that the parameter dump of the default runs does not list it.
inline bool TestKeyBool(ParameterInput *pin, const char *block, const char *key, bool def) {
  return pin->DoesParameterExist(block, key) ? pin->GetBoolean(block, key) : def;
}
inline int TestKeyInt(ParameterInput *pin, const char *block, const char *key, int def) {
  return pin->DoesParameterExist(block, key) ? pin->GetInteger(block, key) : def;
}
inline Real TestKeyReal(ParameterInput *pin, const char *block, const char *key, Real def) {
  return pin->DoesParameterExist(block, key) ? pin->GetReal(block, key) : def;
}
inline std::string TestKeyString(ParameterInput *pin, const char *block, const char *key,
                                 const std::string &def) {
  return pin->DoesParameterExist(block, key) ? pin->GetString(block, key) : def;
}

[[noreturn]] inline void InputFatal(const std::string &msg) {
  std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl << msg
            << std::endl;
  std::exit(EXIT_FAILURE);
}

// a boolean as ParameterInput::GetBoolean reads it: a leading 0 or 1 as an integer, else true /
// false in any case (anything else reads as false)
inline bool AthenaBool(const std::string &v) {
  if (v.compare(0, 1, "0") == 0 || v.compare(0, 1, "1") == 0) return std::atoi(v.c_str()) != 0;
  std::string l = v;
  for (char &c : l) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return l == "true";
}
inline bool LooksBool(const std::string &v) {
  std::string l = v;
  for (char &c : l) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return l == "true" || l == "false" || l == "0" || l == "1";
}

// the shortest of 15 / 17 significant digits that reads back as the same number
inline std::string RealWord(const Real x) {
  for (const int p : {15, 17}) {
    std::ostringstream s;
    s << std::setprecision(p) << x;
    if (static_cast<Real>(std::strtod(s.str().c_str(), nullptr)) == x || p == 17) return s.str();
  }
  return "";
}

inline std::vector<std::string> SplitWords(const std::string &s) {
  std::vector<std::string> w;
  std::istringstream is(s);
  std::string t;
  while (is >> t) w.push_back(t);
  return w;
}

// <dust>/test_resample_after_regrid (hidden): the resampling after the regrids (default off: the
// planned G and R cover them).  Value: off | local | global, then optionally the word derefine
// (also after a regrid that only deleted blocks) and a number dt > 0 (the regrids of dt / omega0
// after the first one are handled together).  local resamples the blocks the regrid made and
// their neighbors, global every block.  Example: test_resample_after_regrid = local derefine 0.05.
// It replaces cloud_resample_after_regrid, cloud_resample_event_local,
// cloud_resample_after_derefine and cloud_event_dt_omega.
struct ResampleAfterRegrid {
  bool on = false, local = true, derefine = false;
  Real dt_omega = 0.0;
  bool operator==(const ResampleAfterRegrid &o) const {
    return on == o.on && (!on || (local == o.local && derefine == o.derefine &&
                                  dt_omega == o.dt_omega));
  }
  std::string Str() const {
    if (!on) return "off";
    std::ostringstream s;
    s << (local ? "local" : "global");
    if (derefine) s << " derefine";
    if (dt_omega > 0.0) s << " " << RealWord(dt_omega);
    return s.str();
  }
  static ResampleAfterRegrid Parse(const std::string &v) {
    ResampleAfterRegrid r;
    const std::vector<std::string> w = SplitWords(v);
    const std::string bad = "<dust>/test_resample_after_regrid = '" + v + "' not recognized "
        "(off, or local / global followed optionally by derefine and a number dt > 0)";
    if (w.empty()) InputFatal(bad);
    if (w[0] == "off" || w[0] == "false") {
      if (w.size() > 1) InputFatal(bad);
      return r;
    }
    if (w[0] != "local" && w[0] != "global") InputFatal(bad);
    r.on = true;
    r.local = (w[0] == "local");
    for (std::size_t i = 1; i < w.size(); ++i) {
      if (w[i] == "derefine") {r.derefine = true; continue;}
      char *end = nullptr;
      const double d = std::strtod(w[i].c_str(), &end);
      if (end == w[i].c_str() || *end != '\0' || !(d > 0.0)) InputFatal(bad);
      r.dt_omega = static_cast<Real>(d);
    }
    return r;
  }
};

// <dust>/test_merge_after_derefine (hidden): G every `interval` cycles during dt / omega0 after
// each regrid that deleted blocks (default off).  Value: off | dt [interval] (interval default 50).
// It replaces cloud_merge_burst_dt_omega and cloud_merge_burst_interval.
struct MergeAfterDerefine {
  Real dt_omega = 0.0;
  int interval = 50;
  bool operator==(const MergeAfterDerefine &o) const {
    return dt_omega == o.dt_omega && (!(dt_omega > 0.0) || interval == o.interval);
  }
  std::string Str() const {
    if (!(dt_omega > 0.0)) return "off";
    std::ostringstream s;
    s << RealWord(dt_omega) << " " << interval;
    return s.str();
  }
  static MergeAfterDerefine Parse(const std::string &v) {
    MergeAfterDerefine m;
    const std::vector<std::string> w = SplitWords(v);
    const std::string bad = "<dust>/test_merge_after_derefine = '" + v + "' not recognized "
        "(off, or dt > 0 followed optionally by an interval >= 1)";
    if (w.empty() || w.size() > 2) InputFatal(bad);
    if (w[0] == "off" || w[0] == "false" || w[0] == "0") {
      if (w.size() > 1) InputFatal(bad);
      return m;
    }
    char *end = nullptr;
    const double d = std::strtod(w[0].c_str(), &end);
    if (end == w[0].c_str() || *end != '\0' || !(d > 0.0)) InputFatal(bad);
    m.dt_omega = static_cast<Real>(d);
    if (w.size() == 2) {
      const long n = std::strtol(w[1].c_str(), &end, 10);
      if (end == w[1].c_str() || *end != '\0' || n < 1 || n > std::numeric_limits<int>::max()) {
        InputFatal(bad);
      }
      m.interval = static_cast<int>(n);
    }
    return m;
  }
};

// <dust>/test_canonical_order (hidden, diagnostic): off (default), or the words resample_tag (the
// R pool in PTAG order, independent of the storage order) and / or sort_random (the cloud sort
// applies a random permutation).  It replaces cloud_resample_order = tag and cloud_sort_order =
// random (the defaults array and linear are fixed).
struct CanonicalOrder {
  bool resample_tag = false, sort_random = false;
  bool operator==(const CanonicalOrder &o) const {
    return resample_tag == o.resample_tag && sort_random == o.sort_random;
  }
  std::string Str() const {
    if (!resample_tag && !sort_random) return "off";
    if (resample_tag && sort_random) return "resample_tag sort_random";
    return resample_tag ? "resample_tag" : "sort_random";
  }
  static CanonicalOrder Parse(const std::string &v) {
    CanonicalOrder c;
    const std::vector<std::string> w = SplitWords(v);
    const std::string bad = "<dust>/test_canonical_order = '" + v + "' not recognized (off, or "
        "resample_tag and / or sort_random)";
    if (w.empty()) InputFatal(bad);
    if (w.size() == 1 && (w[0] == "off" || w[0] == "false")) return c;
    for (const auto &t : w) {
      if (t == "resample_tag") c.resample_tag = true;
      else if (t == "sort_random") c.sort_random = true;
      else InputFatal(bad);
    }
    return c;
  }
};

// The (block, key) -> value pairs of a restart file's header, recorded in main() before an input
// file given with -i is read (RecordRestartHeader).
inline std::map<std::pair<std::string, std::string>, std::string> &RestartHeaderKeys() {
  static std::map<std::pair<std::string, std::string>, std::string> m;
  return m;
}
inline void RecordRestartHeader(ParameterInput *pin) {
  for (auto &blk : pin->block) {
    for (auto &l : blk.line) RestartHeaderKeys()[{blk.block_name, l.param_name}] = l.param_value;
  }
}
// The resampling mode a restart file plans (from its header as written, before -i and the command
// line): 1 physical time, 0 cycles, -1 none (a new run, or no R keys stored).  An older file's
// cloud_resample_schedule decides; else the key of the mode it stores.
inline int HeaderResampleMode() {
  const auto &h = RestartHeaderKeys();
  auto has = [&h](const char *k) {return h.count({"dust", k}) != 0;};
  auto it = h.find({"dust", "cloud_resample_schedule"});
  if (it != h.end()) return it->second == "time" ? 1 : 0;
  if (has("cloud_resample_dt") || has("cloud_resample_dt_omega")) return 1;
  if (has("cloud_resample_interval")) return 0;
  return -1;
}
// How explicit a given key is: 3 set on the command line, 2 given in an input file (a new run, or
// an -i file at a restart that adds or changes it), 1 stored by a restart file as given by the
// run that wrote it, 0 a run-time default stored by a restart file, -1 absent.
inline std::set<std::pair<std::string, std::string>> &CommandLineKeys();
inline int GivenRank(ParameterInput *pin, const std::string &block, const std::string &key) {
  for (auto &blk : pin->block) {
    if (blk.block_name != block) continue;
    const InputLine *pl = blk.GetPtrToLine(key);
    if (pl == nullptr) return -1;
    if (CommandLineKeys().count({block, key}) != 0) return 3;
    auto it = RestartHeaderKeys().find({block, key});
    if (it == RestartHeaderKeys().end() || it->second != pl->param_value) return 2;
    return pl->param_comment.find("Default value added at run time") != std::string::npos ? 0 : 1;
  }
  return -1;
}
inline void EraseKey(ParameterInput *pin, const std::string &block, const std::string &key) {
  for (auto &blk : pin->block) {
    if (blk.block_name != block) continue;
    blk.line.remove_if([&key](const InputLine &l) {return l.param_name == key;});
  }
}

// The keys renamed in this release (hidden test_ keys, same meaning): (block,
// old name, new name).  RenamedKeys maps an old name of an input, the command line or a restart
// header onto the new one, so that a restart file of an earlier code continues with the values it
// stores (also its run-time defaults: e.g. the sort and order intervals, which set the order of
// the G / R decisions, or cloud_resample_m0, which also enters the IMEX amortization).
inline const std::vector<std::tuple<const char *, const char *, const char *>> &RenamedKeyList() {
  static const std::vector<std::tuple<const char *, const char *, const char *>> list = {
      // automatic choices of the R solves, the deposits and the orderings
      {"dust", "cloud_resample_device", "test_cloud_resample_device"},
      {"dust", "cloud_resample_device_mem_mb", "test_cloud_resample_device_mem_mb"},
      {"dust", "cloud_resample_device_wide_team", "test_cloud_resample_device_wide_team"},
      {"dust", "cloud_resample_threads", "test_cloud_resample_threads"},
      {"dust", "cloud_resample_m0", "test_cloud_resample_m0"},
      {"dust", "cloud_resample_batch_pairs", "test_cloud_resample_batch_pairs"},
      {"dust", "amr_rho_device", "test_amr_rho_device"},
      {"dust", "point_sort_interval", "test_point_sort_interval"},
      {"dust", "cloud_sort_interval", "test_cloud_sort_interval"},
      {"dust", "cloud_order_interval", "test_cloud_order_interval"},
      {"dust", "cloud_halo_coarser", "test_cloud_halo_coarser"},
      {"dust", "x3_ghost_deposit", "test_x3_ghost_deposit"},
      // the tolerances of drag_solver = pcg, a prototype switch
      {"dust", "drag_rtol", "test_drag_rtol"}, {"dust", "drag_atol", "test_drag_atol"},
      {"dust", "drag_iter_max", "test_drag_iter_max"},
      {"dust", "gamma_switch", "test_gamma_switch"},
      {"mesh_refinement", "prolong_amplitude_eps", "test_prolong_amplitude_eps"},
      {"shearing_box", "flux_correct", "test_flux_correct"},
      // self-gravity: automatic thread and prefetch choices, the production defaults
      {"gravity", "phase_threads", "test_phase_threads"},
      {"gravity", "setup_threads", "test_setup_threads"},
      {"gravity", "phase_prefetch", "test_phase_prefetch"},
      {"gravity", "rebuild_prefetch", "test_rebuild_prefetch"},
      {"gravity", "kdk_reuse", "test_kdk_reuse"}, {"gravity", "guess", "test_guess"},
      {"gravity", "energy_source", "test_energy_source"}};
  return list;
}

// <gravity>/test_sg_report (hidden, diagnostics): words template_check, mem, level, solve (one
// line per solve) and profile (the setup and solve timers), separated by blanks or commas.  solve
// and profile replace report_each_solve and profile.
struct SgReport {
  std::set<std::string> w;
  bool operator==(const SgReport &o) const {return w == o.w;}
  std::string Str() const {
    if (w.empty()) return "off";
    std::string s;
    for (const auto &x : w) s += (s.empty() ? "" : " ") + x;
    return s;
  }
  static SgReport Parse(const std::string &v) {
    std::string t = v;
    for (char &c : t) if (c == ',') c = ' ';
    SgReport r;
    for (const auto &x : SplitWords(t)) {
      if (x == "off" || x == "false") continue;
      if (x != "template_check" && x != "mem" && x != "level" && x != "solve" && x != "profile") {
        InputFatal("<gravity>/test_sg_report = '" + v + "' not recognized (template_check, mem, "
                   "level, solve, profile)");
      }
      r.w.insert(x);
    }
    return r;
  }
};
// report_each_solve / profile -> the words solve / profile of test_sg_report.  The words combine
// (an old key true adds its word to the other words given); an old key false removes its word
// only when it is more explicit than test_sg_report (MergeSgReport)
inline void MergeSgReport(ParameterInput *pin, std::string &note) {
  const bool given = pin->DoesParameterExist("gravity", "test_sg_report");
  const int rn = given ? GivenRank(pin, "gravity", "test_sg_report") : -1;
  SgReport r = given ? SgReport::Parse(pin->GetString("gravity", "test_sg_report")) : SgReport();
  std::string list;
  for (const char *k : {"report_each_solve", "profile"}) {
    if (!pin->DoesParameterExist("gravity", k)) continue;
    const std::string v = pin->GetString("gravity", k);
    list += std::string(list.empty() ? "" : ", ") + k + " = " + v;
    const std::string w = (std::string(k) == "profile") ? "profile" : "solve";
    if (AthenaBool(v)) {
      r.w.insert(w);
    } else if (GivenRank(pin, "gravity", k) > rn) {
      r.w.erase(w);
    }
    EraseKey(pin, "gravity", k);
  }
  if (list.empty()) return;
  if (given || !r.w.empty()) pin->SetString("gravity", "test_sg_report", r.Str());
  note += " <gravity>/{" + list + "}->test_sg_report=" + r.Str();
}

// <gravity>/test_sg_reference (hidden): the reference assembly of the multigrid hierarchy and the
// isolated-z options.  Words: reference (the host reference setup; default the distributed one),
// direct or vacuum (the isolated-z method; default vacuum with the distributed setup, direct with
// reference; distributed + direct is valid), and slab <mx> <my> (the mode cutoffs of the direct
// method, default 0 0).  It replaces setup, isolated_method, slab_modes_x and slab_modes_y.
struct SgReference {
  bool reference = false;
  std::string method;             // "" (the default of the setup), direct or vacuum
  int slab_x = 0, slab_y = 0;
  std::string Method() const {return method.empty() ? (reference ? "direct" : "vacuum") : method;}
  bool operator==(const SgReference &o) const {
    return reference == o.reference && Method() == o.Method() && slab_x == o.slab_x &&
           slab_y == o.slab_y;
  }
  std::string Str() const {
    std::string s = reference ? "reference" : "";
    if (Method() != (reference ? "direct" : "vacuum")) s += (s.empty() ? "" : " ") + Method();
    if (slab_x != 0 || slab_y != 0) {
      s += (s.empty() ? "" : " ") + std::string("slab ") + std::to_string(slab_x) + " " +
           std::to_string(slab_y);
    }
    return s.empty() ? "off" : s;
  }
  static int Count(const std::string &v, const std::string &what) {
    char *e = nullptr;
    const long n = std::strtol(v.c_str(), &e, 10);
    if (e == v.c_str() || *e != '\0' || n < 0 || n > std::numeric_limits<int>::max()) {
      InputFatal(what + " = " + v + " must be an integer >= 0");
    }
    return static_cast<int>(n);
  }
  static SgReference Parse(const std::string &v) {
    SgReference r;
    const std::vector<std::string> w = SplitWords(v);
    const std::string bad = "<gravity>/test_sg_reference = '" + v + "' not recognized (off, or "
        "reference, direct / vacuum, slab <mx> <my>)";
    for (std::size_t i = 0; i < w.size(); ++i) {
      if (w[i] == "off" || w[i] == "false" || w[i] == "distributed") continue;
      if (w[i] == "reference") {r.reference = true; continue;}
      if (w[i] == "direct" || w[i] == "vacuum") {r.method = w[i]; continue;}
      if (w[i] == "slab" && i + 2 < w.size()) {
        r.slab_x = Count(w[i + 1], "<gravity>/test_sg_reference slab");
        r.slab_y = Count(w[i + 2], "<gravity>/test_sg_reference slab");
        i += 2;
        continue;
      }
      InputFatal(bad);
    }
    return r;
  }
};
inline void ApplySgReference(SgReference &r, const std::string &k, const std::string &v) {
  if (k == "setup") {
    if (v != "reference" && v != "distributed") {
      InputFatal("<gravity>/setup = " + v + " (reference or distributed)");
    }
    r.reference = (v == "reference");
  }
  if (k == "isolated_method") {
    if (v != "direct" && v != "vacuum") {
      InputFatal("<gravity>/isolated_method = " + v + " (direct or vacuum)");
    }
    r.method = (v == (r.reference ? "direct" : "vacuum")) ? "" : v;
  }
  if (k == "slab_modes_x") r.slab_x = SgReference::Count(v, "<gravity>/slab_modes_x");
  if (k == "slab_modes_y") r.slab_y = SgReference::Count(v, "<gravity>/slab_modes_y");
}

// <dust>/test_shear_route_start (hidden, test): true routes the particles (point particles and 3-D
// clouds) that cross a shear-periodic x1 face with the shear offset of the start of the step
// (default false: the offset of the time of their position).  It replaces shear_route_time (point
// particles) and cloud_shear_route_time (3-D clouds), false there = true here.  Each
// old key acted only for its representation, which is known only to the dust module: it calls
// this with the old key of the run's representation.  The more explicit of that key and the new
// one decides (GivenRank; equally explicit with different meanings: FATAL); both old keys are
// then removed and the value is kept under the new name when it differs from the new key, so
// the restart files carry it.
inline bool ShearRouteStart(ParameterInput *pin, const char *old_key) {
  const char *neu = "test_shear_route_start";
  const int ro = GivenRank(pin, "dust", old_key), rn = GivenRank(pin, "dust", neu);
  const bool vo = (ro >= 0) && !AthenaBool(pin->GetString("dust", old_key));
  const bool vn = (rn >= 0) && pin->GetBoolean("dust", neu);
  if (ro >= 0 && rn >= 0 && ro == rn && vo != vn) {
    InputFatal(std::string("<dust>/") + old_key + " = " + pin->GetString("dust", old_key) +
               " and <dust>/test_shear_route_start = " + pin->GetString("dust", neu) +
               " disagree (the old key was renamed to test_shear_route_start, true = old false)");
  }
  const bool v = (ro > rn) ? vo : vn;
  EraseKey(pin, "dust", "shear_route_time");
  EraseKey(pin, "dust", "cloud_shear_route_time");
  if (v != vn) pin->SetString("dust", neu, v ? "true" : "false");
  if (ro >= 0 && global_variable::my_rank == 0) {
    std::cout << "# NOTE: <dust>/" << old_key << " read as test_shear_route_start = "
              << (v ? "true" : "false") << std::endl;
  }
  return v;
}

// the (block, key) set on the command line (RenameCommandLineKeys), the most explicit origin of a
// value
inline std::set<std::pair<std::string, std::string>> &CommandLineKeys() {
  static std::set<std::pair<std::string, std::string>> s;
  return s;
}

// The keys renamed or merged in this release (RenamedKeyList and the groups of ApplyRenamedKeys).
// Called once in main() after the input / restart header and the command line are read, before any
// module reads its keys.  An old name (in an input, on the command line or in a restart header) is
// mapped onto the new key, keeping its value and comment, and listed in one NOTE line; old and new
// name both given with different values stop the run (unless the old one is a run-time default
// stored by a restart file: the new value then wins).  The old lines are removed, so that new
// restart files carry the new names only.
class RenamedKeys {
 public:
  explicit RenamedKeys(ParameterInput *pin) : pin_(pin) {}
  InputLine *Line(const char *block, const char *key) {
    for (auto &blk : pin_->block) {
      if (blk.block_name == block) return blk.GetPtrToLine(key);
    }
    return nullptr;
  }
  bool Stored(const char *block, const char *key) {
    InputLine *pl = Line(block, key);
    return pl != nullptr &&
           pl->param_comment.find("Default value added at run time") != std::string::npos;
  }
  // the parameter dump pads names and values to the longest of the block
  void Widen(const char *block, const std::string &name, const std::string &value) {
    for (auto &blk : pin_->block) {
      if (blk.block_name != block) continue;
      if (blk.max_len_parname < name.length()) blk.max_len_parname = name.length();
      if (blk.max_len_parvalue < value.length()) blk.max_len_parvalue = value.length();
    }
  }
  void Erase(const char *block, const char *key) {
    for (auto &blk : pin_->block) {
      if (blk.block_name != block) continue;
      blk.line.remove_if([key](const InputLine &l) {return l.param_name == key;});
    }
  }
  static bool Same(const std::string &a, const std::string &b) {
    if (a == b) return true;
    auto as_bool = [](const std::string &s, int &v) {
      if (!LooksBool(s)) return false;
      v = AthenaBool(s) ? 1 : 0;
      return true;
    };
    int ia, ib;
    if (as_bool(a, ia) && as_bool(b, ib)) return ia == ib;
    char *ea = nullptr, *eb = nullptr;
    const double da = std::strtod(a.c_str(), &ea), db = std::strtod(b.c_str(), &eb);
    if (ea != a.c_str() && *ea == '\0' && eb != b.c_str() && *eb == '\0') return da == db;
    return SplitWords(a) == SplitWords(b);
  }
  [[noreturn]] void Conflict(const char *block, const std::string &olds, const char *neu) {
    InputFatal(std::string("<") + block + ">/" + olds + " and <" + block + ">/" + neu + " = " +
               pin_->GetString(block, neu) + " are both given with different values: the old "
               "key(s) were renamed to the hidden key " + neu + " (same meaning). Give " + neu +
               " only (to change the value of a restart file that carries the old key, give the "
               "old key on the command line).");
  }
  // how explicit a value is (GivenRank: command line, input file, restart header, stored default)
  int Rank(const char *block, const char *key) {return GivenRank(pin_, block, key);}
  // one key renamed: the old line takes the new name (value and comment kept).  Both present with
  // different values: the more explicit one wins; equally explicit (and not stored defaults):
  // FATAL
  void Rename(const char *block, const char *old, const char *neu) {
    InputLine *po = Line(block, old);
    if (po == nullptr) return;
    if (pin_->DoesParameterExist(block, neu)) {
      const std::string vo = po->param_value;
      if (!Same(vo, pin_->GetString(block, neu))) {
        const int ro = Rank(block, old), rn = Rank(block, neu);
        if (ro == rn && ro > 0) Conflict(block, std::string(old) + " = " + vo, neu);
        if (ro > rn) {
          InputLine *pn = Line(block, neu);
          pn->param_value = vo;
          pn->param_comment = po->param_comment;
          Widen(block, neu, vo);
        }
      }
      Erase(block, old);
    } else {
      po->param_name = neu;
      Widen(block, neu, po->param_value);
      if (CommandLineKeys().count({block, old}) != 0) CommandLineKeys().insert({block, neu});
    }
    note_ += std::string(" <") + block + ">/" + old + "->" + neu;
  }
  // a group merged into one key.  apply(T &, old key, value) sets the member of an old key.  The
  // new value starts from the given new key (or the default); each old key present overrides its
  // member when it is more explicit than the new key, agrees, or is less explicit (then the new
  // key's member wins); an old key as explicit as the new one with another member value: FATAL.
  // The default is not written.
  template <class T, class F>
  void Merge(const char *block, const std::vector<const char *> &olds, const char *neu,
             const F &apply) {
    std::string list;
    for (const char *k : olds) {
      if (!pin_->DoesParameterExist(block, k)) continue;
      list += std::string(list.empty() ? "" : ", ") + k + " = " + pin_->GetString(block, k);
    }
    if (list.empty()) return;
    const bool given = pin_->DoesParameterExist(block, neu);
    const int rn = given ? Rank(block, neu) : -1;
    T t = given ? T::Parse(pin_->GetString(block, neu)) : T();
    for (const char *k : olds) {
      if (!pin_->DoesParameterExist(block, k)) continue;
      T probe = t;
      apply(probe, k, pin_->GetString(block, k));
      if (probe == t) continue;
      const int ro = Rank(block, k);
      if (ro > rn) {
        t = probe;
      } else if (ro == rn && ro > 0) {
        Conflict(block, std::string(k) + " = " + pin_->GetString(block, k), neu);
      }
    }
    if (given) {
      if (!(T::Parse(pin_->GetString(block, neu)) == t)) pin_->SetString(block, neu, t.Str());
    } else if (!(t == T())) {
      pin_->SetString(block, neu, t.Str());
    }
    for (const char *k : olds) Erase(block, k);
    note_ += std::string(" <") + block + ">/{" + list + "}->" + neu + "=" + t.Str();
  }
  void Finish() const {
    if (global_variable::my_rank != 0 || note_.empty()) return;
    std::cout << "# NOTE: keys renamed to hidden test_ keys (same meaning; the restart files "
              << "written from now on carry the new names), read as:" << note_ << std::endl;
  }

 private:
  ParameterInput *pin_;
  std::string note_;
};

// the merged groups: block, old keys, new key
inline const std::vector<std::tuple<const char *, std::vector<const char *>, const char *>> &
MergedKeyGroups() {
  static const std::vector<std::tuple<const char *, std::vector<const char *>, const char *>> g = {
      {"gravity", {"report_each_solve", "profile"}, "test_sg_report"},
      {"gravity", {"setup", "isolated_method", "slab_modes_x", "slab_modes_y"},
       "test_sg_reference"},
      {"dust", {"shear_route_time", "cloud_shear_route_time"}, "test_shear_route_start"}};
  return g;
}

// Called in main() before the command line is applied.  The command line only changes keys
// present in the input or restart file.  For the keys renamed in this release it accepts either
// name: a renamed key given under the name the file does not carry is read under the one it
// carries (old name with a restart file written by this code, new name with an older one), or
// added under the new name if the file carries neither (a hidden key not written by the run).  The
// new key of a merged group is added if the file does not carry it.  The same key given twice (old
// and new name) with different values stops the run.  Every key set on the command line is
// recorded for ApplyRenamedKeys.
inline void RenameCommandLineKeys(ParameterInput *pin, int argc, char *argv[]) {
  static std::list<std::string> keep;   // (argv points into these)
  std::map<std::string, std::pair<std::string, std::string>> seen;   // new name -> (arg, value)
  for (int i = 1; i < argc; ++i) {
    const std::string t = argv[i];
    const std::size_t sl = t.find('/'), eq = t.find('=');
    if (sl == std::string::npos || eq == std::string::npos || eq < sl) continue;
    const std::string block = t.substr(0, sl), name = t.substr(sl + 1, eq - sl - 1);
    const std::string val = t.substr(eq + 1);
    if (!pin->DoesBlockExist(block)) continue;
    // the new key of a merged group, an old member of it, or an old schedule key, given while
    // the file does not carry it: added (ApplyRenamedKeys then merges it with the command-line
    // rank)
    for (const auto &g : MergedKeyGroups()) {
      if (block != std::get<0>(g) || pin->DoesParameterExist(block, name)) continue;
      bool member = (name == std::get<2>(g));
      for (const char *o : std::get<1>(g)) member = member || (name == o);
      if (member) pin->SetString(block, name, val);
    }
    if (block == "dust" && (name == "cloud_merge_schedule" || name == "cloud_resample_schedule") &&
        !pin->DoesParameterExist(block, name)) {
      pin->SetString(block, name, val);
    }
    // <outputN>/precision and test_pbin_compress of a pbin block may be added too
    if (block.compare(0, 6, "output") == 0 && (name == "precision" ||
        name == "test_pbin_compress") && !pin->DoesParameterExist(block, name) &&
        pin->DoesParameterExist(block, "file_type") &&
        pin->GetString(block, "file_type") == "pbin") {
      pin->SetString(block, name, val);
    }
    std::string to = name;
    for (const auto &r : RenamedKeyList()) {
      const std::string b = std::get<0>(r), old = std::get<1>(r), neu = std::get<2>(r);
      if (block != b || (name != old && name != neu)) continue;
      const std::string id = block + "/" + neu;
      auto it = seen.find(id);
      if (it != seen.end() && !RenamedKeys::Same(it->second.second, val)) {
        InputFatal("the command line gives " + it->second.first + " and " + t + ": the same key "
                   "(" + old + " was renamed to the hidden key " + neu + ") with different "
                   "values. Give it once.");
      }
      seen[id] = {t, val};
      if (pin->DoesParameterExist(block, name)) continue;
      if (pin->DoesParameterExist(block, neu)) {
        to = neu;                                                   // old -> new
      } else if (pin->DoesParameterExist(block, old)) {
        to = old;                                                   // new -> old
      } else {
        to = neu;                                                   // neither: added
        pin->SetString(block, neu, val);
      }
    }
    CommandLineKeys().insert({block, to});
    if (to != name) {
      keep.push_back(block + "/" + to + t.substr(eq));
      argv[i] = &keep.back()[0];
    }
  }
}

// <dust>/cloud_merge_schedule and cloud_resample_schedule (removed): the mode of G and
// R follows from the keys given (time: cloud_merge_dt_omega, cloud_resample_dt or
// cloud_resample_dt_omega; cycle: cloud_merge_interval, cloud_resample_interval).  An old schedule
// key (an input, or the header of a restart file, which also stores the run-time defaults of the
// keys of both modes) is translated: time drops the interval key, cycle the time keys; a mode
// without its key gets the former default.  So a restart file of an earlier code continues with
// the plan it stores, as the earlier code did: the stored schedule decides, and keys of the other
// mode (also ones given with -i) are dropped and listed in the NOTE; to change the mode of such a
// file, change its schedule key on the command line (e.g. dust/cloud_resample_schedule=time, which
// the file carries) and give the key of the new mode in an -i file.
inline void RetireScheduleKey(ParameterInput *pin, const char *sched, const char *interval,
                              const char *interval_default,
                              const std::vector<const char *> &time_keys,
                              const char *dt_omega_default, std::string &note) {
  if (!pin->DoesParameterExist("dust", sched)) return;
  const std::string v = pin->GetString("dust", sched);
  if (v != "time" && v != "cycle") InputFatal(std::string("<dust>/") + sched + " = " + v);
  bool have_time = false;
  for (const char *k : time_keys) have_time = have_time || pin->DoesParameterExist("dust", k);
  std::string dropped;
  auto drop = [&](const char *k) {
    if (!pin->DoesParameterExist("dust", k)) return;
    dropped += std::string(dropped.empty() ? "" : ", ") + k + " = " + pin->GetString("dust", k);
    EraseKey(pin, "dust", k);
  };
  if (v == "time") {
    drop(interval);
    if (!have_time) pin->SetString("dust", time_keys.back(), dt_omega_default);
  } else {
    for (const char *k : time_keys) drop(k);
    if (!pin->DoesParameterExist("dust", interval)) {
      pin->SetString("dust", interval, interval_default);
    }
  }
  EraseKey(pin, "dust", sched);
  note += std::string(" <dust>/") + sched + "=" + v;
  if (!dropped.empty()) note += " (dropped: " + dropped + ")";
}

// see RenamedKeys
inline void ApplyRenamedKeys(ParameterInput *pin) {
  RenamedKeys rn(pin);
  for (const auto &r : RenamedKeyList()) rn.Rename(std::get<0>(r), std::get<1>(r), std::get<2>(r));
  std::string sgn;
  MergeSgReport(pin, sgn);
  rn.Merge<SgReference>("gravity", {"setup", "isolated_method", "slab_modes_x", "slab_modes_y"},
                        "test_sg_reference", ApplySgReference);
  rn.Finish();
  if (!sgn.empty() && global_variable::my_rank == 0) {
    std::cout << "# NOTE: keys merged into a hidden test_ key, read as:" << sgn << std::endl;
  }
  std::string sn;
  RetireScheduleKey(pin, "cloud_merge_schedule", "cloud_merge_interval", "10",
                    {"cloud_merge_dt_omega"}, "0.25", sn);
  RetireScheduleKey(pin, "cloud_resample_schedule", "cloud_resample_interval", "625",
                    {"cloud_resample_dt", "cloud_resample_dt_omega"}, "0.25", sn);
  if (!sn.empty() && global_variable::my_rank == 0) {
    std::cout << "# NOTE: the schedule keys were removed (the mode follows from the interval or "
              << "dt_omega key given), read as:" << sn << std::endl;
  }
}

}  // namespace dust

#endif  // DUST_DUST_INPUT_HPP_
