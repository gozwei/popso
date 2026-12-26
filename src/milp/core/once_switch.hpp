#pragma once

#include <optional>

namespace milp {

// Settings read from the environment once a process that tests also switch (T-1005). A test that sets such a variable
// by setenv is ignored when an earlier test of the process has read it, so these have an override (set_once_switch).
// Only the table in once_switch.cpp reads their variables.
enum class OnceSwitch {
  Lmip,              // MILP_LMIP: local MIP's effort budget, 0: off
  NoDive,            // MILP_NO_DIVE, and so on: 1 when the variable is set, whatever its value
  NoFj,
  NoLocalSearch,
  NoNodeCuts,
  NoRootLns,
  NoSubMip,
  RltCliques,        // MILP_RLT_CLIQUES, MILP_RLT_IMPLIED: 1 when set to anything that does not begin with 0
  RltImplied,
  TreeRestart,       // MILP_TREE_RESTART: the share of fixed integers, <= 0: off
  TreeRestartNodes,  // MILP_TREE_RESTART_NODES
  QpWork,            // MILP_QP_WORK: the QP and conic kernels count work (core/work.hpp), 1 when set to anything not 0
  Count
};

// The override where there is one, else the environment's value (or the default), read at the first call.
double once_switch(OnceSwitch s);
inline bool once_switch_on(OnceSwitch s) { return once_switch(s) != 0.0; }

// For tests, between solves: the value from now on (nullopt: the environment's again). Returns the override before.
std::optional<double> set_once_switch(OnceSwitch s, std::optional<double> value);

}  // namespace milp
