#pragma once
// The log level of a recogniser that is on by default (T-0802: MILP_SOFT_GRID, MILP_EXACT_COVER, MILP_ASSIGN_ENUM,
// MILP_PACK_REPAIR). Each acts on one rare kind of model and looks at every other for microseconds.

#include <cstdlib>

namespace milp {

// 1, the summary that a user sees, where the recogniser knew the model, and wherever its switch is set in the environment
// (tools/regress_report.md reads the line with its zeros then). Otherwise 2: nothing happened.
inline int recogniser_level(const char* name, bool known) {
  const char* v = std::getenv(name);
  return known || (v && *v) ? 1 : 2;
}

}  // namespace milp
