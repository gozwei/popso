#pragma once
// The log level of a recogniser that is on by default (T-0802: MILP_SOFT_GRID, MILP_EXACT_COVER, MILP_ASSIGN_ENUM,
// MILP_PACK_REPAIR; T-0898: MILP_PARITY_FIX, MILP_PARTITION_MAX, MILP_SCHED_PRED, MILP_PAIRED_PATTERNS, MILP_BLOCK_COLOR,
// MILP_CUT_PACK, MILP_STAGE_BEAM, MILP_CUMULATIVE; T-0993: MILP_ARGMIN_WEIGHTS, MILP_BALANCE_SPLIT, MILP_MERGE_ITEMS,
// MILP_FOLD_INT, MILP_ITEMSET_ENUM, MILP_DICUT; T-1092: MILP_FLEET_AGG; T-1304: MILP_PEAK_LOAD; T-1317:
// MILP_PRODUCT_PARTITION, MILP_BRANCH_NET, MILP_OBJ_STEP; T-1325: MILP_PATTERN_BOUND). Each acts on one rare kind of model
// and looks at almost every other for microseconds. (T-1304: MILP_SUBMIP_REPAIR's line too; known: it had a point. T-1389:
// MILP_IMPLINT_QUAD's line too, never known: at 1 only with the switch set.)

#include <cstdlib>

namespace milp {

// Level 1, the solve's own counters, where the recogniser knew the model, and wherever its switch is set in the environment
// (tools/regress_report.md reads the line with its zeros then). Otherwise 2: nothing happened.
inline int recogniser_level(const char* name, bool known) {
  const char* v = std::getenv(name);
  return known || (v && *v) ? 1 : 2;
}

}  // namespace milp
