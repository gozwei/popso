#pragma once
// Bound propagation that knows the model's one-of groups (presolve).
//
// Plain activity propagation treats the binaries of a row as independent. Where a set-partitioning row says that
// exactly one of them is 1 (a job's start options, an assignment), a row's activity over that group is the
// coefficient of the chosen member, not the sum of the positive ones: with  S = sum_t t x_t  and  sum_t x_t = 1
// the row gives S its window [min t, max t], and a bound on S removes the options outside it. Time-indexed
// scheduling models are written this way (start and completion rows over the job's options, precedence rows on
// the start and completion columns), and the plain rule sees none of it.
//
// Groups: rows  sum x = 1  (exact) and  sum x <= 1  (at most one) over binaries with coefficient 1; a binary
// belongs to one group (exact rows first, larger first; a row whose members are partly taken becomes an
// at-most-one group of the rest). A row's activity bounds take, per group, the smallest / largest coefficient
// over the group's free members, with 0 as a candidate when a free member is absent from the row or the group
// is at-most-one. From these:
//   - integer columns outside the groups get the usual bounds from the tighter activities;
//   - a member is fixed at 0 when choosing it violates the row; the members absent from a row are fixed at 0
//     when "none of the row's members" violates it.
// Shaving (optional): an integer column with a cost is tested at its cheapest value; if the propagation proves
// that infeasible the bound moves by one, repeatedly (30n20b8: both resource levels 0 -> 2, root bound 123 ->
// 302, the optimum).

#include <vector>

#include "milp/search/mip_problem.hpp"

namespace milp {

struct GroupPropOptions {
  long long work_limit = 0;   // nonzeros touched (0: 50 * nnz + 100000)
  bool shave = true;          // shaving of integer cost columns
  int max_shave_cols = 64;    // no shaving when more columns than this have a cost
  int max_shave_steps = 16;   // per column
  // A row read with its own tolerance (T-0373): an integer column's bound from a row keeps every point the row's
  // feasibility test keeps, the row's tolerance (1e-6 max(1, |side|) plus its carried allowance) in the column's
  // units, divided by |a|, as presolve's propagate() reads it. Off: 1e-6 of the bound's own magnitude, whatever
  // |a|; a row missed within its tolerance by 1.1e-8 then gave a column with the coefficient -1.1e-8 the bound -1,
  // and shaving cut off the optimum (scaled_divisor 2161003 #825: -15 for -20). Presolve sets it from
  // PresolveOptions::group_tol (MILP_GROUP_TOL), on by default since T-0456; a caller that gives no options has it
  // off.
  bool row_tol = false;
  const std::vector<double>* carry = nullptr;  // per row: the allowance presolve's steps carried in (row_tol only)
};

struct GroupPropResult {
  bool infeasible = false;
  std::vector<double> lb, ub;  // the tightened bounds (all columns of the problem)
  long long work = 0;
  Index groups = 0;            // groups found (0: nothing was done)
  Index fixed = 0;             // group members fixed
  Index tightened = 0;         // bounds of other integer columns tightened
  Index shaved = 0;            // bound steps by shaving
  Index shave_probes = 0;
  long long row_tol_kept = 0;  // row_tol: integer bounds it left looser than 1e-6 of the bound would have (probes too)
};

// The rows of p must be feasible for its bounds as far as the caller knows; quadratic rows, implications and
// products of p are not read (the caller passes the linear part: every reduction holds for a relaxation).
GroupPropResult group_propagate(const MipProblem& p, const GroupPropOptions& opt = {});

}  // namespace milp
