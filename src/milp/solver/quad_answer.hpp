#pragma once
// MILP_ANSWER_EXACT_QUAD (T-0787; the default since T-0836, 0 = off; read per call; nothing with MILP_ANSWER_EXACT=0): the
// check of answer_check.hpp for a model with a quadratic objective or quadratic rows, which that check leaves alone ("not
// made (quadratic model)"). The point that the top solve returns is measured against the model as read, every sum
// without rounding error, by the rule for a feasible point (project rules): a row may be missed by 1e-6 plus 4 ulp of its
// largest term at the point, a bound by 1e-6 plus 4 ulp of the column's value, and an integer column may be 1e-6 off its
// integer. A semi-continuous (or semi-integer) column misses by its distance from its bounds or from 0, the smaller one,
// as in Model::violation.
// Quadratic rows have the same absolute rule as linear ones: the search's own measure is relative to a row's terms and
// takes points that miss a constraint of size 1e4 by 1e-3 (T-0780). As with MILP_ANSWER_EXACT_ROUND, the point is
// measured a second time with its integer columns rounded, and the worse measurement counts.
//
// The reach is that of MILP_ANSWER_EXACT=4 and not of its default 3, which acts only on a row with a term of 2^34 or more:
// the wrong answers of T-0779 miss a row by 20 whose largest term is 20.
//
// A point that misses: one solve again without presolve if presolve took part and the answer was OPTIMAL, with what is
// left of the limits (solver.cpp, solve_quadratic_checked); without one, or when that solve has no point that holds
// either, the status OPTIMAL (or a limit, or INTERRUPTED) becomes NUMERIC, the point still returned. The route's own
// objective value is compared with the point's too: 1e-6 relative, at least 1e-6, plus 4 ulp of the objective's largest
// term.
//
// MILP_ANSWER_RETRY_SAME (T-0936; off by default, 1 = on; read per call): no solve without presolve where the presolve
// of the answer's route changed nothing (PresolveSummary::identity, the QP presolve's own record: the reduced problem
// is the model, bit for bit). That solve repeats the first one on the same problem, iteration for iteration, and ends at
// the same point: NUMERIC, as it is now at once. The Maros-Meszaros QPs BOYD1 and BOYD2 took twice the time for it.
//
// Not measured: SOS sets and indicator constraints, as in the linear check; and whether the objective is the optimum.

#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/types.hpp"

namespace milp {

struct SolveResult;

// The switch, and MILP_ANSWER_EXACT not 0.
bool answer_exact_quad();
// MILP_ANSWER_RETRY_SAME: not 0 (and set).
bool answer_retry_same();

struct QuadAnswerCheck {
  // How many are missed beyond the tolerance, the worst of them (its miss, kInf if it is not a number) and which it is.
  struct Class {
    Index missed = 0;
    double worst = 0.0;
    Index at = -1;
    double term = 0.0;  // the worst one's largest term
  };
  Class linear, quadratic, bounds, integers;
  bool holds() const { return linear.missed + quadratic.missed + bounds.missed + integers.missed == 0; }
  double worst() const;         // the largest miss of the four
  std::string text(const Model& model) const;  // the worst of each class, for the log
};
QuadAnswerCheck check_quad_answer(const Model& model, const std::vector<double>& x);

// The two measurements of r's point (the second only with MILP_ANSWER_EXACT_ROUND and a column that moves).
struct QuadAnswer {
  QuadAnswerCheck point, rounded;
  bool moved = false;
  double largest_off = 0.0;  // the largest distance of an integer column from its integer
  bool holds() const { return point.holds() && rounded.holds(); }
  double worst() const;
  std::string text(const Model& model) const;
};
QuadAnswer check_quad_answer_twice(const Model& model, const std::vector<double>& x);

// How far `value`, what a route says the objective of x is, is from x's own objective: 0 within the tolerance above.
double quad_objective_miss(const Model& model, const std::vector<double>& x, double value);

}  // namespace milp
