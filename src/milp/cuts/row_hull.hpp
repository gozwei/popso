#pragma once
// Exact hull cuts of rows with few distinct coefficients (MILP_ROW_HULL, T-0976; 1 by default since T-0993).
//
// A row over non-negative integer columns whose coefficients take the values c_1 .. c_k (k <= 6) says something about
// the k integer sums Y_i = (sum of the columns with coefficient c_i) only:
//   cover (>=):  sum_i c_i Y_i + s >= b,  s >= 0 the row's continuous terms with a positive coefficient,
//   pack  (<=):  sum_i c_i Y_i <= b.
// Every feasible point of a cover row dominates (is >= in each component) a minimal point (Y, max(0, b - c Y)) of a
// finite list P, every feasible point of a pack row is dominated by a maximal point Y of its list. So for every
// pi >= 0 the inequality  pi (Y, s) >= min_P pi p  (pack: pi Y <= max_P pi p) is valid, and the most violated one at an
// LP point is a linear program with k + 1 variables. c-MIR rounds a row with one divisor at a time; the hull of
// 238 Y1 + 322 Y2 + s >= b (roll3000) has facets that no single divisor gives.

#include <memory>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/cuts/cut.hpp"

namespace milp {

// MILP_ROW_HULL (read once per process): 0 off, 1 (the default) the root cut loops of the main search (restarts
// included), 2 also those of the sub-MIPs. set_row_hull(mode): a test's override, -1 the environment.
int row_hull_mode();
void set_row_hull(int mode);

// The small problem of one row side.
struct HullRow {
  static constexpr int kMaxClasses = 6;
  bool cover = true;       // >= (else <=)
  bool slack = false;      // cover only: the row has a continuous part s
  std::vector<double> c;   // the classes' coefficients, > 0
  std::vector<double> ub;  // upper bounds on the Y_i (integers, may be +inf)
  double b = 0.0;
  // An integer point without a slack part counts as feasible when it misses the side by at most tol (the row
  // tolerance the solver accepts points with, kCutRowTol): with integral data the same points as with 0.
  double tol = 0.0;
};

// The list P (one point per dim() entries). Points of a cover row that differ in the last class only and all need
// the slack lie on a line: its two ends stand for them.
struct HullPoints {
  int dim = 0;               // classes, plus one for the slack part
  std::vector<double> pt;    // slack entries are rounded down
  std::vector<double> scale;  // per dimension: the largest entry (> 0)
  size_t count() const { return dim > 0 ? pt.size() / static_cast<size_t>(dim) : 0; }
};

// Lists P. False if the row gives none: more than max_box integer points in the box, no feasible point, a side that
// every point meets, a class that the side alone fixes at 0, or data that are not finite.
bool hull_points(const HullRow& row, double max_box, HullPoints& out);

// sum_i pi_i Y_i (+ pi_k s) >= side (cover) or <= side (pack).
struct HullCut {
  std::vector<double> pi;  // >= 0
  double side = 0.0;
  double violation = 0.0;  // relative to the side, at the point it was made for
};

// The inequality of the hull (its dominant / submissive) that y (dim entries, >= 0) violates most, by more than
// min_violation relative to its side. False if there is none (or the LP failed). The LP only proposes pi: the side is
// the minimum (maximum) of pi p over P, less (plus) the rounding error of those sums, all of whose terms are >= 0, so
// the inequality holds whatever the LP did. safe = false (the tests' control): the LP's own side 1.
// work: matrix entries touched, added.
bool hull_separate(const HullRow& row, const HullPoints& P, const double* y, double min_violation, HullCut& out,
                   long long* work, bool safe = true);

// One accepted row side: the columns of its classes and of its slack part.
struct HullSide {
  Index row = -1;
  size_t pattern = 0;             // the small problem (shared by the rows with equal data)
  std::vector<Index> col;         // integer columns
  std::vector<unsigned char> cls;  // their classes
  std::vector<double> lo;         // the lower bounds that the side was shifted to (kept: the caller's may move later)
  std::vector<Index> scol;        // slack part: continuous columns with a positive coefficient (the side's sign)
  std::vector<double> sval, slo;
};
struct HullPattern {
  HullRow row;
  HullPoints points;
};
struct HullRows {
  std::vector<HullSide> sides;
  std::vector<HullPattern> patterns;
};
// The rows of p that qualify: a finite side, 2 to 6 classes, one of them with two columns or more, all integer
// coefficients of one sign, integer lower bounds >= 0, and (pack) no continuous column that could loosen the side.
// negative_lb = true (the tests' control): accepts integer columns with a negative lower bound as if it were 0.
constexpr double kHullMaxBox = 20000.0;
HullRows find_hull_rows(const MipProblem& p, double max_box = kHullMaxBox, bool negative_lb = false);
// The cut of side s in the model's columns, from its small problem's inequality h (Cut::tol as MILP_CUT_ROWTOL asks).
Cut hull_model_cut(const HullRows& rows, const HullSide& s, const HullCut& h);

// Statistics of the whole process (every separator, restarts and sub-MIPs included). With no side accepted the search
// is the one without the switch. solve() prints what one solve added.
struct RowHullCounts {
  long long sides[HullRow::kMaxClasses + 1] = {0, 0, 0, 0, 0, 0, 0};  // accepted row sides by number of classes
  long long patterns = 0, points = 0;  // different small problems, their points
  long long lps = 0, cuts = 0;         // small LPs solved, violated inequalities given to the cut pool
  long long final_cuts = 0;            // of the cut loops' last LPs' rows, those of this separator
  long long work = 0;
  long long accepted() const {
    long long s = 0;
    for (long long v : sides) s += v;
    return s;
  }
};
RowHullCounts row_hull_counts();
void count_row_hull_final(long long rows);

std::unique_ptr<Separator> make_row_hull_separator();

}  // namespace milp
