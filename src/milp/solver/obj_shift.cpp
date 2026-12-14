#include "milp/solver/obj_shift.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

#include "milp/core/exact_sum.hpp"

namespace milp {

namespace {

constexpr double kMinTerm = 1e10;      // |c m| of a column worth shifting: an ulp of it is 1.9e-6, above the tolerances
constexpr double kNarrow = 1e-3;       // the box's width against |m|
constexpr double kMinDistance = 1e6;   // |m|, so that the tries below stay within 1e-3 of it
constexpr double kMaxDistance = 9e15;  // below 2^53: s is an integer, and x' = x - s is exact
constexpr double kCancel = 1e-3;       // the new constant against the largest number added to the old one
constexpr double kSideError = 1e-9;    // the rounding of a row's side
constexpr double kPointError = 5e-7;   // sum |a| ulp(x) / 2 over a row's shifted columns
constexpr int kTries = 1000;           // integers tried for s: round(m) + t
constexpr size_t kTryWork = 10000000;  // terms summed in all the tries
constexpr int kMoves = 100;            // columns rounded to their farther double in to_model

double spacing(double v) {
  v = std::abs(v);
  return std::nextafter(v, std::numeric_limits<double>::infinity()) - v;
}

// The rows of the shifted columns: their sides moved by the columns' terms, error-free until the final rounding.
class Sides {
 public:
  Sides(const MipProblem& p, const std::vector<std::pair<Index, double>>& cols) : p_(p), cols_(cols) {
    std::vector<Index> slot(static_cast<size_t>(p.num_rows()), -1);
    for (size_t k = 0; k < cols.size(); ++k) {
      const Index j = cols[k].first;
      const double step = spacing(std::max(std::abs(p.col_lb[j]), std::abs(p.col_ub[j])));
      for (Index q = p.A.begin(j); q < p.A.end(j); ++q) {
        const Index i = p.A.index[q];
        const double a = p.A.value[q];
        if (a == 0.0) continue;
        if (slot[i] < 0) {
          slot[i] = static_cast<Index>(rows.size());
          rows.push_back(i);
          point_error.push_back(0.0);
        }
        terms_.push_back({static_cast<size_t>(slot[i]), k, a});
        point_error[static_cast<size_t>(slot[i])] += std::abs(a) * step / 2.0;
      }
    }
  }
  size_t num_terms() const { return terms_.size(); }
  // The sides with column k moved by cols[k].second + t, and the largest rounding of a finite one.
  double move(double t) {
    std::vector<ExactSum> lo, up;
    lo.reserve(rows.size()), up.reserve(rows.size());
    for (const Index i : rows) lo.emplace_back(p_.row_lb[i]), up.emplace_back(p_.row_ub[i]);
    for (const Term& e : terms_) {
      // Both sides move by the same terms, so an equation stays one. The sums of an infinite side are not used.
      const double s = cols_[e.col].second + t;
      lo[e.row].add_product(-e.a, s);
      up[e.row].add_product(-e.a, s);
    }
    double worst = 0.0;
    lb.resize(rows.size()), ub.resize(rows.size());
    for (size_t r = 0; r < rows.size(); ++r) {
      const bool has_lo = is_finite(p_.row_lb[rows[r]]), has_up = is_finite(p_.row_ub[rows[r]]);
      lb[r] = has_lo ? lo[r].value() : p_.row_lb[rows[r]];
      ub[r] = has_up ? up[r].value() : p_.row_ub[rows[r]];
      const double err = std::max(has_lo ? std::abs(lo[r].value_error()) : 0.0,
                                  has_up ? std::abs(up[r].value_error()) : 0.0);
      if (!(err <= worst)) worst = err;  // a NaN (an overflow) stays
    }
    return worst;
  }
  std::vector<Index> rows;
  std::vector<double> point_error;  // per row
  std::vector<double> lb, ub;       // per row, of the last move()

 private:
  struct Term {
    size_t row, col;
    double a;
  };
  const MipProblem& p_;
  const std::vector<std::pair<Index, double>>& cols_;
  std::vector<Term> terms_;
};

}  // namespace

bool objective_shift_enabled() {
  const char* v = std::getenv("MILP_OBJ_SHIFT");
  return !v || std::atoi(v) > 0;
}

void ObjectiveShift::to_shifted(std::vector<double>& x) const {
  for (const auto& [j, s] : cols) x[static_cast<size_t>(j)] -= s;
}

void ObjectiveShift::to_model(std::vector<double>& x, bool nearest) const {
  struct Move {
    Index j;
    double to, change;  // the double on the exact value's other side, and what the objective changes by
  };
  std::vector<Move> moves;
  double error = 0.0;  // the rounded point's objective less the shifted one's
  for (size_t k = 0; k < cols.size(); ++k) {
    const auto& [j, s] = cols[k];
    double& v = x[static_cast<size_t>(j)];
    const double y = v + s, b = y - v;
    const double lost = (v - (y - b)) + (s - b);  // v + s = y + lost, exactly (TwoSum)
    v = y;
    if (nearest || !(lost != 0.0)) continue;
    const ColBounds& c = col_bounds[k];
    const double to = std::nextafter(y, lost > 0.0 ? kInf : -kInf);
    error -= c.cost * lost;
    if (to >= c.lb && to <= c.ub) moves.push_back({j, to, c.cost * (to - y)});
  }
  for (int step = 0; step < kMoves && !moves.empty(); ++step) {
    const auto best = std::min_element(moves.begin(), moves.end(), [&](const Move& a, const Move& b) {
      return std::abs(error + a.change) < std::abs(error + b.change);
    });
    if (!(std::abs(error + best->change) < std::abs(error))) break;
    x[static_cast<size_t>(best->j)] = best->to;
    error += best->change;
    moves.erase(best);
  }
}

void ObjectiveShift::undo(MipProblem& p) const {
  if (!active()) return;
  for (const ColBounds& b : col_bounds) p.col_lb[b.j] = b.lb, p.col_ub[b.j] = b.ub;
  for (const RowSides& r : row_sides) p.row_lb[r.i] = r.lb, p.row_ub[r.i] = r.ub;
  p.offset = offset;
}

ObjectiveShift shift_objective(MipProblem& p, const Logger& log) {
  const ObjectiveShift none;
  ObjectiveShift out;
  if (p.quadratic() || p.nonlinear() || !p.implications.empty()) return none;
  double largest = std::abs(p.offset);
  for (Index j = 0; j < p.num_cols(); ++j) {
    const double c = p.cost[j], l = p.col_lb[j], u = p.col_ub[j];
    if (c == 0.0 || !is_finite(l) || !is_finite(u)) continue;
    const double m = l > 0.0 ? l : u < 0.0 ? u : 0.0;
    if (std::abs(m) < kMinDistance || std::abs(m) > kMaxDistance) continue;
    if (!(std::abs(c * m) >= kMinTerm) || u - l > kNarrow * std::abs(m)) continue;
    out.cols.emplace_back(j, std::round(m));
    out.col_bounds.push_back({j, l, u, c});
    largest = std::max(largest, std::abs(c * m));
  }
  if (!out.active()) return none;
  auto constant = [&](double t) {
    ExactSum k(p.offset);
    for (const auto& [j, s] : out.cols) k.add_product(p.cost[j], s + t);
    return k.value();
  };
  if (!(std::abs(constant(0.0)) <= kCancel * largest)) return none;

  // The sides: any integer near m serves as s, and each rounds them differently. The nearest one that rounds no
  // side by more than kSideError is taken.
  Sides sides(p, out.cols);
  double point = 0.0;
  for (const double v : sides.point_error) point = !(v <= point) ? v : point;
  if (!(point <= kPointError)) {
    log.log(1, "Objective shift: %zu columns not shifted, a point would lose %.3g in a row\n", out.cols.size(), point);
    return none;
  }
  double side = sides.move(0.0), shift = 0.0;
  size_t work = sides.num_terms();
  for (int k = 2; !(side <= kSideError) && k <= kTries && work <= kTryWork; ++k, work += sides.num_terms()) {
    shift = k % 2 == 0 ? k / 2 : -(k / 2);  // 1, -1, 2, -2, ...
    side = sides.move(shift);
  }
  const double offset = constant(shift);
  if (!(side <= kSideError) || !(std::abs(offset) <= kCancel * largest)) {
    log.log(1, "Objective shift: %zu columns not shifted, a row's side would lose %.3g\n", out.cols.size(), side);
    return none;
  }

  out.offset = p.offset;
  for (size_t r = 0; r < sides.rows.size(); ++r) {
    const Index i = sides.rows[r];
    out.row_sides.push_back({i, p.row_lb[i], p.row_ub[i]});
    p.row_lb[i] = sides.lb[r];
    p.row_ub[i] = sides.ub[r];
  }
  for (auto& [j, s] : out.cols) {
    s += shift;
    p.col_lb[j] -= s;
    p.col_ub[j] -= s;
  }
  p.offset = offset;
  log.log(1, "Objective shift: %zu columns, terms up to %.3g, constant %.6g -> %.6g\n", out.cols.size(), largest,
          out.offset, offset);
  return out;
}

}  // namespace milp
