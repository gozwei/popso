// MILP_FLEET_AGG's numbers (T-1067; solver/fleet_agg.hpp, "Rounding" and "Tolerances"). A row of the relaxation that lost 2^-18
// against an entry of 2^37 cut off the optimum of a fleet of two vehicles, and a worse point was proven. So this file asks for
// the proof's claim itself, without a tolerance: a point that holds the model exactly has an image that holds the relaxation
// exactly. Tiny fleets with rows of any sign, size and rounding (they need no meaning: every row is a legal one), every set
// of arcs that their flows allow, and for each the extreme values of the times, each row checked by exact sums. Then the same
// fleets are solved: no bound may pass the best of these points, whatever the gap, the start, a limit or an interrupt.
// MILP_DEBUG_FLEET_AGG=9 is the subtraction in doubles as it was; the same checks have to see it. Fleets with numbers of 1e9 and
// more are declined since T-1091 (fleet_agg_beyond); what the relaxation proves for them is tested with 10, which declines none.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/directed_sum.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/sparse.hpp"
#include "milp/core/timer.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/solver/fleet_agg.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Rng = std::mt19937;
int draw(Rng& rng, int lo, int hi) {  // the same on every platform
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}
size_t at(int i) { return static_cast<size_t>(i); }

// MILP_FUZZ_SEED / MILP_FUZZ_ITERS: other fleets, more of them (the long run); MILP_FUZZ_DUMP=<dir>: the models of wrong answers.
unsigned seed(unsigned own) {
  const char* v = std::getenv("MILP_FUZZ_SEED");
  return v && *v ? own + 1000U * static_cast<unsigned>(std::atoi(v)) : own;
}
int cases(int n, int sanitized_div) {
  const char* v = std::getenv("MILP_FUZZ_ITERS");
  return v && *v ? std::atoi(v) : milp_test::sanitized_count(n, sanitized_div);
}
double after(double v) { return std::nextafter(v, kInf); }
double before(double v) { return std::nextafter(v, -kInf); }

// ---- the fleets ---------------------------------------------------------------------------------------------------

struct Row {
  std::vector<std::pair<int, double>> term;  // positions of a vehicle
  double lb = -kInf, ub = kInf;
};
struct Col {
  double cost, lb, ub;
  VarType type;
};
struct Tiny {
  int vehicles = 2, customers = 2;
  std::vector<std::pair<int, int>> arc;  // from, to (0: the depot); arc a is position a
  std::vector<Col> col;                  // the arcs, then times
  std::vector<Row> own;                  // of each vehicle
  std::vector<char> must;                // [customer]: has to be visited
  bool maximize = false;

  int arcs() const { return static_cast<int>(arc.size()); }
  int positions() const { return static_cast<int>(col.size()); }
};
struct Built {
  Model model;
  std::vector<std::vector<Index>> at;  // [vehicle][position]
};

// All arcs between the depot and the customers, costs and flow rows.
Tiny with_arcs(int vehicles, int customers, const std::function<double(int, int)>& cost) {
  Tiny t;
  t.vehicles = vehicles, t.customers = customers;
  t.must.assign(at(customers + 1), 1);
  for (int i = 0; i <= customers; ++i) {
    for (int j = 0; j <= customers; ++j) {
      if (i == j) continue;
      t.arc.emplace_back(i, j);
      t.col.push_back({cost(i, j), 0.0, 1.0, VarType::Binary});
    }
  }
  for (int i = 0; i <= customers; ++i) {
    Row flow;
    flow.lb = flow.ub = 0.0;
    for (int a = 0; a < t.arcs(); ++a) {
      if (t.arc[at(a)].first == i) flow.term.emplace_back(a, 1.0);
      if (t.arc[at(a)].second == i) flow.term.emplace_back(a, -1.0);
    }
    t.own.push_back(flow);
  }
  return t;
}
int arc_of(const Tiny& t, int i, int j) {
  return static_cast<int>(std::find(t.arc.begin(), t.arc.end(), std::make_pair(i, j)) - t.arc.begin());
}

// rng: columns and rows in any order.
Built build(const Tiny& t, Rng* rng = nullptr) {
  const int P = t.positions(), K = t.vehicles;
  std::vector<int> col(at(K * P));
  std::iota(col.begin(), col.end(), 0);
  std::vector<std::pair<int, int>> row;  // vehicle and own row; or -1 and a customer
  for (int k = 0; k < K; ++k) {
    for (size_t r = 0; r < t.own.size(); ++r) row.emplace_back(k, static_cast<int>(r));
  }
  for (int i = 1; i <= t.customers; ++i) row.emplace_back(-1, i);
  if (rng) {
    for (size_t i = col.size(); i > 1; --i) std::swap(col[i - 1], col[at(draw(*rng, 0, static_cast<int>(i) - 1))]);
    for (size_t i = row.size(); i > 1; --i) std::swap(row[i - 1], row[at(draw(*rng, 0, static_cast<int>(i) - 1))]);
  }
  Built b;
  b.at.assign(at(K), std::vector<Index>(at(P)));
  ModelBuilder m;
  m.model().sense = t.maximize ? ObjSense::Maximize : ObjSense::Minimize;
  for (int c : col) {
    const Col& what = t.col[at(c % P)];
    b.at[at(c / P)][at(c % P)] = m.add_col("c" + std::to_string(c), what.cost, what.lb, what.ub, what.type);
  }
  for (const auto& [k, r] : row) {
    if (k >= 0) {
      const Row& what = t.own[at(r)];
      const Index i = m.add_row("r" + std::to_string(k) + "_" + std::to_string(r), what.lb, what.ub);
      for (const auto& [p, v] : what.term) m.add_coef(i, b.at[at(k)][at(p)], v);
      continue;
    }
    const Index i = m.add_row("visit" + std::to_string(r), t.must[at(r)] ? 1.0 : -kInf, 1.0);
    for (int v = 0; v < K; ++v) {
      for (int a = 0; a < t.arcs(); ++a) {
        if (t.arc[at(a)].second == r) m.add_coef(i, b.at[at(v)][at(a)], 1.0);
      }
    }
  }
  b.model = m.build();
  return b;
}

// ---- the points ---------------------------------------------------------------------------------------------------

// By how much a sum misses [lb, ub], rounded up: 0 only if it does not.
double missed(const DirectedSum& sum, double lb, double ub) {
  double most = 0.0;
  if (is_finite(ub)) {
    DirectedSum over = sum;
    over.add(-ub);
    if (!over.known() || over.sign() > 0) most = over.up();
  }
  if (is_finite(lb)) {
    DirectedSum under;
    under.add(lb), under.add(sum, -1.0);
    if (!under.known() || under.sign() > 0) most = std::max(most, under.up());
  }
  return most;
}
double missed(const Row& row, const std::vector<double>& x) {
  DirectedSum sum;
  for (const auto& [p, v] : row.term) sum.add_product(v, x[at(p)]);
  return missed(sum, row.lb, row.ub);
}

struct Plan {  // a set of arcs that one vehicle may use
  unsigned visits = 0;
  double cost = 0.0;
  std::vector<std::vector<double>> points;  // values of all positions; the times at extremes of what the rows leave them
};

// The points of one vehicle with the arcs of `x`: each time in turn at a bound, or where a row leaves off that has no other open
// time; in every order of the times. Every row and bound holds up to `slack`, by exact sums.
void add_points(const Tiny& t, std::vector<double> x, double slack, size_t most, std::vector<std::vector<double>>* out) {
  std::vector<int> times;
  for (int p = t.arcs(); p < t.positions(); ++p) times.push_back(p);
  for (const Row& r : t.own) {
    const bool timed = std::any_of(r.term.begin(), r.term.end(), [&](const auto& a) { return a.first >= t.arcs(); });
    if (!timed && missed(r, x) > slack) return;
  }
  std::set<std::vector<double>> found;
  std::vector<char> open(at(t.positions()), 0);
  long long looks = 0, limit = 0;
  std::function<void(size_t)> next = [&](size_t i) {
    if (found.size() >= most || ++looks > limit) return;
    if (i == times.size()) {
      if (std::all_of(t.own.begin(), t.own.end(), [&](const Row& r) { return missed(r, x) <= slack; })) found.insert(x);
      return;
    }
    const int p = times[i];
    const Col& c = t.col[at(p)];
    std::set<double> values;
    auto offer = [&](double v) {
      if (std::abs(v) < 1e-100) v = 0.0;  // not the doubles beside 0, whose products are none
      if (is_finite(v) && v >= c.lb - slack && v <= c.ub + slack) values.insert(v);
    };
    offer(c.lb), offer(c.ub);
    if (slack > 0.0) offer(c.lb - slack), offer(c.ub + slack);
    for (const Row& r : t.own) {
      double a = 0.0;
      bool alone = true;
      DirectedSum rest;
      for (const auto& [q, v] : r.term) {
        if (q == p) a = v;
        else if (open[at(q)]) alone = false;
        else rest.add_product(-v, x[at(q)]);
      }
      if (a == 0.0 || !alone) continue;
      for (const auto& [side, way] : {std::pair(r.lb, -1.0), std::pair(r.ub, 1.0)}) {
        if (!is_finite(side)) continue;
        DirectedSum left = rest;
        left.add(side), left.add(way * slack);
        const double v = left.nearest() / a;
        offer(before(v)), offer(v), offer(after(v));
      }
    }
    open[at(p)] = 0;
    for (const double v : values) {
      x[at(p)] = v;
      next(i + 1);
    }
    open[at(p)] = 1;
  };
  do {
    for (int p : times) open[at(p)] = 1;
    limit += 300;  // for each order
    next(0);
    looks = limit;
  } while (std::next_permutation(times.begin(), times.end()));
  out->assign(found.begin(), found.end());
}

std::vector<Plan> plans(const Tiny& t, double slack, size_t most = 64) {
  std::vector<Plan> list;
  for (unsigned set = 0; set < 1U << t.arcs(); ++set) {
    std::vector<int> in(at(t.customers + 1), 0), out(in);
    Plan plan;
    std::vector<double> x(at(t.positions()), 0.0);
    for (int a = 0; a < t.arcs(); ++a) {
      if (!(set >> a & 1)) continue;
      const auto [i, j] = t.arc[at(a)];
      ++out[at(i)], ++in[at(j)];
      x[at(a)] = 1.0;
      plan.cost += t.col[at(a)].cost;
      if (j > 0) plan.visits |= 1U << j;
    }
    if (in != out || *std::max_element(in.begin() + 1, in.end()) > 1) continue;
    add_points(t, x, slack, most, &plan.points);
    if (!plan.points.empty()) list.push_back(std::move(plan));
  }
  return list;
}

// Every way for the vehicles to share the visits.
void every_choice(const Tiny& t, const std::vector<Plan>& list, const std::function<void(const std::vector<const Plan*>&, double)>& see) {
  unsigned must = 0;
  for (int i = 1; i <= t.customers; ++i) must |= t.must[at(i)] ? 1U << i : 0U;
  std::vector<const Plan*> chosen;
  std::function<void(unsigned, double)> next = [&](unsigned visits, double cost) {
    if (static_cast<int>(chosen.size()) == t.vehicles) {
      if ((visits & must) == must) see(chosen, cost);
      return;
    }
    for (const Plan& p : list) {
      if (visits & p.visits) continue;
      chosen.push_back(&p);
      next(visits | p.visits, cost + p.cost);
      chosen.pop_back();
    }
  };
  next(0U, 0.0);
}

double best_of(const Tiny& t, const std::vector<Plan>& list) {  // as a minimum: a point's value, so never below the optimum
  double best = kInf;
  every_choice(t, list, [&](const std::vector<const Plan*>&, double cost) { best = std::min(best, t.maximize ? -cost : cost); });
  return best;
}

std::vector<double> point_of(const Built& b, const std::vector<const Plan*>& chosen, const std::vector<size_t>& which) {
  std::vector<double> x(at(b.model.num_cols()), 0.0);
  for (size_t k = 0; k < chosen.size(); ++k) {
    const std::vector<double>& mine = chosen[k]->points[which[k]];
    for (size_t p = 0; p < mine.size(); ++p) x[b.at[k][p]] = mine[p];
  }
  return x;
}

// ---- inclusion ----------------------------------------------------------------------------------------------------

struct Inclusion {
  long long points = 0, none = 0, outside = 0, other_value = 0;
  double worst = 0.0;  // the most by which a row or a bound is missed
  long long faults() const { return none + outside + other_value; }
  void add(const Inclusion& o) {
    points += o.points, none += o.none, outside += o.outside, other_value += o.other_value;
    worst = std::max(worst, o.worst);
  }
};

// Every choice of plans, with up to `each` ways to combine their points. slack 0: no row and no bound of the relaxation is missed
// at all. Otherwise the points hold the model within its tolerance only: once their times are moved into their bounds, the
// rows that are a row of the model, entry by entry, are missed by no more than that one may be then, and no other one is.
Inclusion include(const Tiny& t, const Built& b, const std::vector<Plan>& list, const FleetAggregate& a, double slack, Rng& rng, int each) {
  Inclusion out;
  const SparseMatrix rows = a.model.A.transpose();
  std::vector<double> allowed(at(a.model.num_rows()), 0.0);
  for (Index r = 0; r < a.model.num_rows() && slack > 0.0; ++r) {
    std::vector<double> mine(rows.value.begin() + rows.begin(r), rows.value.begin() + rows.end(r));
    for (const Row& row : t.own) {
      for (const double s : {1.0, -1.0}) {
        const double lb = s > 0.0 ? row.lb : -row.ub, ub = s > 0.0 ? row.ub : -row.lb;
        if (a.model.row_lb[r] != lb && a.model.row_ub[r] != ub) continue;
        std::vector<double> its;
        double room = 1.0;
        for (const auto& [p, v] : row.term) {
          if (v != 0.0) its.push_back(s * v), room += p >= t.arcs() ? std::abs(v) : 0.0;
        }
        if (std::is_permutation(mine.begin(), mine.end(), its.begin(), its.end())) allowed[r] = std::max(allowed[r], slack * room);
      }
    }
  }
  // A load on the way (rule 5) is a sum that fleet_agg_map takes in doubles, one term for each place: where the weights have
  // digits that such a sum rounds off, the load is only that near to the real one, and so are its rows.
  std::vector<double> rounded(at(a.model.num_cols()), 0.0);
  for (const FleetGroup& g : a.group) {
    for (const FleetGroup::Load& load : g.load) {
      bool whole = true;
      for (const std::vector<double>* v : {&load.weight, &load.low, &load.self}) {
        for (const double w : *v) whole = whole && std::ldexp(w, 40) == std::round(std::ldexp(w, 40)) && w < 100.0;
      }
      for (const Index j : load.col) {
        if (j >= 0 && !whole) rounded[j] = 0x1p-52 * t.customers * a.model.col_ub[j];
      }
    }
  }
  for (Index j = 0; j < a.model.num_cols(); ++j) {
    if (rounded[j] == 0.0) continue;
    for (Index k = a.model.A.begin(j); k < a.model.A.end(j); ++k) allowed[a.model.A.index[k]] += rounded[j];
  }
  every_choice(t, list, [&](const std::vector<const Plan*>& chosen, double cost) {
    long long all = 1;
    for (const Plan* p : chosen) all = std::min(all * static_cast<long long>(p->points.size()), 1LL << 40);
    for (int i = 0; i < std::min<long long>(all, each); ++i) {
      std::vector<size_t> which;
      long long code = i;
      for (const Plan* p : chosen) {
        const int n = static_cast<int>(p->points.size());
        which.push_back(all <= each ? static_cast<size_t>(code % n) : at(draw(rng, 0, n - 1)));
        code /= n;
      }
      std::vector<double> x = point_of(b, chosen, which);
      for (Index j = 0; j < b.model.num_cols(); ++j) {
        if (!is_integral_type(b.model.col_type[j])) x[j] = std::clamp(x[j], b.model.col_lb[j], b.model.col_ub[j]);
      }
      ++out.points;
      const std::vector<double> y = fleet_agg_map(a, x);
      if (y.empty()) {
        ++out.none;
        continue;
      }
      double most = 0.0;
      for (Index j = 0; j < a.model.num_cols(); ++j) {
        most = std::max({most, y[j] - a.model.col_ub[j] - rounded[j], a.model.col_lb[j] - y[j] - rounded[j]});
      }
      for (Index r = 0; r < a.model.num_rows(); ++r) {
        DirectedSum sum;
        for (Index k = rows.begin(r); k < rows.end(r); ++k) sum.add_product(rows.value[k], y[rows.index[k]]);
        most = std::max(most, missed(sum, a.model.row_lb[r], a.model.row_ub[r]) - allowed[r]);
      }
      out.outside += most > 0.0;
      out.worst = std::max(out.worst, most);
      out.other_value += a.model.objective_value(y) != cost;
    }
  });
  return out;
}

bool read(const Model& m, FleetAggregate* a, int broken = 0) {
  const char* reason = "";
  long long looked = 0;
  return fleet_agg_read(m, a, &reason, &looked, broken);
}

// ---- the review's fleet and its relatives -------------------------------------------------------------------------

// Two vehicles, two customers; the way 1, 2, 1 without the depot pays, and the row H x12 - H x21 + t + u <= b allows it to one
// that has t at its least and u at 0. turn: which of its rows and columns have the other sign, and which way the arcs go.
Tiny review_fleet(double H, double b, unsigned turn) {
  const bool back = turn & 1, minus_t = turn & 2, minus_u = turn & 4, minus_row = turn & 8, other = turn & 16;
  Tiny t = with_arcs(2, 2, [](int i, int j) { return i * j == 2 ? -1.0 : 0.0; });
  if (turn & 32) {
    t.maximize = true;
    for (Col& c : t.col) c.cost = -c.cost;
  }
  auto time = [&](double lb, double ub, bool minus) { t.col.push_back({0.0, minus ? -ub : lb, minus ? -lb : ub, VarType::Continuous}); };
  const int T = t.positions(), U = T + 1;
  time(b, std::max(1.0, 2.0 * b), minus_t), time(0.0, 1.0, minus_u);
  auto row = [&](std::vector<std::pair<int, double>> term, double lb, double ub, bool minus) {
    if (minus) {
      for (auto& a : term) a.second = -a.second;
      std::swap(lb, ub), lb = -lb, ub = -ub;
    }
    t.own.push_back({std::move(term), lb, ub});
  };
  const double ts = minus_t ? -1.0 : 1.0, us = minus_u ? -1.0 : 1.0;
  const int one = back ? 2 : 1, two = back ? 1 : 2;
  row({{T, ts}, {arc_of(t, 0, one), 1.0}}, b, kInf, other);
  row({{U, us}, {arc_of(t, 0, two), 1.0}}, -kInf, 1.0, other);
  row({{arc_of(t, one, two), H}, {arc_of(t, two, one), -H}, {T, ts}, {U, us}}, -kInf, b, minus_row);
  return t;
}

// ---- fleets with any rows -----------------------------------------------------------------------------------------

double power(int e) { return std::ldexp(1.0, e); }

// A number that says little by itself: a small dyadic one, one of the tolerance's size, a decimal, or a neighbour of these.
double small_number(Rng& rng) {
  double v = 0.0;
  switch (draw(rng, 0, 7)) {
    case 0: v = draw(rng, 0, 4); break;
    case 1: v = draw(rng, 1, 7) * power(-draw(rng, 1, 6)); break;
    case 2: v = power(-draw(rng, 10, 40)); break;
    case 3: v = draw(rng, 1, 3) + power(-draw(rng, 10, 40)); break;
    case 4: v = draw(rng, 1, 30) / 10.0; break;
    case 5: v = draw(rng, 1, 30) * 1e-7; break;
    case 6: v = draw(rng, 1, 9) / 3.0; break;
    default: v = 1.0; break;
  }
  const int by = v == 0.0 ? 2 : draw(rng, 0, 5);
  return by == 0 ? after(v) : by == 1 ? before(v) : v;
}
double large_number(Rng& rng) {
  double v = draw(rng, 0, 3) == 0 ? draw(rng, 2, 100) * 1.1 : power(draw(rng, 1, draw(rng, 0, 1) ? 12 : 52));
  if (draw(rng, 0, 3) == 0) v += small_number(rng);
  const int by = draw(rng, 0, 7);
  return by == 0 ? after(v) : by == 1 ? before(v) : v;
}

// Flows, visits and costs as in any fleet; the times' rows and the loads take the forms that the rules read, with any numbers.
Tiny random_tiny(Rng& rng) {
  const int n = draw(rng, 0, 3) == 0 ? 3 : 2;
  Tiny t = with_arcs(draw(rng, 0, 3) == 0 ? 3 : 2, n, [&](int, int) { return draw(rng, -4, 9); });
  for (int i = 1; i <= n; ++i) t.must[at(i)] = draw(rng, 0, 3) > 0;
  t.maximize = draw(rng, 0, 1);
  auto in = [&](int i, double v, std::vector<std::pair<int, double>>* term) {
    for (int a = 0; a < t.arcs(); ++a) {
      if (t.arc[at(a)].second == i) term->emplace_back(a, v);
    }
  };
  // plain: times that grow along every arc, so that the loads are read too.
  const bool plain = draw(rng, 0, 2) == 0, second = !plain && n == 2 && draw(rng, 0, 2) == 0, clock = draw(rng, 0, 2) == 0;
  std::vector<int> T(at(n + 1), -1), U(at(n + 1), -1);
  auto time = [&](bool zero) {
    const double lb = zero ? 0.0 : small_number(rng);
    double ub = draw(rng, 0, 5) == 0 ? std::max(after(lb), 1e-12) : lb + draw(rng, 0, 3) * small_number(rng);
    if (zero && ub == 0.0) ub = 1.0;
    if (plain) ub += 6.0;
    t.col.push_back({0.0, lb, std::max(lb, ub), VarType::Continuous});
    return t.positions() - 1;
  };
  for (int i = 1; i <= n; ++i) {
    const bool zero = draw(rng, 0, 3) == 0;
    T[at(i)] = time(zero);
    if (zero) {  // 0 where the customer is not visited
      Row r;
      const double a = draw(rng, 0, 1) ? 1.0 : small_number(rng) + 0.5;
      r.term.emplace_back(T[at(i)], a);
      in(i, -std::max(small_number(rng), a * t.col.back().ub), &r.term);
      r.ub = 0.0;
      t.own.push_back(r);
    }
    if (second) U[at(i)] = time(false);
  }
  // Rows over the times of two customers.
  const double both = draw(rng, 0, 2) == 0 ? small_number(rng) + 0.5 : 1.0;
  for (int i = 1; i <= n; ++i) {
    for (int j = 1; j <= n; ++j) {
      if (i == j || (!plain && draw(rng, 0, 5) == 0)) continue;
      const int form = plain ? 0 : draw(rng, 0, 4);
      const int from = T[at(i)], to = second && form == 4 ? U[at(j)] : T[at(j)];
      const double step = plain ? 0.25 + small_number(rng) : (draw(rng, 0, 2) == 0 ? -1.0 : 1.0) * small_number(rng);
      const double M = draw(rng, 0, 2) ? large_number(rng) : t.col[at(from)].ub - t.col[at(to)].lb + step;
      Row r;
      r.term = {{from, both}, {to, form >= 3 ? both : -both}, {arc_of(t, i, j), M}};
      r.ub = form >= 3 ? small_number(rng) + both * t.col[at(from)].lb : M - step;
      if (form == 1 || form == 3) r.term.emplace_back(arc_of(t, j, i), draw(rng, 0, 1) ? -M : M - small_number(rng));
      if (form == 2) in(j, -small_number(rng), &r.term), in(i, small_number(rng), &r.term);
      std::sort(r.term.begin(), r.term.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      for (size_t k = 1; k < r.term.size();) {
        if (r.term[k].first != r.term[k - 1].first) {
          ++k;
          continue;
        }
        r.term[k - 1].second += r.term[k].second;
        r.term.erase(r.term.begin() + static_cast<std::ptrdiff_t>(k));
      }
      t.own.push_back(r);
    }
  }
  // Rows of one customer.
  for (int i = 1; i <= n; ++i) {
    if (draw(rng, 0, 1)) {
      Row r;
      const double a = draw(rng, 0, 1) ? 1.0 : small_number(rng) + 0.25;
      r.term = {{T[at(i)], a}, {arc_of(t, 0, i), draw(rng, 0, 1) ? large_number(rng) : small_number(rng)}};
      r.lb = a * t.col[at(T[at(i)])].lb + (draw(rng, 0, 1) ? small_number(rng) : 0.0);
      t.own.push_back(r);
    }
    if (second && draw(rng, 0, 1)) {
      Row r;
      r.term = {{T[at(i)], 1.0}, {U[at(i)], draw(rng, 0, 1) ? 1.0 : -1.0}};
      in(i, large_number(rng), &r.term);
      r.ub = r.term.back().second + t.col[at(U[at(i)])].ub + small_number(rng);
      t.own.push_back(r);
    }
  }
  if (clock) {  // a time at the depot, which is passed often: what the ways out ask for, and what the ways back allow
    const int D = t.positions();
    const double most = draw(rng, 4, 12);
    t.col.push_back({0.0, 0.0, most, VarType::Continuous});
    const double a = draw(rng, 0, 1) ? 1.0 : small_number(rng) + 0.5;
    for (int i = 1; i <= n; ++i) {
      Row early, late;
      early.term = {{D, a}, {arc_of(t, 0, i), a * most - small_number(rng)}}, early.ub = a * most;
      late.term = {{D, a}, {arc_of(t, i, 0), -small_number(rng)}}, late.lb = 0.0;
      if (draw(rng, 0, 4)) t.own.push_back(early);
      if (draw(rng, 0, 4)) t.own.push_back(late);
    }
  }
  if (plain || draw(rng, 0, 1)) {  // a load
    Row r;
    double most = 0.0;
    for (int j = 1; j <= n; ++j) {
      const double w = small_number(rng) + 0.5;
      in(j, w, &r.term), most += w;
    }
    r.ub = draw(rng, 0, 2) ? most : 0.75 * most;
    t.own.push_back(r);
  }
  if (draw(rng, 0, 1)) {  // one way out for each vehicle
    Row r;
    for (int j = 1; j <= n; ++j) r.term.emplace_back(arc_of(t, 0, j), 1.0);
    r.ub = 1.0;
    t.own.push_back(r);
  }
  // Other signs, other sizes.
  for (int p = t.arcs(); p < t.positions(); ++p) {
    if (draw(rng, 0, 3)) continue;
    Col& c = t.col[at(p)];
    std::swap(c.lb, c.ub), c.lb = -c.lb, c.ub = -c.ub;
    for (Row& r : t.own) {
      for (auto& [q, v] : r.term) v = q == p ? -v : v;
    }
  }
  for (Row& r : t.own) {
    const double by = (draw(rng, 0, 1) ? 1.0 : -1.0) * power(draw(rng, 0, 2) ? 0 : draw(rng, -4, 6));
    for (auto& a : r.term) a.second *= by;
    r.lb *= by, r.ub *= by;
    if (by < 0.0) std::swap(r.lb, r.ub);
  }
  return t;
}

// ---- solves -------------------------------------------------------------------------------------------------------

SolverParams quiet() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.mip_rel_gap = p.mip_abs_gap = 0.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

SolveResult run(const Model& m, bool on, const SolverParams& p, const std::vector<double>& start = {}, int broken = 0) {
  milp_test::ScopedEnv env("MILP_FLEET_AGG", on ? nullptr : "0");  // on: the default
  env.set("MILP_DEBUG_FLEET_AGG", std::to_string(broken).c_str());
  return solve(m, p, start);
}

// What is wrong with an answer if a point of value `best` (as a minimum) holds the model exactly; "": nothing. The point has to be
// one of the model, no bound may pass `best`, and a proof is worth the gap that was asked for. NUMERIC says nothing of its point:
// the answer's check (answer_check.hpp) gives that status to one that misses a row with a term of 2^34 or more, and keeps it.
std::string fault(const Tiny& t, const Built& b, const SolveResult& r, const SolverParams& p, double best) {
  const double sense = t.maximize ? -1.0 : 1.0, room = 1e-6 * std::max(1.0, std::abs(best));
  char text[200] = "";
  if (r.has_solution && r.status != Status::NumericalError && b.model.violation(r.x).max() > 1e-6) {
    std::snprintf(text, sizeof text, "%s with a point that misses the model by %.3g", to_string(r.status), b.model.violation(r.x).max());
  } else if (r.status == Status::Infeasible && is_finite(best)) {
    std::snprintf(text, sizeof text, "INFEASIBLE with a point of %g", sense * best);
  } else if (is_finite(best) && (std::isnan(r.bound) || sense * r.bound > best + room)) {
    std::snprintf(text, sizeof text, "%s with bound %.12g, but a point of %g", to_string(r.status), r.bound, sense * best);
  } else if (r.status == Status::Optimal) {
    const double gap = std::max(p.mip_abs_gap, p.mip_rel_gap * std::abs(r.objective));
    if (!r.has_solution) std::snprintf(text, sizeof text, "OPTIMAL without a point");
    else if (sense * r.objective > best + gap + room) std::snprintf(text, sizeof text, "OPTIMAL %.12g, but a point of %g", r.objective, sense * best);
  }
  return text;
}

FleetCounts since(const FleetCounts& c0) {
  const FleetCounts c = fleet_agg_counts();
  return {c.looked - c0.looked, c.recognized - c0.recognized, c.proven - c0.proven,
          c.open - c0.open, c.no_point - c0.no_point, c.stopped - c0.stopped};
}

}  // namespace

// The review's row with H from 2^4 to 2^60 and b from 2^-2 to 2^-40 and the doubles beside these, in all 64 arrangements of its
// signs, over the sizes where a sum of the two is a double and where it is not.
TEST(fleet_exact_sweep_through_the_cancellation) {
  Rng rng(1);
  Inclusion now, old;
  long long cases = 0, seen = 0, shared_rows = 0;
  const int step = milp_test::kSanitized ? 8 : 1;
  unsigned turn = 0;
  for (int p = 4; p <= 60; p += step) {
    for (const int q : {2, 9, 18, 19, 27, 40}) {
      for (const double near : {0.0, 1.0, -1.0}) {
        turn = (turn + 37) % 64;  // all of them, in some order
        const double b = near == 0.0 ? power(-q) : std::nextafter(power(-q), near), H = turn % 3 == 0 ? after(power(p)) : power(p);
        const Tiny t = review_fleet(H, b, turn);
        const Built built = build(t, turn % 2 ? &rng : nullptr);
        const std::vector<Plan> list = plans(t, 0.0);
        CHECK_EQ(best_of(t, list), -2.0);
        FleetAggregate a;
        REQUIRE(read(built.model, &a));
        shared_rows += a.shared_rows;
        ++cases;
        const Inclusion i = include(t, built, list, a, 0.0, rng, 16);
        CHECK(i.points > 0);
        CHECK_EQ(i.faults(), 0);
        now.add(i);
        REQUIRE(read(built.model, &a, 9));
        const Inclusion o = include(t, built, list, a, 0.0, rng, 16);
        seen += o.faults() > 0;
        old.add(o);
      }
    }
  }
  std::printf("  %lld fleets, %lld rows with times: %lld points, %lld outside; with the old subtraction %lld fleets lose a point, by up to %.3g\n",
              cases, shared_rows, now.points, now.outside, seen, old.worst);
  CHECK(shared_rows >= 3 * cases);  // the row in question is not simply left out
  CHECK(seen > cases / 20);
}

// Any rows, any numbers.
TEST(fleet_exact_points_of_any_fleet) {
  Rng rng(seed(2));
  Inclusion now, old;
  long long fleets = 0, seen = 0, shared = 0, threshold = 0, loads = 0, certified = 0, uncertified = 0;
  const int count = cases(600, 6);
  for (int i = 0; i < count; ++i) {
    const Tiny t = random_tiny(rng);
    const Built b = build(t, i % 2 ? &rng : nullptr);
    FleetAggregate a;
    if (!read(b.model, &a)) continue;
    const std::vector<Plan> list = plans(t, 0.0);
    const Inclusion in = include(t, b, list, a, 0.0, rng, 6);
    if (in.faults() > 0) std::printf("  fleet %d: %lld of %lld points, by %.3g\n", i, in.faults(), in.points, in.worst);
    CHECK_EQ(in.faults(), 0);
    now.add(in);
    fleets += in.points > 0;
    shared += a.shared_rows, threshold += a.threshold_rows, loads += a.load_rows;
    certified += a.certified, uncertified += a.uncertified;
    REQUIRE(read(b.model, &a, 9));
    const Inclusion was = include(t, b, list, a, 0.0, rng, 6);
    seen += was.faults() > 0;
    old.add(was);
  }
  std::printf("  %lld fleets with a point, %lld points: %lld without an image, %lld outside, %lld of another value; %lld rows with times, "
              "%lld threshold rows, %lld load rows; %lld certified, %lld not; with the old subtraction %lld fleets lose a point, by up to %.3g\n",
              fleets, now.points, now.none, now.outside, now.other_value, shared, threshold, loads, certified, uncertified, seen, old.worst);
  CHECK(fleets > count / 4 && threshold > 0 && loads > 0);
  CHECK(seen > 0);
}

// Points that hold the model within the tolerance, at its edge.
TEST(fleet_exact_points_at_the_tolerance) {
  Rng rng(seed(3));
  Inclusion now;
  long long beyond = 0;
  const int count = cases(300, 4);
  for (int i = 0; i < count; ++i) {
    Tiny t = i % 4 ? random_tiny(rng) : review_fleet(power(draw(rng, 4, 45)), small_number(rng) + power(-20), rng() % 64);
    if (draw(rng, 0, 3) == 0) {  // bounds that an integer value of 1 misses by less than the tolerance
      for (int a = 0; a < t.arcs(); ++a) t.col[at(a)].ub = 0.9999995;
    }
    const Built b = build(t, i % 2 ? &rng : nullptr);
    FleetAggregate a;
    if (!read(b.model, &a)) continue;
    const std::vector<Plan> list = plans(t, 1e-6);
    const Inclusion in = include(t, b, list, a, 1e-6, rng, 6);
    if (in.faults() > 0) std::printf("  fleet %d: %lld of %lld points, by %.3g\n", i, in.faults(), in.points, in.worst);
    CHECK_EQ(in.faults(), 0);
    now.add(in);
    beyond += best_of(t, list) < best_of(t, plans(t, 0.0));
  }
  std::printf("  %lld points, %lld outside; the tolerance gives a better value to %lld fleets\n", now.points, now.outside, beyond);
  CHECK(now.points > count);
}

// The review's fleet, solved: every size of H on both sides of where the subtraction broke, relative and absolute gaps, with
// and without a start, none declined for its size. The optimum is -2 (2 if it is a maximum).
TEST(fleet_exact_review_answers) {
  Rng rng(4);
  const FleetCounts c0 = fleet_agg_counts();
  long long solves = 0, wrong = 0, off_wrong = 0, old_wrong = 0, old_solves = 0;
  unsigned turn = 0;
  for (const int p : {4, 12, 30, 33, 34, 35, 36, 37, 38, 40, 44, 48, 52}) {
    if (milp_test::kSanitized && p != 12 && p != 37 && p != 40) continue;
    for (const int q : {2, 18}) {
      for (const double gap : {0.0, 1e-6, 0.01, 0.1}) {
        for (const double abs_gap : {0.0, 1e-6, 0.5}) {
          turn = (turn + 37) % 64;
          const Tiny t = review_fleet(power(p), power(-q), turn);
          const Built b = build(t, turn % 2 ? &rng : nullptr);
          SolverParams s = quiet();
          s.mip_rel_gap = gap, s.mip_abs_gap = abs_gap;
          const std::string is = fault(t, b, run(b.model, true, s, {}, 10), s, -2.0);
          if (!is.empty()) std::printf("  H = 2^%d, b = 2^-%d, gaps %g and %g: %s\n", p, q, gap, abs_gap, is.c_str());
          CHECK(is.empty());
          ++solves, wrong += !is.empty();
          off_wrong += !fault(t, b, run(b.model, false, s), s, -2.0).empty();
          if (p + q > 53 && gap <= 1e-6 && abs_gap <= 1e-6) {
            ++old_solves;
            old_wrong += !fault(t, b, run(b.model, true, s, {}, 9), s, -2.0).empty();
          }
          if (abs_gap > 0.0) continue;
          // With a start the attempt is not made; the answer is no other one.
          const std::vector<Plan> list = plans(t, 0.0);
          std::vector<std::vector<double>> starts;
          every_choice(t, list, [&](const std::vector<const Plan*>& chosen, double cost) {
            if (starts.size() < 2 && (std::abs(cost) == 2.0) == starts.empty()) starts.push_back(point_of(b, chosen, {0, 0}));
          });
          for (const std::vector<double>& start : starts) {
            const std::string with = fault(t, b, run(b.model, true, s, start, 10), s, -2.0);
            if (!with.empty()) std::printf("  H = 2^%d, b = 2^-%d, gap %g, a start: %s\n", p, q, gap, with.c_str());
            CHECK(with.empty());
            ++solves, wrong += !with.empty();
          }
        }
      }
    }
  }
  const FleetCounts c = since(c0);
  std::printf("  %lld solves, %lld wrong, %lld proven by the relaxation; %lld wrong with the switch off; with the old subtraction %lld of %lld\n",
              solves, wrong, c.proven, off_wrong, old_wrong, old_solves);
  CHECK(c.proven > 0);
  CHECK(old_wrong > 0);
}

// Any fleet, solved with any gaps. One in four is a relative of the review's: any H and b, and other costs.
TEST(fleet_exact_answers_of_any_fleet) {
  Rng rng(seed(5));
  long long solves = 0, wrong = 0, off_wrong = 0, old_wrong = 0, known = 0, numeric = 0, off_numeric = 0;
  FleetCounts c;
  const int count = cases(400, 10);
  for (int i = 0; i < count; ++i) {
    Tiny t = i % 4 ? random_tiny(rng) : review_fleet(large_number(rng), small_number(rng), rng() % 64);
    for (int p = 0; p < t.arcs() && i % 4 == 0; ++p) t.col[at(p)].cost += draw(rng, -1, 1);
    const Built b = build(t, i % 2 ? &rng : nullptr);
    FleetAggregate a;
    if (!read(b.model, &a)) continue;
    const double best = best_of(t, plans(t, 0.0, 1));
    SolverParams s = quiet();
    s.mip_rel_gap = std::vector<double>{0.0, 1e-6, 0.01, 0.1}[rng() % 4];
    s.mip_abs_gap = std::vector<double>{0.0, 1e-6, 1.0}[rng() % 3];
    const FleetCounts c0 = fleet_agg_counts();
    const SolveResult r = run(b.model, true, s);
    c = {c.looked, c.recognized, c.proven + since(c0).proven, c.open + since(c0).open, c.no_point + since(c0).no_point, 0};
    const SolveResult plain = run(b.model, false, s);
    const std::string is = fault(t, b, r, s, best), off = fault(t, b, plain, s, best);
    if (!is.empty() || !off.empty()) {
      if (const char* dir = std::getenv("MILP_FUZZ_DUMP")) {
        write_mps(b.model, std::string(dir) + "/fleet_exact_" + std::to_string(seed(5)) + "_" + std::to_string(i) + ".mps");
      }
      std::printf("  fleet %d, gaps %g and %g: %s; off: %s\n", i, s.mip_rel_gap, s.mip_abs_gap, is.empty() ? "right" : is.c_str(),
                  off.empty() ? "right" : off.c_str());
    }
    CHECK(is == off || is.empty());  // the ordinary search's own faults are printed and counted
    numeric += r.status == Status::NumericalError, off_numeric += plain.status == Status::NumericalError;
    ++solves, known += is_finite(best), wrong += !is.empty(), off_wrong += !off.empty();
    old_wrong += !fault(t, b, run(b.model, true, s, {}, 9), s, best).empty();
  }
  std::printf("  %lld fleets, %lld with a point; %lld wrong, %lld with the switch off, %lld with the old subtraction; %lld proven by the "
              "relaxation, %lld points left open, %lld without a point; %lld NUMERIC, %lld with the switch off\n",
              solves, known, wrong, off_wrong, old_wrong, c.proven, c.open, c.no_point, numeric, off_numeric);
  CHECK(known > count / 4 && c.proven > 0);
}

// The attempt interrupted at every moment, and its solves ended by a limit: that may leave less of an answer, never a proof
// that the solves have not made, and never a bound that a point passes.
TEST(fleet_exact_interrupts_and_limits_prove_nothing) {
  Rng rng(6);
  const milp_test::ScopedEnv env("MILP_DEBUG_FLEET_AGG", "10");
  enum When { BeforeRelaxation, AfterRelaxation, BeforeSplit, AfterSplit, RelaxationAtLimit, NoPointAtLimit, SplitAtLimit, Never, Moments };
  long long proven[Moments] = {}, answers[Moments] = {}, bounds[Moments] = {}, wrong = 0;
  const int count = milp_test::sanitized_count(60, 6);
  for (int i = 0; i < count; ++i) {
    const Tiny t = i % 3 ? random_tiny(rng) : review_fleet(power(draw(rng, 30, 44)), power(-draw(rng, 2, 18)), rng() % 64);
    const Built b = build(t, &rng);
    const double best = best_of(t, plans(t, 0.0, 1)), sense = t.maximize ? -1.0 : 1.0;
    FleetAggregate a;
    if (!read(b.model, &a)) continue;
    for (int when = 0; when < Moments; ++when) {
      std::atomic<bool> stop{false};
      const InterruptScope scope(&stop);
      SolverParams p = quiet();
      p.interrupt = &stop;
      p.mip_rel_gap = i % 2 ? 0.01 : 0.0;
      int calls = 0;
      FleetRecord record;
      const FleetAttempt attempt = fleet_agg_solve(b.model, p, {}, Timer(), Logger(0), [&](const Model& m, const SolverParams& q) {
        const int call = calls++;
        if (when == (call == 0 ? BeforeRelaxation : BeforeSplit)) stop = true;
        SolveResult r = solve(m, q);
        if (when == (call == 0 ? AfterRelaxation : AfterSplit)) stop = true;
        const bool cut = when == (call == 0 ? RelaxationAtLimit : SplitAtLimit);
        if (cut || (call == 0 && when == NoPointAtLimit)) r.status = Status::IterationLimit;
        if (call == 0 && when == NoPointAtLimit) r.has_solution = false, r.x.clear(), r.bound = -sense * kInf;
        return r;
      }, [&](const std::vector<double>& x, double value) {
        CHECK(b.model.violation(x).max() <= 1e-6);
        CHECK_NEAR(b.model.objective_value(x), value, 1e-9);
      }, &record);
      const bool proof = attempt.answer && attempt.answer->status == Status::Optimal;
      proven[when] += proof, answers[when] += attempt.answer.has_value(), bounds[when] += attempt.bound && is_finite(*attempt.bound);
      if (when == BeforeRelaxation || when == AfterRelaxation) {
        REQUIRE(attempt.answer.has_value());
        CHECK(attempt.answer->status == Status::Interrupted);
        CHECK_EQ(calls, 1);
      }
      if (when == RelaxationAtLimit || when == NoPointAtLimit) CHECK(!proof);
      std::string is = attempt.answer ? fault(t, b, *attempt.answer, p, best) : "";
      if (attempt.bound && sense * *attempt.bound > best + 1e-6 * std::max(1.0, std::abs(best))) is = "a bound that a point passes";
      if (!attempt.point.empty() && b.model.violation(attempt.point).max() > 1e-6) is = "a start that is no point";
      if (!is.empty()) std::printf("  fleet %d, moment %d: %s\n", i, when, is.c_str());
      CHECK(is.empty());
      wrong += !is.empty();
    }
  }
  std::printf("  proven / answers / bounds: before the relaxation %lld/%lld/%lld, after it %lld/%lld/%lld, before the split %lld/%lld/%lld, "
              "after it %lld/%lld/%lld, a limit %lld/%lld/%lld and %lld/%lld/%lld and %lld/%lld/%lld, none %lld/%lld/%lld; %lld wrong\n",
              proven[0], answers[0], bounds[0], proven[1], answers[1], bounds[1], proven[2], answers[2], bounds[2], proven[3], answers[3],
              bounds[3], proven[4], answers[4], bounds[4], proven[5], answers[5], bounds[5], proven[6], answers[6], bounds[6], proven[7],
              answers[7], bounds[7], wrong);
  CHECK(proven[Never] > 0 && bounds[RelaxationAtLimit] > 0);
}

// Whole solves under every work limit up to what they take, and with an end asked for at the first point.
TEST(fleet_exact_limits_of_the_solve) {
  Rng rng(7);
  long long solves = 0, ended = 0;
  const int count = milp_test::sanitized_count(24, 6);
  for (int i = 0; i < count; ++i) {
    const Tiny t = i % 2 ? random_tiny(rng) : review_fleet(power(35 + i / 2), power(-18), rng() % 64);
    const Built b = build(t);
    const double best = best_of(t, plans(t, 0.0, 1));
    const long long work = run(b.model, true, quiet(), {}, 10).stats.work;
    for (int k = 0; k <= 13; ++k) {
      SolverParams p = quiet();
      if (k < 13) p.work_limit = static_cast<double>(work) * k / 10.0;
      else p.on_incumbent = [](const std::vector<double>&, double, double) { return true; };
      p.mip_rel_gap = i % 4 ? 0.0 : 0.1;
      const SolveResult r = run(b.model, true, p, {}, 10);
      const std::string is = fault(t, b, r, p, best);
      if (!is.empty()) std::printf("  fleet %d, limit %d: %s\n", i, k, is.c_str());
      CHECK(is.empty());
      ++solves, ended += r.status == Status::IterationLimit || r.status == Status::Interrupted;
    }
  }
  std::printf("  %lld solves, %lld ended by the limit\n", solves, ended);
  CHECK(ended > count);
}

// Numbers that presolve is not trusted with (T-1091): the fleet is declined and the answer is the ordinary solve's. Just under the
// line it is read as before.
TEST(fleet_exact_large_numbers_are_declined) {
  // The review's fleet again: H in a row of two times, the smallest entry of that row, a side, a bound; ratio: H over that entry.
  struct Case {
    double H, small, side, bound;
    bool declined;
    const char* why;
  };
  constexpr double kUnder = 999999999.0;
  const std::vector<Case> all = {
      {1000.0, 1.0, 1.0, 1.0, false, ""},
      {kUnder, 1.0, 1.0, 1.0, false, ""},
      {1e9, 1.0, 1.0, 1.0, true, "an entry of 1e+09"},
      {power(37), 1.0, 1.0, 1.0, true, "an entry of 1.37e+11"},
      {1000.0, 1000.0 / kUnder, 1.0, 1.0, false, ""},
      {1000.0, 0.99e-6, 1.0, 1.0, true, "a row with entries from 9.9e-07 to 1e+03"},
      {1000.0, 1.0, kUnder / 2.0, 1.0, false, ""},
      {1000.0, 1.0, kUnder, 1.0, true, "in the relaxation, a side of 2e+09"},  // of two vehicles together
      {1000.0, 1.0, 1e9, 1.0, true, "a side of 1e+09"},
      {1000.0, 1.0, 1.0, kUnder / 4.0, false, ""},
      {1000.0, 1.0, 1.0, 1e9, true, "a bound of 1e+09"},
  };
  for (const Case& c : all) {
    Tiny t = review_fleet(c.H, 0.25, 0);
    t.own.back().term.back().second = c.small;
    t.own.push_back({{{0, 1.0}, {1, 1.0}}, -kInf, c.side});  // never binding
    t.col[at(t.arcs() + 1)].ub = c.bound;
    const Built b = build(t);
    FleetAggregate a;
    REQUIRE(read(b.model, &a));
    std::string why = fleet_agg_beyond(b.model);
    if (why.empty() && !(why = fleet_agg_beyond(a.model)).empty()) why = "in the relaxation, " + why;
    if (why.empty() == c.declined || !why.starts_with(c.why)) std::printf("  H %g, %g, side %g, bound %g: '%s'\n", c.H, c.small, c.side, c.bound, why.c_str());
    CHECK_EQ(!why.empty(), c.declined);
    CHECK(why.starts_with(c.why));
    const double best = best_of(t, plans(t, 0.0, 1));
    const SolverParams p = quiet();
    const FleetCounts c0 = fleet_agg_counts();
    const SolveResult on = run(b.model, true, p);
    const FleetCounts n = since(c0);
    CHECK_EQ(n.looked, 1);
    CHECK_EQ(n.recognized, c.declined ? 0 : 1);
    CHECK_EQ(n.proven + n.open + n.no_point + n.stopped, n.recognized);
    CHECK_EQ(fault(t, b, on, p, best), "");
    if (!c.declined) continue;
    const SolveResult off = run(b.model, false, p);
    CHECK(on.status == off.status);
    CHECK_EQ(on.objective, off.objective);
    CHECK_EQ(on.bound, off.bound);
    CHECK_EQ(on.stats.nodes, off.stats.nodes);
    CHECK_EQ(on.stats.lp_iterations, off.stats.lp_iterations);
  }
  // No bound at all is no large one.
  ModelBuilder free;
  free.add_col("x", 0.0, -kInf, kInf);
  CHECK_EQ(fleet_agg_beyond(free.build()), "");
}

// Rows whose sums no double can hold are left out, and with them what they would say about their arcs.
TEST(fleet_exact_rows_beyond_the_doubles) {
  Rng rng(8);
  constexpr double kMost = std::numeric_limits<double>::max();
  // The bound of t itself: its sum with the room is above every double.
  Tiny t = review_fleet(power(37), power(-18), 0);
  t.col[at(t.arcs())].ub = kMost;
  FleetAggregate a;
  Built b = build(t);
  auto all_inside = [&] {
    const Inclusion in = include(t, b, plans(t, 0.0), a, 0.0, rng, 16);
    return in.points > 0 && in.faults() == 0;
  };
  REQUIRE(read(b.model, &a));
  CHECK_EQ(a.certified, 0);
  CHECK_EQ(a.uncertified, 2);  // for the arc and the one back
  CHECK_EQ(a.shared_rows, 2);  // those of one place
  CHECK(all_inside());
  // Two bounds that overflow together: what the times may be at most has no value.
  t.col[at(t.arcs())].ub = t.col[at(t.arcs() + 1)].ub = 0.9 * kMost;
  b = build(t);
  REQUIRE(read(b.model, &a));
  CHECK_EQ(a.shared_rows, 2);
  CHECK(all_inside());
  // The largest entries whose sums are doubles: the row is there, and right.
  t = review_fleet(0.9 * kMost, power(-18), 0);
  b = build(t);
  REQUIRE(read(b.model, &a));
  CHECK_EQ(a.certified, 1);
  CHECK_EQ(a.shared_rows, 3);
  CHECK(all_inside());
  // A bound so small that its products have no exact error.
  t = review_fleet(power(37), 1e-300, 0);
  for (auto& [p, v] : t.own.back().term) v = p >= t.arcs() ? v * 1e-10 : v;
  b = build(t);
  REQUIRE(read(b.model, &a));
  CHECK_EQ(a.shared_rows, 2);
}

// Equations and visits with entries so small that a point may break them within the tolerance are not read as such.
TEST(fleet_exact_rows_that_the_tolerance_hides) {
  for (const double scale : {1e-3, 1e-7}) {
    for (const bool flows : {true, false}) {
      const Tiny t = review_fleet(16.0, 0.25, 0);
      Built b = build(t);
      ModelBuilder m;
      for (Index j = 0; j < b.model.num_cols(); ++j) {
        m.add_col(b.model.col_names[j], b.model.obj[j], b.model.col_lb[j], b.model.col_ub[j], b.model.col_type[j]);
      }
      const SparseMatrix rows = b.model.A.transpose();
      for (Index r = 0; r < b.model.num_rows(); ++r) {
        const bool visit = b.model.row_names[r].starts_with("visit"), flow = b.model.row_lb[r] == 0.0 && b.model.row_ub[r] == 0.0;
        const double by = (flows ? flow : visit) ? scale : 1.0;
        const Index i = m.add_row(b.model.row_names[r], by * b.model.row_lb[r], by * b.model.row_ub[r]);
        for (Index k = rows.begin(r); k < rows.end(r); ++k) m.add_coef(i, rows.index[k], by * rows.value[k]);
      }
      FleetAggregate a;
      CHECK_EQ(read(m.build(), &a), scale == 1e-3);
    }
  }
}
