// Integer columns that are a network once the others have values (MILP_BRANCH_NET): see branch_net.hpp for the argument.
#include "milp/search/branch_net.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

#include "milp/solver/recogniser_log.hpp"

namespace milp {

namespace {

constexpr double kTol = 1e-9;  // relative: a ratio this close to a whole number is one

// Union-find over the rows, each with a parity against its set's root: 1 = reflected.
class Reflections {
 public:
  explicit Reflections(Index rows) : up_(static_cast<size_t>(rows)), flip_(static_cast<size_t>(rows), 0) {
    for (Index i = 0; i < rows; ++i) up_[i] = i;
  }
  // Exactly one of the rows a and b is reflected (differ), or both or none. False where the earlier calls rule it out.
  bool tie(Index a, Index b, bool differ) {
    bool fa = false, fb = false;
    const Index ra = root(a, &fa), rb = root(b, &fb);
    if (ra == rb) return (fa != fb) == differ;
    up_[ra] = rb;
    flip_[ra] = (fa != fb) != differ;
    return true;
  }

 private:
  Index root(Index i, bool* reflected) {
    bool f = false;
    Index r = i;
    for (; up_[r] != r; r = up_[r]) f = f != (flip_[r] != 0);
    *reflected = f;
    while (up_[i] != r && i != r) {  // the path's rows onto the root
      const Index next = up_[i];
      const bool own = flip_[i] != 0;
      up_[i] = r;
      flip_[i] = f;
      f = f != own;
      i = next;
    }
    return r;
  }
  std::vector<Index> up_;
  std::vector<char> flip_;  // against up_
};

}  // namespace

int branch_net_mode() {
  const char* v = std::getenv("MILP_BRANCH_NET");
  return !v || !*v || std::atof(v) > 0 ? 1 : 0;  // on by default since T-1317
}

NetColumns find_net_columns(const MipProblem& p) {
  const Index n = p.num_cols(), m = p.num_rows();
  NetColumns r;
  r.net.assign(static_cast<size_t>(n), 0);
  const auto fixed = [&](Index j) { return p.col_lb[j] == p.col_ub[j]; };

  // A row's scale is its smallest entry over the integer columns. A row with a continuous column, or with an entry or a
  // side (less the fixed columns' part) that is no multiple of the scale, bounds its columns by fractions: they all go to N.
  std::vector<double> scale(static_cast<size_t>(m), std::numeric_limits<double>::infinity());
  std::vector<double> constant(static_cast<size_t>(m), 0.0);
  std::vector<char> bad(static_cast<size_t>(m), 0);
  for (Index j = 0; j < n; ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const Index i = p.A.index[k];
      const double a = std::abs(p.A.value[k]);
      if (a == 0.0) continue;
      if (fixed(j)) constant[i] += p.A.value[k] * p.col_lb[j];
      else if (p.is_int[j]) scale[i] = std::min(scale[i], a);
      else bad[i] = 1;
    }
  }
  for (Index j = 0; j < n; ++j) {
    if (fixed(j) || !p.is_int[j]) continue;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const double q = std::abs(p.A.value[k]) / scale[p.A.index[k]];
      if (std::abs(q - std::round(q)) > kTol * q) bad[p.A.index[k]] = 1;
    }
  }
  for (Index i = 0; i < m; ++i) {
    for (const double side : {p.row_lb[i], p.row_ub[i]}) {
      if (!is_finite(side)) continue;
      const double q = (side - constant[i]) / scale[i];
      const double size = (std::abs(side) + std::abs(constant[i])) / scale[i];
      if (std::abs(q - std::round(q)) > kTol * std::max(1.0, size)) bad[i] = 1;
    }
  }

  // F starts with the integer columns that are at the scale in every row of theirs.
  std::vector<Index> count(static_cast<size_t>(m), 0);    // columns of F in row i
  std::vector<long long> sum(static_cast<size_t>(m), 0);  // the sum of their indices: the last one, once count is 1
  for (Index j = 0; j < n; ++j) {
    if (fixed(j) || !p.is_int[j]) continue;
    ++r.ints;
    bool ok = true;
    for (Index k = p.A.begin(j); k < p.A.end(j) && ok; ++k) {
      const Index i = p.A.index[k];
      ok = p.A.value[k] == 0.0 || (!bad[i] && std::abs(p.A.value[k]) <= scale[i] * (1.0 + kTol));
    }
    if (!ok) continue;
    r.net[j] = 1;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      if (p.A.value[k] != 0.0) ++count[p.A.index[k]], sum[p.A.index[k]] += j;
    }
  }

  // The column with the most entries in shared rows leaves first, until none has more than two.
  std::vector<Index> shared(static_cast<size_t>(n), 0);
  std::priority_queue<std::pair<Index, Index>> most;  // (shared rows, -column); an entry whose count has moved is stale
  for (Index j = 0; j < n; ++j) {
    if (!r.net[j]) continue;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) shared[j] += p.A.value[k] != 0.0 && count[p.A.index[k]] >= 2;
    if (shared[j] > 2) most.emplace(shared[j], -j);
  }
  const auto leave = [&](Index j) {
    r.net[j] = 0;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      if (p.A.value[k] == 0.0) continue;
      const Index i = p.A.index[k];
      sum[i] -= j;
      if (--count[i] != 1) continue;
      const Index last = static_cast<Index>(sum[i]);
      if (--shared[last] > 2) most.emplace(shared[last], -last);
    }
  };
  while (!most.empty()) {
    const auto [s, minus_j] = most.top();
    most.pop();
    if (r.net[-minus_j] && shared[-minus_j] == s) leave(-minus_j);
  }

  // Signs: a column's two entries must be opposite once rows are reflected. One that does not fit those before it leaves.
  Reflections rows(m);
  for (Index j = 0; j < n; ++j) {
    if (!r.net[j]) continue;
    Index at[2] = {-1, -1};
    bool minus[2] = {false, false};
    int entries = 0;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      if (p.A.value[k] == 0.0 || count[p.A.index[k]] < 2) continue;
      if (entries < 2) at[entries] = p.A.index[k], minus[entries] = p.A.value[k] < 0.0;
      ++entries;
    }
    if (entries == 2 && !rows.tie(at[0], at[1], minus[0] == minus[1])) leave(j), ++r.sign;
  }

  for (Index j = 0; j < n; ++j) {
    if (fixed(j) || !p.is_int[j]) continue;
    const bool costed = p.cost[j] != 0.0;
    if (r.net[j]) ++r.in_net, r.net_costed += costed;
    else ++r.rest, r.rest_costed += costed;
  }
  for (Index i = 0; i < m; ++i) r.net_rows += count[i] >= 2;
  return r;
}

void log_net_columns(const Logger& log, const NetColumns& nc, int restart) {
  log.log(recogniser_level("MILP_BRANCH_NET", nc.use()),
          "Network branching (MILP_BRANCH_NET): %s; %d integer columns, %d of them (%d with a cost) a network in %d rows"
          " once the other %d (%d with a cost) have values; %d of these for their signs only; restart %d\n",
          nc.use() ? "in use" : "not used", nc.ints, nc.in_net, nc.net_costed, nc.net_rows, nc.rest, nc.rest_costed, nc.sign,
          restart);
}

}  // namespace milp
