#include "milp/cuts/order_cycle.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <set>
#include <tuple>
#include <utility>

namespace milp {

namespace {

std::atomic<int> g_mode_override{-1}, g_break_override{-1};
std::atomic<long long> g_loops{0}, g_arcs{0}, g_nodes{0}, g_components{0}, g_pack_rows{0};
std::atomic<long long> g_cycle_cuts{0}, g_subtour_cuts{0}, g_rows_left{0}, g_work{0};
std::atomic<long long> g_trials{0}, g_kept{0}, g_undone_work{0};

int env_int(const char* name, int def) {
#ifdef _MSC_VER
#pragma warning(suppress : 4996)
#endif
  const char* v = std::getenv(name);
  return v && *v ? std::atoi(v) : def;
}

void add(std::atomic<long long>& a, long long v) { a.fetch_add(v, std::memory_order_relaxed); }

}  // namespace

namespace {

int order_cycle_mode() {
  static const int env = env_int("MILP_ORDER_CYCLE", 1);  // 1 by default since T-0993
  const int o = g_mode_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o;
}

}  // namespace

bool order_cycle_enabled() { return order_cycle_mode() != 0; }
bool order_cycle_trial() { return order_cycle_mode() == 1; }

void set_order_cycle(int mode) { g_mode_override.store(mode, std::memory_order_relaxed); }

OrderCycleBreak order_cycle_break() {
  static const int env = env_int("MILP_DEBUG_ORDER_CYCLE_BREAK", 0);
  const int o = g_break_override.load(std::memory_order_relaxed);
  const int v = o < 0 ? env : o;
  return v >= 1 && v <= 4 ? static_cast<OrderCycleBreak>(v) : OrderCycleBreak::None;
}

void set_order_cycle_break(int mode) { g_break_override.store(mode, std::memory_order_relaxed); }

OrderCycleCounts order_cycle_counts() {
  OrderCycleCounts c;
  c.loops = g_loops.load(std::memory_order_relaxed);
  c.arcs = g_arcs.load(std::memory_order_relaxed);
  c.nodes = g_nodes.load(std::memory_order_relaxed);
  c.components = g_components.load(std::memory_order_relaxed);
  c.pack_rows = g_pack_rows.load(std::memory_order_relaxed);
  c.cycle_cuts = g_cycle_cuts.load(std::memory_order_relaxed);
  c.subtour_cuts = g_subtour_cuts.load(std::memory_order_relaxed);
  c.rows_left = g_rows_left.load(std::memory_order_relaxed);
  c.work = g_work.load(std::memory_order_relaxed);
  c.trials = g_trials.load(std::memory_order_relaxed);
  c.kept = g_kept.load(std::memory_order_relaxed);
  c.undone_work = g_undone_work.load(std::memory_order_relaxed);
  return c;
}

void count_order_cycle_rows(long long rows) { add(g_rows_left, rows); }

void count_order_cycle_trial(bool kept, long long work) {
  add(g_trials, 1);
  if (kept) add(g_kept, 1);
  else add(g_undone_work, work);
}

namespace {

// What the solver accepts of a point: rows, bounds and integrality each missed by this much.
constexpr double kMiss = 1e-6;
// Columns that are no switches in an order row: the two of the order and others whose bounds are finite.
constexpr int kMaxTimes = 4;
constexpr size_t kMaxPacks = 4;  // packing sets kept per node and direction

bool is_switch(const MipProblem& p, Index j) {
  return p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0 && (p.is_int[j] || p.is_implied_int(j));
}

// Strongly connected components of the graph with `n` nodes and the arcs e with keep(e), the heads of node v's arcs at
// head[start[v]] .. head[start[v + 1] - 1] (Tarjan, without recursion). Returns the number of components; comp[v] is
// v's.
template <class Keep>
Index strong_components(Index n, const std::vector<Index>& start, const std::vector<Index>& head, const Keep& keep,
                        std::vector<Index>& comp) {
  comp.assign(static_cast<size_t>(n), -1);
  std::vector<Index> num(static_cast<size_t>(n), -1), low(static_cast<size_t>(n), 0), next(start.begin(), start.end());
  std::vector<Index> stack, path;
  Index count = 0, found = 0;
  for (Index root = 0; root < n; ++root) {
    if (num[root] >= 0) continue;
    path.push_back(root);
    while (!path.empty()) {
      const Index v = path.back();
      if (num[v] < 0) num[v] = low[v] = count++, stack.push_back(v);
      bool down = false;
      while (next[v] < start[v + 1]) {
        const Index e = next[v];
        const Index w = head[e];
        if (!keep(e)) {
          ++next[v];
        } else if (num[w] < 0) {
          path.push_back(w);  // e is looked at again when w is done
          down = true;
          break;
        } else {
          if (comp[w] < 0) low[v] = std::min(low[v], low[w]);
          ++next[v];
        }
      }
      if (down) continue;
      path.pop_back();
      if (low[v] != num[v]) continue;
      Index w = -1;
      do {
        w = stack.back();
        stack.pop_back();
        comp[w] = found;
      } while (w != v);
      ++found;
    }
  }
  return found;
}

// Keeps `set` among the node's packing sets unless one of them holds it (an equal one without an equation gives way to
// one with); drops those inside it, and the smallest beyond kMaxPacks.
bool keep_pack(std::vector<OrderPack>& packs, OrderPack set) {
  auto holds = [](const OrderPack& a, const OrderPack& b) {
    return std::includes(a.arcs.begin(), a.arcs.end(), b.arcs.begin(), b.arcs.end());
  };
  for (const OrderPack& s : packs) {
    if (holds(s, set) && (s.arcs.size() > set.arcs.size() || s.equation >= 0 || set.equation < 0)) return false;
  }
  packs.erase(std::remove_if(packs.begin(), packs.end(), [&](const OrderPack& s) { return holds(set, s); }), packs.end());
  if (packs.size() >= kMaxPacks) {
    auto small = std::min_element(packs.begin(), packs.end(),
                                  [](const OrderPack& a, const OrderPack& b) { return a.arcs.size() < b.arcs.size(); });
    if (small->arcs.size() >= set.arcs.size()) return false;
    packs.erase(small);
  }
  packs.push_back(std::move(set));
  return true;
}

// Row i of R as an OrderEquation divided by `a`; false if it is none.
bool make_equation(const MipProblem& p, const SparseMatrix& R, Index i, double a, OrderEquation& q) {
  if (p.row_lb[i] != p.row_ub[i]) return false;
  q.side = p.row_ub[i] / a;
  for (Index k = R.begin(i); k < R.end(i); ++k) {
    const Index j = R.index[k];
    if (R.value[k] == 0.0) continue;
    if (std::abs(R.value[k]) != std::abs(a) || !(p.is_int[j] || p.is_implied_int(j))) return false;
    const double v = R.value[k] == a ? 1.0 : -1.0;
    if (p.col_lb[j] == p.col_ub[j]) {
      q.side -= v * p.col_lb[j];
    } else {
      q.cols.push_back(j), q.coef.push_back(v);
    }
  }
  return q.side == std::round(q.side) && std::abs(q.side) <= 1e6;
}

}  // namespace

OrderGraph detect_order_graph(const MipProblem& p) {
  OrderGraph g;
  const OrderCycleBreak brk = order_cycle_break();
  const Index n = p.num_cols(), m = p.num_rows();
  // Rows with at least one switch and two to kMaxTimes other free columns.
  std::vector<unsigned char> times(static_cast<size_t>(m), 0), switches(static_cast<size_t>(m), 0);
  for (Index j = 0; j < n; ++j) {
    if (p.col_lb[j] == p.col_ub[j]) continue;
    const bool sw = is_switch(p, j);
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      if (p.A.value[k] == 0.0) continue;
      const Index i = p.A.index[k];
      if (sw) switches[i] = 1;
      else if (times[i] <= kMaxTimes) ++times[i];
    }
  }
  auto candidate = [&](Index i) { return switches[i] && times[i] >= 2 && times[i] <= kMaxTimes; };
  Index rows = 0;
  for (Index i = 0; i < m; ++i) rows += candidate(i);
  if (rows < 2) return g;
  const SparseMatrix R = p.A.transpose();
  g.work += 2 * static_cast<long long>(p.A.nnz());

  // The arcs of each row side c (t_p - t_q) + sum a_j x_j <= b, tail and head as columns here.
  std::vector<OrderArc> arcs;
  for (Index i = 0; i < m; ++i) {
    if (!candidate(i)) continue;
    const Index rb = R.begin(i), re = R.end(i);
    for (double sign : {1.0, -1.0}) {
      const double b = sign > 0 ? p.row_ub[i] : -p.row_lb[i];
      if (!is_finite(b)) continue;
      auto is_time = [&](Index k) {
        const Index j = R.index[k];
        return p.col_lb[j] != p.col_ub[j] && !is_switch(p, j);
      };
      for (Index kp = rb; kp < re; ++kp) {
        if (!(sign * R.value[kp] > 0.0) || !is_time(kp)) continue;
        for (Index kq = rb; kq < re; ++kq) {
          if (R.value[kq] != -R.value[kp] || !is_time(kq)) continue;
          // The least of the other terms, each switch at 0 or 1.
          double rest = 0.0, mag = std::abs(b), size = 0.0;
          bool finite = true;
          for (Index k = rb; k < re && finite; ++k) {
            if (k == kp || k == kq) continue;
            const double a = sign * R.value[k];
            if (a == 0.0) continue;
            const double bnd = a > 0 ? p.col_lb[R.index[k]] : p.col_ub[R.index[k]];
            finite = is_finite(bnd);
            rest += a * bnd, mag += std::abs(a * bnd), size += std::abs(a);
          }
          g.work += re - rb;
          if (!finite) continue;
          const double tol = kMiss * (1.0 + size) + implied_bound_margin(re - rb, mag + size);
          if (rest - b > tol) continue;  // the order holds without a switch
          for (Index k = rb; k < re; ++k) {
            const Index j = R.index[k];
            const double a = sign * R.value[k];
            if (!(a > 0.0) || p.col_lb[j] == p.col_ub[j] || !is_switch(p, j)) continue;
            // With x_j = 1 (its least is 0): c (t_p - t_q) <= b - rest - a.
            const double d = a + rest - b;
            if (d > tol || (brk == OrderCycleBreak::ZeroDuration && d > -tol)) arcs.push_back({R.index[kp], R.index[kq], j});
          }
        }
      }
    }
  }
  if (arcs.size() < 3) return g;

  // Nodes, and the components with a cycle through three nodes. A strongly connected graph on k >= 3 nodes has none only
  // if each of its pairs has its reverse (else the way back from an arc's head is such a cycle) and the undirected graph
  // is a tree: 2 (k - 1) pairs.
  std::vector<Index> node(static_cast<size_t>(n), -1);
  std::vector<Index> cols;
  auto number = [&] {
    cols.clear();
    for (const OrderArc& a : arcs) cols.push_back(a.tail), cols.push_back(a.head);
    std::sort(cols.begin(), cols.end());
    cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
    for (size_t v = 0; v < cols.size(); ++v) node[cols[v]] = static_cast<Index>(v);
  };
  auto key = [](const OrderArc& a) { return std::make_tuple(a.tail, a.head, a.col); };
  auto same_pair = [](const OrderArc& a, const OrderArc& b) { return a.tail == b.tail && a.head == b.head; };
  number();
  for (OrderArc& a : arcs) a.tail = node[a.tail], a.head = node[a.head];
  std::sort(arcs.begin(), arcs.end(), [&](const OrderArc& a, const OrderArc& b) { return key(a) < key(b); });
  arcs.erase(std::unique(arcs.begin(), arcs.end(), [&](const OrderArc& a, const OrderArc& b) { return key(a) == key(b); }),
             arcs.end());
  {
    const Index nv = static_cast<Index>(cols.size());
    std::vector<OrderArc> pairs = arcs;
    pairs.erase(std::unique(pairs.begin(), pairs.end(), same_pair), pairs.end());
    std::vector<Index> start(static_cast<size_t>(nv) + 1, 0), head;
    head.reserve(pairs.size());
    for (const OrderArc& a : pairs) ++start[a.tail + 1], head.push_back(a.head);
    std::partial_sum(start.begin(), start.end(), start.begin());
    std::vector<Index> comp;
    const Index nc = strong_components(nv, start, head, [](Index) { return true; }, comp);
    std::vector<Index> size(static_cast<size_t>(nc), 0), inner(static_cast<size_t>(nc), 0);
    std::vector<char> one_way(static_cast<size_t>(nc), 0), cyclic(static_cast<size_t>(nc), 0);
    for (Index v = 0; v < nv; ++v) ++size[comp[v]];
    for (const OrderArc& a : pairs) {
      if (comp[a.tail] != comp[a.head]) continue;
      ++inner[comp[a.tail]];
      if (!std::binary_search(head.begin() + start[a.head], head.begin() + start[a.head + 1], a.tail)) one_way[comp[a.tail]] = 1;
    }
    for (Index c = 0; c < nc; ++c) {
      cyclic[c] = size[c] >= 3 && (one_way[c] || inner[c] > 2 * (size[c] - 1));
      g.components += cyclic[c];
    }
    g.work += static_cast<long long>(arcs.size() + pairs.size());
    if (g.components == 0) return g;
    arcs.erase(std::remove_if(arcs.begin(), arcs.end(),
                              [&](const OrderArc& a) { return comp[a.tail] != comp[a.head] || !cyclic[comp[a.tail]]; }),
               arcs.end());
    for (OrderArc& a : arcs) a.tail = cols[a.tail], a.head = cols[a.head];
    number();  // (keeps the order of the columns, and with it that of the arcs)
    for (OrderArc& a : arcs) a.tail = node[a.tail], a.head = node[a.head];
  }
  g.node_col = cols;
  const Index nv = g.num_nodes(), na = static_cast<Index>(arcs.size());
  g.in_arcs.resize(nv), g.out_arcs.resize(nv), g.in_packs.resize(nv), g.out_packs.resize(nv);
  for (Index k = 0; k < na; ++k) {
    if (k == 0 || !same_pair(arcs[k - 1], arcs[k])) g.pair_start.push_back(k);
    g.in_arcs[arcs[k].head].push_back(k);
    g.out_arcs[arcs[k].tail].push_back(k);
  }
  g.pair_start.push_back(na);

  // The packing sets: in a row side sum a_j x_j <= b, with r = b less the least activity, any two binaries with
  // a_j > r / 2 exclude each other.
  std::vector<Index> col_start(static_cast<size_t>(n) + 1, 0), col_arcs(static_cast<size_t>(na));
  for (const OrderArc& a : arcs) ++col_start[a.col + 1];
  std::partial_sum(col_start.begin(), col_start.end(), col_start.begin());
  {
    std::vector<Index> next(col_start.begin(), col_start.end() - 1);
    for (Index k = 0; k < na; ++k) col_arcs[next[arcs[k].col]++] = k;
  }
  std::vector<Index> members;
  for (Index i = 0; i < m; ++i) {
    const Index rb = R.begin(i), re = R.end(i);
    bool gave = false;
    for (double sign : {1.0, -1.0}) {
      const double b = sign > 0 ? p.row_ub[i] : -p.row_lb[i];
      if (!is_finite(b)) continue;
      Index with_arc = 0;
      for (Index k = rb; k < re; ++k) with_arc += sign * R.value[k] > 0.0 && col_start[R.index[k] + 1] > col_start[R.index[k]];
      g.work += re - rb;
      if (with_arc < 2) continue;
      double least = 0.0, mag = std::abs(b), size = 0.0;
      bool finite = true;
      for (Index k = rb; k < re && finite; ++k) {
        const double a = sign * R.value[k];
        if (a == 0.0) continue;
        const double bnd = a > 0 ? p.col_lb[R.index[k]] : p.col_ub[R.index[k]];
        finite = is_finite(bnd);
        least += a * bnd, mag += std::abs(a * bnd), size += std::abs(a);
      }
      if (!finite) continue;
      const double room = b - least + kMiss * (1.0 + size) + implied_bound_margin(re - rb, mag + size);
      members.clear();
      for (Index k = rb; k < re; ++k) {
        const Index j = R.index[k];
        if (!(sign * R.value[k] > 0.5 * room)) continue;
        for (Index q = col_start[j]; q < col_start[j + 1]; ++q) members.push_back(col_arcs[q]);
      }
      if (members.size() < 2) continue;
      g.work += static_cast<long long>(members.size());
      // The row as an equation (stored once a node keeps a set of it): divided by one member's coefficient, all members
      // have 1, as they have its sign and an equation's entries are of one size.
      Index equation = -1;
      OrderEquation q;
      bool equal = false;
      for (Index k = rb; k < re && !equal; ++k) {
        equal = R.index[k] == arcs[members[0]].col && make_equation(p, R, i, R.value[k], q);
      }
      for (int dir = 0; dir < 2; ++dir) {
        auto end = [&](Index k) { return dir == 0 ? arcs[k].head : arcs[k].tail; };
        std::sort(members.begin(), members.end(), [&](Index a, Index c) { return std::make_pair(end(a), a) < std::make_pair(end(c), c); });
        for (size_t s = 0, e = 0; s < members.size(); s = e) {
          const Index v = end(members[s]);
          while (e < members.size() && end(members[e]) == v) ++e;
          if (e - s < 2) continue;
          const std::vector<Index>& all = dir == 0 ? g.in_arcs[v] : g.out_arcs[v];
          OrderPack set;
          set.arcs.assign(members.begin() + static_cast<std::ptrdiff_t>(s), members.begin() + static_cast<std::ptrdiff_t>(e));
          if (equal) set.equation = equation >= 0 ? equation : static_cast<Index>(g.equations.size());
          if (brk == OrderCycleBreak::MissingArc && set.arcs.size() + 1 == all.size()) set.arcs = all, set.equation = -1;
          const bool uses = set.equation >= 0;
          if (!keep_pack(dir == 0 ? g.in_packs[v] : g.out_packs[v], std::move(set))) continue;
          gave = true;
          if (uses && equation < 0) equation = static_cast<Index>(g.equations.size()), g.equations.push_back(q);
        }
      }
    }
    g.pack_rows += gave;
  }
  auto full = [&](const std::vector<std::vector<Index>>& all, const std::vector<std::vector<OrderPack>>& packs) {
    for (Index v = 0; v < nv; ++v) {
      if (all[v].size() < 2) continue;
      if (std::none_of(packs[v].begin(), packs[v].end(), [&](const OrderPack& s) { return s.arcs.size() == all[v].size(); })) return false;
    }
    return true;
  };
  g.in_full = full(g.in_arcs, g.in_packs);
  g.out_full = full(g.out_arcs, g.out_packs);
  g.arcs = std::move(arcs);
  return g;
}

namespace {

// A maximum flow between s and t (Dinic) in the residual capacities `cap`; edge e's reverse is e ^ 1.
struct FlowNet {
  std::vector<int> first, next, to, level, iter, queue;
  std::vector<double> cap;
  long long work = 0;
  static constexpr double kTiny = 1e-9;

  explicit FlowNet(int n) : first(static_cast<size_t>(n), -1), level(first), iter(first) {}
  int edge(int u, int v, double uv, double vu) {
    const int e = static_cast<int>(to.size());
    to.push_back(v), cap.push_back(uv), next.push_back(first[u]), first[u] = e;
    to.push_back(u), cap.push_back(vu), next.push_back(first[v]), first[v] = e + 1;
    return e;
  }
  bool reach(int s, int t) {
    std::fill(level.begin(), level.end(), -1);
    queue.assign(1, s);
    level[s] = 0;
    for (size_t h = 0; h < queue.size(); ++h) {
      for (int e = first[queue[h]]; e >= 0; e = next[e]) {
        ++work;
        if (cap[e] > kTiny && level[to[e]] < 0) level[to[e]] = level[queue[h]] + 1, queue.push_back(to[e]);
      }
    }
    return level[t] >= 0;
  }
  double push(int v, int t, double f) {
    if (v == t) return f;
    for (int& e = iter[v]; e >= 0; e = next[e]) {
      ++work;
      if (!(cap[e] > kTiny) || level[to[e]] != level[v] + 1) continue;
      const double g = push(to[e], t, std::min(f, cap[e]));  // (at most a level per node deep)
      if (g > 0.0) {
        cap[e] -= g, cap[e ^ 1] += g;
        return g;
      }
    }
    return 0.0;
  }
  // Afterwards the nodes with level >= 0 are the source side of the smallest minimum cut.
  void run(int s, int t) {
    while (reach(s, t)) {
      iter = first;
      while (push(s, t, kInf) > 0.0) {}
    }
  }
};

class OrderCycleSeparator : public Separator {
 public:
  explicit OrderCycleSeparator(OrderGraph g, Index num_cols)
      : g_(std::move(g)), stamp_(static_cast<size_t>(num_cols), 0), coef_(static_cast<size_t>(num_cols), 0.0),
        used_(static_cast<size_t>(num_cols), 0), brk_(order_cycle_break()) {
    const Index np = g_.num_pairs(), nv = g_.num_nodes();
    pair_of_.resize(g_.arcs.size());
    out_start_.assign(static_cast<size_t>(nv) + 1, 0);
    for (Index e = 0; e < np; ++e) {
      const OrderArc& a = g_.arcs[g_.pair_start[e]];
      tail_.push_back(a.tail), head_.push_back(a.head);
      ++out_start_[a.tail + 1];
      for (Index k = g_.pair_start[e]; k < g_.pair_start[e + 1]; ++k) pair_of_[k] = e;
    }
    std::partial_sum(out_start_.begin(), out_start_.end(), out_start_.begin());
    in_set_.assign(static_cast<size_t>(nv), 0);
  }
  const char* name() const override { return "ordcyc"; }
  long long work() const override { return work_; }
  void separate(const SepaContext& ctx, std::vector<Cut>& out) override;

 private:
  static constexpr double kMinViolation = 1e-3;
  static constexpr double kSupport = 1e-6;    // arcs below it carry nothing
  static constexpr Index kMaxExact = 400;     // nodes of a component for the minimum cuts
  static constexpr double kMaxWork = 5e7;     // of a call, times SepaContext::work_scale (SepaContext::max_work if less)

  // The arcs counted at one node (or one pair): those of `all` with take(arc), of one packing set or a single arc,
  // whichever has the largest value. `best`: the arcs, and the set's equation; returns their value (each binary once).
  template <class Take>
  double best_pack(const std::vector<Index>& all, const std::vector<OrderPack>& packs, const Take& take, OrderPack& best);
  void subtours(int dir, std::vector<Cut>& out);
  void cycles(std::vector<Cut>& out);
  void add_set(const std::vector<Index>& set, int dir, std::vector<Cut>& out);
  bool over() const { return static_cast<double>(work_) > max_work_; }
  // Adds the set's arcs to the inequality being made (coef_, side_): their binaries, or where the set's equation has
  // fewer other columns its side less these.
  void count(const OrderPack& set, std::vector<Index>& cols) {
    ++token_;
    size_t own = 0;
    for (Index k : set.arcs) {
      const Index j = g_.arcs[k].col;
      if (stamp_[j] != token_) stamp_[j] = token_, ++own;  // (the same binary from two tails: one entering arc)
    }
    auto put = [&](Index j, double v) {
      if (!used_[j]) used_[j] = 1, cols.push_back(j);
      coef_[j] += v;
    };
    if (set.equation >= 0 && g_.equations[set.equation].cols.size() < 2 * own) {
      const OrderEquation& q = g_.equations[set.equation];
      for (size_t e = 0; e < q.cols.size(); ++e) {
        if (stamp_[q.cols[e]] != token_) put(q.cols[e], -q.coef[e]);
      }
      side_ -= q.side;
      work_ += static_cast<long long>(q.cols.size());
      return;
    }
    ++token_;
    for (Index k : set.arcs) {
      const Index j = g_.arcs[k].col;
      if (stamp_[j] != token_) stamp_[j] = token_, put(j, 1.0);
    }
  }
  bool make_cut(std::vector<Index>& cols, double rhs, std::vector<Cut>& out);

  OrderGraph g_;
  std::vector<Index> tail_, head_, out_start_, pair_of_;  // per pair, pairs per tail, per arc
  std::vector<double> x_;                                 // per arc: its binary's LP value
  std::vector<long long> stamp_;                          // per column
  long long token_ = 0;
  std::vector<double> coef_;  // per column, zero between cuts
  std::vector<char> used_;    // per column: in the cut being made (its coefficient may have cancelled)
  double side_ = 0.0;         // of the cut being made: what its equations add
  std::vector<char> in_set_;  // per node, zero between cuts
  OrderPack best_, pick_;
  const double* lp_x_ = nullptr;
  OrderCycleBreak brk_;
  long long work_ = 0;
  double max_work_ = 0.0;
};

template <class Take>
double OrderCycleSeparator::best_pack(const std::vector<Index>& all, const std::vector<OrderPack>& packs, const Take& take,
                                      OrderPack& best) {
  best.arcs.clear();
  best.equation = -1;
  double value = 0.0;
  for (Index k : all) {
    if (take(k) && (best.arcs.empty() || x_[k] > value)) best.arcs.assign(1, k), value = x_[k];
  }
  work_ += static_cast<long long>(all.size());
  for (const OrderPack& s : packs) {
    ++token_;
    pick_.arcs.clear();
    pick_.equation = s.equation;
    double v = 0.0;
    for (Index k : s.arcs) {
      if (!take(k)) continue;
      pick_.arcs.push_back(k);
      const Index j = g_.arcs[k].col;
      if (stamp_[j] != token_) stamp_[j] = token_, v += x_[k];
    }
    work_ += static_cast<long long>(s.arcs.size());
    // At the same value the set with more arcs: the stronger inequality.
    if (v > value + 1e-9 || (v > value - 1e-9 && pick_.arcs.size() > best.arcs.size())) std::swap(best, pick_), value = v;
  }
  return value;
}

bool OrderCycleSeparator::make_cut(std::vector<Index>& cols, double rhs, std::vector<Cut>& out) {
  Cut c;
  c.origin = "ordcyc";
  c.rhs = (brk_ == OrderCycleBreak::SideLess ? rhs - 1.0 : rhs) + side_;
  side_ = 0.0;
  std::sort(cols.begin(), cols.end());
  double act = 0.0;
  for (Index j : cols) {
    if (coef_[j] != 0.0) c.idx.push_back(j), c.val.push_back(coef_[j]);
    act += coef_[j] * lp_x_[j];
    coef_[j] = 0.0, used_[j] = 0;
  }
  work_ += static_cast<long long>(cols.size());
  if (!(act > c.rhs + kMinViolation)) return false;
  out.push_back(std::move(c));
  return true;
}

// The inequality of the node set (sorted): each node's best packing set of the arcs inside.
void OrderCycleSeparator::add_set(const std::vector<Index>& set, int dir, std::vector<Cut>& out) {
  for (Index v : set) in_set_[v] = 1;
  std::vector<Index> cols;
  for (Index v : set) {
    double value = 0.0;
    OrderPack arcs;
    for (int d = 0; d < 2; ++d) {
      if (d != dir && brk_ != OrderCycleBreak::MixedDegrees) continue;
      const double f = d == 0 ? best_pack(g_.in_arcs[v], g_.in_packs[v], [&](Index k) { return in_set_[g_.arcs[k].tail] != 0; }, best_)
                              : best_pack(g_.out_arcs[v], g_.out_packs[v], [&](Index k) { return in_set_[g_.arcs[k].head] != 0; }, best_);
      if (arcs.arcs.empty() || f > value) arcs = best_, value = f;
    }
    count(arcs, cols);
  }
  for (Index v : set) in_set_[v] = 0;
  if (make_cut(cols, static_cast<double>(set.size()) - 1.0, out)) add(g_subtour_cuts, 1);
}

// Kind 2, the entering arcs (dir 0) or the leaving ones (1).
void OrderCycleSeparator::subtours(int dir, std::vector<Cut>& out) {
  const Index nv = g_.num_nodes(), np = g_.num_pairs();
  std::vector<double> w(static_cast<size_t>(np), 0.0);
  for (Index v = 0; v < nv; ++v) {
    best_pack(dir == 0 ? g_.in_arcs[v] : g_.out_arcs[v], dir == 0 ? g_.in_packs[v] : g_.out_packs[v],
              [](Index) { return true; }, best_);
    for (Index k : best_.arcs) w[pair_of_[k]] += x_[k];
  }
  std::vector<Index> comp;
  const Index nc = strong_components(nv, out_start_, head_, [&](Index e) { return w[e] > kSupport; }, comp);
  work_ += np;
  std::vector<std::vector<Index>> nodes(static_cast<size_t>(nc)), pairs(static_cast<size_t>(nc));
  for (Index v = 0; v < nv; ++v) nodes[comp[v]].push_back(v);
  for (Index e = 0; e < np; ++e) {
    if (w[e] > kSupport && comp[tail_[e]] == comp[head_[e]]) pairs[comp[tail_[e]]].push_back(e);
  }
  std::vector<int> local(static_cast<size_t>(nv), -1);
  std::set<std::vector<Index>> sets;
  for (Index c = 0; c < nc && !over(); ++c) {
    const Index k = static_cast<Index>(nodes[c].size());
    if (k < 2) continue;
    for (Index v = 0; v < k; ++v) local[nodes[c][v]] = static_cast<int>(v);
    std::vector<double> deg(static_cast<size_t>(k), 0.0);
    for (Index e : pairs[c]) deg[local[tail_[e]]] += w[e], deg[local[head_[e]]] += w[e];
    // The nodes by their arcs' value, the largest first: where the work limit ends the search, it ends at the weakest.
    std::vector<Index> order(static_cast<size_t>(k));
    std::iota(order.begin(), order.end(), Index{0});
    std::sort(order.begin(), order.end(), [&](Index a, Index b) { return deg[a] != deg[b] ? deg[a] > deg[b] : a < b; });
    if (k <= kMaxExact) {
      const int s = static_cast<int>(k), t = s + 1;
      FlowNet net(s + 2);
      std::vector<int> source(static_cast<size_t>(k));
      for (Index e : pairs[c]) net.edge(local[tail_[e]], local[head_[e]], w[e], w[e]);
      for (Index v = 0; v < k; ++v) {
        source[v] = net.edge(s, static_cast<int>(v), std::max(0.0, deg[v] - 2.0), 0.0);
        net.edge(static_cast<int>(v), t, std::max(0.0, 2.0 - deg[v]), 0.0);
      }
      net.run(s, t);  // without a forced node; each node's flow goes on from here
      const std::vector<double> base = net.cap;
      for (Index r : order) {
        net.cap = base;
        net.cap[source[r]] = 4.0 * static_cast<double>(k) + 4.0;  // r on the source side
        net.run(s, t);
        work_ += net.work + static_cast<long long>(base.size());
        net.work = 0;
        std::vector<Index> set;
        for (Index v = 0; v < k; ++v) {
          if (net.level[v] >= 0) in_set_[nodes[c][v]] = 1, set.push_back(nodes[c][v]);
        }
        double inside = 0.0;
        for (Index e : pairs[c]) inside += in_set_[tail_[e]] && in_set_[head_[e]] ? w[e] : 0.0;
        for (Index v : set) in_set_[v] = 0;
        if (inside > static_cast<double>(set.size()) - 1.0 + kMinViolation) sets.insert(std::move(set));
        if (over()) break;
      }
    } else {
      std::vector<std::vector<std::pair<Index, double>>> adj(static_cast<size_t>(k));
      for (Index e : pairs[c]) {
        const Index a = local[tail_[e]], b = local[head_[e]];
        adj[a].push_back({b, w[e]}), adj[b].push_back({a, w[e]});
      }
      for (Index r : order) {
        std::vector<double> link(static_cast<size_t>(k), 0.0);
        std::priority_queue<std::pair<double, Index>> next;  // (an entry of an older value is skipped)
        std::vector<char> in(static_cast<size_t>(k), 0);
        std::vector<Index> grown;
        double inside = 0.0, best = kMinViolation;
        size_t best_size = 0;
        next.push({0.0, r});
        while (!next.empty()) {
          const auto [f, v] = next.top();
          next.pop();
          if (in[v] || f != link[v]) continue;
          in[v] = 1, inside += f, grown.push_back(v);
          const double viol = inside - static_cast<double>(grown.size()) + 1.0;
          if (viol > best) best = viol, best_size = grown.size();
          if (viol < -4.0) break;  // it has not found its way back for a while
          for (const auto& [u, f2] : adj[v]) {
            ++work_;
            if (!in[u]) link[u] += f2, next.push({link[u], u});
          }
        }
        work_ += static_cast<long long>(k);
        if (best_size > 0) {
          std::vector<Index> set;
          for (size_t q = 0; q < best_size; ++q) set.push_back(nodes[c][grown[q]]);
          std::sort(set.begin(), set.end());
          sets.insert(std::move(set));
        }
        if (over()) break;
      }
    }
  }
  for (const std::vector<Index>& set : sets) add_set(set, dir, out);
}

// Kind 1: from each node the shortest cycle through it and nodes after it, lengths 1 - x.
void OrderCycleSeparator::cycles(std::vector<Cut>& out) {
  const Index nv = g_.num_nodes(), np = g_.num_pairs();
  std::vector<double> len(static_cast<size_t>(np), 1.0);
  std::vector<OrderPack> arcs(static_cast<size_t>(np));
  std::vector<Index> all;
  for (Index e = 0; e < np; ++e) {
    all.clear();
    for (Index k = g_.pair_start[e]; k < g_.pair_start[e + 1]; ++k) all.push_back(k);
    auto here = [&](Index k) { return pair_of_[k] == e; };
    double x = best_pack(all, g_.in_packs[head_[e]], here, arcs[e]);
    if (all.size() > 1) {
      if (const double y = best_pack(all, g_.out_packs[tail_[e]], here, best_); y > x) x = y, arcs[e] = best_;
    }
    len[e] = std::clamp(1.0 - x, 0.0, 1.0);
  }
  using Entry = std::pair<double, Index>;
  std::vector<double> dist(static_cast<size_t>(nv));
  std::vector<Index> via(static_cast<size_t>(nv));
  for (Index r = 0; r < nv && !over(); ++r) {
    std::fill(dist.begin(), dist.end(), kInf);
    std::fill(via.begin(), via.end(), Index{-1});
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> next;
    next.push({0.0, r});
    double best = 1.0 - kMinViolation;
    Index last = -1;  // the pair that closes the best cycle
    bool start = true;
    work_ += nv;
    while (!next.empty()) {
      const auto [d, v] = next.top();
      next.pop();
      if (d >= best) break;
      if (!start && d > dist[v]) continue;
      start = false;
      for (Index e = out_start_[v]; e < out_start_[v + 1]; ++e) {
        ++work_;
        const Index u = head_[e];
        const double f = d + len[e];
        if (u < r || len[e] >= 1.0 || f >= best) continue;
        if (u == r) best = f, last = e;
        else if (f < dist[u]) dist[u] = f, via[u] = e, next.push({f, u});
      }
    }
    if (last < 0) continue;
    std::vector<Index> cols;
    Index size = 0;
    for (Index e = last;; e = via[tail_[e]]) {
      count(arcs[e], cols);
      ++size;
      if (tail_[e] == r) break;
    }
    if (make_cut(cols, static_cast<double>(size) - 1.0, out)) add(g_cycle_cuts, 1);
  }
}

void OrderCycleSeparator::separate(const SepaContext& ctx, std::vector<Cut>& out) {
  work_ = 0;
  max_work_ = kMaxWork * ctx.work_scale;
  if (ctx.max_work >= 0) max_work_ = std::min(max_work_, static_cast<double>(ctx.max_work));
  lp_x_ = ctx.x;
  x_.resize(g_.arcs.size());
  for (size_t k = 0; k < x_.size(); ++k) x_[k] = std::clamp(ctx.x[g_.arcs[k].col], 0.0, 1.0);
  // Where the packing rows hold every arc, one direction has every inequality of the other, and every cycle's.
  if (g_.in_full || brk_ == OrderCycleBreak::MixedDegrees) {
    subtours(0, out);
  } else if (g_.out_full) {
    subtours(1, out);
  } else {
    subtours(0, out);
    subtours(1, out);
    cycles(out);
  }
  work_ += static_cast<long long>(x_.size());
  add(g_work, work_);
}

}  // namespace

std::unique_ptr<Separator> make_order_cycle_separator(const MipProblem& p, long long* detect_work) {
  OrderGraph g = detect_order_graph(p);
  if (g.empty()) return nullptr;
  if (detect_work) *detect_work = g.work;
  add(g_work, g.work);
  add(g_loops, 1), add(g_arcs, static_cast<long long>(g.arcs.size())), add(g_nodes, g.num_nodes());
  add(g_components, g.components), add(g_pack_rows, g.pack_rows);
  return std::make_unique<OrderCycleSeparator>(std::move(g), p.num_cols());
}

}  // namespace milp
