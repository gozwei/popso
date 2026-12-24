#include "milp/cuts/dicut.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace milp {

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kFlowEps = 1e-11;  // residual capacities, in units of the sink's demand
constexpr double kSupport = 1e-9;   // a flow or a switch below this carries nothing

int env_int(const char* name, int fallback) {
  const char* v = std::getenv(name);
  return v && *v ? std::atoi(v) : fallback;
}

// a / b with b > 0, rounded down (up): at most (at least) the exact quotient.
double divide_down(double a, double b) {
  const double q = a / b;
  return std::fma(q, b, -a) > 0.0 ? std::nextafter(q, -kInf) : q;
}
double divide_up(double a, double b) { return -divide_down(-a, b); }

// a + b, rounded down: at most the exact sum (its error in double, by Knuth's two sums).
double add_down(double a, double b) {
  const double s = a + b, t = s - a;
  return (a - (s - t)) + (b - t) < 0.0 ? std::nextafter(s, -kInf) : s;
}

bool small_integer(double v) { return v == std::round(v) && std::abs(v) <= 0x1p40; }

uint64_t mix(uint64_t h) {
  h ^= h >> 33, h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33, h *= 0xc4ceb9fe1a85ec53ULL;
  return h ^ (h >> 33);
}
uint64_t mix(uint64_t h, double v) {
  uint64_t b;
  std::memcpy(&b, &v, sizeof b);
  return mix(h * 0x9e3779b97f4a7c15ULL + b);
}

}  // namespace

int dicut_mode() { return env_int("MILP_DICUT", 1); }

DicutBreak dicut_break() {
  const int k = env_int("MILP_DEBUG_DICUT_BREAK", 0);
  return k >= 1 && k <= 4 ? static_cast<DicutBreak>(k) : DicutBreak::None;
}

namespace {

// By row: whether it is an equation among `node` (rows on continuous columns only, one |coefficient| each) that has the
// columns of an earlier one, with the same signs or all of them turned. The rows' sums find the pairs, then every entry
// is compared. The right sides are not: two that differ make the model infeasible, and one of the rows is enough.
std::vector<char> copied_equations(const MipProblem& p, const std::vector<char>& node, long long* work) {
  const Index n = p.num_cols(), m = p.num_rows();
  const SparseMatrix& A = p.A;
  struct Sum {
    uint64_t hash = 0;
    Index len = 0, first = -1;  // the earliest row with this sum
    bool turned = false;        // the first entry is negative: the row is read times -1
  };
  std::vector<Sum> sum(static_cast<size_t>(m));
  auto equation = [&](Index i) { return node[i] && p.row_lb[i] == p.row_ub[i]; };
  for (Index j = 0; j < n; ++j) {
    const uint64_t h = mix(static_cast<uint64_t>(j) + 1);
    for (Index k = A.begin(j); k < A.end(j); ++k) {
      const double a = A.value[k];
      if (a == 0.0 || !equation(A.index[k])) continue;
      Sum& s = sum[A.index[k]];
      if (s.len++ == 0) s.turned = a < 0.0;
      s.hash += (a < 0.0) == s.turned ? h : mix(~h);
    }
  }
  std::vector<Index> order;
  for (Index i = 0; i < m; ++i) {
    if (equation(i)) order.push_back(i);
  }
  std::sort(order.begin(), order.end(), [&](Index a, Index b) {
    if (sum[a].hash != sum[b].hash) return sum[a].hash < sum[b].hash;
    return sum[a].len != sum[b].len ? sum[a].len < sum[b].len : a < b;
  });
  for (size_t k = 0; k < order.size(); ++k) {
    Sum& s = sum[order[k]];
    const bool same = k > 0 && sum[order[k - 1]].hash == s.hash && sum[order[k - 1]].len == s.len;
    s.first = same ? sum[order[k - 1]].first : order[k];
  }
  // Entry by entry against the earliest row.
  std::vector<Index> equal(static_cast<size_t>(m), 0), at(static_cast<size_t>(m), -1);  // `at`: the last column seen
  std::vector<char> negative(static_cast<size_t>(m), 0);  // its sign there, turned rows turned
  for (Index j = 0; j < n; ++j) {
    for (Index k = A.begin(j); k < A.end(j); ++k) {
      const Index i = A.index[k];
      if (A.value[k] != 0.0 && equation(i)) at[i] = j, negative[i] = (A.value[k] < 0.0) != sum[i].turned;
    }
    for (Index k = A.begin(j); k < A.end(j); ++k) {
      const Index i = A.index[k];
      if (A.value[k] == 0.0 || !equation(i)) continue;
      const Index f = sum[i].first;
      equal[i] += f != i && at[f] == j && negative[f] == negative[i];
    }
  }
  std::vector<char> copy(static_cast<size_t>(m), 0);
  for (const Index i : order) copy[i] = sum[i].first != i && equal[i] == sum[i].len;
  *work += 3 * A.nnz() + n + m + 8 * static_cast<long long>(order.size());
  return copy;
}

}  // namespace

DicutNetwork detect_dicut_network(const MipProblem& p, const DicutDetectOptions& opt) {
  DicutNetwork net;
  const Index n = p.num_cols(), m = p.num_rows();
  const SparseMatrix& A = p.A;
  if (n == 0 || m < opt.min_nodes + opt.min_switches) return net;

  // 1. Each row's form. A node: continuous columns only, one magnitude. A switch: two entries, one of a binary.
  struct RowForm {
    Index len = 0, col = -1, bin = -1;  // the last continuous and the last binary column
    double mag = 0.0, col_coef = 0.0, bin_coef = 0.0;
    bool node = true;
  };
  std::vector<RowForm> form(static_cast<size_t>(m));
  for (Index j = 0; j < n; ++j) {
    const bool integer = p.is_int[j], binary = integer && p.col_lb[j] >= 0.0 && p.col_ub[j] <= 1.0;
    for (Index k = A.begin(j); k < A.end(j); ++k) {
      const double a = A.value[k];
      if (a == 0.0) continue;
      RowForm& f = form[A.index[k]];
      ++f.len;
      if (integer) {
        f.node = false;
        if (binary) f.bin = j, f.bin_coef = a;
      } else {
        const double s = std::abs(a);
        if (f.mag == 0.0) f.mag = s;
        else if (f.mag != s) f.node = false;
        f.col = j, f.col_coef = a;
      }
    }
  }
  net.work += A.nnz() + n + m;
  Index nodes = 0, switches = 0;
  auto is_switch = [&](Index i) {
    const RowForm& f = form[i];
    if (f.len != 2 || f.col < 0 || f.bin < 0) return false;
    // col_coef x + bin_coef y <= 0 (or >= 0, negated) with x's coefficient positive and y's negative.
    return f.col_coef > 0.0 ? f.bin_coef < 0.0 && p.row_ub[i] == 0.0 : f.bin_coef > 0.0 && p.row_lb[i] == 0.0;
  };
  for (Index i = 0; i < m; ++i) {
    RowForm& f = form[i];
    f.node = f.node && f.len >= 2 && (is_finite(p.row_lb[i]) || is_finite(p.row_ub[i]));
    nodes += f.node;
    switches += is_switch(i);
  }
  if (nodes < opt.min_nodes || switches < opt.min_switches) return net;
  if (opt.copies) {  // a copy of an equation is no node
    std::vector<char> node(static_cast<size_t>(m));
    for (Index i = 0; i < m; ++i) node[i] = form[i].node;
    const std::vector<char> copy = copied_equations(p, node, &net.work);
    for (Index i = 0; i < m; ++i) {
      if (copy[i]) form[i].node = false, ++net.copies;
    }
  }

  // 2. A column in more than two node rows drops an inequality among them first, then the longest if it is longer than
  // the others (models carry, next to the conservation rows, totals over many flows); else there is no network here.
  // Fewer rows stay a network: a dropped one is no node, and its columns end outside.
  std::vector<Index> rows;
  for (Index j = 0; j < n; ++j) {
    if (p.is_int[j]) continue;
    while (true) {
      rows.clear();
      for (Index k = A.begin(j); k < A.end(j); ++k) {
        if (A.value[k] != 0.0 && form[A.index[k]].node) rows.push_back(A.index[k]);
      }
      if (rows.size() <= 2) break;
      Index worst = rows[0];
      auto key = [&](Index i) { return std::pair<bool, Index>(p.row_lb[i] != p.row_ub[i], form[i].len); };
      size_t ties = 0;
      for (const Index i : rows) {
        if (key(i) > key(worst)) worst = i;
      }
      for (const Index i : rows) ties += key(i) == key(worst);
      if (ties > 1 && !key(worst).first) return net;
      form[worst].node = false;
    }
  }
  net.work += A.nnz();

  // 3. Connected nodes, each with the sign that makes every column leave one of its rows and enter the other.
  std::vector<Index> parent(static_cast<size_t>(m), -1);
  std::vector<int> parity(static_cast<size_t>(m), 1);  // to the parent
  auto find = [&](Index i) {
    int s = 1;
    Index r = i;
    while (parent[r] != r) s *= parity[r], r = parent[r];
    while (parent[i] != i) {  // compress
      const Index next = parent[i];
      const int q = parity[i];
      parent[i] = r, parity[i] = s;
      s *= q, i = next;
    }
    return r;
  };
  for (Index i = 0; i < m; ++i) {
    if (form[i].node) parent[i] = i;
  }
  std::vector<char> refused(static_cast<size_t>(m), 0);  // by row; a component's after the pass
  struct Ends {
    Index row[2] = {-1, -1};
    double coef[2] = {0.0, 0.0};
  };
  auto ends_of = [&](Index j) {
    Ends e;
    int c = 0;
    for (Index k = A.begin(j); k < A.end(j); ++k) {
      if (A.value[k] != 0.0 && form[A.index[k]].node && c < 2) e.row[c] = A.index[k], e.coef[c++] = A.value[k];
    }
    return e;
  };
  for (Index j = 0; j < n; ++j) {
    if (p.is_int[j]) continue;
    const Ends e = ends_of(j);
    if (e.row[0] < 0) continue;
    if (!(p.col_lb[j] >= 0.0)) refused[e.row[0]] = 1;
    if (e.row[1] < 0) continue;
    const Index a = find(e.row[0]), b = find(e.row[1]);
    const int want = (e.coef[0] > 0.0) == (e.coef[1] > 0.0) ? -1 : 1;  // of the two rows' signs
    const int have = (a == e.row[0] ? 1 : parity[e.row[0]]) * (b == e.row[1] ? 1 : parity[e.row[1]]);
    if (a == b) {
      if (have != want) refused[a] = 1;
    } else {
      parent[b] = a, parity[b] = have * want;
    }
  }
  std::vector<Index> comp(static_cast<size_t>(m), -1);  // by row
  std::vector<int> sign(static_cast<size_t>(m), 0);
  std::vector<Index> comp_of_root(static_cast<size_t>(m), -1);
  std::vector<char> comp_refused;
  std::vector<std::vector<Index>> comp_rows;
  for (Index i = 0; i < m; ++i) {
    if (!form[i].node) continue;
    const Index r = find(i);
    if (comp_of_root[r] < 0) {
      comp_of_root[r] = static_cast<Index>(comp_rows.size());
      comp_rows.emplace_back(), comp_refused.push_back(0);
    }
    comp[i] = comp_of_root[r], sign[i] = r == i ? 1 : parity[i];
    comp_rows[comp[i]].push_back(i);
    if (refused[i]) comp_refused[comp[i]] = 1;
  }
  net.work += 2 * (A.nnz() + m);

  // 4. The columns' switches: the smallest u of a column's, with the column's own upper bound (x <= ub y holds too:
  // y = 0 makes x 0).
  std::vector<Index> switch_col(static_cast<size_t>(n), -1);
  std::vector<double> switch_u(static_cast<size_t>(n), kInf);
  for (Index i = 0; i < m; ++i) {
    if (!is_switch(i)) continue;
    const RowForm& f = form[i];
    const double u = std::min(divide_up(std::abs(f.bin_coef), std::abs(f.col_coef)), p.col_ub[f.col]);
    if (switch_col[f.col] < 0 || u < switch_u[f.col]) switch_col[f.col] = f.bin, switch_u[f.col] = u;
  }
  std::vector<std::vector<Index>> comp_cols(comp_rows.size());
  std::vector<Index> comp_switched(comp_rows.size(), 0);
  for (Index j = 0; j < n; ++j) {
    if (p.is_int[j]) continue;
    const Ends e = ends_of(j);
    if (e.row[0] < 0) continue;
    comp_cols[comp[e.row[0]]].push_back(j);
    comp_switched[comp[e.row[0]]] += switch_col[j] >= 0;
  }

  // 5. The components, in one direction or in both.
  std::vector<Index> node_of(static_cast<size_t>(m), -1);
  std::vector<double> least_out[2];  // by row and direction: what the lower bounds take from the node
  std::vector<char> counted(opt.lower_bounds ? static_cast<size_t>(n) : 0, 0);  // in net.bounds
  if (opt.lower_bounds) least_out[0].assign(static_cast<size_t>(m), 0.0), least_out[1] = least_out[0];
  for (size_t c = 0; c < comp_rows.size(); ++c) {
    if (comp_refused[c] || comp_switched[c] == 0 || static_cast<Index>(comp_rows[c].size()) < opt.min_nodes) continue;
    // The row's side in direction w; -inf: it has none there and is no node.
    auto side_of = [&](Index i, int w) { return (w == 0) == (sign[i] > 0) ? p.row_lb[i] : -p.row_ub[i]; };
    std::vector<Index> bounded[2];
    if (opt.lower_bounds) {
      for (const Index j : comp_cols[c]) {
        const double l = p.col_lb[j];
        if (!(l > 0.0 && l <= 1e15)) continue;
        const Ends e = ends_of(j);
        for (int w = 0; w < 2; ++w) {
          Index head = -1, tail = -1;
          for (int k = 0; k < 2; ++k) {
            if (e.row[k] < 0 || !is_finite(side_of(e.row[k], w))) continue;
            (((e.coef[k] > 0.0) == ((w == 0) == (sign[e.row[k]] > 0))) ? head : tail) = e.row[k];
          }
          if (opt.broken == DicutBreak::Bound && tail < 0) std::swap(head, tail);
          if (tail < 0 || head >= 0) continue;
          least_out[w][tail] = add_down(least_out[w][tail], l);
          bounded[w].push_back(j);
        }
      }
      net.work += 2 * static_cast<long long>(comp_cols[c].size());
    }
    // d of a row in direction w, rounded down; -inf: its side for this direction is not there.
    auto demand_of = [&](Index i, int w) {
      const double side = side_of(i, w);
      if (!is_finite(side)) return -kInf;
      const double d = divide_down(side, form[i].mag);
      return opt.lower_bounds && least_out[w][i] > 0.0 ? add_down(d, least_out[w][i]) : d;
    };
    int sinks[2] = {0, 0}, usable[2] = {0, 0};
    for (const Index i : comp_rows[c]) {
      for (int w = 0; w < 2; ++w) {
        const double d = demand_of(i, w);
        usable[w] += d > -kInf, sinks[w] += d > 0.0;
      }
    }
    const int first = sinks[1] > sinks[0] ? 1 : 0;
    bool taken = false;
    for (int round = 0; round < (opt.both_ways ? 2 : 1); ++round) {
      const int w = round == 0 ? first : 1 - first;
      if (sinks[w] == 0 || usable[w] < opt.min_nodes) continue;
      DicutNetwork::Component out;
      out.first_node = net.num_nodes();
      out.integral = true, out.sinks = sinks[w], out.sources = out.stubs = out.switched = 0;
      double total = 0.0;
      for (const Index i : comp_rows[c]) {
        const double d = demand_of(i, w);
        node_of[i] = -1;
        if (!(d > -kInf)) continue;
        node_of[i] = net.num_nodes();
        if (d > 0.0) net.sinks.push_back(net.num_nodes());
        out.sources += d < 0.0;
        out.integral = out.integral && small_integer(d);
        total += std::abs(d);
        net.demand.push_back(d);
        net.node_row.push_back(i);
      }
      out.end_node = net.num_nodes();
      for (const Index j : comp_cols[c]) {
        const Ends e = ends_of(j);
        DicutNetwork::Arc a{-1, -1, j, switch_col[j], switch_u[j]};
        for (int k = 0; k < 2; ++k) {
          if (e.row[k] < 0 || node_of[e.row[k]] < 0) continue;
          const int s = w == 0 ? sign[e.row[k]] : -sign[e.row[k]];
          (((e.coef[k] > 0.0) == (s > 0)) ? a.head : a.tail) = node_of[e.row[k]];
        }
        if (a.head < 0 && a.tail < 0) continue;
        out.stubs += a.head < 0 || a.tail < 0;
        out.switched += a.y >= 0;
        if (a.y >= 0) out.integral = out.integral && small_integer(a.u);
        net.arcs.push_back(a);
      }
      out.integral = out.integral && total <= 0x1p50;
      net.components.push_back(out);
      for (const Index j : bounded[w]) net.bounds += !counted[j], counted[j] = 1;
      if (!taken) net.switched += out.switched;
      taken = true;
    }
  }
  if (net.switched < opt.min_switches) {
    const long long work = net.work;
    const Index copies = net.copies;
    net = DicutNetwork{};
    net.work = work, net.copies = copies;
    return net;
  }

  // 6. The arcs by head and by tail.
  const size_t nn = static_cast<size_t>(net.num_nodes());
  net.in_start.assign(nn + 1, 0), net.out_start.assign(nn + 1, 0);
  for (const DicutNetwork::Arc& a : net.arcs) {
    if (a.head >= 0) ++net.in_start[a.head + 1];
    if (a.tail >= 0) ++net.out_start[a.tail + 1];
  }
  for (size_t v = 0; v < nn; ++v) net.in_start[v + 1] += net.in_start[v], net.out_start[v + 1] += net.out_start[v];
  net.in_arc.resize(net.in_start[nn]), net.out_arc.resize(net.out_start[nn]);
  std::vector<Index> in_pos(net.in_start.begin(), net.in_start.end()), out_pos(net.out_start.begin(), net.out_start.end());
  for (size_t k = 0; k < net.arcs.size(); ++k) {
    const DicutNetwork::Arc& a = net.arcs[k];
    if (a.head >= 0) net.in_arc[in_pos[a.head]++] = static_cast<Index>(k);
    if (a.tail >= 0) net.out_arc[out_pos[a.tail]++] = static_cast<Index>(k);
  }
  net.work += static_cast<long long>(net.arcs.size() + nn) * 4;
  return net;
}

DicutSeparator::DicutSeparator(DicutNetwork net, const DicutOptions& opt) : net_(std::move(net)), opt_(opt) {
  const size_t nn = static_cast<size_t>(net_.num_nodes());
  node_comp_.resize(nn);
  for (size_t c = 0; c < net_.components.size(); ++c) {
    for (Index v = net_.components[c].first_node; v < net_.components[c].end_node; ++v) node_comp_[v] = static_cast<Index>(c);
  }
  in_set_.assign(nn, 0);
  reach_.assign(nn, 0.0);
  order_.assign(nn, -1), low_.assign(nn, 0), scc_.assign(nn, -1);
}

long long DicutSeparator::scratch_bytes() const {
  auto bytes = [](const auto& v) { return static_cast<long long>(v.capacity() * sizeof(v[0])); };
  return bytes(edge_start_) + bytes(edges_) + bytes(level_) + bytes(cursor_) + bytes(queue_) + bytes(set_) +
         bytes(in_set_) + bytes(reach_) + bytes(stack_) + bytes(order_) + bytes(low_) + bytes(scc_) + bytes(bits_) +
         bytes(seen_) + bytes(node_comp_);
}

void DicutSeparator::build_flow_graph(const DicutNetwork::Component& c) {
  first_ = c.first_node, origin_ = c.end_node - c.first_node;
  struct Raw {
    Index from, to, arc;
    double cap;
  };
  std::vector<Raw> raw;
  for (Index v = c.first_node; v < c.end_node; ++v) {
    if (net_.demand[v] < 0.0) raw.push_back({origin_, v - first_, -1, -net_.demand[v]});
    for (Index k = net_.in_start[v]; k < net_.in_start[v + 1]; ++k) {
      const DicutNetwork::Arc& a = net_.arcs[net_.in_arc[k]];
      if (!(x_[a.col] > kSupport) || (a.y >= 0 && !(x_[a.y] > kSupport))) continue;
      raw.push_back({a.tail < 0 ? origin_ : a.tail - first_, v - first_, net_.in_arc[k], x_[a.col]});
    }
    stats_.work += net_.in_start[v + 1] - net_.in_start[v] + 1;
  }
  edge_start_.assign(static_cast<size_t>(origin_) + 2, 0);
  for (const Raw& r : raw) ++edge_start_[r.from + 1], ++edge_start_[r.to + 1];
  for (Index v = 0; v <= origin_; ++v) edge_start_[v + 1] += edge_start_[v];
  std::vector<Index> pos(edge_start_.begin(), edge_start_.end() - 1);
  edges_.resize(2 * raw.size());
  for (const Raw& r : raw) {
    const Index f = pos[r.from]++, b = pos[r.to]++;
    edges_[f] = {r.to, b, 0.0, r.cap, r.arc};
    edges_[b] = {r.from, f, 0.0, 0.0, -2};
  }
  stats_.work += static_cast<long long>(4 * raw.size()) + origin_;
}

double DicutSeparator::max_flow(Index t, double demand) {
  const double inv = 1.0 / demand;
  for (Edge& e : edges_) {
    if (e.arc == -2) {
      e.cap = 0.0;
    } else {
      double cap = e.base;
      if (e.arc >= 0) {
        const DicutNetwork::Arc& a = net_.arcs[e.arc];
        if (a.y >= 0) cap = std::min(cap, std::min(a.u, demand) * x_[a.y]);
      }
      e.cap = cap * inv;
    }
  }
  stats_.work += static_cast<long long>(edges_.size());
  double value = 0.0;
  const size_t nodes = static_cast<size_t>(origin_) + 1;
  std::vector<Index>& path = stack_;  // of edges
  while (value < 1.0 - opt_.min_violation) {
    // Levels: the distance to t in the residual graph.
    level_.assign(nodes, -1);
    queue_.assign(1, t);
    level_[t] = 0;
    for (size_t q = 0; q < queue_.size() && level_[origin_] < 0; ++q) {
      const Index v = queue_[q];
      for (Index k = edge_start_[v]; k < edge_start_[v + 1]; ++k) {
        const Edge& e = edges_[k];
        if (level_[e.to] < 0 && edges_[e.rev].cap > kFlowEps) level_[e.to] = level_[v] + 1, queue_.push_back(e.to);
      }
      stats_.work += edge_start_[v + 1] - edge_start_[v];
    }
    stats_.work += static_cast<long long>(nodes) / 4;
    if (level_[origin_] < 0) break;
    cursor_.assign(edge_start_.begin(), edge_start_.end() - 1);
    path.clear();
    Index v = origin_;
    while (value < 1.0 - opt_.min_violation) {
      if (v == t) {
        double push = 1.0 - value;
        for (const Index k : path) push = std::min(push, edges_[k].cap);
        size_t keep = path.size();
        for (size_t s = path.size(); s-- > 0;) {
          Edge& e = edges_[path[s]];
          e.cap -= push, edges_[e.rev].cap += push;
          if (e.cap <= kFlowEps) keep = s;
        }
        value += push;
        ++stats_.augmentations;
        stats_.work += 2 * static_cast<long long>(path.size());
        if (keep == path.size()) break;  // 1 is reached
        v = edges_[edges_[path[keep]].rev].to;
        path.resize(keep);
        continue;
      }
      Index& k = cursor_[v];
      const Index k0 = k;
      while (k < edge_start_[v + 1] && !(edges_[k].cap > kFlowEps && level_[edges_[k].to] == level_[v] - 1)) ++k;
      stats_.work += k - k0 + 1;
      if (k < edge_start_[v + 1]) {
        path.push_back(k);
        v = edges_[k].to;
      } else {
        if (path.empty()) break;
        level_[v] = -2;  // no way on from here
        const Index back = path.back();
        path.pop_back();
        v = edges_[edges_[back].rev].to;
        ++cursor_[v];
      }
    }
  }
  return value;
}

void DicutSeparator::set_from(std::vector<Index> nodes) {
  for (const Index v : set_) in_set_[v] = 0;
  set_ = std::move(nodes);
  for (const Index v : set_) in_set_[v] = 1;
}

// reach_[v] = the demand that v reaches inside the set (rounded up), v in the set.
void DicutSeparator::reach_all(bool integral) {
  // Strongly connected parts (Tarjan), numbered so that every arc leads to the same or an earlier one.
  for (const Index v : set_) order_[v] = -1, scc_[v] = -1;
  Index counter = 0, parts = 0;
  std::vector<Index>& open = stack_;
  open.clear();
  static thread_local std::vector<std::pair<Index, Index>> frames;  // node, next position in out_arc
  static thread_local std::vector<Index> part_of_order;             // the nodes by part
  static thread_local std::vector<Index> part_start;
  part_of_order.clear(), part_start.assign(1, 0);
  long long steps = 0;
  for (const Index root : set_) {
    if (order_[root] >= 0) continue;
    frames.assign(1, {root, net_.out_start[root]});
    order_[root] = low_[root] = counter++;
    open.push_back(root);
    while (!frames.empty()) {
      auto& [v, k] = frames.back();
      ++steps;
      if (k < net_.out_start[v + 1]) {
        const Index w = net_.arcs[net_.out_arc[k++]].head;
        if (w < 0 || !in_set_[w]) continue;
        if (order_[w] < 0) {
          order_[w] = low_[w] = counter++;
          open.push_back(w);
          frames.push_back({w, net_.out_start[w]});
        } else if (scc_[w] < 0) {
          low_[v] = std::min(low_[v], order_[w]);
        }
        continue;
      }
      const Index done = v;
      frames.pop_back();
      if (!frames.empty()) low_[frames.back().first] = std::min(low_[frames.back().first], low_[done]);
      if (low_[done] == order_[done]) {
        while (true) {
          const Index w = open.back();
          open.pop_back();
          scc_[w] = parts;
          part_of_order.push_back(w);
          if (w == done) break;
        }
        ++parts;
        part_start.push_back(static_cast<Index>(part_of_order.size()));
      }
    }
  }
  stats_.work += 2 * steps;
  auto rounded_up = [&](double s, size_t terms) {
    return integral ? s : s * (1.0 + static_cast<double>(terms + 4) * kEps);
  };
  // Many parts: the whole demand for each, which only weakens the inequality.
  constexpr Index kMaxParts = 2048;
  if (parts == 1 || parts > kMaxParts) {
    double s = 0.0;
    for (const Index v : set_) s += std::max(net_.demand[v], 0.0);
    s = rounded_up(s, set_.size());
    for (const Index v : set_) reach_[v] = s;
    return;
  }
  const size_t words = (static_cast<size_t>(parts) + 63) / 64;
  bits_.assign(words * static_cast<size_t>(parts), 0);
  static thread_local std::vector<double> part_demand;
  part_demand.assign(static_cast<size_t>(parts), 0.0);
  for (Index c = 0; c < parts; ++c) {
    uint64_t* own = &bits_[words * static_cast<size_t>(c)];
    own[c / 64] |= 1ULL << (c % 64);
    for (Index i = part_start[c]; i < part_start[c + 1]; ++i) {
      const Index v = part_of_order[i];
      part_demand[c] += std::max(net_.demand[v], 0.0);
      for (Index k = net_.out_start[v]; k < net_.out_start[v + 1]; ++k) {
        const Index w = net_.arcs[net_.out_arc[k]].head;
        if (w < 0 || !in_set_[w] || scc_[w] == c || (own[scc_[w] / 64] >> (scc_[w] % 64) & 1)) continue;
        const uint64_t* other = &bits_[words * static_cast<size_t>(scc_[w])];
        for (size_t b = 0; b < words; ++b) own[b] |= other[b];
        stats_.work += static_cast<long long>(words);
      }
    }
    double s = 0.0;
    for (size_t b = 0; b < words; ++b) {
      for (uint64_t left = own[b]; left; left &= left - 1) {
        s += part_demand[b * 64 + static_cast<size_t>(std::countr_zero(left))];
        ++stats_.work;
      }
    }
    s = rounded_up(s, set_.size());
    for (Index i = part_start[c]; i < part_start[c + 1]; ++i) reach_[part_of_order[i]] = s;
  }
}

void DicutSeparator::test_set(Index t, Index only, std::vector<DicutRow>& out) {
  ++stats_.sets;
  const bool integral = net_.components[node_comp_[t]].integral;
  double demand = 0.0, supply = 0.0;
  for (const Index v : set_) {
    const double d = net_.demand[v];
    if (d < 0.0) supply -= d;
    else if (only < 0 || v == only) demand += d;
  }
  stats_.work += static_cast<long long>(set_.size());
  if (opt_.broken == DicutBreak::Supply) supply = 0.0;
  double rhs = demand - supply;
  if (!integral && (only < 0 || supply > 0.0)) {
    const double slip = static_cast<double>(set_.size() + 4) * kEps;
    rhs = demand * (1.0 - slip) - supply * (1.0 + slip);
    rhs -= std::abs(rhs) * 2.0 * kEps;
  }
  if (!(rhs > 1e-9 * demand)) return;
  if (only < 0) {
    reach_all(integral);
  } else {
    for (const Index v : set_) reach_[v] = 0.0;
    queue_.assign(1, only);
    reach_[only] = net_.demand[only];
    for (size_t q = 0; q < queue_.size(); ++q) {
      const Index v = queue_[q];
      for (Index k = net_.in_start[v]; k < net_.in_start[v + 1]; ++k) {
        const Index w = net_.arcs[net_.in_arc[k]].tail;
        if (w >= 0 && in_set_[w] && reach_[w] == 0.0) reach_[w] = net_.demand[only], queue_.push_back(w);
      }
      stats_.work += net_.in_start[v + 1] - net_.in_start[v];
    }
  }
  // The arcs into the set: first the value, then the row if it is violated.
  const double limit = rhs * (1.0 - opt_.min_violation);
  double value = 0.0;
  for (const Index v : set_) {
    if (reach_[v] == 0.0) continue;
    for (Index k = net_.in_start[v]; k < net_.in_start[v + 1]; ++k) {
      const DicutNetwork::Arc& a = net_.arcs[net_.in_arc[k]];
      if (a.tail >= 0 && in_set_[a.tail]) continue;
      const double x = std::max(x_[a.col], 0.0);
      value += a.y >= 0 ? std::min(x, std::min(a.u, reach_[v]) * std::max(x_[a.y], 0.0)) : x;
    }
    stats_.work += net_.in_start[v + 1] - net_.in_start[v];
    if (value >= limit) return;
  }
  DicutRow row;
  row.rhs = rhs, row.violation = (rhs - value) / rhs, row.sink = t;
  bool left_out = opt_.broken != DicutBreak::Arc;
  for (const Index v : set_) {
    if (reach_[v] == 0.0) continue;
    for (Index k = net_.in_start[v]; k < net_.in_start[v + 1]; ++k) {
      const DicutNetwork::Arc& a = net_.arcs[net_.in_arc[k]];
      if (a.tail >= 0 && in_set_[a.tail]) continue;
      if (!left_out) {
        left_out = true;
        continue;
      }
      double c = a.y >= 0 ? std::min(a.u, reach_[v]) : 0.0;
      if (opt_.broken == DicutBreak::Coefficient) c = std::max(c - 1.0, 0.0);
      if (a.y >= 0 && c * x_[a.y] <= x_[a.col] + 1e-12 * rhs) {
        if (c > 0.0) row.coef.emplace_back(a.y, c);
      } else {
        row.coef.emplace_back(a.col, 1.0);
      }
    }
  }
  std::sort(row.coef.begin(), row.coef.end());
  size_t w = 0;
  for (size_t k = 0; k < row.coef.size(); ++k) {
    if (w > 0 && row.coef[w - 1].first == row.coef[k].first) {  // two arcs with one switch
      const double sum = row.coef[w - 1].second + row.coef[k].second;
      row.coef[w - 1].second = integral ? sum : std::nextafter(sum, kInf);
    } else {
      row.coef[w++] = row.coef[k];
    }
  }
  row.coef.resize(w);
  uint64_t h = mix(0, row.rhs);
  for (const auto& [j, c] : row.coef) h = mix(h + static_cast<uint64_t>(j) + 1, c);
  row.hash = h;
  stats_.work += static_cast<long long>(8 * w);
  if (std::find(seen_.begin(), seen_.end(), h) != seen_.end()) return;
  seen_.push_back(h);
  ++stats_.found;
  out.push_back(std::move(row));
}

void DicutSeparator::separate(const double* x, std::vector<DicutRow>& out) {
  ++stats_.calls;
  x_ = x;
  seen_.clear();
  comp_ = -1;
  const long long stop = stats_.work + opt_.round_work;
  std::vector<Index> nodes, near;
  std::vector<double> gain(static_cast<size_t>(net_.num_nodes()), 0.0);
  std::vector<Index> touched;
  for (size_t done = 0; done < net_.sinks.size() && stats_.work < stop; ++done) {
    const Index t = net_.sinks[next_sink_];
    next_sink_ = next_sink_ + 1 < net_.sinks.size() ? next_sink_ + 1 : 0;
    const Index c = node_comp_[t];
    if (c != comp_) comp_ = c, build_flow_graph(net_.components[c]);
    const double demand = net_.demand[t];
    ++stats_.flows;
    if (max_flow(t - first_, demand) < 1.0 - opt_.min_violation) {
      ++stats_.below;
      // The minimum cut nearest to t: what still reaches it. The farthest: what the origin does not reach any more.
      near.clear();
      for (Index v = 0; v < origin_; ++v) {
        if (level_[v] != -1) near.push_back(v + first_);
      }
      set_from(near);
      test_set(t, t, out);
      test_set(t, -1, out);
      std::vector<char> reached(static_cast<size_t>(origin_) + 1, 0);
      queue_.assign(1, origin_);
      reached[origin_] = 1;
      for (size_t q = 0; q < queue_.size(); ++q) {
        const Index v = queue_[q];
        for (Index k = edge_start_[v]; k < edge_start_[v + 1]; ++k) {
          if (edges_[k].cap > kFlowEps && !reached[edges_[k].to]) reached[edges_[k].to] = 1, queue_.push_back(edges_[k].to);
        }
        stats_.work += edge_start_[v + 1] - edge_start_[v];
      }
      nodes.clear();
      for (Index v = 0; v < origin_; ++v) {
        if (!reached[v]) nodes.push_back(v + first_);
      }
      if (nodes != near) {
        set_from(nodes);
        test_set(t, t, out);
        test_set(t, -1, out);
      }
    }
    if (opt_.grow > 0) {
      set_from({t});
      touched.clear();
      Index last = t;
      while (true) {
        test_set(t, -1, out);
        if (static_cast<int>(set_.size()) >= opt_.grow) break;
        for (Index k = net_.in_start[last]; k < net_.in_start[last + 1]; ++k) {
          const DicutNetwork::Arc& a = net_.arcs[net_.in_arc[k]];
          if (a.tail < 0 || in_set_[a.tail] || !(x_[a.col] > kSupport)) continue;
          if (gain[a.tail] == 0.0) touched.push_back(a.tail);
          gain[a.tail] += x_[a.col];
        }
        Index best = -1;
        for (const Index v : touched) {
          if (!in_set_[v] && (best < 0 || gain[v] > gain[best])) best = v;
        }
        stats_.work += static_cast<long long>(touched.size()) + net_.in_start[last + 1] - net_.in_start[last];
        if (best < 0) break;
        set_.push_back(best), in_set_[best] = 1;
        last = best;
      }
      for (const Index v : touched) gain[v] = 0.0;
    }
  }
  set_from({});
}

}  // namespace milp
