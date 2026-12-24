// Cut-set cuts with integer capacity modules (MILP_MCF_MODULES, T-0977): the search for node sets, commodities,
// divisors and the split of the arcs between flow and capacity (mcf.hpp, McfModuleSearch).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <numeric>

#include "milp/cuts/mcf.hpp"

namespace milp {

namespace {

std::atomic<int> g_modules_override{-1}, g_yield_override{-1};
std::atomic<long long> g_nets1{0}, g_nets2{0}, g_sets{0}, g_cuts_module{0}, g_cuts_place{0}, g_cuts_flow{0}, g_lp_cuts{0},
    g_work{0}, g_judged{0}, g_stops{0};

constexpr double kSupplyTol = 1e-6;     // a commodity's net demand in a set below this does not count (as separate_mcf)
constexpr double kMinScore = 1e-4;      // violated sets, relative to max(1, side)
constexpr size_t kMaxSizes = 8;         // module sizes tried as divisors for one set
constexpr size_t kMaxPlaces = 2;        // capacities in place, likewise
constexpr size_t kMaxCandidates = 4096;  // violated sets kept until the best are taken

std::uint64_t mix64(std::uint64_t z) {  // splitmix64
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

bool same_size(double a, double b) { return std::abs(a - b) <= 1e-9 * std::max(std::abs(a), std::abs(b)); }

}  // namespace

bool mcf_modules_enabled() {
  // On by default since T-0993.
  static const bool env = [] { const char* v = std::getenv("MILP_MCF_MODULES"); return !v || !*v || std::atoi(v) != 0; }();
  const int o = g_modules_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void set_mcf_modules(int mode) { g_modules_override.store(mode, std::memory_order_relaxed); }

bool mcf_yield_stop_enabled() {
  static const bool env = [] { const char* v = std::getenv("MILP_MCF_YIELD_STOP"); return v && std::atoi(v) != 0; }();
  const int o = g_yield_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void set_mcf_yield_stop(int mode) { g_yield_override.store(mode, std::memory_order_relaxed); }

McfCounts mcf_counts() {
  McfCounts c;
  c.nets1 = g_nets1.load(std::memory_order_relaxed), c.nets2 = g_nets2.load(std::memory_order_relaxed);
  c.sets = g_sets.load(std::memory_order_relaxed);
  c.cuts_module = g_cuts_module.load(std::memory_order_relaxed), c.cuts_place = g_cuts_place.load(std::memory_order_relaxed);
  c.cuts_flow = g_cuts_flow.load(std::memory_order_relaxed), c.lp_cuts = g_lp_cuts.load(std::memory_order_relaxed);
  c.work = g_work.load(std::memory_order_relaxed);
  c.judged = g_judged.load(std::memory_order_relaxed), c.stops = g_stops.load(std::memory_order_relaxed);
  return c;
}

void count_mcf(const McfCounts& add) {
  g_nets1.fetch_add(add.nets1, std::memory_order_relaxed), g_nets2.fetch_add(add.nets2, std::memory_order_relaxed);
  g_sets.fetch_add(add.sets, std::memory_order_relaxed);
  g_cuts_module.fetch_add(add.cuts_module, std::memory_order_relaxed);
  g_cuts_place.fetch_add(add.cuts_place, std::memory_order_relaxed);
  g_cuts_flow.fetch_add(add.cuts_flow, std::memory_order_relaxed);
  g_lp_cuts.fetch_add(add.lp_cuts, std::memory_order_relaxed);
  g_work.fetch_add(add.work, std::memory_order_relaxed);
  g_judged.fetch_add(add.judged, std::memory_order_relaxed), g_stops.fetch_add(add.stops, std::memory_order_relaxed);
}

McfModuleSearch::McfModuleSearch(const MipProblem& p, const McfNetwork& net) : net_(net), n_(p.num_cols()) {
  const Index A = static_cast<Index>(net.arcs.size()), V = net.num_nodes, K = net.num_comms;
  // Flow columns by arc and by commodity.
  arc_start_.assign(A + 1, 0);
  std::vector<Index> comm_start(K + 1, 0);
  for (Index j = 0; j < n_; ++j) {
    if (net.col_arc[j] >= 0) ++arc_start_[net.col_arc[j] + 1], ++comm_start[net.col_comm[j] + 1];
  }
  std::partial_sum(arc_start_.begin(), arc_start_.end(), arc_start_.begin());
  std::partial_sum(comm_start.begin(), comm_start.end(), comm_start.begin());
  arc_cols_.resize(arc_start_[A]);
  std::vector<Index> comm_cols(comm_start[K]), apos(arc_start_.begin(), arc_start_.end() - 1),
      cpos(comm_start.begin(), comm_start.end() - 1);
  for (Index j = 0; j < n_; ++j) {
    if (net.col_arc[j] >= 0) arc_cols_[apos[net.col_arc[j]]++] = j, comm_cols[cpos[net.col_comm[j]]++] = j;
  }
  // The commodities' weights (a unit of flow of k uses weight_k units of capacity) and the arcs' scales r_a, with
  // |coefficient of a flow column in its capacity row| = r_a weight_k: 1 where every coefficient is 1. Where the rows do
  // not agree on such factors, the first met counts, and a base keeps the difference as a flow term.
  weight_.assign(K, 0.0);
  std::vector<double> scale(A, 0.0);
  std::vector<Index> queue;
  for (Index a0 = 0; a0 < A; ++a0) {
    if (net.arcs[a0].cap_row < 0 || scale[a0] > 0.0) continue;
    scale[a0] = 1.0;
    queue.assign(1, a0);
    for (size_t q = 0; q < queue.size(); ++q) {
      const Index a = queue[q];
      for (Index t = arc_start_[a]; t < arc_start_[a + 1]; ++t) {
        const Index j = arc_cols_[t], k = net.col_comm[j];
        if (net.col_cap[j] == 0.0 || weight_[k] > 0.0) continue;
        weight_[k] = std::abs(net.col_cap[j]) / scale[a];
        for (Index u = comm_start[k]; u < comm_start[k + 1]; ++u) {
          const Index i = comm_cols[u], b = net.col_arc[i];
          if (net.col_cap[i] == 0.0 || scale[b] > 0.0) continue;
          scale[b] = std::abs(net.col_cap[i]) / weight_[k];
          queue.push_back(b);
        }
      }
    }
  }
  // The capacity rows as x_a <= side / r + sum c y: the multiplier, and the entries that are not flows.
  const SparseMatrix R = p.A.transpose();
  cap_mult_.assign(A, 0.0);
  ent_start_.assign(1, 0);
  for (Index a = 0; a < A; ++a) {
    const Index c = net.arcs[a].cap_row;
    if (c >= 0) {
      const double sign = net.col_cap[arc_cols_[arc_start_[a]]] > 0.0 ? 1.0 : -1.0;
      cap_mult_[a] = sign / scale[a];
      for (Index k = R.begin(c); k < R.end(c); ++k) {
        const Index j = R.index[k];
        if (net.col_comm[j] < 0) ents_.emplace_back(j, -cap_mult_[a] * R.value[k]);
      }
    }
    ent_start_.push_back(static_cast<Index>(ents_.size()));
    any_undirected_ = any_undirected_ || net.arcs[a].undirected;
  }
  node_key_.resize(V);
  for (Index v = 0; v < V; ++v) node_key_[v] = mix64(static_cast<std::uint64_t>(v) + 1);
  in_.assign(V, 0);
  arc_in_cross_.assign(A, 0);
  supply_.assign(K, 0.0);
  supply_rows_.assign(K, 0);
}

void McfModuleSearch::load_point(const MipProblem& p, const double* x) {
  const Index A = static_cast<Index>(net_.arcs.size()), V = net_.num_nodes;
  flow_start_.assign(1, 0), flows_.clear();
  mod_start_.assign(1, 0), mods_.clear();
  cap_const_.assign(A, 0.0), cap_ok_.assign(A, 0);
  places_.clear();
  sizes_.clear();
  bool many = false;
  for (Index a = 0; a < A; ++a) {
    for (Index t = arc_start_[a]; t < arc_start_[a + 1]; ++t) {
      const Index j = arc_cols_[t], k = net_.col_comm[j];
      if (weight_[k] > 0.0 && x[j] > 1e-9) flows_.push_back({k, net_.col_tail[j], net_.col_head[j], weight_[k] * x[j]});
    }
    flow_start_.push_back(static_cast<Index>(flows_.size()));
    const Index c = net_.arcs[a].cap_row;
    if (c >= 0) {
      // The integer columns from their closest bound, as MirSeparator::transform takes them.
      const double side = cap_mult_[a] > 0.0 ? p.row_ub[c] : p.row_lb[c];
      double K = cap_mult_[a] * side, place = K;
      bool ok = is_finite(side);
      for (Index e = ent_start_[a]; ok && e < ent_start_[a + 1]; ++e) {
        const auto [j, cap] = ents_[e];
        const double l = p.col_lb[j], u = p.col_ub[j];
        if (l == u) {
          K += cap * l, place += cap * l;
          continue;
        }
        if (!is_finite(l) && !is_finite(u)) {
          ok = false;
          break;
        }
        const bool comp = !is_finite(l) || (is_finite(u) && u - x[j] < x[j] - l);
        K += cap * (comp ? u : l);
        place += is_finite(l) ? cap * l : 0.0;
        mods_.push_back({comp ? cap : -cap, std::max(0.0, comp ? u - x[j] : x[j] - l)});
        const double d = std::abs(cap);
        if (!many && d > 1e-9 && std::none_of(sizes_.begin(), sizes_.end(), [&](double s) { return same_size(s, d); })) {
          many = sizes_.size() >= kMaxSizes;
          if (!many) sizes_.push_back(d);
        }
      }
      cap_ok_[a] = ok, cap_const_[a] = K;
      if (ok && place > 1e-6) places_.emplace_back(a, place);
    }
    mod_start_.push_back(static_cast<Index>(mods_.size()));
  }
  if (many) sizes_.clear();
  // The arcs at each node; those without a capacity row only where they carry flow.
  std::vector<Index> count(V + 1, 0);
  auto listed = [&](Index a) {
    const McfNetwork::Arc& arc = net_.arcs[a];
    return arc.tail != arc.head && (arc.cap_row >= 0 || flow_start_[a] < flow_start_[a + 1]);
  };
  for (int pass = 0; pass < 2; ++pass) {
    for (Index a = 0; a < A; ++a) {
      if (!listed(a)) continue;
      for (Index v : {net_.arcs[a].tail, net_.arcs[a].head}) {
        if (v < 0) continue;
        if (pass == 0) ++count[v + 1];
        else inc_[count[v]++] = a;
      }
    }
    if (pass == 0) {
      std::partial_sum(count.begin(), count.end(), count.begin());
      inc_start_ = count;
      inc_.resize(count[V]);
    }
  }
  row_supply_.resize(net_.flow_rows.size());
  for (size_t q = 0; q < net_.flow_rows.size(); ++q) {
    row_supply_[q] = net_.flow_rows[q].mult * -x[n_ + net_.flow_rows[q].row];
  }
  work_ += static_cast<long long>(arc_cols_.size() + ents_.size() + net_.flow_rows.size()) + A;
}

void McfModuleSearch::clear_set() {
  for (Index v : members_) in_[v] = 0;
  for (Index a : cross_) arc_in_cross_[a] = 0;
  for (Index k : comms_) supply_[k] = 0.0, supply_rows_[k] = 0;
  members_.clear(), cross_.clear(), comms_.clear();
}

void McfModuleSearch::enter(Index v) {
  in_[v] = 1;
  undo_.clear();
  for (Index q = net_.node_start[v]; q < net_.node_start[v + 1]; ++q) {
    const Index k = net_.flow_rows[q].comm;
    if (!supply_rows_[k]) supply_rows_[k] = 1, comms_.push_back(k);
    undo_.push_back(supply_[k]);
    supply_[k] += row_supply_[q];
  }
  work_ += net_.node_start[v + 1] - net_.node_start[v];
}

void McfModuleSearch::leave(Index v) {
  in_[v] = 0;
  for (Index q = net_.node_start[v + 1]; q-- > net_.node_start[v];) {  // the values from before, exactly
    supply_[net_.flow_rows[q].comm] = undo_[q - net_.node_start[v]];
  }
}

bool McfModuleSearch::crosses(Index a) const {
  const McfNetwork::Arc& arc = net_.arcs[a];
  return (arc.tail >= 0 && in_[arc.tail]) != (arc.head >= 0 && in_[arc.head]);
}

void McfModuleSearch::add_node(Index v) {
  enter(v);
  members_.push_back(v);
  size_t w = 0;
  for (Index a : cross_) {
    if (crosses(a)) cross_[w++] = a;
    else arc_in_cross_[a] = 0;
  }
  cross_.resize(w);
  for (Index t = inc_start_[v]; t < inc_start_[v + 1]; ++t) {
    const Index a = inc_[t];
    if (!arc_in_cross_[a] && crosses(a)) arc_in_cross_[a] = 1, cross_.push_back(a);
  }
  work_ += static_cast<long long>(cross_.size()) + inc_start_[v + 1] - inc_start_[v];
}

void McfModuleSearch::collect_crossing(Index v) {
  crossing_.clear();
  auto take = [&](Index a) {
    ++work_;
    if (!crosses(a)) return;
    const McfNetwork::Arc& arc = net_.arcs[a];
    const bool enters = arc.head >= 0 && in_[arc.head];
    Crossing c{a, 0.0, 0.0, arc.undirected || enters, arc.undirected || !enters};
    for (Index t = flow_start_[a]; t < flow_start_[a + 1]; ++t) {
      const Flow& f = flows_[t];
      const bool ti = f.tail >= 0 && in_[f.tail], hi = f.head >= 0 && in_[f.head];
      if (hi && !ti && supply_[f.comm] < -kSupplyTol) c.in += f.x;
      if (ti && !hi && supply_[f.comm] > kSupplyTol) c.out += f.x;
    }
    work_ += flow_start_[a + 1] - flow_start_[a];
    crossing_.push_back(c);
  };
  for (Index a : cross_) take(a);
  if (v < 0) return;
  for (Index t = inc_start_[v]; t < inc_start_[v + 1]; ++t) {
    if (!arc_in_cross_[inc_[t]]) take(inc_[t]);
  }
}

double McfModuleSearch::list_arcs(int mode) {
  list_.clear(), list_x_.clear();
  double demand = 0.0;
  for (Index k : comms_) {
    const double s = supply_[k];
    if (mode != 1 && s < -kSupplyTol) demand -= weight_[k] * s;
    if (mode != 0 && s > kSupplyTol) demand += weight_[k] * s;
  }
  work_ += static_cast<long long>(comms_.size());
  for (const Crossing& c : crossing_) {
    if (mode == 0 ? !c.enters : mode == 1 && !c.leaves) continue;
    const double f = (mode != 1 ? c.in : 0.0) + (mode != 0 ? c.out : 0.0);
    if (net_.arcs[c.arc].cap_row < 0 && f == 0.0) continue;
    list_.push_back(c.arc), list_x_.push_back(f);
  }
  return demand;
}

void McfModuleSearch::collect_divisors() {
  divs_.clear();
  auto add = [&](double d, bool in_place) {
    if (std::none_of(divs_.begin(), divs_.end(), [&](const Divisor& e) { return same_size(e.d, d); })) divs_.push_back({d, in_place});
  };
  if (!sizes_.empty()) {
    for (double d : sizes_) add(d, false);
  } else {
    // Many sizes: those of the set's arcs, the columns strictly between their bounds first.
    for (int pass = 0; pass < 2; ++pass) {
      for (Index a : list_) {
        for (Index t = mod_start_[a]; t < mod_start_[a + 1] && divs_.size() < kMaxSizes; ++t) {
          if ((mods_[t].z > 1e-6) == (pass == 0) && std::abs(mods_[t].a) > 1e-9) add(std::abs(mods_[t].a), false);
          ++work_;
        }
      }
    }
  }
  if (places_.empty()) return;
  const size_t limit = divs_.size() + kMaxPlaces;
  for (Index a : list_) {
    if (divs_.size() >= limit) break;
    const auto it = std::lower_bound(places_.begin(), places_.end(), a, [](const auto& e, Index b) { return e.first < b; });
    if (it != places_.end() && it->first == a) add(it->second, true);
  }
}

double McfModuleSearch::split(double demand, double d) {
  const size_t L = list_.size();
  bool constants = false;
  for (size_t i = 0; i < L; ++i) constants = constants || (cap_ok_[list_[i]] && cap_const_[list_[i]] != 0.0);
  const double e = split_from(demand, d, true);
  if (!constants) return e;
  std::swap(flow_, flow2_);
  const double e2 = split_from(demand, d, false);
  if (e2 > e + 1e-9) return e2;
  std::swap(flow_, flow2_);
  return e;
}

double McfModuleSearch::split_from(double demand, double d, bool constants) {
  const size_t L = list_.size();
  flow_.assign(L, 0);
  double K = 0.0;
  auto by_flow_only = [&](Index a) { return !cap_ok_[a] || (!constants && cap_const_[a] != 0.0); };
  for (size_t i = 0; i < L; ++i) {
    if (by_flow_only(list_[i])) flow_[i] = 1;
    else K += cap_const_[list_[i]];
  }
  // The capacity rows' constants move the side, and with it every arc's choice: repeated until the choice's own side
  // is the one it was made for (at once without constants), the last time with the choice kept.
  for (int it = 0;; ++it) {
    const double beta = (K - demand) / d;
    if (!(std::abs(beta) <= 1e8)) return -1.0;
    const double fl = std::floor(beta), f0 = beta - fl;
    if (f0 < 1e-4 || f0 > 0.999) return -1.0;  // as MirSeparator::evaluate
    const double s = 1.0 / (1.0 - f0);
    const bool keep = it == 3;
    double cost = 0.0, K2 = 0.0;
    for (size_t i = 0; i < L; ++i) {
      const Index a = list_[i];
      const double by_flow = s * list_x_[i] / d;
      const bool only_flow = by_flow_only(a);
      double by_cap = 0.0;
      if (!only_flow && !(keep && flow_[i])) {
        for (Index t = mod_start_[a]; t < mod_start_[a + 1]; ++t) {
          if (mods_[t].z == 0.0) continue;
          const double q = mods_[t].a / d, fq = q - std::floor(q);
          by_cap -= (std::floor(q) + std::max(0.0, fq - f0) * s) * mods_[t].z;
        }
        work_ += mod_start_[a + 1] - mod_start_[a];
      }
      if (!keep) flow_[i] = only_flow || by_flow < by_cap - 1e-12;
      cost += flow_[i] ? by_flow : by_cap;
      if (!flow_[i]) K2 += cap_const_[a];
    }
    work_ += static_cast<long long>(L);
    if (keep && K2 != K) return -1.0;
    if (std::abs(K2 - K) <= 1e-12 * (1.0 + std::abs(K))) return (-fl - cost) / std::max(1.0, std::abs(fl));
    K = K2;
  }
}

const McfModuleSearch::Grade& McfModuleSearch::graded(Index v, std::uint64_t key) {
  const auto [it, fresh] = seen_.try_emplace(key);
  Grade& g = it->second;
  if (!fresh) return g;
  ++sets_;
  if (v >= 0) enter(v);
  collect_crossing(v);
  for (int mode = 0; mode < kModes; ++mode) {
    g.score[mode] = -1.0;
    if (mode == 2 && !any_undirected_) break;
    const double demand = list_arcs(mode);
    if (demand <= kSupplyTol || list_.empty()) continue;
    collect_divisors();
    for (const Divisor& d : divs_) {
      const double e = split(demand, d.d);
      if (e > g.score[mode] + 1e-9) g.score[mode] = e, g.div[mode] = d;
    }
    if (g.score[mode] <= kMinScore) continue;
    cands_.push_back({g.score[mode], key, mode, g.div[mode], members_});
    if (v >= 0) cands_.back().nodes.push_back(v);
  }
  if (v >= 0) leave(v);
  if (cands_.size() >= 2 * kMaxCandidates) keep_best(kMaxCandidates);
  return g;
}

void McfModuleSearch::keep_best(size_t count) {
  std::sort(cands_.begin(), cands_.end(), [](const Candidate& a, const Candidate& b) {
    return a.score != b.score ? a.score > b.score : a.key != b.key ? a.key < b.key : a.mode < b.mode;
  });
  if (cands_.size() > count) cands_.erase(cands_.begin() + static_cast<std::ptrdiff_t>(count), cands_.end());
}

void McfModuleSearch::grow(const Index* from, size_t len, int mode, long long budget) {
  clear_set();
  std::uint64_t key = 0;
  for (size_t i = 0; i < len; ++i) add_node(from[i]), key ^= node_key_[from[i]];
  const Index V = net_.num_nodes;
  double cur = graded(-1, key).score[mode];
  std::vector<Index> next;
  for (Index step = 0; step < V / 2 && static_cast<Index>(members_.size()) + 1 < V && work_ < budget; ++step) {
    if (!grown_.insert(key ^ mix64(static_cast<std::uint64_t>(mode) << 32)).second) return;  // another path was here
    next.clear();
    for (Index a : cross_) {
      const Index t = net_.arcs[a].tail, h = net_.arcs[a].head;
      const Index v = t >= 0 && in_[t] ? h : t;
      if (v >= 0) next.push_back(v);
    }
    std::sort(next.begin(), next.end());
    next.erase(std::unique(next.begin(), next.end()), next.end());
    work_ += static_cast<long long>(cross_.size());
    double best = -kInf;
    Index best_v = -1;
    for (Index v : next) {
      if (work_ >= budget) return;
      const double e = graded(v, key ^ node_key_[v]).score[mode];
      if (e > best) best = e, best_v = v;
    }
    if (best_v < 0 || (best < cur - 1e-9 && step > 2)) return;
    add_node(best_v), key ^= node_key_[best_v];
    cur = best;
  }
}

void McfModuleSearch::run(const MipProblem& p, const double* x, const std::vector<Index>& start,
                          const std::vector<Index>& nodes, long long budget, size_t max_bases, std::vector<Base>* out) {
  out->clear();
  work_ = sets_ = 0;
  seen_.clear(), grown_.clear(), cands_.clear();
  load_point(p, x);
  // The sets to grow from: the caller's and the ends of every capacitated arc.
  std::vector<Index> from_start{0}, from;
  for (size_t s = 0; s + 1 < start.size(); ++s) {
    from.insert(from.end(), nodes.begin() + start[s], nodes.begin() + start[s + 1]);
    from_start.push_back(static_cast<Index>(from.size()));
  }
  for (const McfNetwork::Arc& arc : net_.arcs) {
    if (arc.cap_row < 0 || arc.tail < 0 || arc.head < 0 || arc.tail == arc.head) continue;
    from.push_back(arc.tail), from.push_back(arc.head);
    from_start.push_back(static_cast<Index>(from.size()));
  }
  struct Start {
    double score;
    size_t set;
    int mode;
  };
  std::vector<Start> starts;
  for (size_t s = 0; s + 1 < from_start.size() && work_ < budget / 2; ++s) {
    const size_t len = static_cast<size_t>(from_start[s + 1] - from_start[s]);
    if (len == 0 || static_cast<Index>(len) >= net_.num_nodes) continue;
    clear_set();
    std::uint64_t key = 0;
    for (Index t = from_start[s]; t < from_start[s + 1]; ++t) add_node(from[t]), key ^= node_key_[from[t]];
    const bool again = seen_.count(key) != 0;
    const Grade& g = graded(-1, key);
    for (int mode = 0; !again && mode < (any_undirected_ ? kModes : kModes - 1); ++mode) starts.push_back({g.score[mode], s, mode});
  }
  std::stable_sort(starts.begin(), starts.end(), [](const Start& a, const Start& b) { return a.score > b.score; });
  for (const Start& s : starts) {
    if (work_ >= budget) break;
    grow(from.data() + from_start[s.set], static_cast<size_t>(from_start[s.set + 1] - from_start[s.set]), s.mode, budget);
  }
  // The best bases.
  keep_best(max_bases);
  for (const Candidate& c : cands_) {
    clear_set();
    for (Index v : c.nodes) add_node(v);
    collect_crossing(-1);
    const double demand = list_arcs(c.mode);
    Base b;
    b.delta = c.div.d, b.in_place = c.div.in_place;
    b.violation = split(demand, b.delta);
    if (b.violation <= 0.0) continue;
    for (Index v : c.nodes) {
      for (Index q = net_.node_start[v]; q < net_.node_start[v + 1]; ++q) {
        const McfNetwork::FlowRow& fr = net_.flow_rows[q];
        const double s = supply_[fr.comm], w = weight_[fr.comm];
        if (w <= 0.0) continue;
        // outflow - inflow = s: as it stands for a net demand, negated for a net supply.
        if (c.mode != 1 && s < -kSupplyTol) b.rows.emplace_back(fr.row, fr.mult * w);
        if (c.mode != 0 && s > kSupplyTol) b.rows.emplace_back(fr.row, -fr.mult * w);
      }
    }
    for (size_t i = 0; i < list_.size(); ++i) {
      if (flow_[i]) b.flow_term = b.flow_term || list_x_[i] > 0.0;
      else b.rows.emplace_back(net_.arcs[list_[i]].cap_row, cap_mult_[list_[i]]);
    }
    out->push_back(std::move(b));
  }
  clear_set();
}

}  // namespace milp
