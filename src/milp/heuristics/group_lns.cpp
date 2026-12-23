#include "milp/heuristics/group_lns.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <numeric>
#include <utility>

#include "milp/core/timer.hpp"
#include "milp/presolve/presolve.hpp"

namespace milp {

namespace {

std::atomic<int> g_mode_override{-1};

constexpr double kMaxSide = 1048576.0;  // row sides are counts

bool is_count(double v) { return std::abs(v) <= kMaxSide && v == std::floor(v); }

bool is_fixed(const MipProblem& p, Index j) { return p.col_lb[j] == p.col_ub[j]; }

// The first pass: the columns, the rows' sides and the entries, up to the first that does not fit. No memory.
const char* first_pass(const MipProblem& p, const GroupLnsLimits& lim, long long& work) {
  if (!p.implications.empty() || p.nonlinear() || p.quadratic()) return "more than linear rows";
  const Index n = p.num_cols(), m = p.num_rows();
  if (n < 8 || m < 8 || n > lim.max_cols || m > lim.max_rows || p.A.nnz() > lim.max_nnz) return "the size";
  Index binaries = 0, free_of_cost = 0;
  for (Index j = 0; j < n; ++j) {
    ++work;
    const double lb = p.col_lb[j], ub = p.col_ub[j], c = p.cost[j];
    if (lb == ub) {
      if (lb != 0.0 && lb != 1.0) return "a fixed column's value";
      continue;
    }
    if (lb != 0.0 || !(ub >= 1.0)) return "a column's bounds";
    if (!(c >= 0.0)) return "a negative cost";
    if (p.is_int[j] && ub != 1.0) return "an integer column that is not binary";
    binaries += p.is_int[j] && c > 0.0;
    free_of_cost += c == 0.0;
  }
  if (binaries < 4) return "no binary choices with a cost";
  if (free_of_cost < 2) return "no columns for groups";
  Index demands = 0;
  for (Index i = 0; i < m; ++i) {
    ++work;
    const double lb = p.row_lb[i], ub = p.row_ub[i];
    if (lb == -kInf ? !is_count(ub) : !is_count(lb) || (ub != kInf && ub != lb)) return "a row's sides";
    demands += ub == kInf;
  }
  if (demands < 2) return "fewer than two demand rows";
  for (const double a : p.A.value) {
    ++work;
    if (a != 1.0 && a != -1.0) return "a coefficient";
  }
  return nullptr;
}

enum class RowKind : unsigned char { None, Close, Item, Demand, Arc, Penalty };

struct Row {
  Index pos = 0, neg = 0;            // entries 1 and -1 in columns that are not fixed
  Index p0 = -1, p1 = -1, n0 = -1;   // the first two of the former, the first of the latter
  Index fixed = 0;                   // what the fixed columns add up to
  Index id = -1;                     // an item row's place in `items`, a demand row's stage
  RowKind kind = RowKind::None;
};

struct Col {
  Index item = -1;    // a choice's item row (its id)
  Index stage = -1;   // a choice's stage; a group column's: that of the choices linked to it
  Index next = -1;    // a choice's successor
  Index group = -1;   // a choice's group column; a group column's place in `groups`
  bool prev = false;  // a choice with a predecessor
  bool closed = false;
};

struct Item {
  Index size = 0;                 // the row's choices
  Index twin = -1, both = 0;      // another item row and the choices that are in the two
  Index stage = -1, next = -1, prev = -1;
  double best = kInf;  // of the second stage: its cheapest open chain
  bool covered = false;
};

const char* scan(const MipProblem& p, const GroupLnsLimits& lim, GroupLnsReport& r) {
  if (const char* why = first_pass(p, lim, r.scan_work)) {
    r.early = true;
    return why;
  }
  const Index n = p.num_cols(), m = p.num_rows();
  const auto bytes = [](const auto& v) { return static_cast<long long>(v.capacity() * sizeof(v[0])); };
  std::vector<Row> row(static_cast<size_t>(m));
  std::vector<Col> col(static_cast<size_t>(n));
  r.scratch_bytes = bytes(row) + bytes(col);
  r.scan_work += 2LL * m + 4LL * n + 3LL * p.A.nnz();

  // The rows without their fixed columns.
  for (Index j = 0; j < n; ++j) {
    const bool fixed = is_fixed(p, j);
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      Row& w = row[p.A.index[k]];
      const bool plus = p.A.value[k] > 0.0;
      if (fixed) {
        w.fixed += static_cast<Index>(p.col_lb[j]) * (plus ? 1 : -1);
      } else if (plus) {
        if (w.pos == 0) w.p0 = j;
        if (w.pos == 1) w.p1 = j;
        ++w.pos;
      } else if (w.neg++ == 0) {
        w.n0 = j;
      }
    }
  }
  Index items_n = 0, stages = 0;
  for (Index i = 0; i < m; ++i) {
    Row& w = row[i];
    const double lb = p.row_lb[i] - w.fixed, ub = p.row_ub[i] - w.fixed;
    if (w.pos + w.neg == 0) continue;  // the presolve or the root LP judges it
    if (ub == kInf) {
      if (w.neg > 0 || w.pos < 2) return "a row that is no demand";
      w.kind = RowKind::Demand;
      w.id = stages++;
    } else if (w.neg == 0 && w.pos >= 2 && ub == 1.0) {
      w.kind = RowKind::Item;
      w.id = items_n++;
    } else if (lb != -kInf) {
      return "an equation that is no item";
    } else if (w.pos == 1 && w.neg == 0) {
      if (ub < 0.0) return "a row that nothing satisfies";
      if (ub == 0.0) w.kind = RowKind::Close;
    } else if (w.pos == 0 && w.neg == 1 && ub >= 0.0) {
      // x >= 0 or weaker
    } else if (w.pos == 1 && w.neg == 1 && ub == 0.0) {
      w.kind = RowKind::Arc;
    } else if (w.pos == 2 && w.neg == 1 && ub == 1.0) {
      w.kind = RowKind::Penalty;
    } else {
      return "a row of another kind";
    }
  }
  if (stages < 2 || stages > lim.max_stages) return "the number of stages";
  if (items_n < 2) return "no items";

  // The columns by their rows.
  const auto is_group = [&](Index j) { return p.cost[j] == 0.0; };
  std::vector<Item> items(static_cast<size_t>(items_n));
  r.scratch_bytes += bytes(items);
  for (const Row& w : row) {
    if (w.kind == RowKind::Item) items[w.id].size = w.pos;
  }
  for (Index j = 0; j < n; ++j) {
    if (is_fixed(p, j)) continue;
    Col& c = col[j];
    Index penalties = 0, others = 0, items_seen = 0;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const Row& w = row[p.A.index[k]];
      const bool plus = p.A.value[k] > 0.0;
      switch (w.kind) {
        case RowKind::None: break;
        case RowKind::Close:
          c.closed = true;
          ++others;
          break;
        case RowKind::Item:
          // An item can have two rows, "at most one" and "exactly one", with the same choices: the first one counts.
          if (++items_seen > 2) return "a choice of three items";
          if (items_seen == 2) {
            Item &a = items[c.item], &b = items[w.id];
            if ((a.twin >= 0 && a.twin != w.id) || (b.twin >= 0 && b.twin != c.item)) return "a choice of two items";
            a.twin = w.id, b.twin = c.item;
            ++a.both, ++b.both;
          }
          c.item = items_seen == 2 ? std::min(c.item, w.id) : w.id;
          break;
        case RowKind::Demand:
          if (c.stage >= 0) return "a choice of two demands";
          c.stage = w.id;
          break;
        case RowKind::Arc:
          if (!plus) {
            if (is_group(j)) break;
            if (c.prev) return "a choice with two predecessors";
            c.prev = true;
          } else if (is_group(w.n0)) {
            if (c.group >= 0) return "a choice of two groups";
            c.group = w.n0;
          } else {
            if (c.next >= 0) return "a choice with two successors";
            c.next = w.n0;
          }
          ++others;
          break;
        case RowKind::Penalty:
          if (plus != is_group(j)) return "a penalty row's columns";
          ++penalties;
          break;
      }
    }
    if (is_group(j)) {
      if (c.item >= 0 || c.stage >= 0 || c.group >= 0 || c.next >= 0 || c.closed) return "a column without cost in other rows";
    } else if (c.item >= 0 || c.stage >= 0) {
      if (c.item < 0 || c.stage < 0 || penalties > 0) return "a choice without an item or a demand";
      if (p.col_ub[j] != 1.0) return "a choice's bound";
    } else if (penalties != 1 || others > 0) {
      return "a column with a cost that is no choice and no penalty";
    }
  }

  for (const Item& it : items) {
    if (it.twin >= 0 && (it.both != it.size || it.both != items[it.twin].size)) return "a choice of two items";
  }

  // Each item in one stage, and the chains: one stage to the next, one item to the next.
  std::vector<Index> next_stage(static_cast<size_t>(stages), -1), before(static_cast<size_t>(stages), -1);
  for (Index j = 0; j < n; ++j) {
    Col& c = col[j];
    if (c.item < 0) continue;
    Item& it = items[c.item];
    if (it.stage >= 0 && it.stage != c.stage) return "an item of two stages";
    it.stage = c.stage;
    if (c.group >= 0) {
      Col& g = col[c.group];
      if (g.stage >= 0 && g.stage != c.stage) return "a group of two stages";
      g.stage = c.stage;
    }
    if (c.next < 0) continue;
    const Col& d = col[c.next];
    if (d.item < 0) return "a successor that is no choice";
    if (d.stage == c.stage || (next_stage[c.stage] >= 0 && next_stage[c.stage] != d.stage) ||
        (before[d.stage] >= 0 && before[d.stage] != c.stage)) {
      return "chains between other stages";
    }
    next_stage[c.stage] = d.stage;
    before[d.stage] = c.stage;
    Item& to = items[d.item];
    if ((it.next >= 0 && it.next != d.item) || (to.prev >= 0 && to.prev != c.item)) return "a chain between two items";
    it.next = d.item;
    to.prev = c.item;
  }
  Index first = -1;
  for (Index s = 0; s < stages; ++s) {
    if (before[s] >= 0) continue;
    if (first >= 0) return "two first stages";
    first = s;
  }
  if (first < 0) return "no first stage";
  Index reached = 1;
  for (Index s = first; next_stage[s] >= 0; s = next_stage[s]) ++reached;
  if (reached != stages) return "stages that the chains do not reach";
  const Index second = next_stage[first];
  r.stages = stages;

  // Chains end in the last stage, and a choice whose chain has a closed one is closed. The successor of a choice is one
  // stage on, so each walk ends.
  const auto chain = [&](Index j, double& cost) -> const char* {
    cost = 0.0;
    for (Index s = col[j].stage;; s = next_stage[s]) {
      ++r.scan_work;
      if (col[j].closed) cost = kInf;
      cost += p.cost[j];
      if (next_stage[s] < 0) return nullptr;
      if (col[j].next < 0) return "a choice without a successor";
      j = col[j].next;
    }
  };
  double cost = 0.0;
  for (Index j = 0; j < n; ++j) {
    if (col[j].item < 0 || col[j].stage != second) continue;
    if (const char* why = chain(j, cost)) return why;
    items[col[j].item].best = std::min(items[col[j].item].best, cost);
  }
  struct Choice {
    Index group, item;
    double score;
    Index j;
  };
  std::vector<Choice> live;
  std::vector<Index> groups;
  for (Index j = 0; j < n; ++j) {
    const Col& c = col[j];
    if (c.item < 0 || c.stage != first) continue;
    if (!p.is_int[j]) return "a first choice that is not integer";
    if (const char* why = chain(j, cost)) return why;
    if (cost == kInf) continue;
    if (c.group < 0) return "a first choice without a group";
    if (col[c.group].group < 0) {
      col[c.group].group = static_cast<Index>(groups.size());
      groups.push_back(c.group);
    }
    // Finite: the successor's own chain is one of the item's.
    const double score = lim.immediate ? p.cost[j] : cost - items[items[c.item].next].best;
    live.push_back({col[c.group].group, c.item, score, j});
  }
  r.scratch_bytes += bytes(live) + bytes(groups);
  r.live = static_cast<Index>(live.size());
  r.groups = static_cast<Index>(groups.size());
  if (r.groups < 2) return "fewer than two groups";
  for (Index i = 0; i < m; ++i) {
    if (row[i].kind == RowKind::Demand && row[i].id == first) r.demand = static_cast<Index>(p.row_lb[i]) - row[i].fixed;
  }

  // The penalties between these groups: cliques.
  std::vector<std::pair<Index, Index>> edges;
  std::vector<Index> root(groups.size());
  std::iota(root.begin(), root.end(), 0);
  const auto find = [&](Index g) {
    while (root[g] != g) g = root[g] = root[root[g]];
    return g;
  };
  for (const Row& w : row) {
    if (w.kind != RowKind::Penalty) continue;
    const Index a = col[w.p0].group, b = col[w.p1].group;
    if (a < 0 || b < 0) continue;
    edges.emplace_back(std::min(a, b), std::max(a, b));
    const Index ra = find(a), rb = find(b);
    root[std::max(ra, rb)] = std::min(ra, rb);
  }
  std::sort(edges.begin(), edges.end());
  if (std::adjacent_find(edges.begin(), edges.end()) != edges.end()) return "two penalties of a pair of groups";
  std::vector<long long> size(groups.size(), 0), pairs(groups.size(), 0);
  for (size_t g = 0; g < groups.size(); ++g) ++size[find(static_cast<Index>(g))];
  for (const auto& e : edges) ++pairs[find(e.first)];
  for (size_t g = 0; g < groups.size(); ++g) {
    if (size[g] == 0) continue;
    if (size[g] < 2 || pairs[g] != size[g] * (size[g] - 1) / 2) return "groups that are no clique";
    ++r.cliques;
  }
  r.scratch_bytes += bytes(edges) + bytes(root) + bytes(size) + bytes(pairs);
  r.scan_work += 4LL * r.live + 4LL * static_cast<long long>(edges.size());
  r.recognised = true;

  // The scores: per group the least one of each item, then the `quota` least of them.
  std::sort(live.begin(), live.end(), [](const Choice& a, const Choice& b) {
    if (a.group != b.group) return a.group < b.group;
    if (a.item != b.item) return a.item < b.item;
    return a.score < b.score || (a.score == b.score && a.j < b.j);
  });
  for (size_t k = 0; k < live.size(); ++k) {
    Item& it = items[live[k].item];
    r.items += !it.covered;
    it.covered = true;
  }
  if (r.demand < 1) return "no demand in the first stage";
  r.quota = r.demand / r.cliques;
  if (r.quota < 1) return "fewer items asked for than places";
  std::vector<Index> best(groups.size(), -1);  // per clique (its root): the group kept
  std::vector<double> best_score(groups.size(), kInf), least;
  for (size_t k = 0; k < live.size();) {
    const Index g = live[k].group;
    least.clear();
    for (Index item = -1; k < live.size() && live[k].group == g; ++k) {
      if (live[k].item == item) continue;
      item = live[k].item;
      least.push_back(live[k].score);
    }
    if (static_cast<Index>(least.size()) < r.quota) continue;
    std::sort(least.begin(), least.end());
    const double score = std::accumulate(least.begin(), least.begin() + r.quota, 0.0);
    const Index c = find(g);
    if (best[c] < 0 || score < best_score[c] || (score == best_score[c] && groups[g] < groups[best[c]])) {
      best[c] = g;
      best_score[c] = score;
    }
  }
  std::vector<char> kept(groups.size(), 0);
  std::vector<std::pair<Index, double>> order;
  for (size_t c = 0; c < groups.size(); ++c) {
    if (size[c] == 0) continue;
    if (best[c] < 0) return "a place without a group of enough items";
    kept[best[c]] = 1;
    order.emplace_back(groups[best[c]], best_score[c]);
  }
  std::sort(order.begin(), order.end());
  for (const auto& [g, score] : order) r.kept.push_back(g), r.scores.push_back(score);
  for (const Choice& c : live) {
    if (!kept[c.group]) continue;
    r.covered += items[c.item].covered;
    items[c.item].covered = false;
  }
  if (r.covered < r.demand) return "kept groups with too few items";
  for (const Choice& c : live) (kept[c.group] ? r.plan.keep : r.plan.close).push_back(c.j);
  std::sort(r.plan.keep.begin(), r.plan.keep.end());
  std::sort(r.plan.close.begin(), r.plan.close.end());
  return nullptr;
}

struct Counts {
  std::atomic<long long> scans{0}, early{0}, recognised{0}, plans{0}, lost{0}, shorts{0}, attempts{0}, capped{0}, empty{0},
      found{0}, beaten{0}, refused{0}, accepted{0}, scan_work{0}, scan_ns{0}, nodes{0}, lp_work{0}, ns{0}, scratch_bytes{0};
};
Counts g_counts;

}  // namespace

int group_lns_mode() {
  static const int mode = [] {
    const char* v = std::getenv("MILP_GROUP_LNS");
    return v ? std::atoi(v) : 0;
  }();
  const int o = g_mode_override.load(std::memory_order_relaxed);
  return o >= 0 ? o : mode;
}

void set_group_lns_mode(int mode) { g_mode_override.store(mode, std::memory_order_relaxed); }

GroupLnsReport group_lns_scan(const MipProblem& p, const GroupLnsLimits& limits) {
  GroupLnsReport r;
  const Timer timer;
  r.reason = scan(p, limits, r);
  r.scan_seconds = timer.elapsed();
  return r;
}

const char* map_group_lns_plan(const Presolver& pre, GroupLnsPlan& plan) {
  if (plan.empty()) return nullptr;
  const char* fault = nullptr;
  const std::vector<Index>& map = pre.col_map();
  const MipProblem& q = pre.reduced();
  // Where each open choice went. A column of q can stand for a choice in another way (complemented, scaled, merged with
  // a parallel one): two points of the model, all choices at 0 and all at 1, show how its value follows the choice's.
  Index top = 0;
  for (const auto* part : {&plan.keep, &plan.close}) {
    for (const Index j : *part) top = std::max(top, j);
  }
  std::vector<Index> image(static_cast<size_t>(top) + 1, -1);
  for (size_t k = 0; k < map.size(); ++k) {
    if (map[k] <= top) image[map[k]] = static_cast<Index>(k);
  }
  std::vector<double> x(static_cast<size_t>(pre.stats().cols_before), 0.0);
  if (static_cast<Index>(x.size()) <= top) {
    plan.clear();
    return "the columns do not match";
  }
  const std::vector<double> at0 = pre.crush(x);
  for (const auto* part : {&plan.keep, &plan.close}) {
    for (const Index j : *part) x[j] = 1.0;
  }
  const std::vector<double> at1 = pre.crush(x);
  for (auto* part : {&plan.keep, &plan.close}) {
    for (Index& j : *part) {
      const Index k = image[j];
      if (k < 0) fault = "a choice is no column there";
      else if (!q.is_int[k] || q.col_lb[k] < 0.0 || q.col_ub[k] > 1.0) fault = "a choice is not binary there";
      else if (at0[k] != 0.0 || at1[k] != 1.0) fault = "a choice has another meaning there";
      j = k;
    }
  }
  if (fault) plan.clear();
  return fault;
}

Index group_lns_bounds(const MipProblem& p, const GroupLnsPlan& plan, std::vector<double>& lb, std::vector<double>& ub) {
  lb = p.col_lb;
  ub = p.col_ub;
  Index closed = 0;
  for (const Index j : plan.close) {
    if (lb[j] > 0.0) continue;
    ub[j] = 0.0;
    ++closed;
  }
  return closed;
}

GroupLnsCounts group_lns_counts() {
  const Counts& g = g_counts;
  GroupLnsCounts c;
  c.scans = g.scans, c.early = g.early, c.recognised = g.recognised, c.plans = g.plans;
  c.lost = g.lost, c.shorts = g.shorts;
  c.attempts = g.attempts, c.capped = g.capped, c.empty = g.empty, c.found = g.found;
  c.beaten = g.beaten, c.refused = g.refused, c.accepted = g.accepted;
  c.scan_work = g.scan_work, c.scan_ns = g.scan_ns;
  c.nodes = g.nodes, c.lp_work = g.lp_work, c.ns = g.ns;
  c.scratch_bytes = g.scratch_bytes;
  return c;
}

void count_group_lns_scan(const GroupLnsReport& r) {
  ++g_counts.scans;
  g_counts.early += r.early;
  g_counts.recognised += r.recognised;
  g_counts.plans += !r.plan.empty();
  g_counts.scan_work += r.scan_work;
  g_counts.scan_ns += static_cast<long long>(1e9 * r.scan_seconds);
  g_counts.scratch_bytes += r.scratch_bytes;
}

void count_group_lns_lost() { ++g_counts.lost; }
void count_group_lns_short() { ++g_counts.shorts; }

void count_group_lns_attempt(bool capped, bool found, long long nodes, long long lp_work, double seconds) {
  ++g_counts.attempts;
  g_counts.capped += capped;
  g_counts.found += found;
  g_counts.empty += !capped && !found;
  g_counts.nodes += nodes;
  g_counts.lp_work += lp_work;
  g_counts.ns += static_cast<long long>(1e9 * seconds);
}

void count_group_lns_point(GroupLnsPoint what) {
  ++(what == GroupLnsPoint::Beaten ? g_counts.beaten : what == GroupLnsPoint::Refused ? g_counts.refused : g_counts.accepted);
}

}  // namespace milp
