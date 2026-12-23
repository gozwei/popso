#include "milp/heuristics/stage_beam.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>

#include "milp/core/timer.hpp"

namespace milp {

namespace {

std::atomic<int> g_mode_override{-1};

constexpr double kMaxInt = 1099511627776.0;  // 2^40, as in integer_point_holds
constexpr long long kPollSteps = 4096;       // steps between two looks at the solve's limits

bool is_integer(double v) { return std::abs(v) <= kMaxInt && v == std::floor(v); }

// The recognised model. A state is a word, bit i the component i.
struct Transitions {
  Index n = 0, stages = 0;
  std::vector<Index> state;              // (stages + 1) x n: the column of x[t,i]
  std::vector<Index> first;              // the actions of stage t: first[t] .. first[t+1] - 1
  std::vector<Index> column;             // per action: its column, ascending in each stage
  std::vector<std::uint64_t> take, put;  // per action: the components it turns from 1 to 0, from 0 to 1
  std::uint64_t start = 0;
};

struct Sizes {
  Index n = 0, stages = 0, actions = 0, side_rows = 0;
};

// The first pass: sizes, then the columns, the rows' sides and the entries, up to the first that does not fit. No memory.
const char* first_pass(const MipProblem& p, const StageBeamLimits& lim, Sizes& s, long long& work) {
  if (!p.implications.empty() || p.nonlinear() || p.quadratic()) return "more than linear rows";
  if (p.display_sense < 0.0) return "a maximization";
  if (p.offset != 0.0) return "an objective offset";
  const Index n = p.num_cols(), m = p.num_rows();
  if (n < lim.min_components * lim.min_layers || n > lim.max_cols || m > lim.max_rows || p.A.nnz() > lim.max_nnz) {
    return "the size";
  }
  for (Index j = 0; j < n; ++j) {
    ++work;
    if (!p.is_int[j] || p.col_lb[j] != 0.0 || p.col_ub[j] != 1.0) return "a column that is not binary";
    if (p.cost[j] == 0.0) continue;
    if (p.cost[j] != 1.0) return "a cost";
    if (++s.n > lim.max_components) return "the number of columns with a cost";
  }
  if (s.n < lim.min_components) return "the number of columns with a cost";
  Index zeros = 0, ones = 0;  // equations
  for (Index i = 0; i < m; ++i) {
    ++work;
    const double lb = p.row_lb[i], ub = p.row_ub[i];
    if (lb == ub) {
      if (lb == 0.0) ++zeros;
      else if (lb == 1.0) ++ones;
      else return "an equation's side";
    } else if ((lb != -kInf && !is_integer(lb)) || (ub != kInf && !is_integer(ub))) {
      return "a side row's side";
    } else {
      ++s.side_rows;
    }
  }
  // n given states, n transitions and one choice of an action per stage: n + (n + 1) stages equations, of which the
  // choices and the states given as 1 have the side 1.
  const Index rest = zeros + ones - s.n;
  if (rest <= 0 || rest % (s.n + 1) != 0) return "the number of equations";
  s.stages = rest / (s.n + 1);
  if (s.stages + 1 < lim.min_layers || s.stages + 1 > lim.max_layers) return "the number of layers";
  if (ones < s.stages || ones > s.stages + s.n) return "the number of equations of side 1";
  s.actions = n - s.n * (s.stages + 1);
  if (s.actions < lim.min_actions * s.stages || s.actions > lim.max_actions * s.stages) return "the number of actions";
  for (Index j = 0; j < n; ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      ++work;
      const double a = p.A.value[k];
      const Index i = p.A.index[k];
      if (p.row_lb[i] != p.row_ub[i]) {
        if (!is_integer(a)) return "a side row's coefficient";
      } else if (a != 1.0 && (a != -1.0 || p.row_lb[i] != 0.0)) {
        return "an equation's coefficient";
      }
    }
  }
  return nullptr;
}

const char* recognise(const MipProblem& p, const StageBeamLimits& lim, Transitions& M, StageBeamReport& r) {
  Sizes size;
  if (const char* why = first_pass(p, lim, size, r.scan_work)) {
    r.early = true;
    return why;
  }
  const Index cols = p.num_cols(), m = p.num_rows(), n = size.n, stages = size.stages;
  r.side_rows = size.side_rows;
  r.scan_work += 2 * static_cast<long long>(m) + 3 * static_cast<long long>(cols) + 3 * static_cast<long long>(p.A.nnz());
  struct Row {
    Index entries = 0;
    Index group = -1;           // a transition's: the choice row of its actions
    Index from = -1, to = -1;   // its states: the one with -1 and the one with +1
    Index component = -1;
  };
  struct Col {
    Index given = -1;           // the equation that gives this state
    Index group = -1;           // an action's: its choice row
    Index out = -1, in = -1;    // a state's transitions: with -1 (out of it) and with +1 (into it)
  };
  r.scratch_bytes = static_cast<long long>(m) * static_cast<long long>(sizeof(Row)) +
                    static_cast<long long>(cols) * static_cast<long long>(sizeof(Col)) +
                    static_cast<long long>(n) * (stages + 1) * static_cast<long long>(sizeof(Index)) +
                    size.actions * static_cast<long long>(sizeof(Index) + 2 * sizeof(std::uint64_t));
  std::vector<Row> row(static_cast<size_t>(m));
  std::vector<Col> col(static_cast<size_t>(cols));
  for (const Index i : p.A.index) ++row[i].entries;
  Index given = 0, choices = 0, transitions = 0;
  for (Index i = 0; i < m; ++i) {
    if (p.row_lb[i] != p.row_ub[i]) continue;
    if (row[i].entries == 0) return "an empty equation";
    if (row[i].entries == 1) ++given;
    else ++(p.row_lb[i] == 1.0 ? choices : transitions);
  }
  if (given != n || choices != stages || transitions != n * stages) return "the kinds of the equations";

  // The columns by their equations.
  for (Index j = 0; j < cols; ++j) {
    Col& c = col[j];
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const Index i = p.A.index[k];
      if (p.row_lb[i] != p.row_ub[i]) continue;
      if (row[i].entries == 1) {
        if (c.given >= 0) return "a state given twice";
        if (p.A.value[k] != 1.0) return "an equation's coefficient";
        c.given = i;
      } else if (p.row_lb[i] == 1.0) {
        if (c.group >= 0) return "an action in two choices";
        c.group = i;
      }
    }
    if (c.group >= 0 && (c.given >= 0 || p.cost[j] != 0.0)) return "an action that is given or has a cost";
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const Index i = p.A.index[k];
      if (p.row_lb[i] != p.row_ub[i] || p.row_lb[i] == 1.0 || row[i].entries == 1) continue;
      Row& t = row[i];
      if (c.group >= 0) {
        if (t.group >= 0 && t.group != c.group) return "a transition with actions of two choices";
        t.group = c.group;
      } else if (p.A.value[k] < 0.0) {
        if (c.out >= 0 || t.from >= 0) return "a transition from two states, or two from one";
        c.out = i, t.from = j;
      } else {
        if (c.in >= 0 || t.to >= 0) return "a transition to two states, or two to one";
        c.in = i, t.to = j;
      }
    }
    if (c.group < 0 && (c.given >= 0) == (c.in >= 0)) return "a state that is not either given or made";
  }

  // The layers, from the given states on. Every state is given or made by one transition, and goes into one at most: no
  // state comes twice. With n stages transitions in all, none is left over.
  M.n = n, M.stages = stages;
  M.state.reserve(static_cast<size_t>(n) * static_cast<size_t>(stages + 1));
  for (Index j = 0; j < cols; ++j) {
    if (col[j].given < 0) continue;
    if (p.row_lb[col[j].given] == 1.0) M.start |= std::uint64_t{1} << M.state.size();
    M.state.push_back(j);
  }
  std::vector<Index> stage_of(static_cast<size_t>(m), -1);  // per choice row
  for (Index t = 0; t < stages; ++t) {
    Index group = -1;
    for (Index i = 0; i < n; ++i) {
      const Index k = col[M.state[static_cast<size_t>(t) * n + i]].out;
      if (k < 0) return "a chain of states that ends early";
      if (row[k].to < 0) return "a transition without a next state";
      if (row[k].group >= 0) {
        if (group >= 0 && row[k].group != group) return "a stage with two choices";
        group = row[k].group;
      }
      row[k].component = i;
      M.state.push_back(row[k].to);
    }
    if (group < 0) return "a stage without an action";
    if (stage_of[group] >= 0) return "a choice for two stages";
    stage_of[group] = t;
  }
  for (Index i = 0; i < n; ++i) {
    const Index j = M.state[static_cast<size_t>(stages) * n + i];
    if (p.cost[j] != 1.0 || col[j].out >= 0) return "a last state without a cost";
  }

  // The actions of each stage, in the order of their columns.
  M.first.assign(static_cast<size_t>(stages) + 1, 0);
  for (Index j = 0; j < cols; ++j) {
    if (col[j].group >= 0) ++M.first[stage_of[col[j].group] + 1];
  }
  for (Index t = 0; t < stages; ++t) {
    if (M.first[t + 1] < lim.min_actions || M.first[t + 1] > lim.max_actions) return "the number of actions";
    r.max_actions = std::max(r.max_actions, M.first[t + 1]);
    M.first[t + 1] += M.first[t];
  }
  M.column.resize(static_cast<size_t>(M.first[stages]));
  M.take.assign(M.column.size(), 0), M.put.assign(M.column.size(), 0);
  std::vector<Index> at(M.first.begin(), M.first.end() - 1);
  std::vector<int> change(static_cast<size_t>(stages), 0);
  for (Index j = 0; j < cols; ++j) {
    if (col[j].group < 0) continue;
    const Index t = stage_of[col[j].group], a = at[t]++;
    M.column[a] = j;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const Index i = p.A.index[k];
      if (row[i].component < 0) continue;
      (p.A.value[k] > 0.0 ? M.take : M.put)[a] |= std::uint64_t{1} << row[i].component;
    }
    const int d = std::popcount(M.put[a]) - std::popcount(M.take[a]);
    if (a == M.first[t]) change[t] = d;
    else if (d != change[t]) return "a stage whose actions change the sum differently";
  }
  return nullptr;
}

// Elementary steps done, with a look at the solve's limits every kPollSteps.
struct Steps {
  const StageBeamLimits& lim;
  long long before = 0;  // the scan's
  long long done = 0, next_poll = 0;
  bool stopped = false;
  bool step(long long k) {  // true: give up
    done += k;
    if (done >= next_poll && !stopped) {
      next_poll = done + kPollSteps;
      stopped = lim.stop && lim.stop(before + done);
    }
    return stopped;
  }
};

// The states seen in one layer. Only asked whether it has a state: the order of the states is that of their insertion
// into the layer's list, whatever this table does.
class Seen {
 public:
  explicit Seen(size_t most) : slot_(std::bit_ceil(2 * most)), shift_(64 - std::countr_zero(slot_.size())) {}
  void clear() { ++stamp_; }
  bool insert(std::uint64_t s) {
    for (size_t k = static_cast<size_t>((s * 0x9E3779B97F4A7C15ull) >> shift_);; k = (k + 1) & (slot_.size() - 1)) {
      Slot& e = slot_[k];
      if (e.stamp != stamp_) {
        e = {s, stamp_};
        return true;
      }
      if (e.state == s) return false;
    }
  }
  long long bytes() const { return static_cast<long long>(slot_.size() * sizeof(Slot)); }

 private:
  struct Slot {
    std::uint64_t state = 0;
    std::uint32_t stamp = 0;
  };
  std::vector<Slot> slot_;
  int shift_;
  std::uint32_t stamp_ = 1;
};

struct Node {
  std::uint64_t state;
  Index parent;  // in the layer before: its place among the states kept
  Index action;
};

// The last column of the action's stage that is equal to its own in every row. Presolve keeps the last of equal columns
// and fixes the others at 0: a point with another one would be lost there.
Index last_twin(const MipProblem& p, const Transitions& M, Index stage, Index a) {
  const Index j = M.column[a], len = p.A.end(j) - p.A.begin(j);
  for (Index b = M.first[stage + 1] - 1; b > a; --b) {
    if (M.take[b] != M.take[a] || M.put[b] != M.put[a]) continue;
    const Index k = M.column[b];
    if (p.A.end(k) - p.A.begin(k) == len &&
        std::equal(p.A.index.begin() + p.A.begin(j), p.A.index.begin() + p.A.end(j), p.A.index.begin() + p.A.begin(k)) &&
        std::equal(p.A.value.begin() + p.A.begin(j), p.A.value.begin() + p.A.end(j), p.A.value.begin() + p.A.begin(k))) {
      return b;
    }
  }
  return a;
}

// The search. Null with a point in r.x, else why there is none.
const char* search(const MipProblem& p, const StageBeamLimits& lim, const Transitions& M, StageBeamReport& r, Steps& steps) {
  const size_t width = static_cast<size_t>(std::max(1, lim.width));
  std::vector<Node> kept{{M.start, -1, -1}};  // the states of all the layers
  std::vector<Node> next;
  std::vector<std::pair<int, Index>> rank;  // actions left, place in `next`
  Seen seen(static_cast<size_t>(std::min<long long>(static_cast<long long>(width) * r.max_actions, lim.max_tests)));
  size_t begin = 0;  // the layer being expanded: kept[begin ..]
  const long long tables = r.scratch_bytes + seen.bytes();
  auto legal = [&](std::uint64_t s, Index a) { return (s & M.take[a]) == M.take[a] && (s & M.put[a]) == 0; };
  // Room for k more pairs under max_tests.
  auto allowed = [&](long long k) {
    if (r.tests + k > lim.max_tests) r.exhausted = true;
    else r.tests += k;
    return !r.exhausted;
  };
  constexpr const char* kPairs = "the limit of state-action pairs";
  constexpr const char* kStopped = "a limit of the solve";
  for (Index t = 0; t < M.stages; ++t) {
    next.clear();
    seen.clear();
    const size_t end = kept.size();
    for (size_t q = begin; q < end; ++q) {
      const long long pairs = M.first[t + 1] - M.first[t];
      if (!allowed(pairs)) return kPairs;
      const std::uint64_t s = kept[q].state;
      ++r.expanded;
      for (Index a = M.first[t]; a < M.first[t + 1]; ++a) {
        if (!legal(s, a)) continue;
        ++r.legal;
        const std::uint64_t to = s ^ M.take[a] ^ M.put[a];
        if (seen.insert(to)) next.push_back({to, static_cast<Index>(q), a});
      }
      if (steps.step(pairs)) return kStopped;
    }
    if (next.empty()) return "no state left in the beam";
    r.depth = t + 1;
    r.unique += static_cast<long long>(next.size());
    // Too many: those with the most actions allowed in the next stage, the first found among equals. The last layer is
    // not cut: its states are complete sequences.
    const bool narrow = t + 1 < M.stages && next.size() > width;
    if (narrow) {
      ++r.narrowed;
      r.dropped += static_cast<long long>(next.size() - width);
      rank.clear();
      if (lim.rank) {
        const long long pairs = M.first[t + 2] - M.first[t + 1];
        for (size_t k = 0; k < next.size(); ++k) {
          if (!allowed(pairs)) return kPairs;
          int left = 0;
          for (Index a = M.first[t + 1]; a < M.first[t + 2]; ++a) left += legal(next[k].state, a);
          rank.emplace_back(left, static_cast<Index>(k));
          if (steps.step(pairs)) return kStopped;
        }
        std::partial_sort(rank.begin(), rank.begin() + static_cast<std::ptrdiff_t>(width), rank.end(),
                          [](const auto& x, const auto& y) { return x.first != y.first ? x.first > y.first : x.second < y.second; });
        if (steps.step(static_cast<long long>(next.size()))) return kStopped;
      }
      for (size_t k = 0; k < width; ++k) kept.push_back(next[lim.rank ? static_cast<size_t>(rank[k].second) : k]);
    } else {
      kept.insert(kept.end(), next.begin(), next.end());
    }
    begin = end;
    r.scratch_bytes = std::max(r.scratch_bytes,
                               tables + static_cast<long long>((kept.capacity() + next.capacity()) * sizeof(Node) +
                                                               rank.capacity() * sizeof(rank[0])));
  }
  next = {}, rank = {};
  // The complete sequences, one per last state, in the order found. All have the same objective: the first that holds
  // the model is the point. The beam has kept one sequence per state, so those refused here say nothing about others.
  r.finals = static_cast<long long>(kept.size() - begin);
  r.scratch_bytes += 8 * (static_cast<long long>(p.num_cols()) + p.num_rows());
  long long checks = 0;
  std::vector<double> x;
  std::vector<Index> path(static_cast<size_t>(M.stages));
  for (size_t q = begin; q < kept.size(); ++q) {
    x.assign(static_cast<size_t>(p.num_cols()), 0.0);
    long long entries = 0;
    auto set = [&](Index j) {
      x[j] = 1.0;
      entries += p.A.end(j) - p.A.begin(j);
    };
    Index k = static_cast<Index>(q);
    for (Index t = M.stages; t >= 0; --t) {
      for (Index i = 0; i < M.n; ++i) {
        if (kept[k].state >> i & 1) set(M.state[static_cast<size_t>(t) * M.n + i]);
      }
      if (t == 0) break;
      path[t - 1] = M.column[last_twin(p, M, t - 1, kept[k].action)];
      set(path[t - 1]);
      k = kept[k].parent;
    }
    const long long cost = p.num_cols() + static_cast<long long>(p.num_rows()) + entries;
    if (checks + cost > lim.max_check_work) {
      r.exhausted = true;
      return "the limit of the checks";
    }
    checks += cost;
    if (stage_beam_hooks().constructed) stage_beam_hooks().constructed(x);
    ++r.tried;
    long long obj = 0;
    const bool holds = integer_point_holds(p, x, &obj) && obj == std::popcount(kept[q].state);
    if (steps.step(cost)) return kStopped;
    if (!holds) {
      ++r.misses;
      continue;
    }
    r.x = std::move(x);
    r.path = std::move(path);
    r.objective = static_cast<double>(obj);
    return nullptr;
  }
  return "no sequence kept holds the side rows";
}

// Process-wide counts.
struct AtomicCounts {
  std::atomic<long long> scans{0}, early{0}, recognised{0}, exhausted{0}, expanded{0}, unique{0}, dropped{0}, tests{0},
      finals{0}, misses{0}, points{0}, lost{0}, refused{0}, accepted{0}, scan_work{0}, work{0}, scan_ns{0}, ns{0},
      scratch{0};
};
AtomicCounts g_counts;

}  // namespace

int stage_beam_mode() {
  static const int mode = [] {
    const char* v = std::getenv("MILP_STAGE_BEAM");
    return !v || !*v ? 1 : std::atoi(v);
  }();
  const int o = g_mode_override.load(std::memory_order_relaxed);
  return o >= 0 ? o : mode;
}

void set_stage_beam_mode(int mode) { g_mode_override.store(mode, std::memory_order_relaxed); }

StageBeamHooks& stage_beam_hooks() {
  static StageBeamHooks hooks;
  return hooks;
}

StageBeamReport stage_beam(const MipProblem& p, const StageBeamLimits& limits) {
  Timer timer;
  StageBeamReport r;
  Transitions M;
  r.reason = recognise(p, limits, M, r);
  r.scan_seconds = timer.elapsed();
  if (r.reason) return r;
  r.recognised = true;
  r.components = M.n, r.layers = M.stages + 1, r.actions = static_cast<Index>(M.column.size());
  Steps steps{limits, r.scan_work};
  r.reason = search(p, limits, M, r, steps);
  r.work = steps.done;
  r.seconds = timer.elapsed() - r.scan_seconds;
  return r;
}

StageBeamCounts stage_beam_counts() {
  const AtomicCounts& g = g_counts;
  StageBeamCounts c;
  c.scans = g.scans, c.early = g.early, c.recognised = g.recognised, c.exhausted = g.exhausted;
  c.expanded = g.expanded, c.unique = g.unique, c.dropped = g.dropped, c.tests = g.tests;
  c.finals = g.finals, c.misses = g.misses, c.points = g.points;
  c.lost = g.lost, c.refused = g.refused, c.accepted = g.accepted;
  c.scan_work = g.scan_work, c.work = g.work, c.scan_ns = g.scan_ns, c.ns = g.ns, c.scratch_bytes = g.scratch;
  return c;
}

void count_stage_beam(const StageBeamReport& r) {
  AtomicCounts& g = g_counts;
  ++g.scans;
  g.early += r.early;
  g.recognised += r.recognised;
  g.exhausted += r.exhausted;
  g.expanded += r.expanded;
  g.unique += r.unique;
  g.dropped += r.dropped;
  g.tests += r.tests;
  g.finals += r.finals;
  g.misses += r.misses;
  g.points += !r.x.empty();
  g.scan_work += r.scan_work;
  g.work += r.work;
  g.scan_ns += static_cast<long long>(1e9 * r.scan_seconds);
  g.ns += static_cast<long long>(1e9 * r.seconds);
  g.scratch += r.scratch_bytes;
}

void count_stage_beam_candidate(CandidateOutcome o) {
  ++(o == CandidateOutcome::Lost ? g_counts.lost : o == CandidateOutcome::Refused ? g_counts.refused : g_counts.accepted);
}

const CandidateOrigin kStageBeamOrigin{"Stage beam", "stage beam", count_stage_beam_candidate};

}  // namespace milp
