#include "milp/solver/fleet_agg.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <map>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>

#include "milp/core/directed_sum.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/work.hpp"
#include "milp/solver/answer_check.hpp"
#include "milp/solver/recogniser_log.hpp"

namespace milp {

namespace {

std::atomic<long long> g_looked{0}, g_recognized{0}, g_proven{0}, g_open{0}, g_no_point{0}, g_stopped{0};

constexpr Index kMinArcs = 6;           // the arcs of a vehicle over a depot and two customers
constexpr int kLabelRounds = 40;        // rounds of refinement at a time
constexpr int kTieBreaks = 50;          // columns told apart by choice, where labels alone do not
constexpr int kLooks = 60;              // at rows, columns and entries, for each entry of the model: the whole read's
constexpr double kMinSaved = 0.1;       // the part of the model's columns that adding up has to take away
constexpr size_t kMaxThresholds = 400;  // rows of one time over one node
constexpr int kNone = -1, kSeveral = -2;
constexpr double kTolerance = 1.1e-6;   // what a row or a bound may be missed by in a point that holds the model, and a little
constexpr double kMinEntry = 1e-5;      // a row with smaller entries on integer columns may be missed by whole units of them
constexpr double kLargest = 1e9;        // entries, sides and bounds from here on, and a row's entries this far apart: declined

// The attempt's budget, for the relaxation and the split together: a share of what the limits leave, up to these. A deterministic
// solve counts work. Where it has a time limit only, a share of that would not repeat (it may be what the clock left of another
// one): the budget is a fixed one then, 30 s of one thread, more or less, a quarter of 120 s. The split is a small model (1 ms to
// 0.1 s on the fleets seen); a part of the budget is kept for it.
constexpr double kShare = 0.25;
constexpr double kMostTime = 60.0;  // seconds
constexpr double kMostWork = 5e10;  // neos-2746589-doon takes 3e9 to 4.4e10 and more on two threads, by the seed
constexpr double kMostWorkTimed = 1.5e10;
constexpr double kSplitPart = 0.1;

uint64_t mix(uint64_t a, uint64_t b) {
  uint64_t h = a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2));
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebULL;
  return h ^ (h >> 31);
}
uint64_t bits(double v) { return std::bit_cast<uint64_t>(v == 0.0 ? 0.0 : v); }

struct Sets {  // disjoint sets
  std::vector<Index> up;
  explicit Sets(size_t n) : up(n) { std::iota(up.begin(), up.end(), 0); }
  Index root(Index i) {
    while (up[i] != i) i = up[i] = up[up[i]];
    return i;
  }
  void join(Index a, Index b) {
    a = root(a), b = root(b);
    if (a != b) up[std::max(a, b)] = std::min(a, b);  // the root is the smallest member
  }
};

std::vector<double> read_point(const char* file) {
  std::vector<double> x;
  if (std::FILE* fp = std::fopen(file, "r")) {
    double v;
    while (std::fscanf(fp, "%lf", &v) == 1) x.push_back(v);
    std::fclose(fp);
  }
  return x;
}

// Finds the vehicles and their groups, then writes the relaxation's columns and rows.
class Reader {
 public:
  Reader(const Model& model, FleetAggregate* out, int broken, const std::function<bool()>& stop)
      : m_(model), out_(*out), broken_(broken), stop_(stop) {}
  const char* read();  // "": there is a fleet
  long long seen = 0;

 private:
  struct Entry {
    Index key;  // a position, or the number of positions plus a column of the model
    double value;
    bool operator==(const Entry&) const = default;
  };
  struct Side {  // of a node: its number and 0 or 1
    int node = -1, side = 0;
    bool operator==(const Side&) const = default;
  };
  struct Guard {  // a time grows along the arc
    Index arc, low, high;  // positions of the arc and of the two times
  };
  struct Allowed {  // the most or the least of a time that an arc allows
    Index arc;
    double value, outer;  // rounded to the nearest; and with the row's tolerance, on the safe side of the exact one
  };
  enum class Made { Certified, Implied, Unsure };

  bool used_up() const { return seen > limit_; }
  bool halted() { return stopped_ = stopped_ || (stop_ && stop_()); }

  const char* find_blocks();
  void find_ties();
  void count_vehicles();  // single_: which vehicle each row belongs to; loose_
  void refine();
  const char* find_groups();
  std::vector<int> group_of_labels();
  bool equal_vehicles(const std::vector<std::vector<Index>>& col);
  void rename(const std::vector<std::vector<Index>>& col, std::vector<std::vector<Entry>>* rows, int k);
  void describe(FleetGroup& g);
  double zero_without_arcs(Index j) const;
  bool find_places(FleetGroup& g, std::vector<std::vector<Index>>* unit);
  void place_times(FleetGroup& g, const std::vector<Index>& rows);

  void write();
  void vehicle_row(size_t gi, Index r);
  void measure_rows();
  double room(Index r) const;
  // A column's bounds, an integer column's moved out to an integer that the tolerance allows (3.9999995 allows 4).
  double low(Index j) const { return -outer(j, -m_.col_lb[j]); }
  double high(Index j) const { return outer(j, m_.col_ub[j]); }
  double outer(Index j, double bound) const {
    if (!is_integral_type(m_.col_type[j]) || !is_finite(bound)) return bound;
    const double next = std::ceil(bound);
    return next - bound <= kTolerance ? next : bound;
  }
  Made conditional(const DirectedSum& most, const DirectedSum& then, double room, double* entry, double* side) const;
  void sum_row(FleetGroup& g, Index r);
  void time_row(size_t gi, Index r, double s);
  void thresholds(FleetGroup& g);
  void loads(size_t gi);
  bool touches(const FleetGroup& g, Index p, int place) const;
  bool touches_once(const FleetGroup& g, Index p) const;
  Index shared(FleetGroup& g, Index p);
  Index add_col(const std::string& name, double cost, double lb, double ub, VarType type);
  // An optional row: one that makes the relaxation stronger. false: it holds too many entries by now.
  bool add_row(const std::vector<std::pair<Index, double>>& row, double lb, double ub, bool optional);

  const Model& m_;
  FleetAggregate& out_;
  const int broken_;
  const std::function<bool()>& stop_;  // whether the solve is over (a limit, an interrupt)
  bool stopped_ = false;
  long long limit_ = 0;           // of `seen`: past it the comparison ends without a fleet, and the optional rows are left out
  SparseMatrix at_;               // the rows
  std::vector<char> flow_;        // [row]: an equation with side 0, entries of one size and both signs, integer columns
  std::vector<int> vehicle_;      // [column]: or kNone
  std::vector<char> block_;       // [column]: joined by the equations
  int vehicles_ = 0;
  std::vector<int> single_;       // [row]: the one vehicle with columns in it, kNone or kSeveral
  std::vector<Index> loose_;      // [row of one vehicle]: its columns that are not that vehicle's arcs
  std::vector<char> signs_;       // [row]: 0: not looked at yet; 1, 2, 3: entries of these signs on columns >= 0; 4: neither
  std::vector<double> miss_;      // [row]: what a point that holds the model may miss a side by with its columns in their bounds
  std::vector<uint64_t> label_;   // [column]
  std::vector<Index> pos_;        // [column]: position in its vehicle
  std::vector<int> group_, rank_;  // [vehicle]: the group, or kNone; which one in it
  std::vector<std::vector<Index>> first_rows_;  // [group]: the rows of its first vehicle

  // While writing.
  std::vector<std::vector<Side>> inc_;                      // [position]: the sides of nodes that it is on (one group's)
  std::vector<std::vector<Allowed>> at_most_, at_least_;     // [time] (one group's)
  std::vector<double> scale_;                               // [time]: the largest entry of an arc over the time's
  std::vector<double> spill_;                               // [time]: what the other vehicles may add to a sum that is its S
  std::vector<Guard> guard_;
  std::vector<Index> major_, minor_;
  std::vector<double> value_;
  long long optional_ = 0;
};

// The equations with side 0 and the sets of columns that they join. Blocks that no other one looks like are not kept.
const char* Reader::find_blocks() {
  const Index n = m_.num_cols(), rows = m_.num_rows();
  flow_.assign(static_cast<size_t>(rows), 0);
  Index zero = 0;
  for (Index r = 0; r < rows; ++r) {
    if (m_.row_lb[r] == 0.0 && m_.row_ub[r] == 0.0) flow_[r] = 1, ++zero;
  }
  seen += rows;
  if (zero < 4) return "no nodes (equations with side 0)";
  std::vector<double> size(static_cast<size_t>(rows), 0.0);
  std::vector<char> signs(static_cast<size_t>(rows), 0);
  for (Index j = 0; j < n; ++j) {
    const bool counts = is_integral_type(m_.col_type[j]) && m_.col_lb[j] == 0.0 && m_.col_ub[j] > 0.0;
    for (Index k = m_.A.begin(j); k < m_.A.end(j); ++k) {
      const Index r = m_.A.index[k];
      const double v = m_.A.value[k];
      if (!flow_[r] || v == 0.0) continue;
      if (!counts || std::abs(v) < kMinEntry || (size[r] != 0.0 && size[r] != std::abs(v))) {
        flow_[r] = 0;
      } else {
        size[r] = std::abs(v);
        signs[r] |= v > 0.0 ? 1 : 2;
      }
    }
  }
  seen += n + m_.num_nonzeros();
  Index nodes = 0;
  for (Index r = 0; r < rows; ++r) nodes += flow_[r] = flow_[r] && signs[r] == 3;
  if (nodes < 4) return "no nodes (equations with side 0, entries of one size and integer columns)";

  Sets sets(static_cast<size_t>(n));
  std::vector<Index> first(static_cast<size_t>(rows), kNone), entries(static_cast<size_t>(n), 0);
  for (Index j = 0; j < n; ++j) {
    for (Index k = m_.A.begin(j); k < m_.A.end(j); ++k) {
      const Index r = m_.A.index[k];
      if (!flow_[r] || m_.A.value[k] == 0.0) continue;
      if (first[r] == kNone) first[r] = j;
      sets.join(first[r], j);
      ++entries[j];
    }
  }
  struct Block {
    Index size = 0, entries = 0;
    uint64_t costs = 0;
    auto operator<=>(const Block&) const = default;
  };
  std::vector<Block> block(static_cast<size_t>(n));  // at the root
  for (Index j = 0; j < n; ++j) {
    if (entries[j] == 0) continue;
    Block& b = block[sets.root(j)];
    ++b.size;
    b.entries += entries[j];
    if (broken_ != 1) b.costs += mix(1, bits(m_.obj[j]));
  }
  seen += 2 * static_cast<long long>(n) + m_.num_nonzeros();
  std::map<Block, int> alike;
  for (Index j = 0; j < n; ++j) {
    if (block[j].size >= kMinArcs) ++alike[block[j]];
  }
  double saved = 0.0;
  for (const auto& [b, count] : alike) saved += static_cast<double>(count - 1) * b.size;
  if (saved == 0.0) return "no two vehicles alike";
  if (saved < kMinSaved * n) return "vehicles that are alike are a small part of the model";
  block_.assign(static_cast<size_t>(n), 0);
  vehicle_.assign(static_cast<size_t>(n), kNone);
  std::vector<int> id(static_cast<size_t>(n), kNone);
  for (Index j = 0; j < n; ++j) {
    if (entries[j] == 0) continue;
    const Index root = sets.root(j);
    if (block[root].size < kMinArcs || alike[block[root]] < 2) continue;
    if (id[root] == kNone) id[root] = vehicles_++;
    vehicle_[j] = id[root];
    block_[j] = 1;
  }
  return "";
}

void Reader::count_vehicles() {
  single_.assign(static_cast<size_t>(m_.num_rows()), kNone);
  loose_.assign(static_cast<size_t>(m_.num_rows()), 0);
  for (Index r = 0; r < m_.num_rows(); ++r) {
    for (Index k = at_.begin(r); k < at_.end(r); ++k) {
      const int v = vehicle_[at_.index[k]];
      loose_[r] += v == kNone || !block_[at_.index[k]];
      if (v == kNone || v == single_[r]) continue;
      single_[r] = single_[r] == kNone ? v : kSeveral;
      if (single_[r] == kSeveral) break;
    }
  }
  seen += m_.num_nonzeros();
}

// The columns that share rows with one vehicle and with no other go to it; so do those that share short rows with such ones.
void Reader::find_ties() {
  count_vehicles();
  std::vector<int> of(static_cast<size_t>(m_.num_cols()), kNone);
  auto claim = [&](Index j, int v) { of[j] = of[j] == kNone || of[j] == v ? v : kSeveral; };
  for (Index r = 0; r < m_.num_rows(); ++r) {
    if (single_[r] < 0) continue;
    for (Index k = at_.begin(r); k < at_.end(r); ++k) {
      if (vehicle_[at_.index[k]] == kNone) claim(at_.index[k], single_[r]);
    }
  }
  bool more = true;
  for (int pass = 0; more && pass < 10; ++pass) {
    more = false;
    for (Index r = 0; r < m_.num_rows(); ++r) {
      if (single_[r] != kNone || at_.end(r) - at_.begin(r) > 8) continue;
      int v = kNone;
      bool open = false;
      for (Index k = at_.begin(r); k < at_.end(r) && v != kSeveral; ++k) {
        const int w = of[at_.index[k]];
        if (w == kNone) open = true;
        else if (w == kSeveral || (v != kNone && v != w)) v = kSeveral;
        else v = w;
      }
      seen += at_.end(r) - at_.begin(r);
      if (v < 0 || !open) continue;
      for (Index k = at_.begin(r); k < at_.end(r); ++k) claim(at_.index[k], v);
      more = true;
    }
  }
  for (Index j = 0; j < m_.num_cols(); ++j) {
    if (vehicle_[j] == kNone && of[j] >= 0) vehicle_[j] = of[j];
  }
  count_vehicles();
}

// Each column's label takes in those of its rows, a row's those of its columns. Two columns of equal vehicles that
// correspond keep equal labels; those of one vehicle come apart.
void Reader::refine() {
  std::vector<uint64_t> row(static_cast<size_t>(m_.num_rows())), sorted;
  size_t classes = 0;
  for (int round = 0; round < kLabelRounds; ++round) {
    for (Index r = 0; r < m_.num_rows(); ++r) {
      if (single_[r] < 0) continue;
      uint64_t h = 0;
      for (Index k = at_.begin(r); k < at_.end(r); ++k) h += mix(label_[at_.index[k]], bits(at_.value[k]));
      row[r] = mix(mix(h, bits(m_.row_lb[r])), bits(m_.row_ub[r]));
    }
    sorted.clear();
    for (Index j = 0; j < m_.num_cols(); ++j) {
      if (vehicle_[j] == kNone) continue;
      uint64_t h = 0;
      for (Index k = m_.A.begin(j); k < m_.A.end(j); ++k) {
        if (single_[m_.A.index[k]] >= 0) h += mix(row[m_.A.index[k]], bits(m_.A.value[k]));
      }
      sorted.push_back(label_[j] = mix(label_[j], h));
    }
    seen += 2LL * m_.num_nonzeros();
    std::sort(sorted.begin(), sorted.end());
    const size_t now = static_cast<size_t>(std::unique(sorted.begin(), sorted.end()) - sorted.begin());
    if (now == classes || used_up() || halted()) break;
    classes = now;
  }
}

// Vehicles with the same labels, two or more: the number of their group for each vehicle, or kNone.
std::vector<int> Reader::group_of_labels() {
  std::vector<std::pair<uint64_t, Index>> sum(static_cast<size_t>(vehicles_), {0, 0});
  for (Index j = 0; j < m_.num_cols(); ++j) {
    if (vehicle_[j] == kNone) continue;
    sum[static_cast<size_t>(vehicle_[j])].first += mix(3, label_[j]);
    ++sum[static_cast<size_t>(vehicle_[j])].second;
  }
  std::map<std::pair<uint64_t, Index>, std::vector<int>> same;
  for (int v = 0; v < vehicles_; ++v) {
    if (sum[static_cast<size_t>(v)].second > 0) same[sum[static_cast<size_t>(v)]].push_back(v);
  }
  std::vector<std::vector<int>> list;
  for (auto& [key, members] : same) {
    if (members.size() > 1) list.push_back(std::move(members));
  }
  std::sort(list.begin(), list.end());  // by their first vehicles, not by labels
  std::vector<int> group(static_cast<size_t>(vehicles_), kNone);
  for (size_t g = 0; g < list.size(); ++g) {
    for (int v : list[g]) group[static_cast<size_t>(v)] = static_cast<int>(g);
  }
  return group;
}

// The rows of vehicle k with its columns by position, sorted.
void Reader::rename(const std::vector<std::vector<Index>>& col, std::vector<std::vector<Entry>>* rows, int k) {
  const Index n = static_cast<Index>(col[0].size());
  std::vector<Index> own;
  for (Index j : col[static_cast<size_t>(k)]) {
    for (Index e = m_.A.begin(j); e < m_.A.end(j); ++e) {
      if (single_[m_.A.index[e]] >= 0) own.push_back(m_.A.index[e]);
    }
  }
  std::sort(own.begin(), own.end());
  own.erase(std::unique(own.begin(), own.end()), own.end());
  rows->clear();
  for (Index r : own) {
    std::vector<Entry> row;
    for (Index e = at_.begin(r); e < at_.end(r); ++e) {
      const Index j = at_.index[e];
      row.push_back({vehicle_[j] == kNone ? n + j : pos_[j], at_.value[e]});
    }
    std::sort(row.begin(), row.end(), [](const Entry& a, const Entry& b) { return a.key < b.key; });
    row.push_back({flow_[r] ? -3 : -1, m_.row_lb[r]});  // the sides, as two more entries
    row.push_back({-2, m_.row_ub[r]});
    seen += static_cast<long long>(row.size());
    rows->push_back(std::move(row));
  }
  std::sort(rows->begin(), rows->end(), [](const std::vector<Entry>& a, const std::vector<Entry>& b) {
    return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(), [](const Entry& x, const Entry& y) {
      return x.key != y.key ? x.key < y.key : x.value < y.value;
    });
  });
}

// Whether the exchange of any two of these vehicles, position by position, maps the model onto itself: compared exactly.
bool Reader::equal_vehicles(const std::vector<std::vector<Index>>& col) {
  const size_t n = col[0].size();
  for (const std::vector<Index>& c : col) {
    for (size_t p = 0; p < n; ++p) {
      const Index a = col[0][p], b = c[p];
      if (m_.obj[a] != m_.obj[b] || m_.col_lb[a] != m_.col_lb[b] || m_.col_ub[a] != m_.col_ub[b] ||
          m_.col_type[a] != m_.col_type[b] || block_[a] != block_[b]) {
        return false;
      }
      // Rows over several vehicles stay in place, so both have the same entries there (the columns' rows are sorted).
      Index i = m_.A.begin(a), k = m_.A.begin(b);
      while (true) {
        while (i < m_.A.end(a) && single_[m_.A.index[i]] >= 0) ++i;
        while (k < m_.A.end(b) && single_[m_.A.index[k]] >= 0) ++k;
        if (i == m_.A.end(a) || k == m_.A.end(b)) break;
        if (m_.A.index[i] != m_.A.index[k] || m_.A.value[i] != m_.A.value[k]) return false;
        ++i, ++k;
      }
      if (i != m_.A.end(a) || k != m_.A.end(b)) return false;
      seen += m_.A.end(b) - m_.A.begin(b);
    }
  }
  std::vector<std::vector<Entry>> first, other;
  rename(col, &first, 0);
  for (size_t k = 1; k < col.size(); ++k) {
    rename(col, &other, static_cast<int>(k));
    if (first != other) return false;
  }
  return true;
}

// Which positions are arcs, times and columns to add up.
void Reader::describe(FleetGroup& g) {
  const size_t n = g.col[0].size();
  g.summed.assign(n, 0), g.timed.assign(n, 0), g.arc.assign(n, 0);
  g.sum.assign(n, kNone), g.shared.assign(n, kNone), g.place.assign(n, kNone);
  const std::vector<Index>& col = g.col[0];
  for (size_t p = 0; p < n; ++p) {
    const Index j = col[p];
    g.arc[p] = block_[j];
    const bool binary = is_integral_type(m_.col_type[j]) && m_.col_lb[j] >= 0.0 && m_.col_ub[j] <= 1.0;
    g.timed[p] = !g.arc[p] && !binary;
    g.summed[p] = !g.timed[p] || m_.obj[j] != 0.0 || zero_without_arcs(j) > 0.0;
    for (Index e = m_.A.begin(j); e < m_.A.end(j) && !g.summed[p]; ++e) {
      g.summed[p] = single_[m_.A.index[e]] < 0;  // rows over several vehicles hold sums
    }
  }
  seen += m_.num_rows();
  // A time whose rows hold sums alone needs nothing else, unless its sum is the shared column (one vehicle's value).
  std::vector<char> mixed(n, 0);
  for (Index r = 0; r < m_.num_rows(); ++r) {
    if (single_[r] != vehicle_[col[0]]) continue;
    bool sums = true;
    for (Index k = at_.begin(r); k < at_.end(r); ++k) {
      if (vehicle_[at_.index[k]] != kNone) sums = sums && g.summed[pos_[at_.index[k]]];
    }
    for (Index k = at_.begin(r); k < at_.end(r) && !sums; ++k) {
      if (vehicle_[at_.index[k]] != kNone) mixed[pos_[at_.index[k]]] = 1;
    }
  }
  for (size_t p = 0; p < n; ++p) g.timed[p] = g.timed[p] && (mixed[p] || !g.summed[p] || zero_without_arcs(col[p]) > 0.0);
}

// Whether a row of its vehicle says that a column is 0 where that row's arcs are not used: the column's entry there, or 0.
double Reader::zero_without_arcs(Index j) const {
  if (block_[j] || m_.col_lb[j] != 0.0) return 0.0;
  double entry = 0.0;
  for (Index e = m_.A.begin(j); e < m_.A.end(j); ++e) {
    const Index r = m_.A.index[e];
    const double v = m_.A.value[e];
    if (single_[r] < 0 || loose_[r] != 1 || std::abs(v) < kMinEntry) continue;  // the one is j
    if ((v > 0.0 && m_.row_ub[r] == 0.0) || (v < 0.0 && m_.row_lb[r] == 0.0)) entry = std::max(entry, std::abs(v));
  }
  return entry;
}

bool Reader::touches(const FleetGroup& g, Index p, int place) const {
  for (const Side& s : inc_[p]) {
    if (g.node[static_cast<size_t>(s.node)].place == place) return true;
  }
  return false;
}

bool Reader::touches_once(const FleetGroup& g, Index p) const {
  for (const Side& s : inc_[p]) {
    if (g.place_of[static_cast<size_t>(g.node[static_cast<size_t>(s.node)].place)].once) return true;
  }
  return false;
}

// The nodes of a vehicle, the places they form, and which of those all vehicles together pass at most once. false: these are
// less than half of the nodes. unit[p]: the rows that allow one use of the arc in all, and at most one of their columns.
bool Reader::find_places(FleetGroup& g, std::vector<std::vector<Index>>* unit) {
  const std::vector<Index>& col = g.col[0];
  const int v = vehicle_[col[0]];
  g.node.clear(), g.place_of.clear();
  seen += m_.num_rows();
  for (Index r = 0; r < m_.num_rows(); ++r) {
    if (!flow_[r] || single_[r] != v) continue;
    FleetGroup::Node node;
    for (Index k = at_.begin(r); k < at_.end(r); ++k) {
      if (at_.value[k] != 0.0) node.side[at_.value[k] > 0.0 ? 0 : 1].push_back(pos_[at_.index[k]]);
    }
    g.node.push_back(std::move(node));
  }
  // Nodes with the same arc alone on a side are passed together.
  Sets sets(g.node.size());
  std::vector<int> alone(col.size(), kNone);
  for (size_t i = 0; i < g.node.size(); ++i) {
    for (const std::vector<Index>& side : g.node[i].side) {
      if (side.size() != 1) continue;
      int& other = alone[side[0]];
      if (other == kNone) other = static_cast<int>(i);
      else sets.join(static_cast<Index>(other), static_cast<Index>(i));
    }
  }
  std::vector<int> place(g.node.size(), kNone);
  for (size_t i = 0; i < g.node.size(); ++i) {
    const size_t root = static_cast<size_t>(sets.root(static_cast<Index>(i)));
    if (place[root] == kNone) place[root] = static_cast<int>(g.place_of.size()), g.place_of.emplace_back();
    g.node[i].place = place[root];
    g.place_of[static_cast<size_t>(place[root])].nodes.push_back(static_cast<int>(i));
  }

  unit->assign(col.size(), {});
  for (size_t p = 0; p < col.size(); ++p) {
    if (!g.arc[p]) continue;
    for (Index e = m_.A.begin(col[p]); e < m_.A.end(col[p]); ++e) {
      const Index r = m_.A.index[e];
      if (single_[r] != kSeveral) continue;
      const double s = m_.A.value[e] > 0.0 ? 1.0 : -1.0, side = s > 0.0 ? m_.row_ub[r] : -m_.row_lb[r];
      // Two uses miss the row by more than its tolerance may hide.
      if (!is_finite(side) || !(2.0 * s * m_.A.value[e] > side + 1e-5 * (1.0 + std::abs(side)) + miss_[r])) continue;
      if (signs_[r] == 0) {  // which entries the row has, on columns that are not negative: 1: positive ones, 2: negative ones
        signs_[r] = 3;
        for (Index k = at_.begin(r); k < at_.end(r) && signs_[r] != 4; ++k, ++seen) {
          signs_[r] &= m_.col_lb[at_.index[k]] < 0.0 ? 0 : at_.value[k] > 0.0 ? 1 : at_.value[k] < 0.0 ? 2 : 3;
          if (signs_[r] == 0) signs_[r] = 4;
        }
      }
      if (signs_[r] != 4 && (signs_[r] & (s > 0.0 ? 1 : 2))) (*unit)[p].push_back(r);
    }
  }
  size_t once = 0;
  for (const FleetGroup::Node& node : g.node) {
    bool is = false;
    for (const std::vector<Index>& side : node.side) {
      std::vector<Index> common = (*unit)[side[0]], both;
      for (size_t i = 1; i < side.size() && !common.empty(); ++i) {
        const std::vector<Index>& u = (*unit)[side[i]];
        both.clear();
        std::set_intersection(common.begin(), common.end(), u.begin(), u.end(), std::back_inserter(both));
        common.swap(both);
      }
      is = is || !common.empty();
    }
    once += is;
    if (is) g.place_of[static_cast<size_t>(node.place)].once = true;
  }
  return 2 * once >= g.node.size();
}

// The place of each time: the one that all arcs in its rows touch.
void Reader::place_times(FleetGroup& g, const std::vector<Index>& rows) {
  const size_t n = g.summed.size();
  auto intersect = [](std::vector<int>& a, const std::vector<int>& b) {
    std::vector<int> both;
    std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(both));
    a.swap(both);
  };
  auto times = [&](Index r, auto&& see) {
    for (Index k = at_.begin(r); k < at_.end(r); ++k) {
      if (vehicle_[at_.index[k]] != kNone && g.timed[pos_[at_.index[k]]]) see(static_cast<size_t>(pos_[at_.index[k]]));
    }
  };
  std::vector<char> arcs(n, 0);  // the time meets some
  std::vector<std::vector<int>> common(n);
  for (Index r : rows) {
    bool any = false;
    std::vector<int> all, own;  // the places that every arc of the row touches
    for (Index k = at_.begin(r); k < at_.end(r) && !(any && all.empty()); ++k) {
      const Index j = at_.index[k];
      if (!block_[j] || vehicle_[j] == kNone) continue;
      own.clear();
      for (const Side& s : inc_[pos_[j]]) own.push_back(g.node[static_cast<size_t>(s.node)].place);
      std::sort(own.begin(), own.end());
      own.erase(std::unique(own.begin(), own.end()), own.end());
      if (any) intersect(all, own);
      else all = own;
      any = true;
    }
    seen += at_.end(r) - at_.begin(r);
    if (!any) continue;
    times(r, [&](size_t p) {
      if (arcs[p]) intersect(common[p], all);
      else common[p] = all;
      arcs[p] = 1;
    });
  }
  for (size_t p = 0; p < n; ++p) {
    for (int i : common[p]) {
      const bool once = g.place_of[static_cast<size_t>(i)].once;
      if (g.place[p] == kNone || (once && !g.place_of[static_cast<size_t>(g.place[p])].once)) g.place[p] = i;
    }
  }
  // One that meets no arc in its rows (a delay beside a time) goes where the times that it meets are.
  std::vector<int> to(n, kNone);
  auto join = [](int a, int b) { return a == kNone || a == b ? b : b == kNone ? a : kSeveral; };
  for (Index r : rows) {
    int here = kNone;
    times(r, [&](size_t p) { here = join(here, g.place[p]); });
    times(r, [&](size_t p) { to[p] = join(to[p], here); });
  }
  for (size_t p = 0; p < n; ++p) {
    if (g.timed[p] && !arcs[p] && to[p] >= 0) g.place[p] = to[p];
  }
}

const char* Reader::find_groups() {
  const Index n = m_.num_cols();
  label_.assign(static_cast<size_t>(n), 0);
  pos_.assign(static_cast<size_t>(n), kNone);
  const char* why = "no two vehicles equal";
  const char* const over = "the looks at its entries are used up";
  while (true) {
    for (Index j = 0; j < n; ++j) {
      if (vehicle_[j] == kNone) {
        label_[j] = mix(7, static_cast<uint64_t>(j));
        continue;
      }
      uint64_t h = 0;
      for (Index e = m_.A.begin(j); e < m_.A.end(j); ++e) {
        if (single_[m_.A.index[e]] == kSeveral) h += mix(static_cast<uint64_t>(m_.A.index[e]), bits(m_.A.value[e]));
      }
      label_[j] = mix(mix(mix(h, bits(m_.col_lb[j])), bits(m_.col_ub[j])),
                      static_cast<uint64_t>(m_.col_type[j]) * 2 + static_cast<uint64_t>(block_[j]));
      if (broken_ != 1) label_[j] = mix(label_[j], bits(m_.obj[j]));
    }
    seen += m_.num_nonzeros();
    refine();
    if (halted()) return "the solve is at its end";
    if (used_up()) return over;
    std::vector<int> group = group_of_labels();
    std::vector<std::vector<Index>> cols(static_cast<size_t>(vehicles_));
    for (int turn = 0;; ++turn) {
      for (std::vector<Index>& c : cols) c.clear();
      for (Index j = 0; j < n; ++j) {
        if (vehicle_[j] != kNone && group[static_cast<size_t>(vehicle_[j])] != kNone) {
          cols[static_cast<size_t>(vehicle_[j])].push_back(j);
        }
      }
      // Columns of one vehicle with one label: one of them is told apart, the first in each vehicle of the group. A wrong
      // choice shows in the comparison.
      bool tied = false;
      for (std::vector<Index>& c : cols) {
        std::sort(c.begin(), c.end(),
                  [&](Index a, Index b) { return label_[a] != label_[b] ? label_[a] < label_[b] : a < b; });
        for (size_t p = 1; p < c.size(); ++p) {
          if (label_[c[p]] != label_[c[p - 1]]) continue;
          label_[c[p - 1]] = mix(label_[c[p - 1]], 5);
          tied = true;
          break;
        }
      }
      if (!tied) break;
      if (turn == kTieBreaks) return "columns of a vehicle that the model does not tell apart";
      refine();
      if (halted()) return "the solve is at its end";
      if (used_up()) return over;
      group = group_of_labels();
    }
    std::vector<std::vector<int>> members;
    for (int v = 0; v < vehicles_; ++v) {
      const int g = group[static_cast<size_t>(v)];
      if (g == kNone) continue;
      if (static_cast<size_t>(g) >= members.size()) members.resize(static_cast<size_t>(g) + 1);
      members[static_cast<size_t>(g)].push_back(v);
    }
    for (int v = 0; v < vehicles_; ++v) {
      if (group[static_cast<size_t>(v)] == kNone) continue;
      for (size_t p = 0; p < cols[static_cast<size_t>(v)].size(); ++p) {
        pos_[cols[static_cast<size_t>(v)][p]] = static_cast<Index>(p);
      }
    }
    // A vehicle without an equal one is part of the rest of the model, and its rows are then no vehicle's: look again.
    bool again = false;
    for (Index j = 0; j < n; ++j) {
      if (vehicle_[j] != kNone && group[static_cast<size_t>(vehicle_[j])] == kNone) vehicle_[j] = kNone, again = true;
    }
    if (members.empty()) return why;
    out_.group.clear();
    if (!again) {
      for (size_t i = 0; i < members.size(); ++i) {
        if (used_up()) return over;
        FleetGroup g;
        for (int v : members[i]) g.col.push_back(cols[static_cast<size_t>(v)]);
        const char* no = "";
        if (broken_ != 1 && !equal_vehicles(g.col)) {
          no = "no two vehicles equal";
        } else {
          describe(g);
          std::vector<std::vector<Index>> unit;
          if (!find_places(g, &unit)) no = "customers without a row that allows one visit";
        }
        if (*no) {
          why = no;
          for (const std::vector<Index>& c : g.col) {
            for (Index j : c) vehicle_[j] = kNone;
          }
          again = true;
          break;
        }
        out_.group.push_back(std::move(g));
      }
    }
    if (again) {
      count_vehicles();
      continue;
    }
    group_ = std::move(group);
    rank_.assign(static_cast<size_t>(vehicles_), 0);
    for (const std::vector<int>& list : members) {
      for (size_t k = 0; k < list.size(); ++k) rank_[static_cast<size_t>(list[k])] = static_cast<int>(k);
    }
    break;
  }
  double saved = 0.0;
  for (const FleetGroup& g : out_.group) saved += static_cast<double>(g.vehicles() - 1) * g.positions();
  return saved < kMinSaved * n ? "equal vehicles are a small part of the model" : "";
}

Index Reader::add_col(const std::string& name, double cost, double lb, double ub, VarType type) {
  Model& r = out_.model;
  r.col_names.push_back(name);
  r.obj.push_back(cost);
  r.col_lb.push_back(lb);
  r.col_ub.push_back(ub);
  r.col_type.push_back(type);
  return r.num_cols() - 1;
}

bool Reader::add_row(const std::vector<std::pair<Index, double>>& row, double lb, double ub, bool optional) {
  if (optional) {
    if (optional_ + static_cast<long long>(row.size()) > 3LL * m_.num_nonzeros()) return false;
    optional_ += static_cast<long long>(row.size());
  }
  Model& r = out_.model;
  for (const auto& [j, v] : row) {
    major_.push_back(j);
    minor_.push_back(r.num_rows());
    value_.push_back(v);
  }
  r.row_lb.push_back(lb);
  r.row_ub.push_back(ub);
  r.row_names.push_back("r" + std::to_string(r.row_names.size()));
  return true;
}

Index Reader::shared(FleetGroup& g, Index p) {
  if (g.shared[p] == kNone) {
    const Index j = g.col[0][p];
    g.shared[p] = add_col("S" + m_.col_names[j], 0.0, m_.col_lb[j], m_.col_ub[j], m_.col_type[j]);
    ++out_.shared;
  }
  return g.shared[p];
}

// What a point that holds the model may miss a side of each row by, once its continuous columns are moved into their bounds.
void Reader::measure_rows() {
  miss_.assign(static_cast<size_t>(m_.num_rows()), 1.0);
  for (Index j = 0; j < m_.num_cols(); ++j) {
    if (is_integral_type(m_.col_type[j])) continue;
    for (Index k = m_.A.begin(j); k < m_.A.end(j); ++k) miss_[m_.A.index[k]] += std::abs(m_.A.value[k]);
  }
  for (double& v : miss_) v *= kTolerance;
  seen += m_.num_nonzeros();
}

// miss_, or next to nothing where the row takes values far apart only: integer columns, and entries and sides of at most four
// decimals. What is left then is how far these numbers are from the decimals that they stand for.
double Reader::room(Index r) const {
  auto off = [](double v) {
    if (!is_finite(v) || v == std::round(v)) return 0.0;
    const double by = std::abs(std::fma(1e4, v, -std::round(1e4 * v)));
    return std::abs(v) <= 1e5 && by <= 1e-7 ? 1.001e-4 * by : kInf;
  };
  double by = off(m_.row_lb[r]) + off(m_.row_ub[r]);
  for (Index k = at_.begin(r); k < at_.end(r); ++k) {
    const Index j = at_.index[k];
    if (!is_integral_type(m_.col_type[j])) return miss_[r];
    if (const double d = off(at_.value[k]); d > 0.0) by += d * std::max(std::abs(low(j)), std::abs(high(j)));
  }
  return by <= 1e-5 ? by : miss_[r];
}

// A row a S <= most, and a S <= then where an arc is used (X = 1), as one: a S + entry X <= side. What counts is that the two
// doubles say no more than that, with `room` beside it, and that is checked without an error: side >= most + room and
// side - entry >= then + room. (T-1067: `side - entry` taken in doubles lost 2^-18 of `then` against an entry of 2^37, and the
// row cut off the optimum.)
Reader::Made Reader::conditional(const DirectedSum& most, const DirectedSum& then, double room, double* entry, double* side) const {
  DirectedSum need = most;
  need.add(then, -1.0);
  if (!need.known()) return Made::Unsure;
  *entry = need.nearest();
  if (*entry <= 1e-9 * (1.0 + std::abs(then.nearest()))) return Made::Implied;  // the bounds say so already
  DirectedSum used = then, larger = then;
  used.add(*entry);
  larger.add(*entry);
  larger.add(most, -1.0);
  DirectedSum limit = larger.sign() > 0 ? used : most;
  limit.add(room);
  *side = limit.up();
  if (!is_finite(*entry) || !is_finite(*side)) return Made::Unsure;
  auto holds = [&](double of_arc, const DirectedSum& least) {
    DirectedSum spare;
    spare.add(*side);
    spare.add(-of_arc);
    spare.add(least, -1.0);
    spare.add(-room);
    return spare.known() && spare.sign() >= 0;
  };
  return holds(0.0, most) && holds(*entry, then) ? Made::Certified : Made::Unsure;
}

// Rules 1 and 2.
void Reader::sum_row(FleetGroup& g, Index r) {
  std::vector<int> common;  // the places passed at most once that all of the row's arcs touch
  bool first = true;
  for (Index k = at_.begin(r); k < at_.end(r); ++k) {
    const Index j = at_.index[k];
    if (vehicle_[j] == kNone) continue;
    if (first) {
      for (const Side& s : inc_[pos_[j]]) {
        const int place = g.node[static_cast<size_t>(s.node)].place;
        if (g.place_of[static_cast<size_t>(place)].once) common.push_back(place);
      }
    } else {
      std::erase_if(common, [&](int place) { return !touches(g, pos_[j], place); });
    }
    first = false;
  }
  const double K = common.empty() ? g.vehicles() : 1.0;
  const double more = K > 1.0 ? room(r) : 0.0;
  // One side, as s a x <= b. K times an entry of a column that all vehicles share may be no double: it is rounded to the side
  // that the column's sign allows, or the error at the column's bounds goes to b. *exact: no entry was rounded.
  auto side = [&](double s, std::vector<std::pair<Index, double>>* row, bool* exact) {
    DirectedSum b;
    b.add_product(K, s > 0.0 ? m_.row_ub[r] : -m_.row_lb[r]);
    b.add_product(K, more);
    for (Index k = at_.begin(r); k < at_.end(r); ++k) {
      const Index j = at_.index[k];
      if (vehicle_[j] != kNone) {
        row->emplace_back(g.sum[pos_[j]], at_.value[k]);
        continue;
      }
      const double a = s * at_.value[k];
      double entry = K * a;
      if (const double lost = std::fma(K, a, -entry); lost != 0.0) {
        *exact = false;
        if (!is_finite(entry)) return s * kInf;
        if (low(j) >= 0.0) entry = lost < 0.0 ? std::nextafter(entry, -kInf) : entry;
        else if (high(j) <= 0.0) entry = lost > 0.0 ? std::nextafter(entry, kInf) : entry;
        else b.add_product(-lost, lost > 0.0 ? low(j) : high(j));
      }
      row->emplace_back(out_.kept[j], s * entry);
    }
    return s * b.up();
  };
  bool exact = true;
  std::vector<std::pair<Index, double>> row, other;
  const double ub = side(1.0, &row, &exact), lb = side(-1.0, &other, &exact);
  if (exact) {
    add_row(row, lb, ub, false);
  } else {
    if (is_finite(ub)) add_row(row, -kInf, ub, false);
    if (is_finite(lb)) add_row(other, lb, kInf, false);
  }
}

// Rules 3 and 4 for one side of a row, as s a x <= b. All sums are exact, and what they allow is rounded outwards.
void Reader::time_row(size_t gi, Index r, double s) {
  FleetGroup& g = out_.group[gi];
  const double given = s > 0.0 ? m_.row_ub[r] : -m_.row_lb[r];
  if (!is_finite(given)) return;
  if (used_up()) {
    ++out_.left_out;
    return;
  }
  struct Term {
    Index col;
    double value, lb, ub;
  };
  std::vector<Term> term;                          // columns of the relaxation
  std::vector<std::pair<Index, double>> arc, own;  // positions: arcs (and other columns that are summed), times without a shared column
  std::vector<int> places;
  std::vector<Index> timed;
  double largest = 0.0;
  DirectedSum b, spill;  // spill: what the other vehicles may add to the terms
  b.add(given);
  for (Index k = at_.begin(r); k < at_.end(r); ++k) {
    const Index j = at_.index[k];
    const double v = s * at_.value[k];
    if (v == 0.0) continue;
    if (vehicle_[j] == kNone) {
      term.push_back({out_.kept[j], v, low(j), high(j)});
      continue;
    }
    const Index p = pos_[j];
    if (!g.timed[p]) {
      arc.emplace_back(p, v);
      largest = std::max(largest, std::abs(v));
    } else if (g.place[p] != kNone && g.place_of[static_cast<size_t>(g.place[p])].once) {
      const Index col = shared(g, p);
      term.push_back({col, v, low(j), std::max(high(j), out_.model.col_ub[col])});
      if (v > 0.0) spill.add_product(v, spill_[p]);
      places.push_back(g.place[p]);
      timed.push_back(p);
    } else {
      own.emplace_back(p, v);
    }
  }
  if (places.empty() && (own.size() != 1 || arc.empty() || g.place[own[0].first] == kNone)) {
    ++out_.left_out;
    return;
  }
  // Where v x is least. (That may be nowhere: a sum with it is not known.)
  auto least_at = [&](double v, Index p) { return v > 0.0 ? low(g.col[0][p]) : high(g.col[0][p]); };
  // What the other arcs may add where arc[i] is used in a vehicle: 0 where they share a side of a node passed once with it. The
  // sum over all of them, less those; `open` of them have no limit.
  DirectedSum sum, rest;
  int open = 0, rest_open = 0;
  std::vector<double> used(arc.size(), 0.0);  // how often, at most, where that adds
  std::vector<size_t> turn(arc.size(), arc.size());
  std::map<std::pair<int, int>, std::vector<size_t>> beside;  // [side of a node passed once]: the arcs that may add
  auto once = [&](const Side& a) { return g.place_of[static_cast<size_t>(g.node[static_cast<size_t>(a.node)].place)].once; };
  for (size_t i = 0; i < arc.size(); ++i) {
    const auto [p, v] = arc[i];
    if (g.arc[p] && v >= 0.0) continue;
    const double x = g.arc[p] && touches_once(g, p) ? 1.0 : least_at(v, p);
    if (is_finite(x)) sum.add_product(v, x);
    else ++open;
    if (!g.arc[p]) continue;
    used[i] = x;
    for (const Side& a : inc_[p]) {
      if (once(a)) beside[{a.node, a.side}].push_back(i);
    }
  }
  auto others = [&](size_t i) {  // rest; false: no limit
    rest = sum, rest_open = open;
    auto leave = [&](size_t k) {
      if (turn[k] == i || used[k] == 0.0) return;
      turn[k] = i;
      if (is_finite(used[k])) rest.add_product(-arc[k].second, used[k]);
      else --rest_open;
    };
    leave(i);
    if (beside.empty()) return rest_open == 0;
    for (const Side& a : inc_[arc[i].first]) {
      const auto it = beside.find({a.node, a.side});
      if (it == beside.end()) continue;
      for (size_t k : it->second) leave(k);
      seen += static_cast<long long>(it->second.size());
    }
    return rest_open == 0;
  };

  if (places.empty()) {
    // One time at a place that is passed often: what each arc asks of it or allows it.
    for (const Term& t : term) b.add_product(-t.value, t.value > 0.0 ? t.lb : t.ub);
    const auto [p, t] = own[0];
    bool any = false;
    for (size_t i = 0; i < arc.size() && !used_up(); ++i) {
      const auto [z, v] = arc[i];
      if (!g.arc[z] || !others(i)) continue;
      DirectedSum left = b;
      left.add_product(-v, v > 0.0 ? 1.0 : std::max(1.0, high(g.col[0][z])));  // used once or more
      left.add(rest, -1.0);
      const double value = left.nearest() / t;
      left.add(miss_[r]);
      const double most = std::nextafter(left.up() / std::abs(t), kInf);
      if (!is_finite(value) || !is_finite(most)) continue;
      (t > 0.0 ? at_most_ : at_least_)[p].push_back({z, value, t > 0.0 ? most : -most});
      scale_[p] = std::max(scale_[p], largest / std::abs(t));
      any = true;
    }
    if (!any) ++out_.left_out;
    return;
  }
  for (const auto& [p, v] : own) b.add_product(-v, least_at(v, p));
  if (!b.known()) {
    ++out_.left_out;
    return;
  }
  std::sort(places.begin(), places.end());
  places.erase(std::unique(places.begin(), places.end()), places.end());
  std::vector<std::pair<Index, double>> row;
  for (const Term& t : term) row.emplace_back(t.col, t.value);
  DirectedSum most;
  for (const Term& t : term) most.add_product(t.value, t.value > 0.0 ? t.ub : t.lb);
  // The row for one arc z, by what the terms may be at most where it is used. false: there is none.
  auto conditional_row = [&](Index z, const DirectedSum& then) {
    double entry = 0.0, side = 0.0;
    const Made made = conditional(most, then, miss_[r], &entry, &side);
    if (made == Made::Implied) return false;
    ++(made == Made::Certified ? out_.certified : out_.uncertified);
    if (made == Made::Unsure) return false;
    if (broken_ == 3) entry = 0.0, side = then.nearest();
    row.emplace_back(g.sum[z], entry);
    if (add_row(row, -kInf, side, true)) ++out_.shared_rows;
    row.pop_back();
    return true;
  };

  const bool here = places.size() == 1 && std::all_of(arc.begin(), arc.end(), [&](const auto& a) {
    return g.arc[a.first] && touches(g, a.first, places[0]);
  });
  if (here) {
    // As the row of the vehicle that passes the place, or of the first one, which does not use these arcs either.
    DirectedSum left = b;
    left.add(spill, 1.0);
    if (arc.size() == 1 && most.known()) {
      DirectedSum spare = b;
      spare.add(most, -1.0);
      if (spare.sign() > 0) {  // no larger an entry than the bounds need where the arc is not used
        left.add(-arc[0].second);
        conditional_row(arc[0].first, left);
        return;
      }
    }
    for (const auto& [z, v] : arc) row.emplace_back(g.sum[z], v);
    // The row as it is, unless something was put into its side.
    if (!own.empty() || spill.sign() != 0) left.add(miss_[r]);
    const double side = left.up();
    if (is_finite(side) && add_row(row, -kInf, side, true)) ++out_.shared_rows;
    return;
  }
  bool any = false;
  for (size_t i = 0; i < arc.size() && !used_up(); ++i) {
    const auto [z, v] = arc[i];
    if (!g.arc[z] || !std::all_of(places.begin(), places.end(), [&, arc_ = z](int at) { return touches(g, arc_, at); })) continue;
    if (!others(i)) continue;
    DirectedSum then = b;
    then.add(-v);
    then.add(rest, -1.0);
    const double step = -then.nearest();
    then.add(spill, 1.0);
    if (!then.known() || !most.known()) continue;
    any = true;
    if (broken_ == 9) {  // T-1067: the same in doubles, as it was
      const double side = b.nearest() - v - rest.nearest(), need = most.nearest() - side;
      if (need <= 1e-9 * (1.0 + std::abs(side))) continue;
      row.emplace_back(g.sum[z], need);
      if (add_row(row, -kInf, side + need, true)) ++out_.shared_rows;
      row.pop_back();
    } else if (!conditional_row(z, then)) {
      continue;
    }
    // A step that a cycle could not repeat: larger than what the tolerances of the row and of the arc may hide.
    then.add(miss_[r]);
    if (term.size() == 2 && timed.size() == 2 && places.size() == 2 && term[0].value == -term[1].value && then.sign() < 0 &&
        step / std::abs(term[0].value) >= 1e-5 * (1.0 + largest / std::abs(term[0].value))) {
      guard_.push_back({z, timed[term[0].value > 0.0 ? 0 : 1], timed[term[0].value > 0.0 ? 1 : 0]});
    }
  }
  if (!any) ++out_.left_out;
}

// Rule 4: for each time without a shared column, each node of its place, both ways.
void Reader::thresholds(FleetGroup& g) {
  const size_t n = g.summed.size();
  for (size_t p = 0; p < n; ++p) {
    if (g.place[p] == kNone || at_most_[p].empty() || at_least_[p].empty()) continue;
    if (used_up() || halted()) return;
    seen += static_cast<long long>(n);
    std::vector<double> most(n, kInf), least(n, -kInf), sure_most(n, kInf), sure_least(n, -kInf);
    for (const Allowed& a : at_most_[p]) most[a.arc] = std::min(most[a.arc], a.value), sure_most[a.arc] = std::min(sure_most[a.arc], a.outer);
    for (const Allowed& a : at_least_[p]) least[a.arc] = std::max(least[a.arc], a.value), sure_least[a.arc] = std::max(sure_least[a.arc], a.outer);
    for (int i : g.place_of[static_cast<size_t>(g.place[p])].nodes) {
      const FleetGroup::Node& node = g.node[static_cast<size_t>(i)];
      for (int side = 0; side < 2; ++side) {
        std::vector<double> value;
        for (Index z : node.side[1 - side]) {
          if (is_finite(most[z])) value.push_back(most[z]);
        }
        std::sort(value.begin(), value.end());
        value.erase(std::unique(value.begin(), value.end()), value.end());
        const size_t step = value.size() / kMaxThresholds + 1;
        std::vector<std::pair<Index, double>> row, last;
        size_t last_late = 0;
        // Of the values with the same arcs above them the largest allows the fewest on the other side.
        for (size_t d = 0; d < value.size() && !used_up(); d += step) {
          const double gap = 2e-6 * (1.0 + std::abs(value[d]) + scale_[p]);
          double allowed = -kInf;  // by any of the arcs that are left out on the other side, tolerance and rounding included
          for (Index z : node.side[1 - side]) {
            if (most[z] <= value[d]) allowed = std::max(allowed, sure_most[z]);
          }
          row.clear();
          for (Index z : node.side[side]) {
            const bool late = least[z] > value[d] + gap && sure_least[z] > allowed;
            if (broken_ == 4 ? least[z] >= value[d] : late) row.emplace_back(g.sum[z], 1.0);
          }
          const size_t late = row.size();
          if (late == 0) break;
          for (Index z : node.side[1 - side]) {
            if (most[z] > value[d]) row.emplace_back(g.sum[z], -1.0);
          }
          seen += static_cast<long long>(node.side[0].size() + node.side[1].size());
          if (!last.empty() && last_late != late && add_row(last, -kInf, 0.0, true)) ++out_.threshold_rows;
          last = row;
          last_late = late;
        }
        if (!last.empty() && add_row(last, -kInf, 0.0, true)) ++out_.threshold_rows;
      }
    }
  }
}

// Rule 5.
void Reader::loads(size_t gi) {
  FleetGroup& g = out_.group[gi];
  const size_t n = g.summed.size(), places = g.place_of.size();
  // The times that grow along arcs, in families that rows connect: a cycle has to come back to the same time.
  Sets family(n);
  for (const Guard& a : guard_) family.join(a.low, a.high);
  std::map<Index, std::map<Index, std::pair<int, int>>> arcs;  // family, arc, from and to
  std::map<Index, std::map<int, Index>> at;                    // family, place, time
  std::map<Index, bool> bad;
  for (const Guard& a : guard_) {
    const Index f = family.root(a.low);
    for (Index t : {a.low, a.high}) {
      const auto [it, fresh] = at[f].emplace(g.place[t], t);
      if (!fresh && it->second != t) bad[f] = true;
    }
    arcs[f].emplace(a.arc, std::make_pair(g.place[a.low], g.place[a.high]));
  }
  std::vector<int> from(n, kNone), to(n, kNone);
  size_t guarded = 0;
  for (const auto& [f, list] : arcs) {
    if (bad.count(f) || list.size() <= guarded) continue;
    guarded = list.size();
    std::fill(from.begin(), from.end(), kNone);
    std::fill(to.begin(), to.end(), kNone);
    for (const auto& [z, ends] : list) from[z] = ends.first, to[z] = ends.second;
  }
  if (broken_ == 2) {
    for (size_t z = 0; z < n; ++z) {
      for (const Side& s : inc_[z]) {
        const int place = g.node[static_cast<size_t>(s.node)].place;
        if (g.place_of[static_cast<size_t>(place)].once) (s.side == 0 ? to : from)[z] = place;
      }
      if (from[z] == kNone || to[z] == kNone || from[z] == to[z]) from[z] = to[z] = kNone;
      else ++guarded;
    }
  }
  if (guarded == 0) return;

  // The side of a node of each place where its guarded arcs come in, and the one where they go out.
  std::vector<Side> in(places), out(places);
  for (size_t z = 0; z < n; ++z) {
    for (const bool entering : {true, false}) {
      const int place = entering ? to[z] : from[z];
      if (place == kNone) continue;
      Side at_place;
      for (const Side& s : inc_[z]) {
        if (at_place.node < 0 && g.node[static_cast<size_t>(s.node)].place == place) at_place = s;
      }
      Side& known = (entering ? in : out)[static_cast<size_t>(place)];
      if (known.node < 0) known = at_place;
      else if (!(known == at_place)) return;
    }
  }
  for (size_t i = 0; i < places; ++i) {
    if (in[i].node < 0) in[i] = out[i].node < 0 ? Side{g.place_of[i].nodes[0], 0} : Side{out[i].node, 1 - out[i].side};
    if (out[i].node < 0) out[i] = Side{in[i].node, 1 - in[i].side};
  }
  auto arcs_at = [&](const Side& s) -> const std::vector<Index>& { return g.node[static_cast<size_t>(s.node)].side[s.side]; };
  // A guarded arc on the side where a place is entered enters it: the way back from there takes no other turn.
  for (size_t i = 0; i < places; ++i) {
    if (!g.place_of[i].once) continue;
    for (Index z : arcs_at(in[i])) {
      if (to[z] != kNone && to[z] != static_cast<int>(i)) return;
    }
    for (Index z : arcs_at(out[i])) {
      if (from[z] != kNone && from[z] != static_cast<int>(i)) return;
    }
  }

  // The places that this group has to pass: an equation over all of its arcs on one side of a node, and nothing else.
  std::vector<char> must(places, 0);
  for (size_t i = 0; i < places; ++i) {
    if (!g.place_of[i].once) continue;
    for (int node : g.place_of[i].nodes) {
      for (const std::vector<Index>& side : g.node[static_cast<size_t>(node)].side) {
        const Index j = g.col[0][static_cast<size_t>(side[0])];
        for (Index e = m_.A.begin(j); e < m_.A.end(j) && !must[i]; ++e) {
          const Index r = m_.A.index[e];
          if (single_[r] != kSeveral || m_.row_lb[r] != m_.row_ub[r] || m_.A.value[e] != m_.row_ub[r]) continue;
          if (std::abs(m_.row_ub[r]) < kMinEntry) continue;
          if (static_cast<size_t>(at_.end(r) - at_.begin(r)) != side.size() * g.col.size()) continue;
          bool all = true;
          for (Index k = at_.begin(r); k < at_.end(r) && all; ++k, ++seen) {
            const Index c = at_.index[k];
            all = vehicle_[c] != kNone && group_[static_cast<size_t>(vehicle_[c])] == static_cast<int>(gi) &&
                  at_.value[k] == m_.row_ub[r] && std::binary_search(side.begin(), side.end(), pos_[c]);
          }
          must[i] = all;
        }
      }
    }
  }

  // How many guarded arcs have a load by a weight on this column: itself, and those of the places that it stands for.
  std::vector<size_t> serves(n, 0), ends(places, 0);
  for (size_t z = 0; z < n; ++z) {
    if (to[z] != kNone) ++serves[z], ++ends[static_cast<size_t>(to[z])], ++ends[static_cast<size_t>(from[z])];
  }
  for (size_t i = 0; i < places; ++i) {
    for (int node : g.place_of[i].nodes) {
      for (const std::vector<Index>& side : g.node[static_cast<size_t>(node)].side) {
        if (side.size() == 1) serves[side[0]] += ends[i];
      }
    }
  }

  for (Index r : first_rows_[gi]) {
    if (flow_[r]) continue;
    if (used_up() || halted()) return;
    for (const double s : {1.0, -1.0}) {
      const double given = s > 0.0 ? m_.row_ub[r] : -m_.row_lb[r];
      if (!is_finite(given)) continue;
      DirectedSum most;
      most.add(given);
      bool is = true;
      size_t served = 0;
      for (Index k = at_.begin(r); k < at_.end(r) && is; ++k, ++seen) {
        const Index j = at_.index[k];
        const double w = s * at_.value[k];
        is = vehicle_[j] != kNone && !g.timed[pos_[j]] && m_.col_lb[j] >= 0.0 && (w >= 0.0 || is_finite(m_.col_ub[j]));
        if (!is) continue;
        if (w >= 0.0) served += w > 0.0 ? serves[pos_[j]] : 0;
        else most.add_product(-w, high(j));  // room that a column gives (a vehicle's capacity if it is used): all of it
      }
      if (!is || !most.known() || most.sign() <= 0 || 2 * served < guarded) continue;
      // More than that, by the tolerance: that much in each vehicle would be a whole route in the last row below.
      most.add(room(r));
      const double Q = most.up();
      if (!is_finite(Q)) continue;
      seen += static_cast<long long>(n + places);
      FleetGroup::Load load;
      load.weight.assign(n, 0.0);
      for (Index k = at_.begin(r); k < at_.end(r); ++k) load.weight[pos_[at_.index[k]]] = std::max(0.0, s * at_.value[k]);
      load.low.assign(places, 0.0), load.self.assign(places, 0.0);
      load.col.assign(places, kNone), load.near.resize(places);
      load.next.assign(n, kNone);
      auto smallest = [&](const Side& at_side) {
        double w = kInf;
        for (Index z : arcs_at(at_side)) w = std::min(w, load.weight[z]);
        return w;
      };
      double sure[2] = {0.0, 0.0};
      for (size_t i = 0; i < places; ++i) {
        if (g.place_of[i].once) sure[0] += smallest(in[i]), sure[1] += smallest(out[i]);
      }
      load.side = sure[0] >= sure[1] ? 0 : 1;
      std::vector<char> counted(n, 0);
      for (size_t i = 0; i < places && is; ++i) {
        if (!g.place_of[i].once) continue;
        const Side near = load.side == 0 ? in[i] : out[i];
        DirectedSum self;
        load.near[i] = arcs_at(near);
        for (Index z : load.near[i]) is = is && !counted[z], counted[z] = 1;
        for (int node : g.place_of[i].nodes) {
          for (const std::vector<Index>& side : g.node[static_cast<size_t>(node)].side) {
            if (side.size() != 1 || counted[side[0]] || load.weight[side[0]] == 0.0) continue;
            // Used by every visit, and by nothing else: on nodes of this place alone, not on the way to another one.
            const bool inside = std::all_of(inc_[side[0]].begin(), inc_[side[0]].end(), [&](const Side& at_node) {
              return g.node[static_cast<size_t>(at_node.node)].place == static_cast<int>(i);
            });
            const std::vector<Index>& far = arcs_at(load.side == 0 ? out[i] : in[i]);
            if (!inside || std::binary_search(far.begin(), far.end(), side[0])) continue;
            self.add(load.weight[side[0]]);
            counted[side[0]] = 1;
          }
        }
        // Loads are rounded down, so that a way's never exceeds what its vehicle carries.
        load.self[i] = std::max(0.0, self.down());
        self.add(smallest(near));
        load.low[i] = std::max(0.0, self.down());
      }
      size_t loaded = 0;
      for (size_t z = 0; z < n; ++z) {
        const int here = load.side == 0 ? to[z] : from[z];
        if (here == kNone) continue;
        loaded += load.weight[z] + load.self[static_cast<size_t>(here)] > 0.0;
        load.next[z] = load.side == 0 ? from[z] : to[z];
      }
      if (!is || 2 * loaded < guarded) continue;
      for (size_t i = 0; i < places; ++i) {
        if (!g.place_of[i].once) continue;
        load.col[i] = add_col("D" + std::to_string(out_.load_cols), 0.0, load.low[i], std::max(Q, load.low[i]), VarType::Continuous);
        ++out_.load_cols;
      }
      for (size_t z = 0; z < n; ++z) {
        if (load.next[z] == kNone) continue;
        const size_t here = static_cast<size_t>(load.side == 0 ? to[z] : from[z]), before = static_cast<size_t>(load.next[z]);
        DirectedSum apart, step;  // the loads before and here: how far apart at most, and where the arc is used
        apart.add(std::max(Q, load.low[before]));
        apart.add(-load.low[here]);
        step.add(-load.weight[z]);
        step.add(-load.self[here]);
        double entry = 0.0, side = 0.0;
        const Made made = conditional(apart, step, 0.0, &entry, &side);
        if (made == Made::Implied) continue;
        ++(made == Made::Certified ? out_.certified : out_.uncertified);
        if (made == Made::Unsure) continue;
        if (add_row({{load.col[before], 1.0}, {load.col[here], -1.0}, {g.sum[z], entry}}, -kInf, side, true)) ++out_.load_rows;
      }
      DirectedSum total;
      for (size_t i = 0; i < places; ++i) total.add(must[i] ? load.low[i] : 0.0);
      const double routes = std::ceil(total.down() / Q - 1e-6);
      if (routes >= 1.0) {
        std::vector<std::pair<Index, double>> row;
        std::vector<char> there(n, 0);
        for (size_t i = 0; i < places; ++i) {
          if (!g.place_of[i].once) continue;
          for (Index z : arcs_at(in[i])) {
            if (to[z] == kNone && !there[z]) row.emplace_back(g.sum[z], 1.0), there[z] = 1;
          }
        }
        if (add_row(row, routes, kInf, true)) ++out_.route_rows;
      }
      g.load.push_back(std::move(load));
    }
  }
}

void Reader::vehicle_row(size_t gi, Index r) {
  FleetGroup& g = out_.group[gi];
  bool sums = true, times = false;
  for (Index k = at_.begin(r); k < at_.end(r); ++k) {
    if (vehicle_[at_.index[k]] == kNone) continue;
    sums = sums && g.summed[pos_[at_.index[k]]];
    times = times || g.timed[pos_[at_.index[k]]];
  }
  if (sums) sum_row(g, r);
  if (times && broken_ != 5) time_row(gi, r, 1.0), time_row(gi, r, -1.0);
}

void Reader::write() {
  Model& rel = out_.model;
  rel.name = m_.name;
  rel.sense = m_.sense;
  rel.obj_offset = m_.obj_offset;
  const Index n = m_.num_cols();
  out_.kept.assign(static_cast<size_t>(n), kNone);
  for (Index j = 0; j < n; ++j) {
    if (vehicle_[j] == kNone) out_.kept[j] = add_col(m_.col_names[j], m_.obj[j], m_.col_lb[j], m_.col_ub[j], m_.col_type[j]);
  }
  if (broken_ == 8) limit_ = -1;
  first_rows_.assign(out_.group.size(), {});
  for (Index r = 0; r < m_.num_rows(); ++r) {
    const int v = single_[r];
    if (v >= 0 && rank_[static_cast<size_t>(v)] == 0) first_rows_[static_cast<size_t>(group_[static_cast<size_t>(v)])].push_back(r);
  }
  for (size_t gi = 0; gi < out_.group.size(); ++gi) {
    FleetGroup& g = out_.group[gi];
    const size_t positions = g.summed.size();
    std::vector<std::vector<Index>> unit;
    find_places(g, &unit);
    for (FleetGroup::Node& node : g.node) {
      for (std::vector<Index>& side : node.side) std::sort(side.begin(), side.end());
    }
    inc_.assign(positions, {});
    for (size_t i = 0; i < g.node.size(); ++i) {
      for (int s = 0; s < 2; ++s) {
        for (Index p : g.node[i].side[s]) inc_[p].push_back({static_cast<int>(i), s});
      }
    }
    place_times(g, first_rows_[gi]);
    spill_.assign(positions, 0.0);
    const double K = g.vehicles();
    auto times = [](double count, double bound) {
      DirectedSum v;
      v.add_product(count, bound);
      return v;
    };
    for (size_t p = 0; p < positions; ++p) {
      if (!g.summed[p]) continue;
      const Index j = g.col[0][p];
      const bool once = !unit[p].empty() || touches_once(g, static_cast<Index>(p));
      // 0 in every vehicle that does not pass its place: the sum is the passing one's value, and what the tolerance of the row
      // that says so leaves the others.
      const double zero = g.timed[p] && g.place[p] != kNone && g.place_of[static_cast<size_t>(g.place[p])].once ? zero_without_arcs(j) : 0.0;
      const bool one = zero > 0.0;
      if (one && !is_integral_type(m_.col_type[j])) spill_[p] = (K - 1.0) * kTolerance / zero;
      const double lb = times(K, low(j)).down();
      DirectedSum largest = times(one ? 1.0 : K, high(j));
      largest.add(spill_[p]);
      const double ub = once ? std::min(1.0, largest.up()) : largest.up();
      const VarType type = !is_integral_type(m_.col_type[j]) ? VarType::Continuous
                           : lb == 0.0 && ub == 1.0          ? VarType::Binary
                                                             : VarType::Integer;
      g.sum[p] = add_col(m_.col_names[j], m_.obj[j], lb, ub, type);
      if (one) g.shared[p] = g.sum[p], ++out_.shared;
    }
    at_most_.assign(positions, {}), at_least_.assign(positions, {});
    scale_.assign(positions, 0.0);
    guard_.clear();
    for (Index r : first_rows_[gi]) {
      if (halted()) return;
      vehicle_row(gi, r);
      seen += at_.end(r) - at_.begin(r);
    }
    thresholds(g);
    loads(gi);
    if (stopped_) return;
    // A shared time is one of the K values that its sum adds up.
    for (size_t p = 0; p < positions; ++p) {
      if (g.sum[p] == kNone || g.shared[p] == kNone || g.sum[p] == g.shared[p]) continue;
      const Index j = g.col[0][p];
      const double lb = times(K - 1.0, low(j)).down(), ub = times(K - 1.0, high(j)).up();
      if (is_finite(lb) || is_finite(ub)) add_row({{g.sum[p], 1.0}, {g.shared[p], -1.0}}, lb, ub, true);
    }
  }
  // The rows of no vehicle and of several: these hold every vehicle of a group with one entry per position.
  std::vector<std::pair<Index, double>> row;
  for (Index r = 0; r < m_.num_rows(); ++r) {
    if (single_[r] >= 0) continue;
    row.clear();
    double moved = 0.0;  // by the bounds' tolerance on the vehicles' continuous columns: see room()
    for (Index k = at_.begin(r); k < at_.end(r); ++k) {
      const Index j = at_.index[k];
      if (vehicle_[j] != kNone && !is_integral_type(m_.col_type[j])) moved += kTolerance * std::abs(at_.value[k]);
      if (vehicle_[j] == kNone) {
        row.emplace_back(out_.kept[j], at_.value[k]);
      } else if (rank_[static_cast<size_t>(vehicle_[j])] == 0) {
        row.emplace_back(out_.group[static_cast<size_t>(group_[static_cast<size_t>(vehicle_[j])])].sum[pos_[j]], at_.value[k]);
      }
    }
    seen += at_.end(r) - at_.begin(r);
    DirectedSum lb, ub;
    lb.add(m_.row_lb[r]), lb.add(-moved);
    ub.add(m_.row_ub[r]), ub.add(moved);
    add_row(row, lb.down(), ub.up(), false);
  }
  rel.A = SparseMatrix::from_triplets(rel.num_cols(), rel.num_rows(), major_, minor_, value_);
  seen += static_cast<long long>(value_.size());
}

const char* Reader::read() {
  if (!m_.objectives.empty() || m_.has_quadratic() || m_.has_quadratic_rows() || m_.has_logical()) {
    return "not a linear model with one objective";
  }
  limit_ = static_cast<long long>(kLooks) * m_.num_nonzeros();
  if (const char* why = find_blocks(); *why) return why;
  at_ = m_.A.transpose();
  signs_.assign(static_cast<size_t>(m_.num_rows()), 0);
  seen += m_.num_nonzeros();
  measure_rows();
  find_ties();
  if (const char* why = find_groups(); *why) return why;
  write();
  return stopped_ ? "the solve is at its end" : "";
}

// The vehicle that passes a place in x (or 0) and whether one does.
std::pair<size_t, bool> passing(const FleetGroup& g, size_t place, const std::vector<double>& x) {
  for (int node : g.place_of[place].nodes) {
    for (Index p : g.node[static_cast<size_t>(node)].side[0]) {
      for (size_t k = 0; k < g.col.size(); ++k) {
        if (x[g.col[k][p]] > 0.5) return {k, true};
      }
    }
  }
  return {0, false};
}

bool map_loads(const FleetGroup& g, const std::vector<double>& x, std::vector<double>& y) {
  for (const FleetGroup::Load& load : g.load) {
    std::vector<double> value(g.place_of.size(), 0.0);
    std::vector<char> state(g.place_of.size(), 0);  // 1: on the way being followed, 2: known
    for (size_t start = 0; start < g.place_of.size(); ++start) {
      if (load.col[start] == kNone) continue;
      std::vector<std::pair<size_t, double>> way;  // places, each with what it adds
      double base = 0.0;
      for (int at = static_cast<int>(start); at != kNone;) {
        const size_t i = static_cast<size_t>(at);
        if (state[i] == 1) return false;
        if (state[i] == 2) {
          base = value[i];
          break;
        }
        state[i] = 1;
        at = kNone;
        const auto [k, passed] = passing(g, i, x);
        double add = load.low[i];
        for (Index z : load.near[i]) {
          if (!passed || !(x[g.col[k][z]] > 0.5)) continue;
          add = load.weight[z] + load.self[i];
          at = load.next[z];
          break;
        }
        way.emplace_back(i, add);
      }
      for (size_t i = way.size(); i-- > 0;) {
        base += way[i].second;
        value[way[i].first] = base;
        state[way[i].first] = 2;
        y[load.col[way[i].first]] = base;
      }
    }
  }
  return true;
}

double seconds_left(const SolverParams& params, const Timer& timer) { return params.time_limit - timer.elapsed(); }

}  // namespace

int fleet_agg_mode() {
  const char* v = std::getenv("MILP_FLEET_AGG");
  return !v || !*v ? 1 : std::clamp(std::atoi(v), 0, 1);  // on by default since T-1092
}

int fleet_agg_break() {
  const char* v = std::getenv("MILP_DEBUG_FLEET_AGG");
  return !v || !*v ? 0 : std::atoi(v);
}

FleetCounts fleet_agg_counts() {
  return {g_looked.load(), g_recognized.load(), g_proven.load(), g_open.load(), g_no_point.load(), g_stopped.load()};
}

int FleetAggregate::vehicles() const {
  int k = 0;
  for (const FleetGroup& g : group) k += g.vehicles();
  return k;
}

bool fleet_agg_read(const Model& model, FleetAggregate* out, const char** reason, long long* looked, int broken,
                    const std::function<bool()>& stop) {
  *out = FleetAggregate{};
  Reader reader(model, out, broken, stop);
  *reason = reader.read();
  *looked = reader.seen;
  if (**reason) *out = FleetAggregate{};
  return !**reason;
}

std::string fleet_agg_beyond(const Model& model) {
  char text[120];
  auto large = [&](const char* what, double v) {
    if (!is_finite(v) || std::abs(v) < kLargest) return false;
    std::snprintf(text, sizeof text, "%s of %.3g (the limit is %g)", what, std::abs(v), kLargest);
    return true;
  };
  std::vector<double> least(static_cast<size_t>(model.num_rows()), kInf), most(static_cast<size_t>(model.num_rows()), 0.0);
  for (Index j = 0; j < model.num_cols(); ++j) {
    if (large("a bound", model.col_lb[j]) || large("a bound", model.col_ub[j])) return text;
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      const double v = std::abs(model.A.value[k]);
      if (v == 0.0) continue;
      if (large("an entry", v)) return text;
      const Index r = model.A.index[k];
      least[r] = std::min(least[r], v), most[r] = std::max(most[r], v);
    }
  }
  for (Index r = 0; r < model.num_rows(); ++r) {
    if (large("a side", model.row_lb[r]) || large("a side", model.row_ub[r])) return text;
    if (most[r] > kLargest * least[r]) {
      std::snprintf(text, sizeof text, "a row with entries from %.3g to %.3g (the limit is a factor of %g)", least[r], most[r], kLargest);
      return text;
    }
  }
  return "";
}

std::vector<double> fleet_agg_map(const FleetAggregate& fleet, const std::vector<double>& x) {
  std::vector<double> y(static_cast<size_t>(fleet.model.num_cols()), 0.0);
  for (size_t j = 0; j < fleet.kept.size(); ++j) {
    if (fleet.kept[j] != kNone) y[fleet.kept[j]] = x[j];
  }
  for (const FleetGroup& g : fleet.group) {
    for (size_t p = 0; p < g.summed.size(); ++p) {
      if (g.sum[p] != kNone) {
        for (const std::vector<Index>& c : g.col) y[g.sum[p]] += x[c[p]];
      }
      if (g.shared[p] != kNone && g.shared[p] != g.sum[p]) y[g.shared[p]] = x[g.col[passing(g, static_cast<size_t>(g.place[p]), x).first][p]];
    }
    if (!map_loads(g, x, y)) return {};
  }
  return y;
}

bool fleet_agg_lift(const Model& model, const FleetAggregate& fleet, const std::vector<double>& y, FleetLift* out) {
  const Index n = model.num_cols(), rows = model.num_rows();
  *out = FleetLift{};
  out->base.assign(static_cast<size_t>(n), 0.0);
  std::vector<char> fixed(static_cast<size_t>(n), 0);
  for (Index j = 0; j < n; ++j) {
    if (fleet.kept[j] == kNone || !is_integral_type(model.col_type[j])) continue;
    fixed[j] = 1;
    out->base[j] = std::clamp(std::round(y[fleet.kept[j]]), model.col_lb[j], model.col_ub[j]);
  }
  for (const FleetGroup& g : fleet.group) {
    for (size_t p = 0; p < g.summed.size(); ++p) {
      const Index j = g.col[0][p];
      if (g.sum[p] == kNone || !is_integral_type(model.col_type[j]) || model.col_lb[j] != 0.0) continue;
      if (std::round(y[g.sum[p]]) != 0.0) continue;
      for (const std::vector<Index>& c : g.col) fixed[c[p]] = 1;
    }
  }
  std::vector<double> act(static_cast<size_t>(rows), 0.0);
  std::vector<Index> count(static_cast<size_t>(rows), 0), to(static_cast<size_t>(rows), kNone);
  for (Index j = 0; j < n; ++j) {
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      if (fixed[j]) act[model.A.index[k]] += model.A.value[k] * out->base[j];
      else ++count[model.A.index[k]];
    }
  }
  Model& m = out->model;
  m.name = model.name;
  m.sense = model.sense;
  m.obj_offset = model.obj_offset;
  for (Index r = 0; r < rows; ++r) {
    if (count[r] == 0) {
      const double room = 1e-6 * std::max(1.0, std::abs(act[r]));
      if (act[r] < model.row_lb[r] - room || act[r] > model.row_ub[r] + room) return false;
      continue;
    }
    to[r] = m.num_rows();
    m.row_lb.push_back(model.row_lb[r] - act[r]);
    m.row_ub.push_back(model.row_ub[r] - act[r]);
    m.row_names.push_back(model.row_names[r]);
  }
  m.A.num_minor = m.num_rows();
  std::vector<Index> index;
  std::vector<double> value;
  for (Index j = 0; j < n; ++j) {
    if (fixed[j]) {
      m.obj_offset += model.obj[j] * out->base[j];
      continue;
    }
    out->free.push_back(j);
    m.col_names.push_back(model.col_names[j]);
    m.obj.push_back(model.obj[j]);
    m.col_lb.push_back(model.col_lb[j]);
    m.col_ub.push_back(model.col_ub[j]);
    m.col_type.push_back(model.col_type[j]);
    index.clear(), value.clear();
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      index.push_back(to[model.A.index[k]]);
      value.push_back(model.A.value[k]);
    }
    m.A.append(index.data(), value.data(), static_cast<Index>(index.size()));
  }
  return true;
}

FleetAttempt fleet_agg_solve(const Model& model, const SolverParams& params, const std::vector<double>& start,
                             const Timer& timer, const Logger& log,
                             const std::function<SolveResult(const Model&, const SolverParams&)>& solve,
                             const std::function<void(const std::vector<double>&, double)>& found, FleetRecord* record) {
  const int broken = fleet_agg_break();
  const long long work_start = work::now();
  FleetAttempt out;
  out.work_limit = params.work_limit;
  record->attempts = record->early_rejects = 1;
  // What the attempt has no answer for goes to the ordinary solve, by name.
  const char* reason = !start.empty()                ? "a start is given"
                       : std::getenv("MILP_CUTOFF") ? "MILP_CUTOFF is set"
                       : params.presolve && (std::getenv("MILP_PRESOLVE_ONLY") || std::getenv("MILP_PRESOLVE_DUMP") ||
                                             std::getenv("MILP_PRESOLVE_CHECK")) ? "a tool of the presolve is asked for"
                       : params.duals >= 2      ? "duals are asked for"
                       : params.node_limit >= 0 ? "a node limit, which nodes of another model do not count in"
                                                : "";
  if (*reason) {
    log.log(recogniser_level("MILP_FLEET_AGG", false), "Fleet aggregation (MILP_FLEET_AGG=1): not tried: %s\n", reason);
    return out;
  }
  ++g_looked;
  const Timer reading;
  FleetAggregate fleet;
  long long looked = 0;
  const bool eligible = fleet_agg_read(model, &fleet, &reason, &looked, broken,
                                       [&] { return interrupted() || seconds_left(params, timer) <= 0.0; });
  work::add(looked);
  record->scan_s = reading.elapsed();
  record->work = work::now() - work_start;
  if (!eligible) {
    log.log(recogniser_level("MILP_FLEET_AGG", false),
            "Fleet aggregation (MILP_FLEET_AGG=1): not tried: %s; %lld rows, columns and entries looked at in %.1f us\n", reason,
            looked, 1e6 * record->scan_s);
    return out;
  }
  const Model& rel = fleet.model;
  if (broken < 9) {  // (one pass over the entries of both, beside the 14 and more of the read: not counted as work)
    std::string beyond = fleet_agg_beyond(model);
    if (beyond.empty() && !(beyond = fleet_agg_beyond(rel)).empty()) beyond = "in the relaxation, " + beyond;
    if (!beyond.empty()) {
      log.log(recogniser_level("MILP_FLEET_AGG", false),
              "Fleet aggregation (MILP_FLEET_AGG=1): a fleet, declined for its numbers: %s\n", beyond.c_str());
      return out;
    }
  }
  ++g_recognized;
  record->early_rejects = 0, record->recognized = 1;
  record->peak_scratch_bytes = static_cast<long long>(rel.num_nonzeros() + model.num_nonzeros()) * 12 +
                               64LL * (rel.num_cols() + rel.num_rows() + model.num_cols() + model.num_rows());
  std::string sizes;
  for (const FleetGroup& g : fleet.group) {
    sizes += (sizes.empty() ? "" : ", ") + std::to_string(g.vehicles()) + " equal vehicles of " + std::to_string(g.positions()) +
             " columns";
  }
  log.log(1, "Fleet aggregation (MILP_FLEET_AGG=1): %s; %d x %d becomes %d x %d with %lld shared times in %lld rows, %lld "
             "threshold rows, %lld loads in %lld rows, %lld rows for the fewest routes, %lld time rows left out; of the rows for "
             "one arc %lld certified, %lld not (left out); %lld rows, columns and entries looked at in %.3g s\n",
          sizes.c_str(), static_cast<int>(model.num_rows()), static_cast<int>(model.num_cols()), static_cast<int>(rel.num_rows()),
          static_cast<int>(rel.num_cols()), fleet.shared, fleet.shared_rows, fleet.threshold_rows, fleet.load_cols, fleet.load_rows,
          fleet.route_rows, fleet.left_out, fleet.certified, fleet.uncertified, looked, record->scan_s);
  // A known point of the model as read: without presolve MILP_DEBUG_SOL's is one too.
  const char* debug_point = std::getenv("MILP_DEBUG_SOL_ORIG");
  if (!debug_point && !params.presolve) debug_point = std::getenv("MILP_DEBUG_SOL");
  if (debug_point) {
    const std::vector<double> x = read_point(debug_point);
    if (x.size() == static_cast<size_t>(model.num_cols()) && model.violation(x).max() <= 1e-6) {
      const std::vector<double> y = fleet_agg_map(fleet, x);
      const double off = y.empty() ? kInf : std::max(rel.violation(y).max(), std::abs(rel.objective_value(y) - model.objective_value(x)));
      if (off > 1e-5 * std::max(1.0, std::abs(model.objective_value(x)))) {
        log.log(0, "DEBUG-SOL: the debug point is cut off by the fleet's relaxation (by %.3g)\n", off);
      }
    }
  }

  const Timer acting;
  const double sense = model.sense == ObjSense::Minimize ? 1.0 : -1.0;
  const double work_limit = params.deterministic && params.work_limit >= 0.0 ? params.work_limit : kInf;
  auto work_left = [&] { return work_limit - static_cast<double>(work::now() - work_start); };
  SolverParams inner = params;
  inner.on_incumbent = nullptr;
  inner.offered = nullptr;  // a point of the model: the relaxation and the split into routes have other columns
  inner.trace_incumbents = false;
  inner.duals = 0;
  inner.verbosity = std::max(0, params.verbosity - 1);
  // (Not below 0: less than no work is no limit.)
  const double most_time = std::clamp(kShare * seconds_left(params, timer), 0.0, kMostTime);
  const bool timed = !is_finite(work_limit) && is_finite(params.time_limit);
  const double most_work = std::clamp(kShare * work_left(), 0.0, timed ? kMostWorkTimed : kMostWork);
  const long long work_acting = work::now();
  // `part` of the budget, or all that is left of it where that is more. The clock counts where the solve is not deterministic.
  auto limit_solve = [&](SolverParams& p, double part, bool rest) {
    p.time_limit = seconds_left(params, timer);
    if (params.deterministic) {
      p.work_limit = std::max(part * most_work, rest ? most_work - static_cast<double>(work::now() - work_acting) : 0.0);
    } else {
      p.time_limit = std::min(p.time_limit, std::max(part * most_time, rest ? most_time - acting.elapsed() : 0.0));
    }
  };
  limit_solve(inner, 1.0 - kSplitPart, false);
  const SolveResult whole = solve(rel, inner);
  out.nodes = whole.stats.nodes, out.lp_iterations = whole.stats.lp_iterations;
  char value[40] = "none";
  if (whole.has_solution) std::snprintf(value, sizeof value, "%.12g", whole.objective);
  log.log(1, "Fleet aggregation: the relaxation is %s: best %s, bound %.12g, %lld nodes, %.3g s\n", to_string(whole.status), value,
          whole.bound, whole.stats.nodes, acting.elapsed());
  const bool infeasible = whole.status == Status::Infeasible || whole.status == Status::InfeasibleOrUnbounded;
  if (!infeasible && whole.status != Status::Unbounded && whole.status != Status::NumericalError && is_finite(whole.bound)) {
    out.bound = whole.bound;
    if (broken == 7) *out.bound += sense * (1.0 + std::abs(whole.bound));
  }

  // Back to the vehicles.
  std::vector<double> x;
  double objective = kInf;
  const char* lifted = "nothing to split into routes";
  auto stopped = [&] {
    return interrupted()                     ? Status::Interrupted
           : seconds_left(params, timer) <= 0.0 ? Status::TimeLimit
           : work_left() <= 0.0              ? Status::IterationLimit
                                             : Status::Unknown;
  };
  if (whole.has_solution && stopped() == Status::Unknown) {
    lifted = "no routes of single vehicles for it";
    FleetLift lift;
    const bool possible = fleet_agg_lift(model, fleet, whole.x, &lift);
    work::add(model.num_cols() + model.num_rows() + model.num_nonzeros());
    if (possible) {
      SolverParams small = inner;
      small.threads = 1, small.racing = 1;
      small.mip_rel_gap = 0.0;
      limit_solve(small, kSplitPart, true);
      const SolveResult r = solve(lift.model, small);
      out.nodes += r.stats.nodes, out.lp_iterations += r.stats.lp_iterations;
      if (r.has_solution) {
        x = std::move(lift.base);
        for (size_t i = 0; i < lift.free.size(); ++i) {
          const Index j = lift.free[i];
          x[j] = is_integral_type(model.col_type[j]) ? std::round(r.x[i]) : r.x[i];
        }
        work::add(2LL * model.num_cols() + model.num_rows() + model.num_nonzeros());
        if (broken == 6) {  // one more arc into a node than out of it
          const FleetGroup& g = fleet.group[0];
          x[g.col[0][static_cast<size_t>(std::find(g.arc.begin(), g.arc.end(), 1) - g.arc.begin())]] += 1.0;
        }
        if (answer_holds(model, x)) {
          objective = model.objective_value(x);
          lifted = "";
          found(x, objective);
        } else {
          lifted = "its routes miss the model's rows";
          x.clear();
        }
      }
    }
  }
  double open = x.empty() || !out.bound ? kInf : sense * (objective - *out.bound);
  if (open < -1e-5 * std::max(1.0, std::abs(objective))) {  // no tolerance: the relaxation is not one, whatever the reason
    log.log(1, "Fleet aggregation: the point %.12g is better than the bound %.12g, which is dropped\n", objective, *out.bound);
    out.bound.reset();
    open = kInf;
  }
  // Without a point nothing is: a gap relative to no objective is no gap.
  const bool proven = whole.status == Status::Optimal && !x.empty() && is_finite(open) &&
                      open <= std::max(params.mip_abs_gap, params.mip_rel_gap * std::abs(objective));
  const Status limit = proven ? Status::Unknown : stopped();
  ++(proven ? g_proven : limit != Status::Unknown ? g_stopped : x.empty() ? g_no_point : g_open);
  record->action_s = acting.elapsed();
  record->work = work::now() - work_start;
  record->constructed = !x.empty();
  record->accepted = proven;
  record->budget_exhausted = whole.status != Status::Optimal && !infeasible;
  record->fallbacks = !proven && limit == Status::Unknown;
  if (x.empty()) std::snprintf(value, sizeof value, "none");
  else std::snprintf(value, sizeof value, "%.12g", objective);
  log.log(1, "Fleet aggregation: point of the model %s%s%s%s; %s, %.3g s\n", value, *lifted ? " (" : "", lifted, *lifted ? ")" : "",
          proven ? "optimal" : limit != Status::Unknown ? to_string(limit) : "the ordinary solve goes on", record->action_s);
  if (record->fallbacks) {
    if (is_finite(work_limit)) out.work_limit = std::max(0.0, work_left());
    out.point = std::move(x);
    return out;
  }
  SolveResult r;
  r.status = proven ? Status::Optimal : limit;
  r.stats = whole.stats;
  r.stats.nodes = out.nodes, r.stats.lp_iterations = out.lp_iterations;
  if (out.bound) r.bound = *out.bound;
  else if (sense < 0.0) r.bound = kInf;
  if (!x.empty()) {
    r.has_solution = true;
    r.objective = objective;
    r.x = std::move(x);
    r.bound = sense * std::min(sense * r.bound, sense * objective);
  }
  r.stats.time = timer.elapsed();
  out.answer = std::move(r);
  return out;
}

}  // namespace milp
