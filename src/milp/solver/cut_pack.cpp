#include "milp/solver/cut_pack.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "milp/core/interrupt.hpp"
#include "milp/core/memory.hpp"
#include "milp/core/work.hpp"
#include "milp/solver/recogniser_log.hpp"

namespace milp {

namespace {

std::atomic<long long> g_looked{0}, g_tried{0}, g_proven{0}, g_capped{0}, g_stopped{0}, g_refused{0};

// What a row is, from its sides and then from its columns.
enum class Kind : uint8_t {
  Inequality,  // one side: an XOR row or an activation row
  Equation,    // side 0: a fixed vertex; 1 or -1: an edge
  Xor,
  Activation,
  Edge,
  Pin,
};

// What a column is, from the kinds of its rows.
enum class Role : uint8_t { None, Activation, Edge, Vertex, Slack };

std::vector<double> read_point(const char* file) {
  std::vector<double> x;
  if (std::FILE* fp = std::fopen(file, "r")) {
    double v;
    while (std::fscanf(fp, "%lf", &v) == 1) x.push_back(v);
    std::fclose(fp);
  }
  return x;
}

// The vector of `basis` (a reduced basis by pivots, the lowest edge of each vector) whose XOR is `v`, as the XOR of the
// combinations of these vectors in *combo; false if v is not in the span.
bool combine(const std::vector<uint64_t>& basis, const std::vector<uint64_t>& combos, uint64_t v, uint64_t* combo) {
  uint64_t sum = 0, c = 0;
  for (size_t k = 0; k < basis.size(); ++k) {
    if (v >> std::countr_zero(basis[k]) & 1) {
      sum ^= basis[k];
      c ^= combos[k];
    }
  }
  *combo = c;
  return sum == v;
}

}  // namespace

int cut_pack_mode() {
  const char* v = std::getenv("MILP_CUT_PACK");
  return !v || !*v ? 1 : std::clamp(std::atoi(v), 0, 1);
}

int cut_pack_break() {
  const char* v = std::getenv("MILP_DEBUG_CUT_PACK");
  return !v || !*v ? 0 : std::atoi(v);
}

long long cut_pack_debug_scans() {
  const char* v = std::getenv("MILP_DEBUG_CUT_PACK_SCANS");
  return !v || !*v ? 0 : std::max(0LL, std::atoll(v));
}

int cut_pack_debug_greedy() {
  const char* v = std::getenv("MILP_DEBUG_CUT_PACK_GREEDY");
  return !v || !*v ? 0 : std::clamp(std::atoi(v), 0, static_cast<int>(CutPackInstance::kMaxSlots));
}

CutPackCounts cut_pack_counts() {
  return {g_looked.load(), g_tried.load(), g_proven.load(), g_capped.load(), g_stopped.load(), g_refused.load()};
}

long long CutPackInstance::bytes() const {
  long long b = static_cast<long long>(sizeof(Index)) * (slots + edges + slots * edges);
  for (Index s = 0; s < slots; ++s) {
    b += static_cast<long long>(sizeof(Index) * free_vertices[s].size() + 2 * sizeof(uint64_t) * basis[s].size());
  }
  return b;
}

bool cut_pack_read(const Model& model, CutPackInstance* out, const char** reason, long long* looked, int broken) {
  long long seen = 0;
  auto no = [&](const char* why) {
    *reason = why;
    *looked = seen;
    return false;
  };
  using In = CutPackInstance;
  const Index cols = model.num_cols(), rows = model.num_rows();
  const long long entries = model.A.nnz();
  // R = 4 S m + 2 S + m rows and Z = 14 S m + 2 S + m entries: S m = (Z - R) / 10 and 2 S + m = R - 4 S m.
  const long long products = (entries - rows) / 10, sum = rows - 4 * products;
  bool shape = false;
  for (long long s = In::kMinSlots; s <= In::kMaxSlots && entries > rows && (entries - rows) % 10 == 0; ++s) {
    const long long m = sum - 2 * s;
    shape |= m >= In::kMinEdges && m <= In::kMaxEdges && s * m == products;
  }
  if (!shape) return no("not the numbers of rows and entries of 2 to 64 slots of a graph of 2 to 63 edges");
  if (model.sense != ObjSense::Minimize) return no("not a minimization");
  if (model.obj_offset != 0.0) return no("an objective constant");
  if (!model.objectives.empty() || model.has_quadratic() || model.has_quadratic_rows() || !model.sos.empty() ||
      !model.indicators.empty()) {
    return no("not a linear model with one objective");
  }

  // The columns: their types, bounds and costs. The columns of cost -1 are the slots.
  Index slots = 0;
  for (Index j = 0; j < cols; ++j) {
    ++seen;
    if (is_semi_type(model.col_type[j]) || !is_integral_type(model.col_type[j])) return no("a column that is not integer");
    if (!(model.col_lb[j] == 0.0 && model.col_ub[j] == 1.0)) return no("a column whose bounds are not 0 and 1");
    if (model.obj[j] == -1.0) {
      ++slots;
    } else if (!(model.obj[j] == 0.0)) {
      return no("a cost that is not 0 or -1");
    }
  }
  const long long edges = sum - 2 * slots;
  if (slots < In::kMinSlots || slots > In::kMaxSlots || edges < In::kMinEdges || edges > In::kMaxEdges ||
      slots * edges != products) {
    return no("not as many columns of cost -1 as the rows and entries have slots");
  }
  const Index S = slots, m = static_cast<Index>(edges);

  // The rows' sides: as "a z <= side" (sign -1 for a row ">= lb"), an equation as it is.
  std::vector<Kind> kind(static_cast<size_t>(rows));
  std::vector<int8_t> sign(static_cast<size_t>(rows), 1);
  std::vector<double> side(static_cast<size_t>(rows));
  for (Index i = 0; i < rows; ++i) {
    ++seen;
    const double lb = model.row_lb[i], ub = model.row_ub[i];
    if (lb == ub) {
      if (!(lb == 0.0 || lb == 1.0 || lb == -1.0)) return no("an equation whose side is not 0, 1 or -1");
      kind[i] = Kind::Equation;
      side[i] = lb;
    } else if (lb == -kInf && is_finite(ub)) {
      kind[i] = Kind::Inequality;
      side[i] = ub;
    } else if (ub == kInf && is_finite(lb)) {
      kind[i] = Kind::Inequality;
      sign[i] = -1;
      side[i] = -lb;
    } else {
      return no("a row with two sides or none");
    }
  }

  // The entries: 1 or -1, each row's count. The activation rows: those of the columns of cost -1, "x <= ..." with side 0.
  std::vector<Index> count(static_cast<size_t>(rows), 0);
  std::vector<Index> slot_of_row(static_cast<size_t>(rows), -1);
  CutPackInstance in;
  in.slots = S;
  in.edges = m;
  in.cols = cols;
  for (Index j = 0; j < cols; ++j) {
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      ++seen;
      const Index i = model.A.index[k];
      if (i < 0 || i >= rows) return no("an entry outside the rows");
      if (!(model.A.value[k] == 1.0 || model.A.value[k] == -1.0)) return no("an entry that is not 1 or -1");
      ++count[i];
    }
    if (model.obj[j] != -1.0) continue;
    if (model.A.end(j) - model.A.begin(j) != 1) return no("a column of cost -1 with another number of entries than 1");
    const Index k = model.A.begin(j), i = model.A.index[k];
    if (kind[i] != Kind::Inequality || side[i] != 0.0 || sign[i] * model.A.value[k] != 1.0) {
      return no("a column of cost -1 that is not x in a row \"x <= ...\" with side 0");
    }
    if (slot_of_row[i] >= 0) return no("two columns of cost -1 in one row");
    slot_of_row[i] = static_cast<Index>(in.activation.size());
    in.activation.push_back(j);
    kind[i] = Kind::Activation;
  }
  // Each row's kind, its count of entries and side.
  Index xors = 0, edge_rows = 0, pins = 0;
  std::vector<Index> edge_of_row(static_cast<size_t>(rows), -1);
  std::vector<Index> xor_of_row(static_cast<size_t>(rows), -1);
  for (Index i = 0; i < rows; ++i) {
    ++seen;
    switch (kind[i]) {
      case Kind::Activation:
        if (count[i] != m + 1) return no("an activation row with another number of entries than the edges and 1");
        break;
      case Kind::Inequality:
        if (count[i] != 3) return no("an inequality without x that has another number of entries than 3");
        if (broken != 4 && !(side[i] == 0.0 || side[i] == 2.0)) return no("an XOR row whose side is not 0 or 2");
        kind[i] = Kind::Xor;
        xor_of_row[i] = xors++;
        break;
      default:
        if (side[i] == 0.0) {
          if (count[i] != 1) return no("an equation with side 0 and another number of entries than 1");
          kind[i] = Kind::Pin;
          ++pins;
        } else {
          if (count[i] != S + 1) return no("an equation with side 1 and another number of entries than the slots and 1");
          kind[i] = Kind::Edge;
          edge_of_row[i] = edge_rows++;
        }
    }
  }
  if (xors != 4 * S * m || edge_rows != m || pins != S) {
    return no("not 4 S m XOR rows, m edge equations and S fixed vertices");
  }

  // The columns' roles, from the kinds of their rows. An edge column: its activation row, its edge equation and four XOR
  // rows. A slack: an edge equation only. A vertex: XOR rows, at most one fixed vertex's equation.
  std::vector<Role> role(static_cast<size_t>(cols), Role::None);
  in.edge_col.assign(static_cast<size_t>(S) * static_cast<size_t>(m), -1);
  in.slack.assign(static_cast<size_t>(m), -1);
  std::vector<std::array<Index, 3>> xor_cols(static_cast<size_t>(xors), {-1, -1, -1});
  std::vector<std::array<int8_t, 3>> xor_coefs(static_cast<size_t>(xors), {0, 0, 0});
  std::vector<uint8_t> xor_fill(static_cast<size_t>(xors), 0);
  Index edge_cols = 0;
  for (Index j = 0; j < cols; ++j) {
    std::array<Index, 6> by_kind{};  // per Kind
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      const Index i = model.A.index[k];
      ++by_kind[static_cast<size_t>(kind[i])];
      if (kind[i] == Kind::Xor) {
        const Index x = xor_of_row[i];
        xor_cols[x][xor_fill[x]] = j;
        xor_coefs[x][xor_fill[x]++] = static_cast<int8_t>(sign[i] * model.A.value[k]);
      } else if (kind[i] == Kind::Edge && model.A.value[k] != side[i]) {
        return no("an edge equation whose entries are not all its side");
      }
    }
    seen += model.A.end(j) - model.A.begin(j);
    const Index n_xor = by_kind[static_cast<size_t>(Kind::Xor)], n_act = by_kind[static_cast<size_t>(Kind::Activation)];
    const Index n_edge = by_kind[static_cast<size_t>(Kind::Edge)], n_pin = by_kind[static_cast<size_t>(Kind::Pin)];
    if (model.obj[j] == -1.0) {
      role[j] = Role::Activation;
    } else if (n_act == 1 && n_edge == 1 && n_xor == 4 && n_pin == 0 && model.A.end(j) - model.A.begin(j) == 6) {
      role[j] = Role::Edge;
      Index slot = -1, edge = -1;
      for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
        const Index i = model.A.index[k];
        if (kind[i] == Kind::Activation) {
          if (sign[i] * model.A.value[k] != -1.0) return no("an activation row that is not \"x <= sum of edges\"");
          slot = slot_of_row[i];
        }
        if (kind[i] == Kind::Edge) edge = edge_of_row[i];
      }
      Index& at = in.edge_col[static_cast<size_t>(slot) * static_cast<size_t>(m) + static_cast<size_t>(edge)];
      if (at >= 0) return no("two edge columns of one slot in one edge equation");
      at = j;
      ++edge_cols;
    } else if (n_edge == 1 && model.A.end(j) - model.A.begin(j) == 1) {
      role[j] = Role::Slack;
      Index& at = in.slack[static_cast<size_t>(edge_of_row[model.A.index[model.A.begin(j)]])];
      if (at >= 0) return no("two slacks in one edge equation");
      at = j;
    } else if (n_xor >= 1 && n_act == 0 && n_edge == 0 && n_pin <= 1) {
      role[j] = Role::Vertex;
    } else {
      return no("a column that is no activation, edge, vertex or slack of a slot");
    }
  }
  // S m edge columns, one of each slot in each edge equation, so each activation row has one of each edge equation (it has
  // m entries besides x, all edge columns) and each edge equation one of each slot and its slack.
  if (edge_cols != S * m) return no("not S m edge columns");

  // Each edge column's four XOR rows: the same two vertices, the four odd sets once each, and these rows have one edge
  // column. So the 4 S m XOR rows are those of the edge columns, each once.
  std::vector<Index> vertex_slot(static_cast<size_t>(cols), -1);
  std::vector<std::array<Index, 2>> ends(static_cast<size_t>(S) * static_cast<size_t>(m));
  for (Index s = 0; s < S; ++s) {
    for (Index e = 0; e < m; ++e) {
      const Index y = in.edge_col[static_cast<size_t>(s) * static_cast<size_t>(m) + static_cast<size_t>(e)];
      Index a = -1, b = -1;
      uint32_t sets = 0;
      for (Index k = model.A.begin(y); k < model.A.end(y); ++k) {
        const Index i = model.A.index[k];
        if (kind[i] != Kind::Xor) continue;
        const Index x = xor_of_row[i];
        seen += 3;
        // The row's columns: y and two vertices, ordered by column.
        std::array<Index, 3> c = xor_cols[x];
        std::array<int8_t, 3> v = xor_coefs[x];
        int at_y = -1;
        for (int t = 0; t < 3; ++t) {
          if (c[t] == y) {
            if (at_y >= 0) return no("two entries of an edge column in one XOR row");
            at_y = t;
          } else if (role[c[t]] != Role::Vertex) {
            return no("an XOR row with two edge columns or no vertex");
          }
        }
        const int p = at_y == 0 ? 1 : 0, q = at_y == 2 ? 1 : 2;
        Index u = c[p], w = c[q];
        int8_t cu = v[p], cw = v[q];
        if (u == w) return no("an XOR row with one vertex twice");
        if (u > w) std::swap(u, w), std::swap(cu, cw);
        if (a < 0) a = u, b = w;
        if (u != a || w != b) return no("XOR rows of an edge column with other vertices");
        // The odd set: bit 0 y, bit 1 the lower vertex, bit 2 the other.
        const uint32_t set = (v[at_y] > 0 ? 1u : 0u) | (cu > 0 ? 2u : 0u) | (cw > 0 ? 4u : 0u);
        const int size = std::popcount(set);
        if (size % 2 == 0) return no("an XOR row whose positive entries are not an odd set");
        if (broken != 4 && side[i] != static_cast<double>(size - 1)) return no("an XOR row whose side is not its set's size less 1");
        if (sets >> set & 1) return no("two XOR rows of an edge column with the same signs");
        sets |= 1u << set;
      }
      if (sets != (1u << 1 | 1u << 2 | 1u << 4 | 1u << 7)) return no("an edge column without its four XOR rows");
      for (const Index u : {a, b}) {
        if (vertex_slot[u] >= 0 && vertex_slot[u] != s) return no("a vertex column in two slots");
        vertex_slot[u] = s;
      }
      ends[static_cast<size_t>(s) * static_cast<size_t>(m) + static_cast<size_t>(e)] = {a, b};
    }
  }

  // The fixed vertices: one per slot.
  std::vector<Index> fixed(static_cast<size_t>(S), -1);
  for (Index j = 0; j < cols; ++j) {
    if (role[j] != Role::Vertex) continue;
    ++seen;
    if (vertex_slot[j] < 0) return no("a vertex column in no edge column's XOR rows");
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      if (kind[model.A.index[k]] != Kind::Pin) continue;
      if (fixed[vertex_slot[j]] >= 0) return no("two fixed vertices in one slot");
      fixed[vertex_slot[j]] = j;
    }
  }
  for (Index s = 0; s < S; ++s) {
    if (fixed[s] < 0) return no("a slot without a fixed vertex");
  }

  // Each slot's free vertices, their incidence vectors over the edges, and the reduced basis of these.
  in.free_vertices.assign(static_cast<size_t>(S), {});
  std::vector<Index> local(static_cast<size_t>(cols), -1);
  for (Index j = 0; j < cols; ++j) {
    if (role[j] != Role::Vertex || fixed[vertex_slot[j]] == j) continue;
    std::vector<Index>& f = in.free_vertices[vertex_slot[j]];
    if (f.size() == 64) return no("a slot of more than 64 vertices, so of a rank above 19");
    local[j] = static_cast<Index>(f.size());
    f.push_back(j);
  }
  seen += cols;
  in.basis.assign(static_cast<size_t>(S), {});
  in.combo.assign(static_cast<size_t>(S), {});
  for (Index s = 0; s < S; ++s) {
    std::vector<uint64_t> incidence(in.free_vertices[s].size(), 0);
    for (Index e = 0; e < m; ++e) {
      for (const Index u : ends[static_cast<size_t>(s) * static_cast<size_t>(m) + static_cast<size_t>(e)]) {
        if (local[u] >= 0) incidence[static_cast<size_t>(local[u])] ^= uint64_t{1} << e;
      }
    }
    std::vector<uint64_t>& basis = in.basis[s];
    std::vector<uint64_t>& combo = in.combo[s];
    for (size_t v = 0; v < incidence.size(); ++v) {
      uint64_t r = incidence[v], c = uint64_t{1} << v;
      for (size_t k = 0; k < basis.size(); ++k) {
        if (r >> std::countr_zero(basis[k]) & 1) r ^= basis[k], c ^= combo[k];
      }
      seen += static_cast<long long>(basis.size());
      if (r == 0) continue;
      // The new pivot out of the others, then in its place by pivots.
      const int pivot = std::countr_zero(r);
      for (size_t k = 0; k < basis.size(); ++k) {
        if (basis[k] >> pivot & 1) basis[k] ^= r, combo[k] ^= c;
      }
      size_t at = 0;
      while (at < basis.size() && std::countr_zero(basis[at]) < pivot) ++at;
      basis.insert(basis.begin() + static_cast<std::ptrdiff_t>(at), r);
      combo.insert(combo.begin() + static_cast<std::ptrdiff_t>(at), c);
      if (basis.size() > static_cast<size_t>(In::kMaxRank)) return no("a rank above 19");
    }
    if (broken == 2 ? basis.size() != in.basis[0].size() : basis != in.basis[0]) {
      return no("slots whose cuts are not the same");
    }
  }
  in.rank = static_cast<int>(in.basis[0].size());
  *out = std::move(in);
  *reason = "";
  *looked = seen;
  return true;
}

std::vector<double> cut_pack_point(const CutPackInstance& in, const std::vector<uint64_t>& cuts) {
  std::vector<double> x(static_cast<size_t>(in.cols), 0.0);
  std::vector<bool> taken(static_cast<size_t>(in.slots), false);
  uint64_t used = 0;
  for (const uint64_t cut : cuts) {
    if (cut == 0 || (cut & used) != 0) return {};
    used |= cut;
    // The first slot not taken whose span has it (with equal spans: the next slot).
    Index s = 0;
    uint64_t combo = 0;
    while (s < in.slots && (taken[s] || !combine(in.basis[s], in.combo[s], cut, &combo))) ++s;
    if (s == in.slots) return {};
    taken[s] = true;
    x[in.activation[s]] = 1.0;
    for (size_t v = 0; v < in.free_vertices[s].size(); ++v) {
      if (combo >> v & 1) x[in.free_vertices[s][v]] = 1.0;
    }
    for (Index e = 0; e < in.edges; ++e) {
      if (cut >> e & 1) x[in.edge_col[static_cast<size_t>(s) * static_cast<size_t>(in.edges) + static_cast<size_t>(e)]] = 1.0;
    }
  }
  for (Index e = 0; e < in.edges; ++e) {
    if (!(used >> e & 1)) x[in.slack[e]] = 1.0;
  }
  return x;
}

std::vector<uint64_t> cut_pack_cuts(const CutPackInstance& in, const std::vector<double>& x, bool* ok) {
  constexpr double kTol = 1e-6;
  *ok = false;
  auto one = [&](Index j) { return std::abs(x[j] - 1.0) <= kTol; };
  for (const double v : x) {
    if (!(std::abs(v) <= kTol || std::abs(v - 1.0) <= kTol)) return {};  // a NaN as well
  }
  std::vector<uint64_t> cuts;
  for (Index s = 0; s < in.slots; ++s) {
    if (static_cast<size_t>(in.activation[s]) >= x.size()) return {};
    if (!one(in.activation[s])) continue;
    uint64_t cut = 0;
    for (Index e = 0; e < in.edges; ++e) {
      const Index y = in.edge_col[static_cast<size_t>(s) * static_cast<size_t>(in.edges) + static_cast<size_t>(e)];
      if (static_cast<size_t>(y) >= x.size()) return {};
      if (one(y)) cut |= uint64_t{1} << e;
    }
    cuts.push_back(cut);
  }
  *ok = true;
  return cuts;
}

namespace {

class Search {
 public:
  Search(const CutPackInstance& in, const CutPackOptions& options)
      : opt_(options), basis_(in.basis[0]), rank_(in.rank), edges_(in.edges),
        most_(std::min<int>(static_cast<int>(in.slots), in.rank)) {}

  CutPackResult run() {
    r_.end = asked() ? CutPackEnd::Stopped : search();
    if (opt_.broken == 3 && r_.end == CutPackEnd::Scans && !r_.best.empty()) r_.end = CutPackEnd::Complete;
    if (r_.end == CutPackEnd::Complete) lose("end of the search", static_cast<int>(r_.best.size()) + 1);
    charge();
    return std::move(r_);
  }

 private:
  enum class Found { Yes, No, Scans, Stopped };

  bool asked() const { return opt_.stop && opt_.stop(); }

  // A vector of the enumeration is about four units of work (~1 ns, core/work.hpp), a vector looked at two and a step of
  // the search four and its rank bound half the square of the rank.
  void charge() {
    const long long w = 4 * r_.vectors + 2 * r_.scans + step_ * r_.calls;
    work::add(w - charged_);
    charged_ = w;
  }

  // Every kPoll units of the searches' work: charged, and the limits asked. True: stop.
  bool polled() {
    poll_ = CutPackOptions::kPoll;
    charge();
    return asked();
  }

  // The witness is lost where a step excludes the packings of `count` vectors while it has that many.
  void lose(const char* step, int count) {
    if (has_witness_ && !r_.lost && count <= static_cast<int>(witness_.size())) r_.lost = step;
  }

  // Every nonzero vector of the span by the Gray code over the basis, twice: first the counts of each size, then each in
  // its place. Ordered by size, and within a size as enumerated.
  void enumerate() {
    const uint64_t n = (uint64_t{1} << rank_) - 1;
    std::array<size_t, 66> first{};
    uint64_t v = 0;
    for (uint64_t i = 1; i <= n; ++i) {
      v ^= basis_[static_cast<size_t>(std::countr_zero(i))];
      ++first[static_cast<size_t>(std::popcount(v)) + 1];
    }
    for (size_t s = 1; s < first.size(); ++s) first[s] += first[s - 1];
    for (size_t s = 0; s < 65; ++s) end_[s] = first[s + 1];
    vectors_.resize(static_cast<size_t>(n));
    v = 0;
    for (uint64_t i = 1; i <= n; ++i) {
      v ^= basis_[static_cast<size_t>(std::countr_zero(i))];
      vectors_[first[static_cast<size_t>(std::popcount(v))]++] = v;
    }
    r_.vectors = static_cast<long long>(n);
    charge();
  }

  CutPackEnd search() {
    enumerate();
    if (asked()) return CutPackEnd::Stopped;
    // The witness's vectors by their places, in increasing order.
    if (!opt_.witness.empty()) {
      has_witness_ = true;
      for (const uint64_t w : opt_.witness) {
        const auto at = std::find(vectors_.begin(), vectors_.end(), w);
        if (at == vectors_.end()) {
          lose("enumeration of the cuts", 0);
          has_witness_ = false;
          break;
        }
        witness_.push_back(static_cast<size_t>(at - vectors_.begin()));
      }
      std::sort(witness_.begin(), witness_.end());
    }
    // The greedy packing from the smallest.
    std::vector<uint64_t> greedy;
    uint64_t used = 0;
    const int most_greedy = std::min(most_, std::max(1, opt_.greedy));
    for (size_t k = 0; k < vectors_.size() && static_cast<int>(greedy.size()) < most_greedy; ++k) {
      ++r_.scans;
      if ((vectors_[k] & used) == 0) {
        used |= vectors_[k];
        greedy.push_back(vectors_[k]);
      }
    }
    r_.greedy = static_cast<int>(greedy.size());
    charge();
    if (!take(greedy)) return CutPackEnd::Refused;
    if (asked()) return CutPackEnd::Stopped;
    // Each larger count, while there is a packing of it.
    const long long cap = opt_.scans;
    for (int t = r_.greedy + 1; t <= most_; ++t) {
      chosen_.assign(static_cast<size_t>(t), 0);
      target_ = t;
      switch (find(t, 0, edges_, 0, true, cap)) {
        case Found::Yes:
          if (!take(chosen_)) return CutPackEnd::Refused;
          if (asked()) return CutPackEnd::Stopped;
          break;
        case Found::No: return CutPackEnd::Complete;
        case Found::Scans: return CutPackEnd::Scans;
        case Found::Stopped: return CutPackEnd::Stopped;
      }
    }
    return CutPackEnd::Complete;  // as many as min(S, rank)
  }

  bool take(const std::vector<uint64_t>& cuts) {
    if (opt_.accept && !opt_.accept(cuts)) return false;
    r_.best = cuts;
    return true;
  }

  // The dimension of the vectors of the span that are 0 on `used`: the rank less that of the basis cut down to `used`. In
  // *any one of them (0 if there is none).
  int free_dimension(uint64_t used, uint64_t* any) {
    std::array<uint64_t, CutPackInstance::kMaxRank> part{}, whole{};
    int independent = 0, dimension = 0;
    *any = 0;
    for (const uint64_t b : basis_) {
      uint64_t p = b & used, w = b;
      for (int k = 0; k < independent; ++k) {
        if (p >> std::countr_zero(part[k]) & 1) p ^= part[k], w ^= whole[k];
      }
      if (p == 0) {
        ++dimension;
        if (*any == 0) *any = w;
      } else {
        part[independent] = p, whole[independent] = w;
        ++independent;
      }
    }
    return dimension;
  }

  // k more vectors from place `from` on, disjoint from `used`, with `free` edges outside it. follows: the vectors chosen so
  // far are the witness's first ones.
  //   The rank bound: k disjoint nonzero vectors are independent, and with those chosen so far they are 0 on `used`. So
  // there are k such vectors only if these vectors of the span have a dimension of k at least. For the last one (k = 1)
  // any of them will do, and the bound finds one.
  //   The size bound: the next vector is the smallest of the k, as they come in increasing order, so it has floor(free /
  // k) edges at most.
  Found find(int k, uint64_t used, int free, size_t from, bool follows, long long cap) {
    ++r_.calls;
    if ((poll_ -= step_) <= 0 && polled()) return Found::Stopped;
    const int depth = target_ - k;
    const bool on_witness = follows && has_witness_ && static_cast<size_t>(depth) < witness_.size();
    uint64_t any = 0;
    if (free_dimension(used, &any) < k + (opt_.broken == 5 ? 1 : 0)) {
      if (on_witness) lose("rank bound", target_);
      return Found::No;
    }
    if (k == 1) {
      chosen_[static_cast<size_t>(depth)] = any;
      return Found::Yes;
    }
    const int largest = free / (opt_.broken == 1 ? k + 1 : k);
    const size_t end = largest <= 0 ? 0 : end_[static_cast<size_t>(std::min(largest, 64))];
    for (size_t at = from; at < end; ++at) {
      if (scans_ >= cap) return Found::Scans;
      ++scans_;
      ++r_.scans;
      if ((poll_ -= 2) <= 0 && polled()) return Found::Stopped;
      const uint64_t v = vectors_[at];
      if (v & used) continue;
      chosen_[static_cast<size_t>(depth)] = v;
      const Found f = find(k - 1, used | v, free - std::popcount(v), at + 1, on_witness && witness_[depth] == at, cap);
      if (f != Found::No) return f;
    }
    // The witness's next vector is beyond the bound: the first step that excludes it.
    if (on_witness && witness_[depth] >= end) lose("size bound", target_);
    return Found::No;
  }

  const CutPackOptions& opt_;
  const std::vector<uint64_t>& basis_;
  const int rank_, edges_, most_;
  const long long step_ = 4 + rank_ * rank_ / 2;  // the work of a step
  std::vector<uint64_t> vectors_;
  std::array<size_t, 65> end_{};  // per size s, the place after the last vector of size s at most
  std::vector<uint64_t> chosen_;
  std::vector<size_t> witness_;
  int target_ = 0;
  long long scans_ = 0, poll_ = CutPackOptions::kPoll, charged_ = 0;
  bool has_witness_ = false;
  CutPackResult r_;
};

}  // namespace

CutPackResult cut_pack_search(const CutPackInstance& in, const CutPackOptions& options) {
  return Search(in, options).run();
}

CutPackAttempt cut_pack_solve(const Model& model, const SolverParams& params, const std::vector<double>& start,
                              const Timer& timer, const Logger& log,
                              const std::function<void(const std::vector<double>&, double)>& found, CutPackRecord* record) {
  const int mode = cut_pack_mode(), broken = cut_pack_break();
  const long long work_start = work::now();
  CutPackAttempt out;
  out.work_limit = params.work_limit;
  record->attempts = record->early_rejects = 1;
  // What the attempt has no answer for goes to the ordinary solve, by name.
  const char* reason = !start.empty()                ? "a start is given"
                       : std::getenv("MILP_CUTOFF") ? "MILP_CUTOFF is set"
                       : params.presolve && (std::getenv("MILP_PRESOLVE_ONLY") || std::getenv("MILP_PRESOLVE_DUMP") ||
                                             std::getenv("MILP_PRESOLVE_CHECK")) ? "a tool of the presolve is asked for"
                       : params.duals >= 2    ? "duals are asked for"
                       : params.node_limit >= 0 ? "a node limit, which the search's steps have no count in"
                                                : "";
  if (*reason) {
    log.log(recogniser_level("MILP_CUT_PACK", false), "Cut packing (MILP_CUT_PACK=%d): not tried: %s\n", mode, reason);
    return out;
  }
  ++g_looked;
  const Timer reading;
  CutPackInstance in;
  long long looked = 0;
  bool eligible = cut_pack_read(model, &in, &reason, &looked, broken);
  work::add(looked);
  record->scan_s = reading.elapsed();
  record->work = work::now() - work_start;
  if (eligible) {
    record->early_rejects = 0, record->recognized = 1;
    // The vectors of the span, the instance, and a point with its rows' sums. The memory limit as the search reads it:
    // deterministic mode by what the solve holds, not by what is resident.
    record->peak_scratch_bytes = static_cast<long long>(sizeof(uint64_t)) * ((1LL << in.rank) - 1) + in.bytes() +
                                 static_cast<long long>(sizeof(double)) * (model.num_cols() + model.num_rows());
    const long long limit = static_cast<long long>(params.mem_limit_mb) * (1LL << 20) / 20 * 19;
    if (record->peak_scratch_bytes > limit - (params.deterministic ? 0 : resident_bytes())) {
      eligible = false;
      reason = "not enough memory";
      record->budget_exhausted = record->fallbacks = 1;
    }
  }
  char what[120] = "";
  if (eligible) {
    std::snprintf(what, sizeof what, "%d slots of a graph of %d edges, the same cuts of rank %d", static_cast<int>(in.slots),
                  static_cast<int>(in.edges), in.rank);
  }
  log.log(recogniser_level("MILP_CUT_PACK", record->recognized > 0),
          "Cut packing (MILP_CUT_PACK=%d): %s%s; %lld rows, columns and entries looked at in %.1f us\n", mode,
          eligible ? "" : "not tried: ", eligible ? what : reason, looked, 1e6 * record->scan_s);
  if (!eligible) return out;

  const Timer searching;
  ++g_tried;
  CutPackOptions options;
  options.broken = broken;
  if (const long long n = cut_pack_debug_scans(); n > 0) options.scans = n;
  if (const int n = cut_pack_debug_greedy(); n > 0) options.greedy = n;
  // A known point of the model as read: without presolve MILP_DEBUG_SOL's is one too. Its cuts are the witness.
  const char* debug_point = std::getenv("MILP_DEBUG_SOL_ORIG");
  if (!debug_point && !params.presolve) debug_point = std::getenv("MILP_DEBUG_SOL");
  if (debug_point) {
    const std::vector<double> x = read_point(debug_point);
    bool ok = false;
    if (x.size() == static_cast<size_t>(model.num_cols()) && model.violation(x).max() <= 1e-6) {
      options.witness = cut_pack_cuts(in, x, &ok);
    }
  }
  // The limits of the solve, in the search's order.
  Status stopped = Status::Unknown;
  const double work_limit = params.deterministic && params.work_limit >= 0.0 ? params.work_limit : kInf;
  options.stop = [&] {
    stopped = interrupted()                          ? Status::Interrupted
              : timer.elapsed() >= params.time_limit ? Status::TimeLimit
              : static_cast<double>(work::now() - work_start) >= work_limit ? Status::IterationLimit
                                                                            : Status::Unknown;
    return stopped != Status::Unknown;
  };
  const char* refused = "";
  std::vector<double> best;  // the best packing's point and its objective
  double objective = kInf;
  options.accept = [&](const std::vector<uint64_t>& cuts) {
    std::vector<double> x = cut_pack_point(in, cuts);
    work::add(2LL * model.num_cols() + model.num_rows() + model.A.nnz());
    if (x.empty()) {
      refused = ": a packing that does not lift to the slots";
      return false;
    }
    const double value = model.objective_value(x);
    if (model.violation(x).max() != 0.0) refused = ": a packing that misses the model's rows";
    if (value != -static_cast<double>(cuts.size())) refused = ": a packing of another objective";
    if (*refused) return false;
    best = std::move(x);
    objective = value;
    found(best, objective);
    return true;
  };
  const CutPackResult s = cut_pack_search(in, options);
  if (s.lost) log.log(0, "DEBUG-SOL: the debug point is cut off by the cut packing's %s\n", s.lost);
  const char* end = "";
  switch (s.end) {
    case CutPackEnd::Complete: ++g_proven, end = "no packing of one more cut, the best is optimal"; break;
    case CutPackEnd::Scans: ++g_capped, end = "the cap on cuts looked at, the ordinary solve goes on"; break;
    case CutPackEnd::Stopped: ++g_stopped, end = to_string(stopped); break;
    case CutPackEnd::Refused: ++g_refused, end = "nothing is concluded, the ordinary solve goes on"; break;
  }
  char value[40] = "none";
  if (!best.empty()) std::snprintf(value, sizeof value, "%.17g", objective);
  record->action_s = searching.elapsed();
  record->work = work::now() - work_start;
  record->accepted = s.end == CutPackEnd::Complete;
  record->constructed = !best.empty();
  record->budget_exhausted = s.end == CutPackEnd::Scans;
  record->fallbacks = s.end == CutPackEnd::Scans || s.end == CutPackEnd::Refused;
  log.log(1, "Cut packing: %s%s; best %s (greedy %d), %lld cuts, %lld looked at, %lld steps, %.3g s\n", end, refused,
          value, s.greedy, s.vectors, s.scans, s.calls, record->action_s);
  if (record->fallbacks) {
    // Nothing is proven. The best point holds the model, as a start of the caller's would have to.
    if (is_finite(work_limit)) out.work_limit = std::max(0.0, work_limit - static_cast<double>(record->work));
    out.point = std::move(best);
    return out;
  }
  SolveResult r;
  r.status = s.end == CutPackEnd::Complete ? Status::Optimal : stopped;
  if (!best.empty()) {
    r.has_solution = true;
    r.objective = objective;
    if (s.end == CutPackEnd::Complete) r.bound = r.stats.root_bound = objective;
    r.x = std::move(best);
  }
  r.stats.time = timer.elapsed();
  out.answer = std::move(r);
  return out;
}

}  // namespace milp
