#include "milp/solver/block_color.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <utility>

#include "milp/core/interrupt.hpp"
#include "milp/core/memory.hpp"
#include "milp/core/work.hpp"
#include "milp/solver/recogniser_log.hpp"

namespace milp {

namespace {

std::atomic<long long> g_looked{0}, g_tried{0}, g_proven{0}, g_capped{0}, g_stopped{0}, g_refused{0}, g_large{0};

std::vector<double> read_point(const char* file) {
  std::vector<double> x;
  if (std::FILE* fp = std::fopen(file, "r")) {
    double v;
    while (std::fscanf(fp, "%lf", &v) == 1) x.push_back(v);
    std::fclose(fp);
  }
  return x;
}

uint64_t edge_key(Index a, Index b) { return static_cast<uint64_t>(a) << 32 | static_cast<uint32_t>(b); }

// The graph of the edges (a < b each) into in: sorted, repeats merged. Returns the steps taken.
long long build_graph(ColorInstance& in, std::vector<uint64_t>& keys) {
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  const size_t n = static_cast<size_t>(in.objects);
  in.start.assign(n + 1, 0);
  for (const uint64_t key : keys) {
    ++in.start[static_cast<size_t>(key >> 32) + 1];
    ++in.start[static_cast<size_t>(key & 0xffffffffu) + 1];
  }
  for (size_t i = 0; i < n; ++i) in.start[i + 1] += in.start[i];
  in.adj.assign(2 * keys.size(), 0);
  std::vector<Index> fill(in.start.begin(), in.start.end() - 1);
  // In the order of the keys each object's neighbors come in order: the smaller ones first, as the second of their key.
  for (const uint64_t key : keys) {
    const Index a = static_cast<Index>(key >> 32), b = static_cast<Index>(key & 0xffffffffu);
    in.adj[static_cast<size_t>(fill[static_cast<size_t>(a)]++)] = b;
    in.adj[static_cast<size_t>(fill[static_cast<size_t>(b)]++)] = a;
  }
  return static_cast<long long>(keys.size()) * (std::bit_width(keys.size()) + 4) + static_cast<long long>(n);
}

}  // namespace

int block_color_mode() {
  const char* v = std::getenv("MILP_BLOCK_COLOR");
  return !v || !*v ? 1 : std::clamp(std::atoi(v), 0, 1);
}

int block_color_break() {
  const char* v = std::getenv("MILP_DEBUG_BLOCK_COLOR");
  return !v || !*v ? 0 : std::atoi(v);
}

long long block_color_debug_calls() {
  const char* v = std::getenv("MILP_DEBUG_BLOCK_COLOR_CALLS");
  return !v || !*v ? 0 : std::max(0LL, std::atoll(v));
}

BlockColorCounts block_color_counts() {
  return {g_looked.load(), g_tried.load(), g_proven.load(), g_capped.load(), g_stopped.load(), g_refused.load(),
          g_large.load()};
}

long long ColorInstance::bytes() const {
  return static_cast<long long>(sizeof(Index) * (activation.size() + choice.size() + start.size() + adj.size()));
}

ColorInstance block_color_graph(Index objects, const std::vector<std::pair<Index, Index>>& edges, Index colors,
                                Index clique) {
  ColorInstance in;
  if (objects < 0 || colors < 1 || colors > ColorInstance::kMaxColors) return in;
  std::vector<uint64_t> keys;
  keys.reserve(edges.size());
  for (auto [a, b] : edges) {
    if (a == b || a < 0 || b < 0 || a >= objects || b >= objects) return in;
    keys.push_back(edge_key(std::min(a, b), std::max(a, b)));
  }
  in.colors = colors;
  in.objects = objects;
  in.cols = colors + objects * colors;
  in.clique = clique;
  in.activation.resize(static_cast<size_t>(colors));
  std::iota(in.activation.begin(), in.activation.end(), 0);
  in.choice.resize(static_cast<size_t>(objects) * static_cast<size_t>(colors));
  std::iota(in.choice.begin(), in.choice.end(), colors);
  build_graph(in, keys);
  return in;
}

bool block_color_read(const Model& model, ColorInstance* out, const char** reason, long long* looked,
                      long long* scratch, long long budget, int broken) {
  long long seen = 0;
  *scratch = 0;
  auto no = [&](const char* why) {
    *reason = why;
    *looked = seen;
    return false;
  };
  if (model.sense != ObjSense::Minimize) return no("not a minimization");
  if (model.obj_offset != 0.0) return no("an objective constant");
  if (!model.objectives.empty() || model.has_quadratic() || model.has_quadratic_rows() || model.has_logical()) {
    return no("not a linear model with one objective");
  }
  const Index cols = model.num_cols(), rows = model.num_rows();
  const long long nnz = model.A.nnz();

  // The columns: binaries with costs 0 and 1, the colors those of cost 1.
  Index colors = 0;
  for (Index j = 0; j < cols; ++j) {
    ++seen;
    if (is_semi_type(model.col_type[j]) || !is_integral_type(model.col_type[j])) return no("a column that is not integer");
    if (!(model.col_lb[j] == 0.0 && model.col_ub[j] == 1.0)) return no("a column whose bounds are not 0 and 1");
    if (model.obj[j] == 1.0) {
      if (++colors > ColorInstance::kMaxColors) return no("more than 32 columns of cost 1");
    } else if (!(model.obj[j] == 0.0)) {
      return no("a cost that is not 0 or 1");
    }
  }
  if (colors < ColorInstance::kMinColors) return no("fewer than 2 columns of cost 1");
  if (cols == colors || (cols - colors) % colors != 0) return no("not a column of each color for each object");
  const Index n = (cols - colors) / colors;

  // The rows: one equation with side 1 for each object, the groups at most 0.
  Index ones = 0, groups = 0;
  for (Index i = 0; i < rows; ++i) {
    ++seen;
    if (model.row_lb[i] == 1.0 && model.row_ub[i] == 1.0) {
      ++ones;
    } else if (model.row_lb[i] == -kInf && model.row_ub[i] == 0.0) {
      ++groups;
    } else {
      return no("a row that is neither an equation with side 1 nor at most 0");
    }
  }
  if (ones != n) return no("not one equation with side 1 for each object");
  if (groups % colors != 0) return no("not the same number of rows at most 0 for each color");
  const Index per = groups / colors;  // groups of a color

  // The entries: an activation in each group, each choice in its equation and in two groups. The 2n group entries of
  // the choices of one color are those of its groups, 2 or 3 each.
  if (nnz != groups + 3LL * n * colors) return no("not the number of entries of such a model");
  if (2LL * n < 2LL * per || 2LL * n > 3LL * per) return no("groups that cannot all have 2 or 3 objects");

  // The memory the attempt holds at most: the reading's tables, the graph (at most 3 edges a group), its blocks, the
  // search, and the point with the rows' sums.
  const long long edges = 3LL * per;
  *scratch = 4LL * rows + 21LL * groups + 16LL * edges + 4LL * n * colors + 4LL * colors + 4LL * (n + 1) +
             8LL * edges + 44LL * n + 24LL * edges + 8LL * cols + 8LL * rows;
  if (*scratch > budget) return no(kBlockColorMemory);

  // The rows' places: an equation its object, a group -1 - its number.
  std::vector<Index> place(static_cast<size_t>(rows));
  ones = groups = 0;
  for (Index i = 0; i < rows; ++i) place[static_cast<size_t>(i)] = model.row_lb[i] == 1.0 ? ones++ : -1 - groups++;

  // The activations, whose order gives the colors their numbers, and the colors of the groups.
  ColorInstance in;
  in.colors = colors;
  in.objects = n;
  in.cols = cols;
  in.activation.reserve(static_cast<size_t>(colors));
  std::vector<Index> group_color(static_cast<size_t>(groups), -1);
  std::vector<Index> of_color(static_cast<size_t>(colors), 0);
  for (Index j = 0; j < cols; ++j) {
    if (model.obj[j] != 1.0) continue;
    const Index c = static_cast<Index>(in.activation.size());
    in.activation.push_back(j);
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      ++seen;
      const Index i = model.A.index[k];
      if (i < 0 || i >= rows) return no("an entry outside the rows");
      if (place[static_cast<size_t>(i)] >= 0) return no("an activation in an equation with side 1");
      if (!(model.A.value[k] == -1.0)) return no("an activation's entry that is not -1");
      Index& color = group_color[static_cast<size_t>(-1 - place[static_cast<size_t>(i)])];
      if (color >= 0) return no("a group with two activations");
      color = c;
      ++of_color[static_cast<size_t>(c)];
    }
  }
  // per groups of each color, each counted once: every group has one activation.
  for (const Index count : of_color) {
    if (count != per) return no("not the same number of groups for each color");
  }

  // The choices: each in its equation and in two groups of one color.
  in.choice.assign(static_cast<size_t>(n) * static_cast<size_t>(colors), -1);
  std::vector<std::array<Index, 3>> members(static_cast<size_t>(groups), std::array<Index, 3>{-1, -1, -1});
  std::vector<uint8_t> size(static_cast<size_t>(groups), 0);
  for (Index j = 0; j < cols; ++j) {
    if (model.obj[j] != 0.0) continue;
    if (model.A.end(j) - model.A.begin(j) != 3) return no("a choice that is not in one equation and two groups");
    Index object = -1, found = 0;
    std::array<Index, 2> in_groups{-1, -1};
    for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
      ++seen;
      const Index i = model.A.index[k];
      if (i < 0 || i >= rows) return no("an entry outside the rows");
      if (!(model.A.value[k] == 1.0)) return no("a choice's entry that is not 1");
      const Index p = place[static_cast<size_t>(i)];
      if (p >= 0) {
        if (object >= 0) return no("a choice in two equations with side 1");
        object = p;
      } else {
        if (found == 2) return no("a choice that is not in one equation and two groups");
        in_groups[static_cast<size_t>(found++)] = -1 - p;
      }
    }
    if (object < 0 || found != 2) return no("a choice that is not in one equation and two groups");
    if (in_groups[0] == in_groups[1]) return no("a choice twice in one group");
    const Index c = group_color[static_cast<size_t>(in_groups[0])];
    if (group_color[static_cast<size_t>(in_groups[1])] != c) return no("a choice in groups of two colors");
    Index& slot = in.choice[static_cast<size_t>(object) * static_cast<size_t>(colors) + static_cast<size_t>(c)];
    if (slot >= 0) return no("two choices of one color for one object");
    slot = j;
    for (const Index g : in_groups) {
      uint8_t& z = size[static_cast<size_t>(g)];
      if (z == 3) return no("a group of more than 3 choices");
      members[static_cast<size_t>(g)][z++] = object;
    }
  }
  // n K choices in n K places, none twice: each object has one of each color. The objects of a group differ, as an
  // object has one choice of the group's color, and a choice is in a group once.
  for (Index g = 0; g < groups; ++g) {
    const uint8_t z = size[static_cast<size_t>(g)];
    if (z < 2) return no("a group of fewer than 2 choices");
    std::sort(members[static_cast<size_t>(g)].begin(), members[static_cast<size_t>(g)].begin() + z);
    in.clique = std::max<Index>(in.clique, z);
  }

  // The groups of each color in order, each compared with the first color's, member by member.
  std::vector<Index> order(static_cast<size_t>(groups));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](Index a, Index b) {
    const Index ca = group_color[static_cast<size_t>(a)], cb = group_color[static_cast<size_t>(b)];
    if (ca != cb) return ca < cb;
    return members[static_cast<size_t>(a)] < members[static_cast<size_t>(b)];
  });
  seen += static_cast<long long>(groups) * std::bit_width(static_cast<uint64_t>(groups));
  if (broken != 2) {
    for (Index c = 1; c < colors; ++c) {
      for (Index t = 0; t < per; ++t) {
        ++seen;
        if (members[static_cast<size_t>(order[static_cast<size_t>(c * per + t)])] !=
            members[static_cast<size_t>(order[static_cast<size_t>(t)])]) {
          return no("colors whose groups differ");
        }
      }
    }
  }

  // The graph, from the groups of the first color.
  std::vector<uint64_t> keys;
  keys.reserve(static_cast<size_t>(edges));
  for (Index t = 0; t < per; ++t) {
    const Index g = order[static_cast<size_t>(t)];
    const std::array<Index, 3>& s = members[static_cast<size_t>(g)];
    const Index z = size[static_cast<size_t>(g)];
    for (Index p = 0; p < z; ++p) {
      for (Index q = p + 1; q < z; ++q) keys.push_back(edge_key(s[static_cast<size_t>(p)], s[static_cast<size_t>(q)]));
    }
  }
  seen += build_graph(in, keys);
  *out = std::move(in);
  *looked = seen;
  return true;
}

bool block_color_split(const ColorInstance& in, ColorBlocks* out, const char** reason, long long* looked) {
  const size_t n = static_cast<size_t>(in.objects);
  long long seen = static_cast<long long>(n);
  std::vector<Index> disc(n, -1), low(n, 0), mark(n, -1);
  struct Frame {
    Index v, parent, next;
  };
  std::vector<Frame> frames;
  std::vector<std::pair<Index, Index>> stack;  // the edges of the blocks not closed yet
  std::vector<Index> closed_start{0}, closed;  // the blocks in the order in which they close
  Index time = 0, largest = 0;
  for (Index r = 0; r < in.objects; ++r) {
    const size_t rr = static_cast<size_t>(r);
    if (disc[rr] >= 0 || in.start[rr] == in.start[rr + 1]) continue;
    disc[rr] = low[rr] = time++;
    frames.push_back({r, -1, in.start[rr]});
    while (!frames.empty()) {
      Frame& f = frames.back();
      const Index v = f.v;
      const size_t vv = static_cast<size_t>(v);
      if (f.next < in.start[vv + 1]) {
        const Index w = in.adj[static_cast<size_t>(f.next++)];
        const size_t ww = static_cast<size_t>(w);
        ++seen;
        if (w == f.parent) continue;  // the graph has no repeated edges
        if (disc[ww] < 0) {
          stack.emplace_back(v, w);
          disc[ww] = low[ww] = time++;
          frames.push_back({w, v, in.start[ww]});
        } else if (disc[ww] < disc[vv]) {
          stack.emplace_back(v, w);
          low[vv] = std::min(low[vv], disc[ww]);
        }
        continue;
      }
      const Index p = f.parent;
      frames.pop_back();
      if (p < 0) continue;
      const size_t pp = static_cast<size_t>(p);
      low[pp] = std::min(low[pp], low[vv]);
      if (low[vv] < disc[pp]) continue;
      // A block closes: its edges are those down to (p, v).
      const Index id = static_cast<Index>(closed_start.size()) - 1;
      Index count = 0;
      for (;;) {
        const auto [a, b] = stack.back();
        stack.pop_back();
        ++seen;
        for (const Index u : {a, b}) {
          if (mark[static_cast<size_t>(u)] == id) continue;
          mark[static_cast<size_t>(u)] = id;
          closed.push_back(u);
          ++count;
        }
        if (a == p && b == v) break;
      }
      if (count > ColorBlocks::kMaxBlock) {
        *reason = "a block of more than 32 objects";
        *looked = seen;
        return false;
      }
      std::sort(closed.end() - count, closed.end());
      seen += static_cast<long long>(count) * 5;
      closed_start.push_back(static_cast<Index>(closed.size()));
      largest = std::max(largest, count);
    }
  }
  // The order of the proof: the reverse. Each block shares with the blocks before it the object that it hangs on (none
  // for the first of a connected part), as the other objects of a block are below that object in the traversal.
  ColorBlocks blocks;
  blocks.largest = largest;
  blocks.members.reserve(closed.size());
  blocks.start.reserve(closed_start.size());
  for (size_t b = closed_start.size() - 1; b-- > 0;) {
    blocks.members.insert(blocks.members.end(), closed.begin() + closed_start[b], closed.begin() + closed_start[b + 1]);
    blocks.start.push_back(static_cast<Index>(blocks.members.size()));
  }
  seen += static_cast<long long>(closed.size());
  *out = std::move(blocks);
  *looked = seen;
  return true;
}

std::vector<double> block_color_point(const ColorInstance& in, const std::vector<Index>& color) {
  if (color.size() != static_cast<size_t>(in.objects)) return {};
  std::vector<double> x(static_cast<size_t>(in.cols), 0.0);
  uint64_t used = 0;
  for (size_t i = 0; i < color.size(); ++i) {
    if (color[i] < 0 || color[i] >= in.colors) return {};
    x[static_cast<size_t>(in.choice[i * static_cast<size_t>(in.colors) + static_cast<size_t>(color[i])])] = 1.0;
    used |= uint64_t{1} << color[i];
  }
  for (Index c = 0; c < in.colors; ++c) {
    if (used >> c & 1) x[static_cast<size_t>(in.activation[static_cast<size_t>(c)])] = 1.0;
  }
  return x;
}

std::vector<Index> block_color_colors(const ColorInstance& in, const std::vector<double>& x) {
  if (x.size() != static_cast<size_t>(in.cols)) return {};
  for (const double v : x) {
    if (!(std::abs(v) <= 1e-6 || std::abs(v - 1.0) <= 1e-6)) return {};
  }
  std::vector<Index> color(static_cast<size_t>(in.objects), -1);
  for (size_t i = 0; i < color.size(); ++i) {
    for (Index c = 0; c < in.colors; ++c) {
      if (!(x[static_cast<size_t>(in.choice[i * static_cast<size_t>(in.colors) + static_cast<size_t>(c)])] > 0.5)) continue;
      if (color[i] >= 0) return {};
      color[i] = c;
    }
    if (color[i] < 0) return {};
  }
  return color;
}

namespace {

// The search of all blocks, one test (a block at one number of colors) at a time.
class Search {
 public:
  Search(const ColorInstance& in, const ColorBlocks& blocks, const BlockColorOptions& opt)
      : in_(in), blocks_(blocks), opt_(opt) {
    has_witness_ = opt.witness.size() == static_cast<size_t>(in.objects);
  }

  BlockColorResult run() {
    const size_t n = static_cast<size_t>(in_.objects);
    k_ = std::max<Index>(in_.clique, n > 0 ? 1 : 0);
    if (has_witness_) {
      // The lower bound of the largest group: a proper coloring of the witness with fewer colors is excluded by it.
      bool proper = true;
      uint64_t colors = 0;
      for (size_t i = 0; i < n && proper; ++i) {
        colors |= uint64_t{1} << std::clamp<Index>(opt_.witness[i], 0, 63);
        for (Index e = in_.start[i]; e < in_.start[i + 1]; ++e) {
          if (opt_.witness[i] == opt_.witness[static_cast<size_t>(in_.adj[static_cast<size_t>(e)])]) proper = false;
        }
      }
      if (proper && std::popcount(colors) < k_) r_.lost = "lower bound of its largest group";
    }
    if (opt_.stop && opt_.stop()) return finish(BlockColorEnd::Stopped);
    std::vector<Index> color(n, -1);
    pos_.assign(n, -1);
    for (Index b = 0; b < blocks_.count(); ++b) {
      const Index* members = blocks_.members.data() + blocks_.start[static_cast<size_t>(b)];
      m_ = blocks_.start[static_cast<size_t>(b) + 1] - blocks_.start[static_cast<size_t>(b)];
      for (Index t = 0; t < m_; ++t) pos_[static_cast<size_t>(members[t])] = t;
      for (Index t = 0; t < m_; ++t) {
        const size_t u = static_cast<size_t>(members[t]);
        adj_[static_cast<size_t>(t)] = 0;
        for (Index e = in_.start[u]; e < in_.start[u + 1]; ++e) {
          const Index q = pos_[static_cast<size_t>(in_.adj[static_cast<size_t>(e)])];
          if (q >= 0) adj_[static_cast<size_t>(t)] |= uint32_t{1} << q;
        }
        deg_[static_cast<size_t>(t)] = std::popcount(adj_[static_cast<size_t>(t)]);
        ops_ += in_.start[u + 1] - in_.start[u] + 1;
      }
      const BlockColorEnd end = color_block(members);
      for (Index t = 0; t < m_; ++t) pos_[static_cast<size_t>(members[t])] = -1;
      if (end != BlockColorEnd::Complete) return finish(end);
      // The block's colors into the whole coloring, exchanged so that the object it shares keeps its color.
      Index shared = -1;
      for (Index t = 0; t < m_; ++t) {
        if (color[static_cast<size_t>(members[t])] < 0) continue;
        if (shared >= 0) return finish(BlockColorEnd::Shared);
        shared = t;
      }
      std::array<Index, 32> label{};
      std::iota(label.begin(), label.end(), 0);
      if (shared >= 0 && opt_.broken != 4) {
        std::swap(label[static_cast<size_t>(col_[static_cast<size_t>(shared)])],
                  label[static_cast<size_t>(color[static_cast<size_t>(members[shared])])]);
      }
      for (Index t = 0; t < m_; ++t) {
        if (t != shared) color[static_cast<size_t>(members[t])] = label[static_cast<size_t>(col_[static_cast<size_t>(t)])];
      }
      ops_ += 2 * m_;
    }
    // Objects without neighbors (none in a model that was read) take the first color. Then every edge is checked.
    for (Index& c : color) c = std::max<Index>(c, 0);
    for (size_t i = 0; i < n && opt_.broken != 4; ++i) {
      for (Index e = in_.start[i]; e < in_.start[i + 1]; ++e) {
        const Index w = in_.adj[static_cast<size_t>(e)];
        if (color[i] == color[static_cast<size_t>(w)] || color[i] >= k_) return finish(BlockColorEnd::Improper);
      }
    }
    ops_ += static_cast<long long>(n + in_.adj.size());
    r_.color = std::move(color);
    return finish(BlockColorEnd::Complete);
  }

 private:
  enum class Test { Found, Exhausted, Cap, Stop };

  BlockColorResult finish(BlockColorEnd end) {
    r_.end = end;
    r_.colors = k_;
    if (end != BlockColorEnd::Complete) r_.color.clear();
    charge();
    return std::move(r_);
  }

  void charge() {
    work::add(ops_ - charged_);
    charged_ = ops_;
  }

  // The block in adj_ (members: its objects) with k_ colors, k_ raised for each exhausted search. Complete: colored in
  // col_.
  BlockColorEnd color_block(const Index* members) {
    for (;;) {
      if (k_ > in_.colors || k_ > 32) return BlockColorEnd::Palette;
      ++r_.tests;
      for (Index t = 0; t < m_; ++t) {
        col_[static_cast<size_t>(t)] = -1;
        sat_[static_cast<size_t>(t)] = 0;
        cnt_[static_cast<size_t>(t)].fill(0);
      }
      test_calls_ = 0;
      const uint32_t all = m_ == 32 ? ~uint32_t{0} : (uint32_t{1} << m_) - 1;
      Test t = dfs(all, 0);
      r_.most = std::max(r_.most, test_calls_);
      if (t == Test::Stop) return BlockColorEnd::Stopped;
      if (t == Test::Cap) {
        if (r_.calls >= opt_.calls || opt_.broken != 3) return BlockColorEnd::Calls;
        t = Test::Exhausted;  // the control: a cap taken for the end of the search
      }
      if (t == Test::Found) return BlockColorEnd::Complete;
      if (has_witness_ && !r_.lost && witness_fits(members)) r_.lost = "exhausted search of a block";
      ++k_;
      ++r_.raised;
    }
  }

  // The witness colors the block properly with at most k_ colors.
  bool witness_fits(const Index* members) const {
    uint64_t colors = 0;
    for (Index t = 0; t < m_; ++t) {
      const Index c = opt_.witness[static_cast<size_t>(members[t])];
      colors |= uint64_t{1} << std::clamp<Index>(c, 0, 63);
      for (uint32_t rest = adj_[static_cast<size_t>(t)]; rest; rest &= rest - 1) {
        if (opt_.witness[static_cast<size_t>(members[std::countr_zero(rest)])] == c) return false;
      }
    }
    return std::popcount(colors) <= k_;
  }

  void paint(Index v, Index c) {
    col_[static_cast<size_t>(v)] = static_cast<int8_t>(c);
    for (uint32_t rest = adj_[static_cast<size_t>(v)]; rest; rest &= rest - 1) {
      const size_t w = static_cast<size_t>(std::countr_zero(rest));
      if (cnt_[w][static_cast<size_t>(c)]++ == 0) sat_[w] |= uint32_t{1} << c;
    }
    ops_ += deg_[static_cast<size_t>(v)] + 1;
  }

  void unpaint(Index v, Index c) {
    for (uint32_t rest = adj_[static_cast<size_t>(v)]; rest; rest &= rest - 1) {
      const size_t w = static_cast<size_t>(std::countr_zero(rest));
      if (--cnt_[w][static_cast<size_t>(c)] == 0) sat_[w] &= ~(uint32_t{1} << c);
    }
    col_[static_cast<size_t>(v)] = -1;
    ops_ += deg_[static_cast<size_t>(v)] + 1;
  }

  // The colorings of the open objects, the others colored, used colors 0 .. used - 1 so far.
  Test dfs(uint32_t open, Index used) {
    if (test_calls_ >= opt_.test_calls || r_.calls >= opt_.calls) return Test::Cap;
    ++test_calls_;
    ++r_.calls;
    if (--poll_ <= 0) {
      poll_ = BlockColorOptions::kPoll;
      charge();
      if (opt_.stop && opt_.stop()) return Test::Stop;
    }
    if (!open) return Test::Found;
    // The next object: the most different colors among its neighbors, then the most neighbors, then the first.
    Index v = -1;
    int best_sat = -1, best_deg = -1;
    for (uint32_t rest = open; rest; rest &= rest - 1) {
      const Index u = std::countr_zero(rest);
      const int s = std::popcount(sat_[static_cast<size_t>(u)]), d = deg_[static_cast<size_t>(u)];
      if (s > best_sat || (s == best_sat && d > best_deg)) v = u, best_sat = s, best_deg = d;
    }
    ops_ += m_;
    open &= ~(uint32_t{1} << v);
    for (Index c = 0; c < used; ++c) {
      if (sat_[static_cast<size_t>(v)] >> c & 1) continue;
      paint(v, c);
      const Test t = dfs(open, used);
      if (t != Test::Exhausted) return t;
      unpaint(v, c);
      if (opt_.broken == 1) break;  // the control: the colors used so far taken as alike as the others
    }
    // One color not used so far stands for all of them.
    if (used < k_) {
      paint(v, used);
      const Test t = dfs(open, used + 1);
      if (t != Test::Exhausted) return t;
      unpaint(v, used);
    }
    return Test::Exhausted;
  }

  const ColorInstance& in_;
  const ColorBlocks& blocks_;
  const BlockColorOptions& opt_;
  BlockColorResult r_;
  bool has_witness_ = false;
  Index k_ = 0, m_ = 0;
  std::vector<Index> pos_;  // per object, its place in the block at hand (-1: none)
  std::array<uint32_t, 32> adj_{}, sat_{};  // per object of the block: its neighbors, the colors among them
  std::array<int, 32> deg_{};
  std::array<int8_t, 32> col_{};
  std::array<std::array<uint8_t, 32>, 32> cnt_{};  // per object and color: neighbors of the color
  long long test_calls_ = 0, poll_ = BlockColorOptions::kPoll, ops_ = 0, charged_ = 0;
};

}  // namespace

BlockColorResult block_color_search(const ColorInstance& in, const ColorBlocks& blocks, const BlockColorOptions& options) {
  return Search(in, blocks, options).run();
}

BlockColorAttempt block_color_solve(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                    const Timer& timer, const Logger& log,
                                    const std::function<void(const std::vector<double>&, double)>& found,
                                    BlockColorRecord* record) {
  const int mode = block_color_mode(), broken = block_color_break();
  const long long work_start = work::now();
  BlockColorAttempt out;
  out.work_limit = params.work_limit;
  record->attempts = record->early_rejects = 1;
  // What the attempt has no answer for goes to the ordinary solve, by name.
  const char* reason = !start.empty()                ? "a start is given"
                       : std::getenv("MILP_CUTOFF") ? "MILP_CUTOFF is set"
                       : params.presolve && (std::getenv("MILP_PRESOLVE_ONLY") || std::getenv("MILP_PRESOLVE_DUMP") ||
                                             std::getenv("MILP_PRESOLVE_CHECK")) ? "a tool of the presolve is asked for"
                       : params.duals >= 2    ? "duals are asked for"
                       : params.node_limit >= 0 ? "a node limit, which the search's calls have no count in"
                                                : "";
  if (*reason) {
    log.log(recogniser_level("MILP_BLOCK_COLOR", false), "Block coloring (MILP_BLOCK_COLOR=%d): not tried: %s\n", mode,
            reason);
    return out;
  }
  ++g_looked;
  const Timer reading;
  // The memory limit as the search reads it: deterministic mode by what the solve holds, not by what is resident.
  const long long limit = static_cast<long long>(params.mem_limit_mb) * (1LL << 20) / 20 * 19;
  const long long budget = limit - (params.deterministic ? 0 : resident_bytes());
  ColorInstance in;
  long long looked = 0, scratch = 0;
  const bool eligible = block_color_read(model, &in, &reason, &looked, &scratch, budget, broken);
  work::add(looked);
  record->scan_s = reading.elapsed();
  record->work = work::now() - work_start;
  if (!eligible) {
    if (reason == kBlockColorMemory) record->budget_exhausted = 1;
    else record->peak_scratch_bytes = scratch;
    log.log(recogniser_level("MILP_BLOCK_COLOR", false),
            "Block coloring (MILP_BLOCK_COLOR=%d): not tried: %s; %lld rows, columns and entries looked at in %.1f us\n",
            mode, reason, looked, 1e6 * record->scan_s);
    return out;
  }
  record->early_rejects = 0, record->recognized = 1;
  record->peak_scratch_bytes = scratch;
  log.log(1, "Block coloring (MILP_BLOCK_COLOR=%d): %d objects in %d colors, %d groups a color (the largest of %d), "
             "%lld conflicts; %lld rows, columns and entries looked at in %.1f us\n",
          mode, in.objects, in.colors, (model.num_rows() - in.objects) / in.colors, in.clique, in.edges(),
          looked, 1e6 * record->scan_s);

  const Timer searching;
  const double work_limit = params.deterministic && params.work_limit >= 0.0 ? params.work_limit : kInf;
  auto fall_back = [&](const char* what) {
    record->fallbacks = 1;
    record->action_s = searching.elapsed();
    record->work = work::now() - work_start;
    log.log(1, "Block coloring: %s, the ordinary solve goes on\n", what);
    if (is_finite(work_limit)) out.work_limit = std::max(0.0, work_limit - static_cast<double>(record->work));
    return out;
  };
  ColorBlocks blocks;
  long long split = 0;
  const bool small = block_color_split(in, &blocks, &reason, &split);
  work::add(split);
  if (!small) {
    ++g_large;
    return fall_back(reason);
  }

  ++g_tried;
  BlockColorOptions options;
  options.broken = broken;
  if (const long long n = block_color_debug_calls(); n > 0) options.test_calls = n;
  // A known point of the model as read: without presolve MILP_DEBUG_SOL's is one too.
  const char* debug_point = std::getenv("MILP_DEBUG_SOL_ORIG");
  if (!debug_point && !params.presolve) debug_point = std::getenv("MILP_DEBUG_SOL");
  if (debug_point) {
    const std::vector<double> x = read_point(debug_point);
    options.witness = block_color_colors(in, x);
    if (options.witness.empty() && x.size() == static_cast<size_t>(model.num_cols()) && model.violation(x).max() <= 1e-6) {
      log.log(0, "DEBUG-SOL: the debug point is cut off by the block coloring's reading of the model\n");
    }
  }
  // The limits of the solve, in the search's order.
  Status stopped = Status::Unknown;
  options.stop = [&] {
    stopped = interrupted()                          ? Status::Interrupted
              : timer.elapsed() >= params.time_limit ? Status::TimeLimit
              : static_cast<double>(work::now() - work_start) >= work_limit ? Status::IterationLimit
                                                                            : Status::Unknown;
    return stopped != Status::Unknown;
  };
  const BlockColorResult s = block_color_search(in, blocks, options);
  if (s.lost) log.log(0, "DEBUG-SOL: the debug point is cut off by the block coloring's %s\n", s.lost);
  log.log(1, "Block coloring: %d blocks (the largest of %d objects), %d colors from a group of %d, raised %d times; %lld "
             "tests, %lld calls, the most in one test %lld, %.3g s\n",
          blocks.count(), blocks.largest, s.colors, in.clique, s.raised, s.tests, s.calls, s.most, searching.elapsed());
  switch (s.end) {
    case BlockColorEnd::Complete: break;
    case BlockColorEnd::Stopped: {
      ++g_stopped;
      record->action_s = searching.elapsed();
      record->work = work::now() - work_start;
      log.log(1, "Block coloring: %s\n", to_string(stopped));
      SolveResult r;
      r.status = stopped;
      r.stats.time = timer.elapsed();
      out.answer = std::move(r);
      return out;
    }
    case BlockColorEnd::Calls:
      ++g_capped;
      record->budget_exhausted = 1;
      return fall_back("a cap on the calls of the search, nothing is concluded");
    case BlockColorEnd::Palette:
      ++g_refused;
      return fall_back("more colors needed than the model has, nothing is concluded");
    case BlockColorEnd::Shared:
      ++g_refused;
      return fall_back("a block that shares more than one object with the blocks before it, nothing is concluded");
    case BlockColorEnd::Improper:
      ++g_refused;
      return fall_back("a coloring that breaks an edge, nothing is concluded");
  }

  // The point of the coloring, checked on the model: its rows without any miss, and its cost the bound.
  record->constructed = 1;
  std::vector<double> x = block_color_point(in, s.color);
  work::add(2LL * model.num_cols() + model.num_rows() + model.A.nnz());
  const char* refused = x.empty()                                                        ? "a coloring without a point"
                        : broken != 2 && broken != 4 && model.violation(x).max() != 0.0 ? "a point that misses the model's rows"
                        : broken != 2 && broken != 4 && model.objective_value(x) != static_cast<double>(s.colors)
                            ? "a point of another cost than the bound"
                            : "";
  if (*refused) {
    ++g_refused;
    return fall_back(refused);
  }
  ++g_proven;
  const double objective = model.objective_value(x);
  found(x, objective);
  record->accepted = 1;
  record->action_s = searching.elapsed();
  record->work = work::now() - work_start;
  log.log(1, "Block coloring: every block colored, %.17g colors are optimal\n", objective);
  SolveResult r;
  r.status = Status::Optimal;
  r.has_solution = true;
  r.objective = objective;
  r.bound = r.stats.root_bound = static_cast<double>(s.colors);
  r.x = std::move(x);
  r.stats.time = timer.elapsed();
  out.answer = std::move(r);
  return out;
}

}  // namespace milp
