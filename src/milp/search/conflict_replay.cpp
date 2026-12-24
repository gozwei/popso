#include "milp/search/conflict_replay.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

#include "milp/core/heap_count.hpp"

namespace milp {

namespace {

constexpr double kBigBound = 1e12;  // larger bounds are treated as infinite

// Whether a bound of a trail entry follows (Ok), or what is in the way.
enum class Why : char { Ok, Row, Linear, Decision, Other, Limit };

bool implies(bool up, double b, double v) { return up ? b <= v : b >= v; }

double global_bound(const std::vector<double>& glb, const std::vector<double>& gub, Index j, bool up) {
  const double b = up ? gub[j] : glb[j];
  return std::abs(b) > kBigBound ? (b > 0 ? kInf : -kInf) : b;
}

size_t bound_key(Index j, bool up) { return 2 * static_cast<size_t>(j) + (up ? 1 : 0); }
size_t literal_key(const Conflict& c, size_t k) { return bound_key(c.idx[k], c.upper[k] != 0); }

// Ok for the reasons that may justify a bound here.
Why reason_kind(const BoundTrail::Entry& e) {
  switch (e.kind) {
    case BoundTrail::kDecision: return Why::Decision;
    case BoundTrail::kRow: return Why::Row;
    case BoundTrail::kImpl: return e.row >= 0 ? Why::Ok : Why::Other;
    case BoundTrail::kConflict: return !e.conf ? Why::Other : e.conf->is_clause() ? Why::Ok : Why::Linear;
    default: return Why::Other;
  }
}

// Asks holds(column, upper, value) for every bound the reason of entry e relies on. Ok if they all hold and the reason
// then gives the entry's bound: a stored implication does; of a clause exactly one literal has to be the negation of
// this bound or of a tighter one (integer x, integer v: not x <= v is x >= v + 1). take() pays for one bound read.
template <class Take, class Holds>
Why read_reason(const BoundTrail::Entry& e, const std::vector<char>& is_int, Take&& take, Holds&& holds) {
  if (const Why w = reason_kind(e); w != Why::Ok) return w;
  if (!is_int[e.col]) return Why::Other;
  if (e.kind == BoundTrail::kImpl) {
    const Index b = e.row / 2;
    if (!is_int[b]) return Why::Other;
    if (!take()) return Why::Limit;
    return holds(b, e.row % 2 == 0, static_cast<double>(e.row % 2));
  }
  const Conflict& c = *e.conf;
  const bool up = e.upper != 0;
  int own = 0;
  for (size_t k = 0; k < c.idx.size(); ++k) {
    if (!take()) return Why::Limit;
    const bool lup = c.upper[k] != 0;
    const double v = c.val[k];
    if (!is_int[c.idx[k]] || !(std::abs(v) <= kBigBound) || v != std::floor(v)) return Why::Other;
    if (c.idx[k] == e.col && lup != up) {
      if (++own > 1 || !implies(up, lup ? v + 1.0 : v - 1.0, e.val)) return Why::Other;
      continue;
    }
    if (const Why w = holds(c.idx[k], lup, v); w != Why::Ok) return w;
  }
  return own == 1 ? Why::Ok : Why::Other;
}

class Replay {
 public:
  Replay(const BoundTrail& tr, const std::vector<char>& is_int, const std::vector<double>& glb,
         const std::vector<double>& gub, const Conflict& c, ConflictReplay& r)
      : tr_(tr), is_int_(is_int), glb_(glb), gub_(gub), c_(c), r_(r), s_(scratch()) {}

  bool run(Conflict& out) {
    ++r_.clauses;
    r_.lits_in += static_cast<long long>(c_.idx.size());
    const bool shorter = shorten(out);
    r_.entries += used_;
    return shorter;
  }

 private:
  struct Lit {
    size_t key;
    double val;
    int src;      // the earliest trail entry that implies it (-1: the global bound does)
    bool in;      // still a literal of the clause
    bool stays;   // and will be
  };
  struct Scratch {  // thread_local: past the counted heap (core/heap_count.hpp)
    heap::scratch_vector<Lit> lits;
    heap::scratch_vector<char> mark;
    heap::scratch_vector<int> parent, stack, pending, order;
  };
  static Scratch& scratch() {
    thread_local Scratch s;
    return s;
  }
  // Of a trail entry: nothing known; asked for by the current try; proved; from kNo on not to be proved (kNo + why).
  enum Mark : char { kFree, kPending, kProved, kNo };

  // The final check reads what the successful tries read again: that much stays in reserve.
  bool take(int again) {
    if (used_ + 1 + reserve_ + try_ + again > r_.limit) return false;
    ++used_, try_ += again;
    return true;
  }

  bool shorten(Conflict& out) {
    const size_t n = c_.idx.size();
    if (!c_.is_clause() || n < 2) return false;
    s_.lits.clear(), s_.order.clear();
    int top = 0;
    for (size_t k = 0; k < n; ++k) {
      const bool up = c_.upper[k] != 0;
      Lit l{literal_key(c_, k), c_.val[k], -1, true, true};
      if (k > 0 && !(s_.lits.back().key < l.key)) return false;  // not sorted: not a clause of the analysis
      if (!take(1)) return ++r_.stops, false;
      if (!implies(up, global_bound(glb_, gub_, c_.idx[k], up), l.val)) {
        int e = tr_.last[l.key];
        for (; e >= 0 && implies(up, tr_.e[e].val, l.val); e = tr_.e[e].prev) {
          if (!take(1)) return ++r_.stops, false;
          l.src = e;
        }
        if (l.src < 0) return false;  // does not hold on this trail
        top = std::max(top, tr_.e[l.src].level);
      }
      s_.lits.push_back(l);
    }
    reserve_ = try_, try_ = 0;
    bool eligible = false;
    for (size_t k = 0; k < n; ++k) {
      Lit& l = s_.lits[k];
      if (l.src < 0) continue;
      const BoundTrail::Entry& e = tr_.e[l.src];
      if (e.kind == BoundTrail::kDecision || e.level >= top) continue;
      l.stays = false;
      s_.order.push_back(static_cast<int>(k));
      eligible |= reason_kind(e) == Why::Ok;
    }
    r_.eligible += eligible;
    std::sort(s_.order.begin(), s_.order.end(), [this](int a, int b) { return s_.lits[a].src > s_.lits[b].src; });
    s_.mark.assign(tr_.e.size(), kFree);
    if (s_.parent.size() < tr_.e.size()) s_.parent.resize(tr_.e.size());
    size_t left = n;
    std::vector<int> steps;
    for (const int k : s_.order) {
      Lit& l = s_.lits[k];
      l.in = false;
      const Why w = prove(l.src);
      if (w == Why::Ok) {
        --left;
        for (const int e : s_.pending) s_.mark[e] = kProved, steps.push_back(e);
        reserve_ += try_, try_ = 0;
        continue;
      }
      try_ = 0;
      l.in = l.stays = true;
      if (w == Why::Limit) {
        ++r_.stops;
        break;
      }
      ++(w == Why::Row ? r_.at_row : w == Why::Linear ? r_.at_linear : w == Why::Decision ? r_.at_decision : r_.at_other);
    }
    if (left == n) return false;
    Conflict s;
    s.idx.reserve(left), s.val.reserve(left), s.upper.reserve(left);
    for (size_t k = 0; k < n; ++k) {
      if (!s_.lits[k].in) continue;
      s.idx.push_back(c_.idx[k]), s.val.push_back(c_.val[k]), s.upper.push_back(c_.upper[k]);
    }
    std::sort(steps.begin(), steps.end());
    if (!check_replay(tr_, is_int_, glb_, gub_, c_, steps, r_.limit - used_, &used_, s)) {
      ++r_.rejected;
      return false;
    }
    s.owner = c_.owner, s.sb_closed = c_.sb_closed, s.replayed = true;
    ++r_.shrunk;
    r_.dropped += static_cast<long long>(n - left);
    r_.scoped += s.cutoff < c_.cutoff;
    if (r_.steps) *r_.steps = std::move(steps);
    out = std::move(s);
    return true;
  }

  // Whether entry `goal` follows from the literals still in the clause. The entries it takes (goal and what its reasons
  // need, all of them) are then in s_.pending. If not, those on the way from goal to the obstacle are marked: the clause
  // only loses literals, so they cannot be proved later either (one that becomes provable because a literal is now sure
  // to stay is passed over).
  Why prove(int goal) {
    s_.stack.clear(), s_.pending.clear();
    if (s_.mark[goal] >= kNo) return static_cast<Why>(s_.mark[goal] - kNo);
    if (s_.mark[goal] == kProved) return Why::Ok;
    ask(goal, -1);
    while (!s_.stack.empty()) {
      const int e = s_.stack.back();
      s_.stack.pop_back();
      const Why w = read_reason(tr_.e[e], is_int_, [this] { return take(2); },
                                [this, e](Index j, bool up, double v) { return holds(j, up, v, e); });
      if (w == Why::Ok) continue;
      for (const int p : s_.pending) s_.mark[p] = kFree;
      if (w != Why::Limit) {
        for (int p = e; p >= 0; p = s_.parent[p]) s_.mark[p] = static_cast<char>(kNo + static_cast<char>(w));
      }
      s_.pending.clear();
      return w;
    }
    return Why::Ok;
  }
  void ask(int e, int parent) {
    s_.mark[e] = kPending, s_.parent[e] = parent;
    s_.stack.push_back(e), s_.pending.push_back(e);
  }

  // Whether a bound that entry e's reason relies on holds: globally, by a literal of the clause (one that will stay, or
  // one from before e: if it is dropped later, then by entries before it), or by an entry before e, proved or asked for.
  Why holds(Index j, bool up, double v, int e) {
    if (implies(up, global_bound(glb_, gub_, j, up), v)) return Why::Ok;
    const size_t key = bound_key(j, up);
    const auto l = std::lower_bound(s_.lits.begin(), s_.lits.end(), key,
                                    [](const Lit& a, size_t b) { return a.key < b; });
    if (l != s_.lits.end() && l->key == key && l->in && implies(up, l->val, v) && (l->stays || l->src < e)) return Why::Ok;
    int k = tr_.last[key], first = -1;
    for (; k >= e; k = tr_.e[k].prev) {
      if (!take(1)) return Why::Limit;
    }
    for (; k >= 0 && implies(up, tr_.e[k].val, v); k = tr_.e[k].prev) {
      if (s_.mark[k] == kProved || s_.mark[k] == kPending) return Why::Ok;
      if (!take(1)) return Why::Limit;
      first = k;
    }
    if (first < 0) return Why::Other;
    if (s_.mark[first] >= kNo) return static_cast<Why>(s_.mark[first] - kNo);
    if (const Why w = reason_kind(tr_.e[first]); w != Why::Ok) return w;
    ask(first, e);
    return Why::Ok;
  }

  const BoundTrail& tr_;
  const std::vector<char>& is_int_;
  const std::vector<double>&glb_, &gub_;
  const Conflict& c_;
  ConflictReplay& r_;
  Scratch& s_;
  long long used_ = 0;     // entries read
  long long reserve_ = 0;  // what the final check will read for the literals and the successful tries
  long long try_ = 0;      // and for the current try, if it succeeds
};

}  // namespace

bool check_replay(const BoundTrail& trail, const std::vector<char>& is_int, const std::vector<double>& glb,
                  const std::vector<double>& gub, const Conflict& c, const std::vector<int>& steps, long long limit,
                  long long* entries, Conflict& shorter) {
  const size_t n = shorter.idx.size();
  if (!c.is_clause() || !shorter.is_clause() || n == 0 || n >= c.idx.size()) return false;
  for (size_t k = 0, p = 0; k < n; ++k, ++p) {
    while (p < c.idx.size() && literal_key(c, p) < literal_key(shorter, k)) ++p;
    if (p == c.idx.size() || literal_key(c, p) != literal_key(shorter, k) || c.val[p] != shorter.val[k]) return false;
  }
  const int end = static_cast<int>(trail.e.size());
  long long used = 0;
  const auto take = [&] { return used < limit ? (++used, true) : false; };
  // Whether a bound holds before entry e: globally, by a literal of the shorter clause, or by one of the first m steps.
  const auto holds = [&](Index j, bool up, double v, int e, size_t m) {
    if (implies(up, global_bound(glb, gub, j, up), v)) return Why::Ok;
    const size_t key = bound_key(j, up);
    size_t lo = 0, hi = n;
    while (lo < hi) {
      const size_t mid = (lo + hi) / 2;
      if (literal_key(shorter, mid) < key) lo = mid + 1;
      else hi = mid;
    }
    if (lo < n && literal_key(shorter, lo) == key && implies(up, shorter.val[lo], v)) return Why::Ok;
    int k = trail.last[key];
    for (; k >= e; k = trail.e[k].prev) {
      if (!take()) return Why::Limit;
    }
    const auto proved = steps.begin() + static_cast<std::ptrdiff_t>(m);
    for (; k >= 0 && implies(up, trail.e[k].val, v); k = trail.e[k].prev) {
      if (std::binary_search(steps.begin(), proved, k)) return Why::Ok;
      if (!take()) return Why::Limit;
    }
    return Why::Other;
  };
  bool ok = true;
  double cutoff = c.cutoff;
  for (size_t i = 0; ok && i < steps.size(); ++i) {
    const int x = steps[i];
    ok = x >= 0 && x < end && (i == 0 || steps[i - 1] < x);
    if (!ok) break;
    const BoundTrail::Entry& e = trail.e[x];
    ok = read_reason(e, is_int, take, [&](Index j, bool up, double v) { return holds(j, up, v, x, i); }) == Why::Ok;
    if (!ok || e.kind != BoundTrail::kConflict) continue;
    ok = e.conf->cutoff > -kInf;
    cutoff = std::min(cutoff, e.conf->cutoff);
  }
  for (size_t k = 0; ok && k < c.idx.size(); ++k) {
    ok = take() && holds(c.idx[k], c.upper[k] != 0, c.val[k], end, steps.size()) == Why::Ok;
  }
  *entries += used;
  if (!ok || !(cutoff > -kInf)) return false;
  shorter.cutoff = cutoff;
  return true;
}

bool replay_clause(const BoundTrail& trail, const std::vector<char>& is_int, const std::vector<double>& glb,
                   const std::vector<double>& gub, const Conflict& c, ConflictReplay& r, Conflict& out) {
  return Replay(trail, is_int, glb, gub, c, r).run(out);
}

}  // namespace milp
