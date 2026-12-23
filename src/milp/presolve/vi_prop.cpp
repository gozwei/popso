#include "milp/presolve/vi_prop.hpp"

#include "milp/presolve/literal_cliques.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <unordered_set>

namespace milp {

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kBigBound = 1e9;    // sides and bounds beyond it are left alone
constexpr double kFeas = 1e-6;       // a row's tolerance, times max(1, |side|)
constexpr int kMaxSweeps = 4;
constexpr int kPairMisses = 10;      // pairs in a row without a new conflict that end a loop over them
constexpr size_t kNone = static_cast<size_t>(-1);

// "The literal is true, so y >= bound" (y in the lower list; y <= bound in the upper one), up to tol.
struct Vi {
  Index lit;
  double bound, tol;
};

class ViProp {
 public:
  ViProp(const MipProblem& p, const ViPropOptions& opt, ViPropResult& res)
      : p_(p), opt_(opt), res_(res), n_(p.num_cols()), m_(p.num_rows()), broken_((vi_debug_broken() & 2) != 0) {
    rows_ = p.A.transpose();
    res.lb = p.col_lb;
    res.ub = p.col_ub;
    limit_ = opt.work_limit > 0 ? opt.work_limit : 20000000LL + 100LL * p.A.nnz();
  }

  void run() {
    collect();
    if (res_.vis == 0) return;
    pos_.assign(n_, kNone);
    add_.assign(2 * static_cast<size_t>(n_), 0.0);
    add2_ = add_;
    seen_.assign(2 * static_cast<size_t>(n_), 0);
    std::vector<Index> oi;  // the objective's columns
    std::vector<double> ov;
    if (opt_.level >= 2 && (is_finite(opt_.obj_upper) || is_finite(opt_.obj_lower))) {
      for (Index j = 0; j < n_; ++j) {
        if (p_.cost[j] != 0.0) oi.push_back(j), ov.push_back(p_.cost[j]);
      }
    }
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
      changed_ = false;
      for (Index i = 0; i < m_; ++i) {
        if (over()) return;
        const Index b = rows_.begin(i), len = rows_.end(i) - b;
        if (len < 1) continue;
        const double c = carry(i);
        if (!side(&rows_.index[b], &rows_.value[b], len, 1.0, p_.row_ub[i], c)) return;
        if (!side(&rows_.index[b], &rows_.value[b], len, -1.0, -p_.row_lb[i], c)) return;
      }
      if (!oi.empty()) {
        if (over()) return;
        objective_ = true;
        const Index len = static_cast<Index>(oi.size());
        const bool ok = side(oi.data(), ov.data(), len, 1.0, opt_.obj_upper - p_.offset, 0.0) &&
                        side(oi.data(), ov.data(), len, -1.0, p_.offset - opt_.obj_lower, 0.0);
        objective_ = false;
        if (!ok) return;
      }
      if (!changed_) return;
    }
  }

 private:
  // An entry of the row at hand whose column a true literal moves, and by how much that raises the row's least activity.
  struct Move {
    size_t at;
    Index lit;
    double by;
  };

  double carry(Index i) const { return opt_.carry ? (*opt_.carry)[i] : 0.0; }
  bool over() {
    if (res_.work > limit_) res_.stopped = true;
    return res_.stopped;
  }
  bool binary(Index j) const { return p_.is_int[j] && res_.lb[j] == 0.0 && res_.ub[j] == 1.0; }

  // The VIs of the rows with one column besides binaries, and of the rows with two binaries.
  void collect() {
    struct Found {
      Index y;  // 2 column + (upper)
      Vi vi;
    };
    std::vector<Found> found;
    for (Index i = 0; i < m_; ++i) {
      const Index rb = rows_.begin(i), re = rows_.end(i);
      Index y = -1, free = 0, others = 0;
      double ay = 0.0;
      for (Index k = rb; k < re && others < 2; ++k) {
        const Index j = rows_.index[k];
        if (rows_.value[k] == 0.0 || res_.lb[j] == res_.ub[j]) continue;
        ++free;
        if (!binary(j)) ++others, y = j, ay = rows_.value[k];
      }
      res_.work += re - rb;
      if (others > 1 || free < 2 || (others == 0 && free > 2)) continue;
      for (Index k = rb; k < re; ++k) {
        const Index j = rows_.index[k];
        if (others == 1 ? j != y : (rows_.value[k] == 0.0 || res_.lb[j] == res_.ub[j])) continue;
        if (others == 0) ay = rows_.value[k];
        for (const double s : {1.0, -1.0}) {
          const double b = s > 0.0 ? p_.row_lb[i] : -p_.row_ub[i];  // s row >= b
          if (!is_finite(b) || std::abs(b) > kBigBound) continue;
          target(i, j, s * ay, s, b, [&](Index lit, double bound, double tol, bool lower) {
            found.push_back({2 * j + (lower ? 0 : 1), {lit, bound, tol}});
          });
        }
        if (others == 1) break;
      }
    }
    res_.vis = static_cast<long long>(found.size());
    res_.work += 4 * res_.vis;
    // Per column side, the best VI of each literal.
    std::sort(found.begin(), found.end(), [](const Found& u, const Found& v) {
      if (u.y != v.y) return u.y < v.y;
      if (u.vi.lit != v.vi.lit) return u.vi.lit < v.vi.lit;
      const double s = u.y & 1 ? -1.0 : 1.0;
      return s * u.vi.bound - u.vi.tol > s * v.vi.bound - v.vi.tol;
    });
    vstart_.assign(2 * static_cast<size_t>(n_) + 1, 0);
    for (size_t t = 0; t < found.size(); ++t) {
      if (t > 0 && found[t].y == found[t - 1].y && found[t].vi.lit == found[t - 1].vi.lit) continue;
      vis_.push_back(found[t].vi);
      ++vstart_[found[t].y + 1];
    }
    for (size_t t = 0; t + 1 < vstart_.size(); ++t) vstart_[t + 1] += vstart_[t];
    res_.vis = static_cast<long long>(vis_.size());
  }

  // Row i as  a y + (binaries) >= b: with every binary at its most lenient the row leaves a y >= rest, with one of them
  // at its other value a y >= rest + |its coefficient|.
  template <class Out>
  void target(Index i, Index y, double a, double s, double b, const Out& out) {
    const Index rb = rows_.begin(i), re = rows_.end(i);
    double most = 0.0, size = std::abs(b);
    for (Index k = rb; k < re; ++k) {
      const Index j = rows_.index[k];
      if (j == y) continue;
      const double d = s * rows_.value[k];
      const double t = d > 0.0 ? d * res_.ub[j] : d * res_.lb[j];
      most += t;
      size += std::abs(t);
    }
    res_.work += re - rb;
    if (!(size < kBigBound)) return;
    const bool lower = a > 0.0;
    const double own = lower ? res_.lb[y] : res_.ub[y], aa = std::abs(a);
    if (!is_finite(own) || std::abs(own) > kBigBound) return;
    const double tol = (kFeas * std::max(1.0, std::abs(b)) + carry(i) +
                        4.0 * kEps * static_cast<double>(re - rb + 2) * size) / aa;
    for (Index k = rb; k < re; ++k) {
      const Index x = rows_.index[k];
      if (x == y || !binary(x) || rows_.value[k] == 0.0) continue;
      double bound = (b - most + std::abs(rows_.value[k])) / a, t = tol;
      if (!(std::abs(bound) < kBigBound)) continue;
      if (p_.is_int[y]) {
        const double e = std::max(kFeas, tol);
        bound = lower ? std::ceil(bound - e) : std::floor(bound + e);
        t = 0.0;
      }
      const double gain = (lower ? bound - own : own - bound) - t;
      if (gain <= 1e-9 * std::max({1.0, std::abs(bound), std::abs(own)})) continue;
      // The value that asks more of y.
      out(2 * x + (s * rows_.value[k] < 0.0 ? 1 : 0), bound, t, lower);
    }
  }

  // The row  s sum val x <= b. False: infeasible.
  bool side(const Index* idx, const double* val, Index count, double s, double b, double carried) {
    if (!is_finite(b) || std::abs(b) > kBigBound) return true;
    const size_t len = static_cast<size_t>(count);
    res_.work += count;
    double least = 0.0, most = 0.0, size = std::abs(b);
    for (size_t k = 0; k < len; ++k) {
      const double a = s * val[k];
      const double lo = a > 0.0 ? res_.lb[idx[k]] : res_.ub[idx[k]], hi = a > 0.0 ? res_.ub[idx[k]] : res_.lb[idx[k]];
      if (a == 0.0) continue;
      if (!is_finite(lo)) return true;
      least += a * lo;
      most += a * hi;
      size += std::abs(a * lo);
    }
    const double tol = kFeas * std::max(1.0, std::abs(b)) + carried;
    if (most <= b + tol) return true;

    // What each literal adds to the least activity through the VIs of the row's columns.
    moves_.clear();
    lits_.clear();
    ++tick_;
    for (size_t k = 0; k < len; ++k) {
      const double a = s * val[k];
      const Index y = idx[k];
      if (a == 0.0 || res_.lb[y] == res_.ub[y]) continue;
      const bool lower = a > 0.0;
      const size_t ys = 2 * static_cast<size_t>(y) + (lower ? 0 : 1);
      const double own = lower ? res_.lb[y] : res_.ub[y];
      res_.work += static_cast<long long>(vstart_[ys + 1] - vstart_[ys]);
      for (size_t t = vstart_[ys]; t < vstart_[ys + 1]; ++t) {
        const Vi& v = vis_[t];
        if (!binary(v.lit >> 1)) continue;
        double by = std::abs(a) * ((lower ? v.bound - own : own - v.bound) - v.tol);
        if (by <= 1e-9 * std::abs(a)) continue;
        if (broken_) by = 2.0 * by + 1.0;
        touch(v.lit);
        add_[v.lit] += by;
        size += by;
        moves_.push_back({k, v.lit, by});
      }
    }
    if (moves_.empty()) return true;
    res_.work += 2 * static_cast<long long>(len + moves_.size());
    const double fp = 4.0 * kEps * static_cast<double>(len + moves_.size() + 4) * size;
    const double most_ok = b + tol + fp;
    for (size_t k = 0; k < len; ++k) {
      if (val[k] != 0.0) pos_[idx[k]] = k;
    }
    const bool ok = learn(idx, val, len, s, b, least, tol, fp, most_ok);
    for (size_t k = 0; k < len; ++k) pos_[idx[k]] = kNone;
    for (const Index l : lits_) add_[l] = add2_[l] = 0.0;
    return ok;
  }

  void touch(Index l) {
    if (seen_[l] != tick_) seen_[l] = tick_, lits_.push_back(l);
  }

  bool learn(const Index* idx, const double* val, size_t len, double s, double b, double least, double tol, double fp,
             double most_ok) {
    // Groups: a column y that is no binary joins the binary x of the row whose cheap value moves it, the one with the
    // most to add. in_group_[k]: the entry of that x; group_[k]: what the group's columns add at x's cheap value; up_[k]:
    // by how much the group raises the row's least activity.
    in_group_.assign(len, kNone);
    group_.assign(len, 0.0);
    up_.assign(len, 0.0);
    own_move_.assign(len, 0.0);
    double joint = 0.0;
    for (size_t t = 0, e = 0; t < moves_.size(); t = e) {
      const size_t k = moves_[t].at;
      while (e < moves_.size() && moves_[e].at == k) ++e;
      if (binary(idx[k])) continue;
      double best = 0.0;
      size_t pick = kNone;
      for (size_t q = t; q < e; ++q) {
        const Index l = moves_[q].lit;
        const size_t kx = pos_[l >> 1];
        if (kx == kNone || costly(s * val[kx], l)) continue;
        const double v = std::min(std::abs(val[kx]), add_[l]);
        if (v > best) best = v, pick = q;
      }
      if (pick == kNone) continue;
      const size_t kx = pos_[moves_[pick].lit >> 1];
      in_group_[k] = kx;
      group_[kx] += moves_[pick].by;
      own_move_[k] = moves_[pick].by;
    }
    for (size_t k = 0; k < len; ++k) {
      if (group_[k] > 0.0) up_[k] = std::min(std::abs(val[k]), group_[k]), joint += up_[k];
    }
    if (joint > 0.0) ++res_.joint_rows;
    if (least + joint > most_ok) return refuted();
    if (joint > 0.0) {
      // What a literal adds beside the other groups: columns of its own group and of none; a binary that leads a group
      // has the group's part counted already.
      for (const Move& mv : moves_) {
        if (in_group_[mv.at] != kNone && idx[in_group_[mv.at]] != mv.lit >> 1) continue;
        add2_[mv.lit] += std::max(0.0, mv.by - up_[mv.at]);
      }
    }
    // The least activity with literal l true, by all its VIs alone or with the other groups.
    const auto at = [&](Index l, double own, size_t k) {
      return std::max(least + own + add_[l], least + joint - (k == kNone ? 0.0 : up_[k]) + own + add2_[l]);
    };
    // Every bound below follows from the bounds that the row was read with, so they are taken together.
    refuted_.clear();
    for (const Index l : lits_) {
      const size_t k = pos_[l >> 1];
      const double own = k != kNone && costly(s * val[k], l) ? std::abs(val[k]) : 0.0;
      const double most = std::max(most_ok, b + kFeas * own + fp);
      if (at(l, own, k) > most) refuted_.push_back({l, least + own > most});
    }
    for (size_t k = 0; k < len; ++k) {
      const Index j = idx[k];
      const double a = s * val[k];
      if (a == 0.0 || !p_.is_int[j] || res_.lb[j] == res_.ub[j]) continue;
      if (binary(j)) {
        const Index l = 2 * j + (a > 0.0 ? 1 : 0);
        if (seen_[l] == tick_ || joint == 0.0) continue;  // done above; the plain rule's
        const double own = std::abs(a), most = std::max(most_ok, b + kFeas * own + fp);
        if (at(l, own, k) > most) refuted_.push_back({l, least + own > most});
        continue;
      }
      if (joint == 0.0) continue;
      // The row's least activity without x_j: its group keeps what the others in it add.
      double rest = least + joint - a * (a > 0.0 ? res_.lb[j] : res_.ub[j]);
      const double plain = least - a * (a > 0.0 ? res_.lb[j] : res_.ub[j]);
      if (const size_t g = in_group_[k]; g != kNone) {
        rest += std::min(std::abs(val[g]), std::max(0.0, group_[g] - own_move_[k])) - up_[g];
      }
      const auto bound = [&](double r) {
        const double v = (b - r) / a;
        const double e = std::max(kFeas * std::max(1.0, std::abs(v)), (tol + fp) / std::abs(a));
        return a > 0.0 ? std::floor(v + e) : std::ceil(v - e);
      };
      const double v = bound(rest), v0 = bound(plain);
      if (a > 0.0 ? v < res_.ub[j] : v > res_.lb[j]) ints_.push_back({j, a > 0.0, v, v == v0});
    }
    if (opt_.level >= 3 && res_.conflicts.size() < kMaxPairs) pairs(idx, val, len, s, least, most_ok);

    bool ok = true;
    for (const auto& [l, plain] : refuted_) ok = ok && fix(l >> 1, (l & 1) ? 0.0 : 1.0, plain);
    for (const IntBound& t : ints_) {
      if (!ok) break;
      double& to = t.upper ? res_.ub[t.j] : res_.lb[t.j];
      to = t.v;
      if (res_.lb[t.j] > res_.ub[t.j]) ok = false;
      count(t.plain, res_.tightened);
    }
    ints_.clear();
    return ok || refuted();
  }

  // Pairs of literals whose activity together exceeds the row's side, though neither literal's alone does. The excess of
  // a pair is at most the sum of the two literals' own, so they are taken by that, largest first (the paper's loop, which
  // gives up after a few pairs without a conflict). A pair holds for points whose binaries are exactly 0 or 1: unlike the
  // test of a single literal (kFeas * own) it allows nothing for a binary that is whole only within the tolerance.
  void pairs(const Index* idx, const double* val, size_t len, double s, double least, double most_ok) {
    const double slack = most_ok - least;
    struct Cand {
      double by, own;
      Index lit;
    };
    std::vector<Cand> cand;
    const auto add = [&](Index l) {
      const size_t k = pos_[l >> 1];
      const double own = k != kNone && costly(s * val[k], l) ? std::abs(val[k]) : 0.0;
      const double by = own + (seen_[l] == tick_ ? add_[l] : 0.0);
      if (by > 0.0 && by <= slack) cand.push_back({by, own, l});
    };
    for (const Index l : lits_) add(l);
    for (size_t k = 0; k < len; ++k) {
      const double a = s * val[k];
      if (a == 0.0 || !binary(idx[k])) continue;
      const Index l = 2 * idx[k] + (a > 0.0 ? 1 : 0);
      if (seen_[l] != tick_) add(l);
    }
    if (cand.size() < 2) return;
    std::sort(cand.begin(), cand.end(), [](const Cand& u, const Cand& v) {
      return u.by != v.by ? u.by > v.by : u.lit < v.lit;
    });
    if (cand[0].by + cand[1].by <= slack) return;
    // Each literal's moves.
    by_lit_ = moves_;
    std::sort(by_lit_.begin(), by_lit_.end(), [](const Move& u, const Move& v) {
      return u.lit != v.lit ? u.lit < v.lit : u.at < v.at;
    });
    res_.work += 4 * static_cast<long long>(cand.size() + by_lit_.size());
    const auto of = [&](Index l) {
      return std::lower_bound(by_lit_.begin(), by_lit_.end(), l, [](const Move& u, Index v) { return u.lit < v; });
    };
    first_.assign(len, 0.0);
    int idle = 0;
    // u has a VI in the row: two literals without one meet in the row's own coefficients only.
    for (size_t u = 0; u < cand.size() && idle < kPairMisses && res_.work <= limit_; ++u) {
      if (cand[u].by + cand[0].by <= slack) break;
      if (seen_[cand[u].lit] != tick_) continue;
      const auto ub = of(cand[u].lit);
      for (auto t = ub; t != by_lit_.end() && t->lit == cand[u].lit; ++t) first_[t->at] = t->by;
      int misses = 0;
      bool any = false;
      for (size_t v = 0; v < cand.size() && misses < kPairMisses; ++v) {
        if (cand[u].by + cand[v].by <= slack) break;
        if (v <= u && seen_[cand[v].lit] == tick_) continue;  // u itself, and the pairs that were u's before
        ++misses;
        const Index xu = cand[u].lit >> 1, xv = cand[v].lit >> 1;
        // The row's own coefficients show the last kind to every clique step.
        if (xu == xv || cand[u].own + cand[v].own > slack) continue;
        // Both literals' own terms, and each other column at the larger of its two moves.
        double sum = cand[u].by + cand[v].own;
        if (pos_[xv] != kNone) sum -= first_[pos_[xv]];
        for (auto t = of(cand[v].lit); t != by_lit_.end() && t->lit == cand[v].lit; ++t) {
          ++res_.work;
          if (idx[t->at] != xu) sum += std::max(0.0, t->by - first_[t->at]);
        }
        ++res_.work;
        if (!(sum > slack)) continue;
        const std::pair<Index, Index> pr{std::min(cand[u].lit, cand[v].lit), std::max(cand[u].lit, cand[v].lit)};
        if (opt_.known && std::binary_search(opt_.known->begin(), opt_.known->end(), pr)) continue;
        // A pair that a single row shows is no news to any step that looks for cliques.
        if (!cliques_read_) {
          cliques_read_ = true;
          collect_literal_cliques(p_, rows_, nullptr, opt_.carry, nullptr, limit_, res_.work, cliques_);
        }
        if (cliques_.together(pr.first, pr.second, res_.work)) continue;
        const unsigned long long key = static_cast<unsigned long long>(pr.first) * 2ULL * static_cast<unsigned long long>(n_) +
                                       static_cast<unsigned long long>(pr.second);
        if (!pair_seen_.insert(key).second) continue;
        res_.conflicts.push_back(pr);
        any = true;
        misses = 0;
        if (res_.conflicts.size() >= kMaxPairs) break;
      }
      for (auto t = ub; t != by_lit_.end() && t->lit == cand[u].lit; ++t) first_[t->at] = 0.0;
      idle = any ? 0 : idle + 1;
      if (res_.conflicts.size() >= kMaxPairs) break;
    }
  }

  // Whether literal l is the value of its column at which a term with coefficient a is not at its least.
  static bool costly(double a, Index l) { return (a > 0.0) == ((l & 1) != 0); }

  bool refuted() {
    res_.infeasible = true;
    return false;
  }

  void count(bool plain, long long& kind) {
    changed_ = true;
    if (plain) return;
    ++kind;
    res_.by_objective += objective_;
  }

  bool fix(Index j, double v, bool plain) {
    if (v < res_.lb[j] || v > res_.ub[j]) return false;
    if (res_.lb[j] == res_.ub[j]) return true;
    res_.lb[j] = res_.ub[j] = v;
    count(plain, res_.fixed);
    return true;
  }

  static constexpr size_t kMaxPairs = 1000000;
  struct IntBound {
    Index j;
    bool upper;
    double v;
    bool plain;
  };

  const MipProblem& p_;
  const ViPropOptions& opt_;
  ViPropResult& res_;
  const Index n_, m_;
  const bool broken_;
  long long limit_ = 0;
  SparseMatrix rows_;
  std::vector<Vi> vis_;           // by column side (2 j + upper), from vstart_
  std::vector<size_t> vstart_;
  bool changed_ = false, objective_ = false;
  // The row side at hand.
  std::vector<size_t> pos_;       // column -> its entry
  std::vector<double> add_, add2_;  // per literal: what its VIs add, all of them / beside the other groups
  std::vector<unsigned> seen_;
  unsigned tick_ = 0;
  std::vector<Index> lits_;
  std::vector<Move> moves_, by_lit_;
  std::vector<size_t> in_group_;
  std::vector<double> group_, up_, own_move_, first_;
  std::vector<std::pair<Index, bool>> refuted_;
  std::vector<IntBound> ints_;
  std::unordered_set<unsigned long long> pair_seen_;
  LiteralCliques cliques_;  // the rows' own, read when a first pair is found
  bool cliques_read_ = false;
};

}  // namespace

ViPropResult vi_propagate(const MipProblem& p, const ViPropOptions& opt) {
  ViPropResult res;
  ViProp(p, opt, res).run();
  std::sort(res.conflicts.begin(), res.conflicts.end());
  return res;
}

int vi_debug_broken() {
  const char* v = std::getenv("MILP_DEBUG_VI");
  return v ? std::atoi(v) : 0;
}

}  // namespace milp
