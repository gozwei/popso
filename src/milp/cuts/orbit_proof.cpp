#include "milp/cuts/orbit_proof.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <unordered_map>
#include <utility>

#include "milp/core/sparse.hpp"
#include "milp/core/work.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/symmetry.hpp"

namespace milp {

namespace {

// The rule's constants, set on neos-3988577-wolgan and on development models (T-1408).
constexpr int kMaxRounds = 200;
constexpr int kFlatRounds = 10;    // rounds after the last rise of the folded LP's value
constexpr int kCutsPerRound = 200;
constexpr int kMaxAge = 3;         // rounds with a basic logical after which a cut row leaves
constexpr double kCancel = 1e-9;   // a sum this far below its largest term is rounding

using Entry = std::pair<Index, double>;

// Sorted entries of one orbit added up, in place.
void add_up(std::vector<Entry>& e) {
  size_t w = 0;
  for (size_t k = 0; k < e.size(); ++k) {
    if (w > 0 && e[w - 1].first == e[k].first) {
      e[w - 1].second += e[k].second;
    } else {
      e[w++] = e[k];
    }
  }
  e.resize(w);
}

bool whole(double v) { return std::abs(v) < 9007199254740992.0 && v == std::floor(v); }

std::atomic<int> g_stop_at{static_cast<int>(OrbitPoll::None)}, g_stop_from{1}, g_polls{0};

// The folded rows' columns written over the problem's.
std::vector<Cut> unfold(const std::vector<Cut>& rows, const OrbitClasses& c, size_t* entries) {
  const size_t K = c.size.size(), n = c.of.size();
  std::vector<size_t> start(K + 1, 0);
  for (size_t j = 0; j < n; ++j) ++start[static_cast<size_t>(c.of[j]) + 1];
  for (size_t k = 0; k < K; ++k) start[k + 1] += start[k];
  std::vector<Index> member(n);
  std::vector<size_t> at(start.begin(), start.end() - 1);
  for (size_t j = 0; j < n; ++j) member[at[static_cast<size_t>(c.of[j])]++] = static_cast<Index>(j);
  std::vector<Cut> out;
  for (const Cut& r : rows) {
    Cut u;
    u.origin = "orbit", u.rhs = r.rhs, u.tol = r.tol;
    for (size_t t = 0; t < r.idx.size(); ++t) {
      const size_t o = static_cast<size_t>(r.idx[t]);
      for (size_t q = start[o]; q < start[o + 1]; ++q) u.idx.push_back(member[q]), u.val.push_back(r.val[t]);
    }
    *entries += u.idx.size();
    out.push_back(std::move(u));
  }
  return out;
}

void add_cut_rows(DualSimplex& lp, const std::vector<Cut>& cuts, bool with_tol) {
  if (cuts.empty()) return;
  std::vector<Index> start{0}, idx;
  std::vector<double> val, lb(cuts.size(), -kInf), ub;
  for (const Cut& k : cuts) {
    idx.insert(idx.end(), k.idx.begin(), k.idx.end());
    val.insert(val.end(), k.val.begin(), k.val.end());
    start.push_back(static_cast<Index>(idx.size()));
    ub.push_back(with_tol ? k.rhs + k.tol : k.rhs);
  }
  lp.add_rows(static_cast<Index>(cuts.size()), start, idx, val, lb, ub);
}

}  // namespace

void set_orbit_proof_stop(OrbitPoll at, int from) {
  g_polls = 0, g_stop_from = from, g_stop_at = static_cast<int>(at);
}

bool orbit_proof_stop_seen(OrbitPoll at) {
  if (g_stop_at.load(std::memory_order_relaxed) != static_cast<int>(at)) return false;
  return ++g_polls >= g_stop_from.load();
}

OrbitClasses orbit_classes(const Symmetry& sym, Index n) {
  std::vector<Index> up(static_cast<size_t>(n));
  std::iota(up.begin(), up.end(), 0);
  const auto root = [&](Index j) {
    while (up[j] != j) j = up[j] = up[up[j]];
    return j;
  };
  for (const auto& g : sym.gens) {
    for (const auto& [a, b] : g) {
      const Index ra = root(a), rb = root(b);
      if (ra != rb) up[std::max(ra, rb)] = std::min(ra, rb);
    }
  }
  OrbitClasses c;
  c.of.assign(static_cast<size_t>(n), -1);
  for (Index j = 0; j < n; ++j) {
    const Index r = root(j);  // the smallest column of its orbit, so numbered before
    if (r == j) c.of[j] = c.num(), c.size.push_back(0), c.first.push_back(j);
    c.of[j] = c.of[r];
    ++c.size[c.of[j]];
  }
  return c;
}

FoldedProblem fold_problem(const MipProblem& p, const OrbitClasses& c) {
  const Index m = p.num_rows(), K = c.num();
  FoldedProblem res;
  MipProblem& f = res.p;
  res.row_of.assign(static_cast<size_t>(m), -1);
  f.offset = p.offset, f.display_sense = p.display_sense;
  for (Index k = 0; k < K; ++k) {
    const Index j = c.first[k];
    const double s = static_cast<double>(c.size[k]);
    f.cost.push_back(p.cost[j]);
    f.col_lb.push_back(is_finite(p.col_lb[j]) ? s * p.col_lb[j] : p.col_lb[j]);
    f.col_ub.push_back(is_finite(p.col_ub[j]) ? s * p.col_ub[j] : p.col_ub[j]);
    f.is_int.push_back(p.is_int[j]);
  }
  // The rows' forms: the sums of the coefficients on each orbit, and the sides. Each form once, with the number of its rows.
  const SparseMatrix R = p.A.transpose();
  std::vector<size_t> start{0};
  std::vector<Entry> ent, row;
  std::vector<double> lo, up;
  std::vector<long long> count;
  std::unordered_multimap<uint64_t, Index> seen;
  const auto mix = [](uint64_t h, uint64_t v) { return ((h ^ v) * 0x9E3779B97F4A7C15ULL) ^ (h >> 29); };
  const auto bits = [](double v) {
    uint64_t u = 0;
    v = v == 0.0 ? 0.0 : v;  // -0.0 is 0.0
    std::memcpy(&u, &v, sizeof u);
    return u;
  };
  for (Index r = 0; r < m; ++r) {
    row.clear();
    for (Index k = R.begin(r); k < R.end(r); ++k) row.push_back({c.of[R.index[k]], R.value[k]});
    std::sort(row.begin(), row.end());  // by value too: the images of a row add up in one order, so to one double
    add_up(row);
    row.erase(std::remove_if(row.begin(), row.end(), [](const Entry& e) { return e.second == 0.0; }), row.end());
    if (row.empty()) continue;
    uint64_t h = mix(bits(p.row_lb[r]), bits(p.row_ub[r]));
    for (const auto& [o, s] : row) h = mix(mix(h, static_cast<uint64_t>(o)), bits(s));
    Index same = -1;
    const auto range = seen.equal_range(h);
    for (auto it = range.first; it != range.second && same < 0; ++it) {
      const size_t q = static_cast<size_t>(it->second);
      if (lo[q] == p.row_lb[r] && up[q] == p.row_ub[r] && start[q + 1] - start[q] == row.size() &&
          std::equal(row.begin(), row.end(), ent.begin() + static_cast<std::ptrdiff_t>(start[q]))) {
        same = it->second;
      }
    }
    if (same >= 0) {
      res.row_of[r] = same;
      ++count[same];
      continue;
    }
    res.row_of[r] = static_cast<Index>(count.size());
    seen.emplace(h, res.row_of[r]);
    ent.insert(ent.end(), row.begin(), row.end());
    start.push_back(ent.size());
    lo.push_back(p.row_lb[r]), up.push_back(p.row_ub[r]), count.push_back(1);
  }
  // The sum of a form's rows has the coefficient (sum on O) * rows / |O| on z_O; whole numbers over their common divisor.
  std::vector<Index> major, minor;
  std::vector<double> val;
  for (size_t q = 0; q < count.size(); ++q) {
    const double images = static_cast<double>(count[q]);
    double g = 0.0;
    bool ints = true;
    for (size_t k = start[q]; k < start[q + 1]; ++k) {
      double& a = ent[k].second;
      a = a * images / static_cast<double>(c.size[ent[k].first]);
      ints = ints && whole(a);
      if (!ints) continue;
      double x = std::abs(a), y = g;
      while (y != 0.0) x = std::fmod(x, y), std::swap(x, y);
      g = x;
    }
    if (!ints || g == 0.0) g = 1.0;
    res.row_scale.push_back(1.0 / g);
    for (size_t k = start[q]; k < start[q + 1]; ++k) {
      major.push_back(ent[k].first), minor.push_back(static_cast<Index>(q)), val.push_back(ent[k].second / g);
    }
    f.row_lb.push_back(is_finite(lo[q]) ? lo[q] * images / g : lo[q]);
    f.row_ub.push_back(is_finite(up[q]) ? up[q] * images / g : up[q]);
  }
  f.A = SparseMatrix::from_triplets(K, static_cast<Index>(count.size()), major, minor, val);
  return res;
}

bool fold_cut(const OrbitClasses& c, const MipProblem& folded, const Cut& cut, Cut* out) {
  std::vector<Entry> sums;
  sums.reserve(cut.idx.size());
  for (size_t k = 0; k < cut.idx.size(); ++k) sums.push_back({c.of[cut.idx[k]], cut.val[k]});
  std::sort(sums.begin(), sums.end());  // by value too: one order of adding up with every library's sort
  // The largest term of each orbit, in the order of the sums.
  std::vector<double> top;
  for (size_t k = 0; k < sums.size(); ++k) {
    if (k == 0 || sums[k].first != sums[k - 1].first) top.push_back(0.0);
    top.back() = std::max(top.back(), std::abs(sums[k].second));
  }
  add_up(sums);
  // Scaled by the smallest orbit, so that a cut that meets orbits of one size keeps the sums of its own coefficients.
  double scale = 0.0;
  for (const auto& [o, s] : sums) {
    const double size = static_cast<double>(c.size[o]);
    scale = scale == 0.0 ? size : std::min(scale, size);
  }
  *out = Cut{};
  out->origin = cut.origin;
  out->rhs = cut.rhs * scale;
  out->tol = cut.tol * scale;  // every image of the cut is valid up to the cut's own carry, and so is their mean
  for (size_t k = 0; k < sums.size(); ++k) {
    const Index o = sums[k].first;
    const double a = sums[k].second * (scale / static_cast<double>(c.size[o]));
    if (a == 0.0) continue;
    if (std::abs(sums[k].second) > kCancel * top[k]) {
      out->idx.push_back(o), out->val.push_back(a);
      continue;
    }
    // Terms that cancel leave a rounding error of 1e-17 or so, which the LP would take for a coefficient. Without the term
    // the cut holds with the side moved by the least that a z_O can be.
    const double b = a > 0.0 ? folded.col_lb[o] : folded.col_ub[o];
    if (!is_finite(b)) return false;
    out->rhs -= a * b;
  }
  return true;
}

double orbit_ray_margin(const MipProblem& p, const std::vector<Cut>& cuts, std::vector<double> ray) {
  if (ray.size() != static_cast<size_t>(p.num_rows()) + cuts.size()) return -kInf;
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  add_cut_rows(lp, cuts, true);  // a cut with a carry (MILP_CUT_ROWTOL) is valid up to it
  const double one = lp.farkas_bound(ray, 1e-9);
  for (double& v : ray) v = -v;
  const double other = lp.farkas_bound(ray, 1e-9);
  double margin = -kInf;
  for (const double v : {one, other}) {
    if (v > margin) margin = v;  // false for a NaN
  }
  return margin;
}

double orbit_ray_tolerance(const MipProblem& p, const OrbitClasses& c, const std::vector<Cut>& cuts,
                           const std::vector<double>& ray, const Tolerances& tol) {
  const size_t m = static_cast<size_t>(p.num_rows());
  if (ray.size() != m + cuts.size()) return kInf;
  const double ft = std::max(tol.primal_feas, Tolerances{}.primal_feas), it = std::max(ft, tol.integrality);
  std::vector<double> r(static_cast<size_t>(p.num_cols()), 0.0);  // A^T y, the cuts' rows with it
  double worth = 0.0;
  for (size_t i = 0; i < m; ++i) worth += std::abs(ray[i]) * ft;
  for (size_t k = 0; k < cuts.size(); ++k) {
    const double y = ray[m + k];
    // fold_cut's scale: a row that the average of a cut gives is the sum of so many of its images. (An orbit that left the cut
    // may have been smaller; then this is too much, which is the safe side.)
    Index images = 0;
    for (size_t t = 0; t < cuts[k].idx.size(); ++t) {
      const Index j = cuts[k].idx[t], size = c.size[c.of[j]];
      images = images == 0 ? size : std::min(images, size);
      r[j] += cuts[k].val[t] * y;
    }
    worth += std::abs(y) * std::max<Index>(images, 1) * ft;
  }
  for (Index j = 0; j < p.num_cols(); ++j) {
    for (Index q = p.A.begin(j); q < p.A.end(j); ++q) r[j] += p.A.value[q] * ray[p.A.index[q]];
    worth += std::abs(r[j]) * (p.is_int[j] ? it : ft);
  }
  return worth;
}

long long orbit_proof_work_limit(const MipProblem& p) {
  const long long size = static_cast<long long>(p.num_cols()) + p.num_rows() + 2 * static_cast<long long>(p.A.index.size());
  return std::min(400 * size + 30000000LL, 500000000LL);
}

OrbitProof orbit_proof(const MipProblem& p, const OrbitClasses& c, const OrbitProofOptions& opt) {
  OrbitProof res;
  OrbitProofStats& st = res.stats;
  const Index n = p.num_cols(), m = p.num_rows();
  if (static_cast<Index>(c.of.size()) != n) return res;
  const long long w0 = work::now(), nnz = static_cast<long long>(p.A.index.size());
  const long long max_work = opt.max_work > 0 ? opt.max_work : orbit_proof_work_limit(p);
  const auto used = [&] { return work::now() - w0; };
  const auto stopped = [&](OrbitPoll at) { return orbit_proof_stop_seen(at) || (opt.stop && opt.stop()); };

  const FoldedProblem folded = fold_problem(p, c);
  const MipProblem& f = folded.p;
  work::add(6 * nnz);
  const Index K = f.num_cols(), fm = f.num_rows();
  st.ran = true, st.orbits = K, st.rows = fm;

  // The problem's own LP, unsolved: the clique separator reads the rows from it.
  DualSimplex own;
  own.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  // The two separators read only the cut probing's conflicts of it, and there are none: the pairs of literals that the
  // clique separator finds at the point itself (pair_probe.hpp, SepaContext::orbits) are in their place.
  const CutData data;
  std::vector<std::unique_ptr<Separator>> separators;
  separators.push_back(make_clique_separator());
  separators.push_back(make_zerohalf_separator());

  DualSimplex fl;
  fl.load(f.A, f.cost, f.col_lb, f.col_ub, f.row_lb, f.row_ub);
  LpOptions lo;
  lo.tol = opt.tol;
  lo.farkas_tol_resolve = false;
  lo.checkpoint = [&](long long) { return !stopped(OrbitPoll::FoldedLp); };
  lo.checkpoint_every = 1;
  const auto solve = [&] {
    fl.set_work_limit(fl.work() + std::max(0LL, max_work - used()));  // its work is in used() too
    const LpStatus s = fl.solve(lo);
    if (s == LpStatus::Infeasible) {
      st.lp_infeasible = true, st.end = "infeasible";
    } else if (s == LpStatus::TimeLimit) {
      st.end = used() >= max_work ? "work limit" : "stopped";
    } else if (s != LpStatus::Optimal) {
      st.end = to_string(s);
    }
    return s;
  };

  std::vector<Cut> rows, dropped;  // the cut rows in the folded LP, and those that left it
  std::vector<int> age;            // of each row: rounds in a row with a basic logical
  LpStatus ls = solve();
  if (ls == LpStatus::Optimal) st.first = st.last = fl.objective();
  int last_rise = 0;
  std::vector<double> z, mean(static_cast<size_t>(n));
  for (int round = 1; ls == LpStatus::Optimal; ++round) {
    if (round > kMaxRounds) { st.end = "rounds"; break; }
    if (round - last_rise > kFlatRounds) { st.end = "flat"; break; }
    if (used() > max_work) { st.end = "work limit"; break; }
    if (stopped(OrbitPoll::Round)) { st.end = "stopped"; break; }
    z.assign(fl.x(), fl.x() + K);
    for (Index j = 0; j < n; ++j) mean[j] = z[c.of[j]] / static_cast<double>(c.size[c.of[j]]);
    CutPoolOptions po;
    po.max_cuts = kCutsPerRound;
    CutPool pool(f, po);
    SepaContext ctx{p, own, mean.data(), m, data, round};
    ctx.orbits = &c;
    bool stop = false;
    for (const auto& sep : separators) {
      std::vector<Cut> found;
      sep->separate(ctx, found);
      work::add(sep->work());
      for (Cut& k : found) {
        if (!(k.activity(mean.data()) - k.rhs > 1e-6 * std::max(1.0, std::abs(k.rhs)))) continue;
        k.rhs -= opt.shift;
        Cut avg;
        if (fold_cut(c, f, k, &avg)) pool.add(std::move(avg), z.data());
      }
      stop = stopped(OrbitPoll::Separator);
      if (stop) break;
    }
    if (stop) { st.end = "stopped"; break; }
    for (size_t k = 0; k < dropped.size(); ++k) {
      Cut again = dropped[k];
      again.pool_id = static_cast<int>(k);
      pool.add(std::move(again), z.data());
    }
    std::vector<Cut> cuts = pool.select();
    if (cuts.empty()) { st.end = "no cut"; break; }
    std::vector<char> back(dropped.size(), 0);
    for (Cut& k : cuts) {
      if (k.pool_id >= 0) back[static_cast<size_t>(k.pool_id)] = 1;
      k.pool_id = -1;
    }
    size_t left = 0;
    for (size_t k = 0; k < dropped.size(); ++k) {
      if (back[k]) continue;
      if (left != k) dropped[left] = std::move(dropped[k]);
      ++left;
    }
    dropped.resize(left);
    add_cut_rows(fl, cuts, false);
    st.added += cuts.size(), st.rounds = round;
    rows.insert(rows.end(), cuts.begin(), cuts.end());
    age.resize(rows.size(), 0);
    ls = solve();
    if (ls != LpStatus::Optimal) break;
    if (fl.objective() > st.last + 1e-7 * std::max(1.0, std::abs(st.last))) last_rise = round;
    st.last = std::max(st.last, fl.objective());
    // Rows with a basic logical for three rounds leave; the pool takes them back where they are violated.
    std::vector<Index> gone;
    size_t keep = 0;
    for (size_t k = 0; k < rows.size(); ++k) {
      const Index i = fm + static_cast<Index>(k);
      age[k] = fl.row_is_basic(i) ? age[k] + 1 : 0;
      if (age[k] >= kMaxAge) {
        gone.push_back(i);
        dropped.push_back(std::move(rows[k]));
        continue;
      }
      if (keep != k) rows[keep] = std::move(rows[k]), age[keep] = age[k];
      ++keep;
    }
    rows.resize(keep), age.resize(keep);
    if (!gone.empty()) {
      fl.remove_rows(gone);
      ls = solve();  // the same vertex: no pivot
    }
  }

  // The ray back on the problem: a folded row is its rows' sum times the scale, and a cut's row over the orbits' sums is its
  // row over the columns, so both LPs give the ray the same margin.
  std::vector<double> y;
  if (st.lp_infeasible && fl.farkas_proof(y) && y.size() == static_cast<size_t>(fm) + rows.size()) {
    res.cuts = unfold(rows, c, &st.entries);
    st.cuts = res.cuts.size();
    res.ray.assign(static_cast<size_t>(m) + rows.size(), 0.0);
    for (Index r = 0; r < m; ++r) {
      const Index q = folded.row_of[r];
      if (q >= 0) res.ray[r] = y[q] * folded.row_scale[q];
    }
    for (size_t k = 0; k < rows.size(); ++k) res.ray[static_cast<size_t>(m) + k] = y[static_cast<size_t>(fm) + k];
    st.margin = orbit_ray_margin(p, res.cuts, res.ray);
    st.tolerance = orbit_ray_tolerance(p, c, res.cuts, res.ray, opt.tol);
    work::add(3 * nnz + 3 * static_cast<long long>(st.entries));
    st.proved = st.margin > st.tolerance;
  }
  st.work = used();
  return res;
}

}  // namespace milp
