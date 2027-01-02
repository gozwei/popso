#include "milp/search/localcut_stats.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <memory>
#include <utility>

#include "milp/core/interrupt.hpp"
#include "milp/core/work.hpp"

namespace milp {

namespace {

constexpr int kRowsAdded = 20;  // cuts a round adds, as the tree's node separation

std::unique_ptr<Separator> make(int cls) {
  switch (cls) {
    case LocalCutArm::kCover: return make_cover_separator();
    case LocalCutArm::kMir: return make_mir_separator(false);  // no flow covers, as at nodes
    case LocalCutArm::kClique: return make_clique_separator();
    case LocalCutArm::kImplied: return make_implied_bound_separator();
    case LocalCutArm::kGomory: return make_gomory_separator();
    default: return make_tableau_mir_separator();
  }
}

// The cut data under q's bounds: the variable bounds of single rows as they follow from these bounds, then those of
// `data`, which hold in the smaller box too, as its implications and conflicts do.
CutData cut_data(const MipProblem& q, const CutData& data) {
  CutData d = data;
  d.build(q, data.lot_sizing ? LotSizing::Yes : LotSizing::No);
  const Index n = std::min(q.num_cols(), static_cast<Index>(std::min(data.vlb.size(), data.vub.size())));
  for (Index j = 0; j < n; ++j) {
    for (const bool upper : {false, true}) {
      for (const VarBound& vb : (upper ? data.vub : data.vlb)[static_cast<size_t>(j)]) {
        if (q.col_lb[static_cast<size_t>(vb.y)] < q.col_ub[static_cast<size_t>(vb.y)]) d.add_vb(j, vb, upper);
      }
    }
  }
  return d;
}

// One call of each separator, made for this round: some keep what they derived from the bounds of their first call.
void separate(const MipProblem& q, const CutData& data, DualSimplex& lp, const double* x, Index max_nnz,
              std::initializer_list<int> classes, LocalCutArm& arm, std::vector<Cut>& cand) {
  for (const int cls : classes) {
    if (interrupted_or_expired()) return;
    SepaContext ctx{q, lp, x, q.num_rows(), data, 0};
    if (cls == LocalCutArm::kGomory) ctx.max_nnz = max_nnz;
    const size_t from = cand.size();
    const std::unique_ptr<Separator> sep = make(cls);
    sep->separate(ctx, cand);
    arm.found[static_cast<size_t>(cls)].work = sep->work();
    for (size_t k = from; k < cand.size(); ++k) cand[k].sepa = cls;
  }
}

// The pool's choice among the candidates, and the node's LP with it.
void solve_with(const MipProblem& q, const DualSimplex& node, const double* x, Index max_nnz, const LpOptions& opt,
                std::vector<Cut> cand, LocalCutArm& arm) {
  arm.objective = node.objective();
  CutPoolOptions popt;
  popt.max_cuts = kRowsAdded;
  popt.max_nnz = max_nnz;
  popt.set_dense(q, false);
  CutPool pool(q, popt);
  for (Cut& c : cand) {
    LocalCutArm::Found& f = arm.found[static_cast<size_t>(c.sepa)];
    if (!pool.add(std::move(c), x)) continue;
    ++f.cuts;
    f.efficacy = std::max(f.efficacy, pool.cuts().back().efficacy);
  }
  arm.rows = pool.select();
  if (arm.rows.empty() || interrupted_or_expired()) return;
  std::vector<Index> start{0}, index;
  std::vector<double> value;
  std::vector<double> ub;
  for (const Cut& c : arm.rows) {
    ++arm.found[static_cast<size_t>(c.sepa)].chosen;
    index.insert(index.end(), c.idx.begin(), c.idx.end());
    value.insert(value.end(), c.val.begin(), c.val.end());
    start.push_back(static_cast<Index>(index.size()));
    ub.push_back(c.rhs);
  }
  const auto copy = std::make_unique<DualSimplex>(node);
  DualSimplex& lp = *copy;
  lp.set_weight_threads(1);
  lp.set_work_limit(-1);
  lp.set_node_cap(-1, false);
  const Index first = lp.num_rows();
  lp.add_rows(static_cast<Index>(ub.size()), start, index, value, std::vector<double>(ub.size(), -kInf), ub);
  for (size_t k = 0; k < arm.rows.size(); ++k) {
    if (arm.rows[k].tol > 0.0) lp.set_row_carry(first + static_cast<Index>(k), arm.rows[k].tol);
  }
  const long long work0 = lp.work(), iters0 = lp.iterations();
  arm.status = lp.solve(opt);
  arm.lp_work = lp.work() - work0;
  arm.lp_iters = lp.iterations() - iters0;
  if (arm.status == LpStatus::Optimal) arm.objective = lp.objective();
  arm.closed = arm.status == LpStatus::Infeasible || arm.status == LpStatus::CutoffReached ||
               (arm.status == LpStatus::Optimal && arm.objective >= opt.objective_cutoff);
  for (size_t k = 0; k < arm.rows.size(); ++k) {
    const Index j = lp.num_cols() + first + static_cast<Index>(k);
    if (lp.status(j) != VarStatus::Basic && std::abs(lp.reduced_cost(j)) > 1e-9) {
      ++arm.found[static_cast<size_t>(arm.rows[k].sepa)].binding;
    }
  }
}

void append(std::string& s, const char* name, const LocalCutArm& a, double sense, double offset) {
  static constexpr std::array<const char*, LocalCutArm::kClasses> kNames{"cover",   "mir",    "clique",
                                                                        "implied", "gomory", "tableau"};
  char buf[256];
  std::snprintf(buf, sizeof buf, " | %s status=%d closed=%d z=%.12g lpwork=%lld iters=%lld", name,
                static_cast<int>(a.status), a.closed ? 1 : 0, sense * (a.objective + offset), a.lp_work, a.lp_iters);
  s += buf;
  for (size_t c = 0; c < a.found.size(); ++c) {
    const LocalCutArm::Found& f = a.found[c];
    if (f.cuts == 0 && f.work == 0) continue;
    std::snprintf(buf, sizeof buf, " %s=%d,%.4g,%d,%d,%lld", kNames[c], f.cuts, f.efficacy, f.chosen, f.binding, f.work);
    s += buf;
  }
}

}  // namespace

long long LocalCutArm::sep_work() const {
  long long w = 0;
  for (const Found& f : found) w += f.work;
  return w;
}

LocalCutSample localcut_sample(const MipProblem& p, const CutData& data, const std::vector<double>& glb,
                               const std::vector<double>& gub, const DualSimplex& lp, const LpOptions& opt,
                               long long lp_work) {
  using A = LocalCutArm;
  LocalCutSample s;
  long long spent = 0;
  const work::Collect collect(&spent);
  const DeadlineScope deadline(opt.time_limit);
  s.objective = lp.objective();
  s.cutoff = opt.objective_cutoff;
  s.lp_work = lp_work;
  const Index n = lp.num_cols();
  const double* at = lp.x();
  const std::vector<double> x(at, at + n + lp.num_rows());
  const Index max_nnz = std::max<Index>(50, n / 4 + 20);  // the pool's limit at nodes
  MipProblem q = p;
  std::vector<Cut> cand;
  // G: the global bounds, on the LP copy too, where the Gomory separator reads them. A tableau row with a column at a
  // bound of the node alone then fails that separator's check against x and gives no cut: the others hold everywhere.
  // T: these candidates and the tableau c-MIR's.
  {
    q.col_lb = glb, q.col_ub = gub;
    const CutData d = cut_data(q, data);
    const auto g = std::make_unique<DualSimplex>(lp);
    for (Index j = 0; j < n; ++j) {
      if (g->col_lower(j) == glb[static_cast<size_t>(j)] && g->col_upper(j) == gub[static_cast<size_t>(j)]) continue;
      g->set_col_bounds(j, glb[static_cast<size_t>(j)], gub[static_cast<size_t>(j)]);
      ++s.tight;
    }
    separate(q, d, *g, x.data(), max_nnz, {A::kCover, A::kMir, A::kClique, A::kImplied, A::kGomory}, s.global, cand);
    solve_with(q, lp, x.data(), max_nnz, opt, cand, s.global);
    for (int c = 0; c < A::kTableau; ++c) {
      s.tableau.found[static_cast<size_t>(c)].work = s.global.found[static_cast<size_t>(c)].work;
    }
    separate(q, d, *g, x.data(), max_nnz, {A::kTableau}, s.tableau, cand);
    solve_with(q, lp, x.data(), max_nnz, opt, std::move(cand), s.tableau);
  }
  // L: the node's bounds.
  cand.clear();
  for (Index j = 0; j < n; ++j) {
    q.col_lb[static_cast<size_t>(j)] = lp.col_lower(j);
    q.col_ub[static_cast<size_t>(j)] = lp.col_upper(j);
  }
  const CutData d = cut_data(q, data);
  const auto l = std::make_unique<DualSimplex>(lp);
  separate(q, d, *l, x.data(), max_nnz, {A::kCover, A::kMir, A::kClique, A::kImplied, A::kGomory}, s.local, cand);
  solve_with(q, lp, x.data(), max_nnz, opt, std::move(cand), s.local);
  s.stopped = interrupted_or_expired();
  for (const LocalCutArm* a : {&s.global, &s.tableau, &s.local}) s.stopped = s.stopped || a->status == LpStatus::TimeLimit;
  return s;
}

std::string LocalCutSample::line(double sense, double offset) const {
  char buf[256];
  std::snprintf(buf, sizeof buf, "z=%.12g cutoff=%.12g lpwork=%lld tight=%d stopped=%d", sense * (objective + offset),
                sense * (cutoff + offset), lp_work, tight, stopped ? 1 : 0);
  std::string s = buf;
  append(s, "G", global, sense, offset);
  append(s, "T", tableau, sense, offset);
  append(s, "L", local, sense, offset);
  return s;
}

}  // namespace milp
