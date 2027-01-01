#include "milp/conic/recentre.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

#include "milp/conic/infeasible.hpp"
#include "milp/conic/relaxation.hpp"
#include "milp/core/exact_sum.hpp"
#include "milp/core/timer.hpp"

namespace milp {

namespace {

constexpr int kRuns = 3;
constexpr int kGridBits = 40;  // left for a coefficient: 13 bits of a double
constexpr double kEps = std::numeric_limits<double>::epsilon();
// The proof after a run that stopped, under MILP_OA_SIDE_EXACT=2 (T-1326). The first LP proves that a chain has no point
// where it has none (24 of 129 to 8,193 columns, equal weights and not); small models with dense rows took up to 192 LPs. So
// it is a short look, and the full one (kFullProof) comes only where no run finds a point.
constexpr ProofWork kFirstLook{1e7, 250.0};

// A plain sum of products that knows whether it lost anything.
struct Plain {
  double sum = 0.0;
  bool exact = true;
  void add(double a, double b) {
    const double t = a * b, v = sum + t, z = v - sum;
    if (std::fma(a, b, -t) != 0.0 || (sum - (v - z)) + (t - z) != 0.0) exact = false;
    sum = v;
  }
};

// What an ExactSum of this many terms, their sizes adding up to `size`, may be off by beside value_error().
double second_order(size_t terms, double size) { return 16.0 * static_cast<double>(terms + 4) * kEps * kEps * size; }

// The sum as an upper (dir 1) or a lower side (dir -1): itself where it is exact, else beyond it.
double side_of(const ExactSum& s, double dir, double lost) {
  const double v = s.value();
  if (lost == 0.0 && s.value_error() == 0.0) return v;
  return std::nextafter(std::nextafter(v, dir * kInf) + dir * lost, dir * kInf);
}

}  // namespace

bool recentre(const MipProblem& p, const std::vector<double>& at, Recentred& out) {
  const size_t n = static_cast<size_t>(p.num_cols()), m = static_cast<size_t>(p.num_rows());
  if (at.size() != n || !p.bilinear.empty() || !p.implications.empty() || p.quadratic()) return false;
  for (const QuadRow& q : p.quad_rows) {
    if (q.cone || q.epigraph >= 0) return false;
  }
  double top = 0.0;
  for (const double v : at) top = std::isfinite(v) ? std::max(top, std::abs(v)) : kInf;
  if (!(top > 1e-100) || top > 1e100) return false;
  const double grid = std::ldexp(1.0, std::ilogb(top) + 1 - kGridBits);
  out.p = p;
  out.exact = true;
  ExactSum offset(p.offset);
  out.centre.resize(n);
  std::vector<ExactSum> moved(m, ExactSum(0.0));
  std::vector<double> size(m, 0.0);
  std::vector<size_t> terms(m, 0);
  std::vector<Plain> plain(m);
  for (size_t j = 0; j < n; ++j) {
    const double c = out.centre[j] = std::nearbyint(at[j] / grid) * grid;
    if (c == 0.0) continue;
    offset.add_product(p.cost[j], c);
    // (Of two terms value() and value_error() are the exact difference.)
    ExactSum lo(-c), hi(-c);
    lo.add(p.col_lb[j]), hi.add(p.col_ub[j]);
    if (is_finite(p.col_lb[j])) out.p.col_lb[j] = side_of(lo, -1.0, 0.0);
    if (is_finite(p.col_ub[j])) out.p.col_ub[j] = side_of(hi, 1.0, 0.0);
    for (Index k = p.A.begin(static_cast<Index>(j)); k < p.A.end(static_cast<Index>(j)); ++k) {
      const size_t i = static_cast<size_t>(p.A.index[k]);
      moved[i].add_product(-p.A.value[k], c);
      plain[i].add(p.A.value[k], c);
      size[i] += std::abs(p.A.value[k] * c);
      ++terms[i];
    }
  }
  out.p.offset = offset.value();
  for (size_t i = 0; i < m; ++i) {
    if (terms[i] == 0) continue;
    ExactSum lo = moved[i], hi = moved[i];
    lo.add(p.row_lb[i]), hi.add(p.row_ub[i]);
    const double lost = plain[i].exact ? 0.0 : second_order(terms[i], size[i]);
    if (p.row_lb[i] == p.row_ub[i]) {
      if (lost != 0.0 || hi.value_error() != 0.0) out.exact = false;
      out.p.row_lb[i] = out.p.row_ub[i] = hi.value();
      continue;
    }
    if (is_finite(p.row_lb[i])) out.p.row_lb[i] = side_of(lo, -1.0, lost);
    if (is_finite(p.row_ub[i])) out.p.row_ub[i] = side_of(hi, 1.0, lost);
  }
  // a'x + x'Sx = (a'c + c'Sc) + (a + 2 S c)'y + y'Sy.
  for (QuadRow& q : out.p.quad_rows) {
    std::map<Index, Plain> slope;
    const auto c = [&](Index j) { return out.centre[static_cast<size_t>(j)]; };
    const bool up = is_finite(q.hi);
    ExactSum side(up ? q.hi : q.lo);
    double sum = 0.0;
    for (size_t k = 0; k < q.idx.size(); ++k) {
      slope[q.idx[k]].add(q.val[k], 1.0);
      side.add_product(-q.val[k], c(q.idx[k]));
      sum += std::abs(q.val[k] * c(q.idx[k]));
    }
    for (size_t k = 0; k < q.qc.size(); ++k) {
      const double ci = c(q.qi[k]), cj = c(q.qj[k]);
      slope[q.qi[k]].add(q.qc[k], cj);
      slope[q.qj[k]].add(q.qc[k], ci);
      side.add_product(-q.qc[k], ci, cj);
      sum += std::abs(q.qc[k] * ci * cj);
    }
    (up ? q.hi : q.lo) = side_of(side, up ? 1.0 : -1.0, second_order(q.idx.size() + 2 * q.qc.size(), sum));
    q.idx.clear(), q.val.clear();
    bool finite = std::isfinite(sum) && std::isfinite(up ? q.hi : q.lo);
    for (const auto& [j, v] : slope) {
      finite = finite && std::isfinite(v.sum);
      out.exact = out.exact && v.exact;
      if (v.sum != 0.0) q.idx.push_back(j), q.val.push_back(v.sum);
    }
    if (!finite) return false;
  }
  return true;
}

RecentredConic recentred_conic(const MipProblem& p, std::vector<double> at, ConicOptions co,
                               const std::function<double(const std::vector<double>&)>& miss, double tol, const Logger& log,
                               bool bounded) {
  RecentredConic out;
  const Timer timer;
  const double limit = co.time_limit;
  const auto proven = [&](const MipProblem& q, const ConicProblem& cp, const ConicMap& map, const ConicResult& cr,
                          const ProofWork& most) {
    const InfeasProof proof = prove_infeasible(q, cp, map, cr.z, limit - timer.elapsed(), Tolerances{}.primal_feas, most);
    out.infeasible = proof.verdict == InfeasProof::Proven;
    log.log(1, "  conic method around its own point: %s, %s on the model's rows (%d LPs, MILP_OA_SIDE_EXACT)\n",
            to_string(cr.status), to_string(proof.verdict), proof.rounds);
    return proof;
  };
  // The bounded proof after the first run that ended for want of work: asked again, with more, if no run finds a point.
  struct {
    bool any = false;
    MipProblem p;
    ConicProblem cp;
    ConicMap map;
    ConicResult cr;
  } open;
  for (int run = 0; run < kRuns; ++run) {
    Recentred r;
    ConicProblem cp;
    ConicMap map;
    co.time_limit = limit - timer.elapsed();
    if (!(co.time_limit > 0.0) || !recentre(p, at, r) || !conic_relaxation(r.p, cp, nullptr, &map)) break;
    ConicResult cr = solve_conic(cp, co);
    const bool stopped = cr.status == ConicStatus::NumericalError || cr.status == ConicStatus::IterationLimit;
    // A run that stopped without a claim: its multipliers may still say where to look (once: up to 200 LPs).
    if (r.exact && (cr.status == ConicStatus::PrimalInfeasible || (stopped && run == 0 && !cr.z.empty()))) {
      const InfeasProof proof = proven(r.p, cp, map, cr, !bounded ? ProofWork{} : stopped ? kFirstLook : kFullProof);
      if (out.infeasible || !stopped) break;
      if (bounded && proof.verdict == InfeasProof::Open && proof.spent) {
        open.any = true, open.p = r.p, open.cp = cp, open.map = map, open.cr.status = cr.status, open.cr.z = cr.z;
      }
    }
    if ((cr.status != ConicStatus::Optimal && !stopped) || cr.x.size() != at.size()) {
      log.log(1, "  conic method around its own point: %s (MILP_OA_SIDE_EXACT)\n", to_string(cr.status));
      break;
    }
    for (size_t j = 0; j < at.size(); ++j) at[j] = r.centre[j] + cr.x[j];
    const double v = miss(at);
    log.log(1, "  conic method around its own point: %s, violation %.2e (MILP_OA_SIDE_EXACT)\n", to_string(cr.status), v);
    if (stopped) continue;  // the next run around where it stopped
    if (out.x.empty() || v < out.violation) {
      cr.x = at;
      cr.reduced_accuracy = cr.reduced_accuracy || !r.exact;
      out.x = at, out.violation = v, out.cr = std::move(cr), out.cp = std::move(cp), out.map = std::move(map);
    }
    if (v <= tol) break;
  }
  if (open.any && !out.infeasible && (out.x.empty() || out.violation > tol)) proven(open.p, open.cp, open.map, open.cr, kFullProof);
  return out;
}

}  // namespace milp
