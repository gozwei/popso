// Implied bound cuts. For a row and a binary y in it, fixing y to 0 or to 1
// implies (by activity bounds of the rest of the row) bounds v0 / v1 on each
// other variable x of the row. Since y is binary, x <= v0 + (v1 - v0) y holds
// (similarly for lower bounds); it is a cut when tighter than x's own bound,
// e.g. the disaggregated facility constraints x_ij <= u_ij y_i implied by a
// capacity row sum_j x_ij <= cap_i y_i. Bounds on general integers implied
// over several rows come from probing (CutData::probe).
//
// MILP_IMP_CLIQUE (imp_clique.hpp, off): the implied bounds of single rows on one column, combined over binaries of
// which at most one is 1, as further cuts.

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "milp/cuts/cut.hpp"
#include "milp/cuts/imp_clique.hpp"

namespace milp {

namespace {

struct Implication {
  Index x, y;
  double v0, v1;  // bound on x when y = 0 / y = 1
  bool upper;     // x <= ... (true) or x >= ... (false)
};

class ImpliedBoundSeparator : public Separator {
 public:
  const char* name() const override { return "implbd"; }
  void separate(const SepaContext& ctx, std::vector<Cut>& out) override;
  long long work() const override { return work_ + extra_work_; }
  long long extra_work() const override { return extra_work_; }

 private:
  long long work_ = 0;  // implications checked by the last call
  void build(const MipProblem& p, bool keep_sides);
  void separate_single(const SepaContext& ctx, std::vector<Cut>& out);
  bool built_ = false;
  bool vb_store_ = !std::getenv("MILP_NO_IMPLBD_VB");
  std::vector<Implication> imps_;
  // MILP_IMP_CLIQUE (SepaContext::imp_clique at the first call): the row side of each implication (2 i: row i's upper
  // side, 2 i + 1: its lower side), -1 for those on a binary; else empty.
  std::vector<Index> imp_side_;
  ImpCliqueCombiner combiner_;
  long long extra_work_ = 0;  // the combiner's, in the last call
};

bool binary(const MipProblem& p, Index j) { return p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0; }

void ImpliedBoundSeparator::build(const MipProblem& p, bool keep_sides) {
  built_ = true;
  const SparseMatrix R = p.A.transpose();
  // Rows up to MILP_IMPLBD_ROWLEN entries (default 500). neos-848589 (uncapacitated facility location, rows
  // sum_j x_ij <= M y_i with 737 entries): its disaggregated rows x_ij <= d_j y_i come from these implications,
  // and with the limit of 500 the root bound stays at 513; with 5000 it is
  // 2008 (optimum 2351.4).
  static const Index kMaxRowLen = [] { const char* v = std::getenv("MILP_IMPLBD_ROWLEN"); return v ? static_cast<Index>(std::atoi(v)) : Index{500}; }();
  constexpr size_t kMaxImplications = 2000000;
  // MILP_IMPLBD_MARGIN (T-0188): s_v = b - rest - ay v is a difference of numbers as large as the row's terms; on rows
  // of 2e9 (shifted integer columns) its rounding, a few ulps of 2e9, divided by a small |ax| (1.5e-8) moved the
  // implied bound 1e-5 to 8 units past an optimum tight on the row (search fuzz, implied 1110003 #9797 and six
  // more cases). On (the default since T-0287; =0 restores the old bounds): s_0 and s_1 are relaxed outward by their
  // rounding error bound (implied_bound_margin) before the division, and the implication is kept only if it still
  // beats x's bound.
  const bool margin = implbd_margin_enabled();
  for (Index i = 0; i < p.num_rows() && imps_.size() < kMaxImplications; ++i) {
    const Index rb = R.begin(i), re = R.end(i);
    if (re - rb < 2 || re - rb > kMaxRowLen) continue;
    for (double sign : {1.0, -1.0}) {  // the row side as  sum (sign * a) x <= b
      const double b = sign > 0 ? p.row_ub[i] : -p.row_lb[i];
      if (!is_finite(b)) continue;
      // Minimal activity of the row; rows with unbounded terms are skipped.
      double minact = 0.0, mag = std::abs(b);
      bool finite = true;
      for (Index k = rb; k < re && finite; ++k) {
        const Index j = R.index[k];
        const double a = sign * R.value[k];
        const double bnd = a > 0 ? p.col_lb[j] : p.col_ub[j];
        finite = is_finite(bnd);
        minact += a * bnd;
        mag += std::abs(a * bnd);
      }
      if (!finite) continue;
      const double err = margin ? implied_bound_margin(re - rb, mag) : 0.0;
      for (Index ky = rb; ky < re; ++ky) {
        const Index y = R.index[ky];
        if (!binary(p, y)) continue;
        const double ay = sign * R.value[ky];
        const double ymin = std::min(ay, 0.0);  // y's share of minact
        for (Index kx = rb; kx < re; ++kx) {
          const Index x = R.index[kx];
          if (x == y) continue;
          const double ax = sign * R.value[kx];
          const double xmin = ax > 0 ? ax * p.col_lb[x] : ax * p.col_ub[x];
          const double rest = minact - ymin - xmin;  // minimal activity without x and y
          // ax * x <= b - rest - ay * y  for y in {0, 1}
          double s0 = b - rest, s1 = b - rest - ay;
          if (margin) s0 += err, s1 += err;
          if (ax > 0) {
            const double ub = p.col_ub[x];
            const double c0 = std::min(s0 / ax, ub), c1 = std::min(s1 / ax, ub);
            if (is_finite(c0) && is_finite(c1) && std::min(c0, c1) < ub - 1e-6) imps_.push_back({x, y, c0, c1, true});
          } else {
            const double lb = p.col_lb[x];
            const double c0 = std::max(s0 / ax, lb), c1 = std::max(s1 / ax, lb);
            if (is_finite(c0) && is_finite(c1) && std::max(c0, c1) > lb + 1e-6) imps_.push_back({x, y, c0, c1, false});
          }
          if (keep_sides) imp_side_.resize(imps_.size(), binary(p, x) ? -1 : 2 * i + (sign < 0));  // of the one added
          if (imps_.size() >= kMaxImplications) break;
        }
      }
    }
  }
}

void ImpliedBoundSeparator::separate(const SepaContext& ctx, std::vector<Cut>& out) {
  if (!built_) build(ctx.p, ctx.imp_clique > 0);
  separate_single(ctx, out);
  extra_work_ = 0;
  if (ctx.imp_clique < 2 || imp_side_.size() != imps_.size()) return;
  combiner_.begin_call();
  if (!combiner_.ready()) {
    combiner_.begin(ctx);
    for (size_t k = 0; k < imps_.size(); ++k) {
      const Implication& im = imps_[k];
      if (imp_side_[k] >= 0) combiner_.offer(ctx.p, im.x, im.y, im.v0, im.v1, im.upper, imp_side_[k]);
    }
    combiner_.close();
  }
  combiner_.separate(ctx, out);  // after all the others: their order is the one without it
  extra_work_ = combiner_.work();
}

void ImpliedBoundSeparator::separate_single(const SepaContext& ctx, std::vector<Cut>& out) {
  const double* xv = ctx.x;
  auto check = [&](const auto& im) {
    const double bound = im.v0 + (im.v1 - im.v0) * xv[im.y];
    // The test first: nearly every implication holds at the LP point, and building the cut before the test
    // allocated its index array for each of them (neos-3046615-murg: 5% of the thread time in malloc / free).
    if (im.upper ? xv[im.x] <= bound + 1e-6 : xv[im.x] >= bound - 1e-6) return;
    Cut c;
    c.origin = "implbd";
    c.idx = {im.x, im.y};
    if (im.upper) {
      c.val = {1.0, -(im.v1 - im.v0)};  // x - (v1 - v0) y <= v0
      c.rhs = im.v0;
    } else {
      c.val = {-1.0, im.v1 - im.v0};  // -x + (v1 - v0) y <= -v0
      c.rhs = -im.v0;
    }
    out.push_back(std::move(c));
  };
  for (const Implication& im : imps_) check(im);
  for (const ProbeImplication& im : ctx.data.probe_imps) check(im);
  work_ = static_cast<long long>(imps_.size() + ctx.data.probe_imps.size());
  // Variable bounds of the store (two-variable rows, implied by single rows, probing) on binaries.
  const MipProblem& p = ctx.p;
  if (!vb_store_) return;
  for (Index j = 0; j < static_cast<Index>(ctx.data.vub.size()); ++j) {
    work_ += 1 + static_cast<long long>(ctx.data.vlb[j].size() + ctx.data.vub[j].size());
    for (int side = 0; side < 2; ++side) {
      for (const VarBound& vb : side ? ctx.data.vlb[j] : ctx.data.vub[j]) {
        if (!binary(p, vb.y)) continue;
        check(Implication{j, vb.y, vb.constant, vb.constant + vb.coef, side == 0});
      }
    }
  }
}

}  // namespace

std::unique_ptr<Separator> make_implied_bound_separator() { return std::make_unique<ImpliedBoundSeparator>(); }

}  // namespace milp
