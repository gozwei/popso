#pragma once
// MILP_CUT_FRAC_SAFE (T-0758; on by default since T-0771, 0: off; read once per process): no Gomory or MIR cut is built
// from a fractional part that rounding has moved onto the next integer. Meant to go with MILP_LP_COL_SCALE=2 and
// MILP_TMIR_DROPVAL=2: each of the three alone turns some right answer wrong.
//
// Both roundings read the fraction of a coefficient as a - floor(a). In doubles that is 1.0 for a = -5.5e-17, so the
// GMI function's 1 - f is 0 (exactly: 5.5e-17) and the c-MIR function's floor(a) + (f - f0) / (1 - f0) is -1 + 1 = 0
// (exactly: a / (1 - f0)): the term is lost from the cut. On a column with a range of 2^53 to 2^59 it is worth 1 or
// more, and the cut removes the optimum (a continuous column in tiny units that presolve finds implied integer, or a
// declared integer one; T-0696's m203 and m81, T-0759's tiny1_70 and tiny1_674: wrong OPTIMAL since v0.5.0). The same
// holds for a quotient a / delta that rounds up to an integer.
//
// With the switch on, each cut built (gomory.cpp, mir.cpp: paths, tableau rows, network cut-sets, root and nodes; the
// reasons' MIR step of genres.cpp) adds up what its rounded coefficients can lose: the coefficient's distance from a
// bound on its safe side (the two functions below) times the column's range. While the sum is at most kCutFracShare of
// the cut's largest coefficient, a quarter of the safety margin clean_cut gives every cut (MILP_GMI_ROUND and
// MILP_TMIR_EXACT leave up to half of it to other errors), the cut stays as it is, bit for bit. Above, the cut is built
// again with the coefficients from the safe side: weakened, or refused by clean_cut where a tiny coefficient stands on
// a column that has no bound to move it to.
//
// The integer slack of a one-sided row has no finite range in the LP, so by that range alone the rounding of any of its
// fractions is charged in full, however small: 187,078 of the 187,578 Gomory cuts built again on 155 MIPLIB models, for
// slacks that their rows keep small (T-0784). A slack's range in a Gomory cut is therefore also bounded by its row's
// activity over the bounds of the row's columns (LogicalReach). Both are bounds on the loss, and the smaller one counts.
// Not covered: the rounding of the continuous terms' coefficients, and on a column without a bound a coefficient's own
// last bits (2^-49 of it): no side covers those.

namespace milp {

bool cut_frac_safe_enabled();
void set_cut_frac_safe(int mode);  // a test's override: 0 off, 1 on, -1 the environment

constexpr double kCutFracShare = 0.25e-10;
constexpr double kCutFracUlps = 0x1p-49;  // a coefficient's own last bits, relative

// The c-MIR coefficient delta F(a / delta), F(q) = floor(q) + max(0, q - floor(q) - f0) / (1 - f0), of a <= cut, from
// below: at most the exact value and within about 2^-49 of it, relative. delta > 0, 0 < f0 < 1.
double mir_coef_below(double a, double delta, double f0);

// What the side delta floor(beta / delta) of a c-MIR cut lacks because delta (fl + f0), with fl and f0 the floor and
// the fraction as computed, may lie below beta: at least max(0, beta - delta (fl + f0)) / (1 - f0).
double mir_side_loss(double beta, double delta, double fl, double f0);

// The GMI coefficient min(f / f0, (1 - f) / (1 - f0)), f = a - floor(a), of a >= cut: within 2^-50 of the exact value,
// relative.
double gmi_coef(double a, double f0);

// What a GMI cut sum g_j y_j >= 1 can lose because some g_j lie below the exact function's G_j, by e_j. Each term is
// charged one of two ways: e_j times y_j's range (added up), or the share e_j / G_j of the cut, since all the terms are
// >= 0 and sum G y >= 1 (the largest one, once for all such terms). The share starts at the 2^-49 that every term's own
// rounding is within.
class GmiLoss {
 public:
  void add(double e, double range, double share) {
    const double by_range = e * range;
    if (by_range <= share) {
      sum_ += by_range;
    } else if (share > share_) {
      share_ = share;
    }
  }
  void add(double loss) { sum_ += loss; }
  double total() const { return (sum_ + share_) * (1.0 + 0x1p-40); }

 private:
  double sum_ = 0.0, share_ = kCutFracUlps;
};

// How far a row's logical s = sum v_k x_k can be from the bound it stands at, with x_k in [lb_k, ub_k]: at least
// bound - min s (at its upper bound) or max s - bound (at its lower), rounding included; kInf where a column has no
// bound on the side that counts.
class LogicalReach {
 public:
  LogicalReach(double bound, bool at_upper) : bound_(bound), at_upper_(at_upper), size_(bound < 0.0 ? -bound : bound) {}
  void add(double v, double lb, double ub);
  double value() const;

 private:
  double bound_;
  bool at_upper_;
  double size_;  // |bound| + the sum of |v_k x_k|
  double act_ = 0.0;
  long long terms_ = 0;
};

// What the switch did, over the whole process (every search, sub-MIPs and concurrent solves included): cuts built
// again, those of them with a coefficient off by more than its last bits, and those then refused. solve() prints what
// one solve added (verbosity 2, when not 0).
enum class CutFracKind { Gomory, Mir, Conflict };
struct CutFracCounts {
  long long again[3] = {0, 0, 0}, lost[3] = {0, 0, 0}, refused[3] = {0, 0, 0};
};
CutFracCounts cut_frac_counts();
void count_cut_frac(CutFracKind kind, bool lost);
void count_cut_frac_refused(CutFracKind kind);

}  // namespace milp
