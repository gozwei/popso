#include "milp/search/tmir_yield.hpp"

#include <cstdio>
#include <mutex>

namespace milp {

namespace {
std::mutex g_mu;
TmirYieldTally g_total;
}  // namespace

TmirYieldTally tmir_yield_counts() {
  std::lock_guard<std::mutex> lk(g_mu);
  return g_total;
}

void count_tmir_yield(const TmirYieldTally& t) {
  std::lock_guard<std::mutex> lk(g_mu);
  g_total.add(t);
}

std::string tmir_yield_text(const TmirYieldTally& t, const char* of) {
  std::string s;
  char b[640];
  for (int k = 0; k < 2; ++k) {
    const TmirYieldTally::Class& c = t.c[k];
    std::snprintf(b, sizeof b,
                  "Tableau call yield (MILP_TMIR_YIELD=%d, %s), %s: %lld calls, work %.4g, %lld empty, %lld over budget"
                  " (%lld rows left); cuts %lld made = %lld refused + %lld dropped + %lld pool duplicates + %lld"
                  " selected (in %lld calls); rows %lld applied at once, %lld first and %lld repeated by pool scans, %lld"
                  " binding\n",
                  t.mode, of,
                  k == 0        ? "calls the rule runs"
                  : t.mode == 1 ? "calls the rule would skip (they ran)"
                                : "calls the rule skipped",
                  c.calls, static_cast<double>(c.work),
                  c.empty, c.budget, c.rows_left, c.made, c.refused, c.dropped, c.dup, c.selected, c.useful, c.applied,
                  c.first, c.again, c.bound);
    s += b;
  }
  std::snprintf(b, sizeof b,
                "Tableau call yield: %lld calls without a finite gap, %lld workers with a first selected cut after %d calls,"
                " longest interval %d\n",
                t.no_gap, t.late_first, TmirYield::kGuard, t.max_interval);
  return s + b;
}

}  // namespace milp
