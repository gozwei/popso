#include "milp/search/lexred.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace milp {

namespace {

// Integer bounds read rounded inward (bounds of integer columns are whole numbers up to the propagation's rounding).
double ilo(double v) { return std::ceil(v - 1e-6); }
double ihi(double v) { return std::floor(v + 1e-6); }

// Whether the pairs from k on can satisfy x_a >=lex x_b: some pair can have x_a > x_b with all before it able to be
// equal, or all can be equal. Crossed bounds: true (no conclusion).
bool suffix_can_hold(const LexInvolution& g, size_t k, const std::vector<double>& lb, const std::vector<double>& ub) {
  for (; k < g.pairs.size(); ++k) {
    const auto [a, b] = g.pairs[k];
    const double la = ilo(lb[a]), ua = ihi(ub[a]), lo_b = ilo(lb[b]), ub_b = ihi(ub[b]);
    if (la > ua || lo_b > ub_b) return true;
    if (ua > lo_b) return true;                                    // x_a > x_b possible
    if (std::max(la, lo_b) <= std::min(ua, ub_b)) continue;       // only equal possible
    return false;                                                  // x_a < x_b forced
  }
  return true;
}

}  // namespace

int lexred_mode() {
  const char* v = std::getenv("MILP_LEXRED");
  return v != nullptr ? std::atoi(v) : 0;
}

std::vector<LexInvolution> detect_lex_involutions(const MipProblem& p, const Symmetry& sym,
                                                  std::vector<char>* used_gen) {
  std::vector<LexInvolution> out;
  if (sym.gens.empty()) return out;
  const Index n = p.num_cols();
  if (used_gen && used_gen->size() != sym.gens.size()) used_gen->assign(sym.gens.size(), 0);
  // How many generators move each column, and each generator's images (dense, reset after each generator).
  std::vector<int> movers(n, 0);
  for (const auto& gen : sym.gens) {
    for (const auto& [a, b] : gen) ++movers[a];
  }
  std::vector<Index> img(n, -1);
  for (size_t g = 0; g < sym.gens.size(); ++g) {
    const auto& gen = sym.gens[g];
    if (gen.empty() || (used_gen && (*used_gen)[g])) continue;
    bool ok = true;
    for (const auto& [a, b] : gen) ok = ok && movers[a] == 1 && a != b;
    if (!ok) continue;
    for (const auto& [a, b] : gen) img[a] = b;
    for (const auto& [a, b] : gen) ok = ok && img[b] == a && p.is_int[a] == p.is_int[b];
    for (const auto& [a, b] : gen) img[a] = -1;
    if (!ok) continue;
    LexInvolution L;
    L.gen = static_cast<int>(g);
    for (const auto& [a, b] : gen) {
      if (a > b) continue;
      L.swaps.emplace_back(a, b);
      if (p.is_int[a]) L.pairs.emplace_back(a, b);
    }
    if (L.pairs.empty()) continue;  // continuous columns only: no order (left to orbital branching)
    std::sort(L.pairs.begin(), L.pairs.end());
    std::sort(L.swaps.begin(), L.swaps.end());
    if (used_gen) (*used_gen)[g] = 1;
    out.push_back(std::move(L));
  }
  return out;
}

bool lexred_propagate(const LexInvolution& g, std::vector<double>& lb, std::vector<double>& ub,
                      std::vector<LexFix>& fixes) {
  for (size_t k = 0; k < g.pairs.size(); ++k) {
    const auto [a, b] = g.pairs[k];
    const double la = ilo(lb[a]), ua = ihi(ub[a]), lo_b = ilo(lb[b]), ub_b = ihi(ub[b]);
    if (la > ua || lo_b > ub_b) return true;  // crossed: no conclusion here
    if (ua < lo_b) return false;              // x_a < x_b forced at the deciding pair
    if (la > ub_b) return true;               // x_a > x_b forced: the order holds whatever follows
    // Here the pair can be equal (the intervals meet). With it equal the later pairs must hold the order; if they
    // cannot, x_a > x_b, i.e. x_a >= x_b + 1.
    const bool strict = !suffix_can_hold(g, k + 1, lb, ub);
    if (strict && ua == lo_b) return false;  // x_a > x_b impossible
    const double na = std::max(la, strict ? lo_b + 1.0 : lo_b), nb = std::min(ub_b, strict ? ua - 1.0 : ua);
    if (na > la) {
      lb[a] = na;
      fixes.push_back({a, false, na});
    }
    if (nb < ub_b) {
      ub[b] = nb;
      fixes.push_back({b, true, nb});
    }
    // Go on only if the pair is now fixed equal.
    if (!(na == ua && lo_b == nb && na == nb)) return true;
  }
  return true;  // every pair fixed equal: x = gamma(x) on the integer pairs
}

void lexred_canonicalize(const LexInvolution& g, std::vector<double>& x) {
  for (const auto& [a, b] : g.pairs) {
    const double va = std::round(x[a]), vb = std::round(x[b]);
    if (va == vb) continue;
    if (va < vb) {
      for (const auto& [c, d] : g.swaps) std::swap(x[c], x[d]);
    }
    return;
  }
}

}  // namespace milp
