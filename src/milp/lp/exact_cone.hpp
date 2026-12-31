#pragma once
// Does a small cone have an improving ray, in exact arithmetic (T-0850)? Of rows that are rounded copies of each other the
// last bits decide, and a chain of them, or a ray's entry that is exactly 0, is beyond what the LP over the cone
// (lp/recession.hpp), with twice the working precision at most, can tell.
//
//   min c^T d,  (A d)_i >= 0 (<= 0) where row i has a lower (upper) side,  d_j >= 0 (<= 0) where column j has a lower
//   (upper) bound
//
// The primal simplex from d = 0, which is feasible, with the logicals as the basis. Every variable stays 0 until a column
// improves that no row stops: that column's direction is the ray. Or no column improves: c^T d >= 0 on the whole cone.
// Bland's rule, so it ends. The tableau is kept in integers over one denominator (the fraction-free pivoting of Edmonds
// and Bareiss: each entry is a minor of the matrix, and its division by the last pivot has no remainder). Doubles are
// integers times powers of two, so both answers are proofs for the data as given.

#include <vector>

#include "milp/core/sparse.hpp"

namespace milp::exact {

enum class ConeAnswer { Ray, None, GaveUp };  // GaveUp: max_work reached, or a limit

struct ConeResult {
  ConeAnswer answer = ConeAnswer::GaveUp;
  std::vector<double> ray;  // of size A.num_major, its largest entry 1 in size, each entry rounded
  int pivots = 0;
  long long work = 0;  // products of 32-bit words
};

// A: CSC (columns x rows), finite entries, the last row the cost. cl, cu, rl, ru: 0 or infinite (the cost row's are not
// read). The tableau is dense: a cone of more than max_work / 1024 entries is given up at once. limits: it also gives up at
// the thread's deadline and at an interrupt (core/interrupt.hpp).
ConeResult cone_ray(const SparseMatrix& A, const std::vector<double>& cl, const std::vector<double>& cu,
                    const std::vector<double>& rl, const std::vector<double>& ru, long long max_work,
                    bool limits = false);

}  // namespace milp::exact
