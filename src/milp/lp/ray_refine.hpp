#pragma once
// Is there an exact improving ray near a long one that is given in doubles (T-1296, MILP_UNBD_CONFIRM)?
//
// The tableau of lp/exact_cone.hpp is dense and its numbers grow with the pivots: at some hundred columns it gives up. An
// exact product of the matrix with the given ray does not settle it either: a true ray is rational, and its rounding misses
// the rows that it lies in. Here the ray is made more accurate until its miss is so small that it proves an exact one:
//
// - Digits. The rows that the ray leaves (nearly) at 0 are to be 0. An LU factorization in doubles gives the next digits
//   of the ray; what is left of those rows is computed exactly, in integers, and scaled up as the next right-hand side
//   (Wan, "An algorithm to solve integer linear systems exactly using numerical methods", J. Symb. Comput. 41 (2006)).
//   The matrix stays sparse and the integers of a fixed size, so a step costs a few passes over the ray's columns.
// - The bound. Let the rows be scaled to integers, and suppose that no exact ray exists in these columns. Then by Farkas
//   there are multipliers y >= 0 of the rows and signs, 1 on the cost row, whose sum is 0. A vertex y has at most n + 1
//   entries that are not 0, each a quotient of minors of the integer matrix, so of at most Hadamard's bound H. A direction
//   that gains g, has the signs right and misses no row by more than v would give g <= (n + 1) H v. So one with
//   (n + 1) H v < g proves that an exact ray exists.
//
// The digits prove nothing and need not be good; the residuals, the signs and the bound are what counts. The bits needed
// grow with the columns (some 50 for a row with a factor of 1.01), which max_work limits.

#include <vector>

#include "milp/core/sparse.hpp"

namespace milp {

struct RayRefinement {
  bool proven = false;      // the ray's columns have an exact improving ray
  const char* why = "";     // else: what ended it (says nothing of the model)
  int steps = 0;
  long long work = 0;       // entries touched
};

// A: CSC (columns x rows); the arguments as recession_ray's, in the model's data. It stops at the thread's deadline and at an
// interrupt (core/interrupt.hpp).
RayRefinement refine_ray(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                         const std::vector<double>& col_ub, const std::vector<double>& row_lb,
                         const std::vector<double>& row_ub, const std::vector<double>& ray, long long max_work);

}  // namespace milp
