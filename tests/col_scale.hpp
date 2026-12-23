#pragma once

#include "milp/lp/simplex.hpp"

namespace milp_test {

// MILP_LP_COL_SCALE (2 by default since T-0771) at mode (0 off, 1, 2) for the time of the scope; scopes nest, and the
// outermost gives the environment's value back. Tests that need an unscaled tiny column to reach what they test set 0.
struct ColScale {
  explicit ColScale(int mode) : outer(current) { milp::DualSimplex::set_col_scale(current = mode); }
  ColScale(const ColScale&) = delete;
  ColScale& operator=(const ColScale&) = delete;
  ~ColScale() { milp::DualSimplex::set_col_scale(current = outer); }
  static inline int current = -1;
  const int outer;
};

}  // namespace milp_test
