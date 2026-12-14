// The root dives' budget under MILP_ROOT_DIVE_REL (search/root_dive_budget.hpp), with the vector-length dive's own
// floor MILP_ROOT_DIVE_VL_MIN (T-0175, T-0288).

#include "milp/search/root_dive_budget.hpp"
#include "test_framework.hpp"

using namespace milp;

TEST(root_dive_budget_off_keeps_the_default) {
  // MILP_ROOT_DIVE_REL=0 (off; the default before T-0583): the budget is the default one whatever the floor.
  CHECK(root_dive_budget(364800, 0.0, 50000, 1000) == 364800);
  CHECK(root_dive_budget(364800, 0.0, 15000, 1000) == 364800);
  CHECK(root_dive_budget(5000, 0.0, 30000, 100000) == 5000);
}

TEST(root_dive_budget_floor_and_relative_cap) {
  // At most max(5000, floor, rel x lp0), never above the default budget.
  CHECK(root_dive_budget(364800, 2.0, 50000, 1000) == 50000);
  CHECK(root_dive_budget(364800, 2.0, 50000, 40000) == 80000);
  CHECK(root_dive_budget(40000, 2.0, 50000, 1000) == 40000);
  CHECK(root_dive_budget(364800, 2.0, 1000, 100) == 5000);
}

TEST(root_dive_budget_split_floor) {
  // REL=2 MIN=15000 VL_MIN=30000: on a small root LP the vector-length dive keeps twice the others' budget; on a
  // large one both follow rel x lp0; below the floors the default budget wins.
  const long long budget = 200000;
  CHECK(root_dive_budget(budget, 2.0, 15000, 2000) == 15000);
  CHECK(root_dive_budget(budget, 2.0, 30000, 2000) == 30000);
  CHECK(root_dive_budget(budget, 2.0, 15000, 20000) == 40000);
  CHECK(root_dive_budget(budget, 2.0, 30000, 20000) == 40000);
  CHECK(root_dive_budget(20000, 2.0, 15000, 2000) == 15000);
  CHECK(root_dive_budget(20000, 2.0, 30000, 2000) == 20000);
}
