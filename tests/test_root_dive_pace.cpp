// MILP_INC_DIVE_PACE's rules (search/root_dive_pace.hpp): which root dives run, the kept dive's credit, and the spacing
// of the tree's sub-MIPs with it (T-1121). Whole solves: test_inc_dive_pace_* in tests/cli/test_regressions.py.

#include <limits>

#include "milp/search/root_dive_pace.hpp"
#include "test_framework.hpp"

using namespace milp;

TEST(root_dive_keep_needs_the_switch_the_main_search_and_a_point) {
  for (int pace = 1; pace <= 3; ++pace) {
    CHECK(root_dive_keep(pace, true, false, false) == RootDiveKeep::All);  // no incumbent
    CHECK(root_dive_keep(pace, false, true, false) == RootDiveKeep::All);  // a sub-MIP's search
    CHECK(root_dive_keep(pace, true, true, false) != RootDiveKeep::All);   // an incumbent, found here or carried
  }
  CHECK(root_dive_keep(0, true, true, false) == RootDiveKeep::All);
  CHECK(root_dive_keep(-1, true, true, false) == RootDiveKeep::All);
  CHECK(root_dive_keep(4, true, true, false) == RootDiveKeep::All);
}

TEST(root_dive_keep_by_value) {
  CHECK(root_dive_keep(1, true, true, false) == RootDiveKeep::VectorLength);
  CHECK(root_dive_keep(2, true, true, false) == RootDiveKeep::Guided);
  CHECK(root_dive_keep(3, true, true, false) == RootDiveKeep::Guided);
  // The cut loop has run the guided dive from this point: the root would leave it out and run none.
  CHECK(root_dive_keep(2, true, true, true) == RootDiveKeep::VectorLength);
  CHECK(root_dive_keep(3, true, true, true) == RootDiveKeep::VectorLength);
}

TEST(root_dive_credit_only_for_a_dive_that_failed_at_its_limit) {
  for (int pace = 1; pace <= 2; ++pace) {
    CHECK(root_dive_credit(pace, false, true, 15000) == 45000);
    CHECK(root_dive_credit(pace, true, false, 15000) == 0);   // a point
    CHECK(root_dive_credit(pace, true, true, 15000) == 0);
    CHECK(root_dive_credit(pace, false, false, 15000) == 0);  // infeasible or at the cutoff
    CHECK(root_dive_credit(pace, false, true, 0) == 0);
  }
  CHECK(root_dive_credit(0, false, true, 15000) == 0);
  CHECK(root_dive_credit(3, false, true, 15000) == 0);  // 3: without the credit
  const long long most = std::numeric_limits<long long>::max();
  CHECK(root_dive_credit(1, false, true, most) > 0);  // bounded: the sum with the search's iterations too
  CHECK(root_dive_credit(1, false, true, most) < most / 4);
}

TEST(lns_spacing_without_credit_is_the_old_test) {
  // The test before the switch: wait while since < gap and (no iteration gap, or since < min_gap, or iters < iter_gap).
  for (long long gap : {2LL, 25LL, 100LL})
    for (long long min_gap : {2LL, 10LL})
      for (long long iter_gap : {-1LL, 0LL, 6250LL, 50000LL})
        for (long long nodes : {0LL, 1LL, 2LL, 9LL, 10LL, 24LL, 25LL, 99LL, 100LL, 5000LL})
          for (long long iters : {0LL, 6249LL, 6250LL, 49999LL, 50000LL, 900000LL}) {
            const bool wait = nodes < gap && (iter_gap < 0 || nodes < min_gap || iters < iter_gap);
            CHECK(lns_spacing(nodes, iters, gap, min_gap, iter_gap, 0) == (wait ? LnsSpacing::Wait : LnsSpacing::Over));
          }
}

TEST(lns_spacing_credit) {
  CHECK(lns_spacing(10, 5000, 100, 10, 50000, 44999) == LnsSpacing::Wait);
  CHECK(lns_spacing(10, 5000, 100, 10, 50000, 45000) == LnsSpacing::ByCredit);
  CHECK(lns_spacing(10, 50000, 100, 10, 50000, 45000) == LnsSpacing::Over);   // it did not need the credit
  CHECK(lns_spacing(100, 0, 100, 10, 50000, 45000) == LnsSpacing::Over);      // by nodes
  CHECK(lns_spacing(9, 5000, 100, 10, 50000, 1000000) == LnsSpacing::Wait);   // the minimum spacing stays
  CHECK(lns_spacing(99, 5000, 100, 10, -1, 1000000) == LnsSpacing::Wait);     // MILP_LNS_ITER_GAP=0: nodes only
  // After the first sub-MIP the caller passes no credit: the ordinary spacing again.
  CHECK(lns_spacing(10, 5000, 100, 10, 50000, 0) == LnsSpacing::Wait);
}
