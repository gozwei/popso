// The zero-gain back-off of node cut blocks (MILP_NC_ZERO_BACKOFF, search/node_cut_backoff.hpp): the block
// classification, the streak, the doubling skips and the reset.

#include <vector>

#include "milp/core/types.hpp"
#include "milp/search/node_cut_backoff.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// Runs `due` blocks through the rule: a block that is not skipped gets the outcome g. Returns the number skipped.
int run_blocks(NodeCutBackoff& b, int due, CutBlockGain g) {
  int skipped = 0;
  for (int k = 0; k < due; ++k) {
    if (b.skip_block()) ++skipped;
    else b.record(g);
  }
  return skipped;
}

}  // namespace

TEST(nc_backoff_classify_with_cutoff) {
  // Gap 100: < 0.1 closed is zero, >= 1 pays, in between neither.
  CHECK(classify_cut_block(10.0, 10.0, 110.0, false) == CutBlockGain::Zero);
  CHECK(classify_cut_block(10.0, 10.09, 110.0, false) == CutBlockGain::Zero);
  CHECK(classify_cut_block(10.0, 10.11, 110.0, false) == CutBlockGain::Small);
  CHECK(classify_cut_block(10.0, 10.99, 110.0, false) == CutBlockGain::Small);
  CHECK(classify_cut_block(10.0, 11.0, 110.0, false) == CutBlockGain::Paid);
  CHECK(classify_cut_block(10.0, 60.0, 110.0, false) == CutBlockGain::Paid);
  // A prune pays whatever the bound did.
  CHECK(classify_cut_block(10.0, 10.0, 110.0, true) == CutBlockGain::Paid);
  CHECK(classify_cut_block(10.0, 10.0, kInf, true) == CutBlockGain::Paid);
}

TEST(nc_backoff_classify_without_cutoff) {
  // No incumbent (or no gap left): zero below a relative movement of 1e-6, else it pays.
  CHECK(classify_cut_block(1000.0, 1000.0, kInf, false) == CutBlockGain::Zero);
  CHECK(classify_cut_block(1000.0, 1000.0009, kInf, false) == CutBlockGain::Zero);
  CHECK(classify_cut_block(1000.0, 1000.002, kInf, false) == CutBlockGain::Paid);
  CHECK(classify_cut_block(-0.5, -0.5 + 5e-7, kInf, false) == CutBlockGain::Zero);  // scale at least 1
  CHECK(classify_cut_block(-0.5, -0.5 + 2e-6, kInf, false) == CutBlockGain::Paid);
  CHECK(classify_cut_block(5.0, 5.0, 5.0, false) == CutBlockGain::Zero);
  CHECK(classify_cut_block(5.0, 5.1, 5.0, false) == CutBlockGain::Paid);
}

TEST(nc_backoff_streak_starts_after_eight) {
  NodeCutBackoff b;
  for (int k = 0; k < NodeCutBackoff::kStreak - 1; ++k) {
    CHECK(!b.skip_block());
    CHECK(b.record(CutBlockGain::Zero) == NodeCutBackoff::Event::None);
  }
  CHECK(!b.skip_block());
  CHECK(b.record(CutBlockGain::Zero) == NodeCutBackoff::Event::Started);
  CHECK_EQ(b.skip, 2);
  CHECK(b.skip_block());
  CHECK(b.skip_block());
  CHECK(!b.skip_block());
}

TEST(nc_backoff_doubling_up_to_64) {
  NodeCutBackoff b;
  CHECK_EQ(run_blocks(b, NodeCutBackoff::kStreak, CutBlockGain::Zero), 0);
  // Each further zero block doubles the skip: 2, 4, ..., 64, then 64 again.
  const std::vector<int> expect = {2, 4, 8, 16, 32, 64, 64, 64};
  for (size_t k = 0; k < expect.size(); ++k) {
    int skipped = 0;
    while (b.skip_block()) ++skipped;
    CHECK_EQ(skipped, expect[k]);
    const NodeCutBackoff::Event e = b.record(CutBlockGain::Zero);
    CHECK(e == NodeCutBackoff::Event::Longer);
    CHECK_EQ(b.skip, k + 1 < expect.size() ? expect[k + 1] : 64);
  }
  // A long zero phase: once s is 64, one block runs per 65 due.
  NodeCutBackoff c;
  const int skipped = run_blocks(c, 8 + 2 + 1 + 4 + 1 + 8 + 1 + 16 + 1 + 32 + 1 + 65 * 10, CutBlockGain::Zero);
  CHECK_EQ(skipped, 2 + 4 + 8 + 16 + 32 + 64 * 10);
}

TEST(nc_backoff_small_blocks_change_nothing) {
  NodeCutBackoff b;
  for (int k = 0; k < 5; ++k) b.record(CutBlockGain::Zero);
  CHECK(b.record(CutBlockGain::Small) == NodeCutBackoff::Event::None);
  CHECK_EQ(b.streak, 5);
  for (int k = 0; k < 2; ++k) b.record(CutBlockGain::Zero);
  CHECK(b.record(CutBlockGain::Zero) == NodeCutBackoff::Event::Started);
  while (b.skip_block()) {
  }
  // In a back-off, a small gain neither ends it nor makes it longer.
  CHECK(b.record(CutBlockGain::Small) == NodeCutBackoff::Event::None);
  CHECK_EQ(b.skip, 2);
  CHECK(!b.skip_block());
  CHECK(b.record(CutBlockGain::Zero) == NodeCutBackoff::Event::Longer);
  CHECK_EQ(b.skip, 4);
}

TEST(nc_backoff_reset_on_paid_block) {
  NodeCutBackoff b;
  run_blocks(b, 8 + 2 + 1 + 4 + 1, CutBlockGain::Zero);  // in the back-off, s = 8 now
  CHECK_EQ(b.skip, 8);
  while (b.skip_block()) {
  }
  CHECK(b.record(CutBlockGain::Paid) == NodeCutBackoff::Event::Reset);
  CHECK_EQ(b.streak, 0);
  CHECK_EQ(b.skip, 0);
  CHECK(!b.skip_block());
  // The streak counts from zero again and the next back-off starts at 2.
  CHECK_EQ(run_blocks(b, NodeCutBackoff::kStreak - 1, CutBlockGain::Zero), 0);
  CHECK(b.record(CutBlockGain::Zero) == NodeCutBackoff::Event::Started);
  CHECK_EQ(b.skip, 2);
  // A paid block before the streak is complete resets it without a back-off to end.
  NodeCutBackoff c;
  run_blocks(c, 7, CutBlockGain::Zero);
  CHECK(c.record(CutBlockGain::Paid) == NodeCutBackoff::Event::None);
  CHECK_EQ(run_blocks(c, 7, CutBlockGain::Zero), 0);
  CHECK(!c.skip_block());
}
