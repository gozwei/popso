\ T-0860: the adversary's copy family, seed 8600003, model 1245 (tests/test_unbounded_original.cpp, kLastBitCases).
\ r1 is 0.3333333333333367 times the equation r0 but for one term, -7.9e-16 x1 (1.2e-16 of its coefficient);
\ MILP_COPY_DIFF_LAST replaces r1 by that term: x1 <= 0.
Minimize
 obj: 2 x0 - 3 x1 + 4 x2
Subject To
 r0: - 1853.9999999999814 x0 + 19.664999999999804 x1 = 0
 r1: - 618 x0 + 6.555 x1 >= 0
End
