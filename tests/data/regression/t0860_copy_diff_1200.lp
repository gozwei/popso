\ T-0851 / T-0860: the adversary's copy family, seed 2, model 1200 (tests/test_unbounded_original.cpp, kCopyCases).
\ r1 is a near copy of 3 r0, e2 of -0.1 e3; MILP_COPY_DIFF replaces e2 by its exact difference from e3.
Minimize
 obj: - x0 + 2 x1 - x2 + 2 x3
Subject To
 r0: 800 x0 - 66.97 x2 <= 1
 r00: 800 x0 - 66.97 x2 >= 0
 r1: 2400 x0 - 200.91000020091 x2 <= 1
 e2: - 3.5000000035e-05 x0 + 0.3000000003 x1 + 6.3999999936e-05 x2 - 3.4519999965480004 x3 = 0
 e3: 0.00035 x0 - 3 x1 - 0.00064 x2 + 34.52 x3 = 0
Bounds
 x1 <= 2
Generals
 x1
End
