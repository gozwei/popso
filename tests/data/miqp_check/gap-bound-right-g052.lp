\ T-1402: a bound that is right without MILP_MIQP_GAP_BOUND and was lower with it before (T-1362's set).
\ T-1362 g052: optimum 188 / 400 = 0.4700
Minimize
 obj: 0.00
  - 0.36 x0
  - 0.56 x1
  + 0.05 x2
  + 0.44 x3
  + 0.86 x4
  + 0.14 x5
  - 0.08 x6
  + 0.13 x7
  + 0.47 x8
  + [ 0.14 x0 ^2
  + 0.34 x1 ^2
  + 0.04 x2 ^2
  + 0.32 x3 ^2
  + 0.24 x4 ^2
  + 0.16 x5 ^2
  + 0.18 x7 ^2
  + 0.28 x8 ^2
  + 0.24 e0 ^2
  + 0.24 e0 * g0
  + 0.24 g0 ^2 ] / 2
Subject To
 r0: + 7 x0 + 4 x1 + 6 x2 + 7 x3 + 5 x4 + 6 x6 + 6 x7 + 6 x8 >= 51
 r1: + 8 x1 + 7 x2 + 2 x3 + 5 x4 + 4 x5 + 2 x6 + 2 x7 + 2 x8 >= 22
 p0: e0 + g0 + 2 x0 + 3 x1 - 3 x2 + 1 x3 - 2 x4 - 3 x5 + 3 x7 >= 4
Bounds
 0 <= x0 <= 2
 0 <= x1 <= 1
 0 <= x2 <= 2
 0 <= x3 <= 2
 0 <= x4 <= 2
 0 <= x5 <= 1
 0 <= x6 <= 1
 0 <= x7 <= 3
 0 <= x8 <= 1
 0 <= e0 <= 1000
 0 <= g0 <= 1000
General
 x0 x1 x2 x3 x4 x5 x6 x7 x8
End
