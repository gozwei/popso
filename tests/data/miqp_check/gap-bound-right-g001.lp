\ T-1402: a bound that is right without MILP_MIQP_GAP_BOUND and was lower with it before (T-1362's set).
\ T-1362 g001: optimum 399753 / 400 = 999.3825
Minimize
 obj: 1000.00
  - 0.31 x0
  - 0.30 x1
  - 0.29 x2
  + [ 0.26 x0 ^2
  + 0.78 x1 ^2
  + 0.16 x2 ^2
  - 0.56 x2 * x1
  + 0.78 e0 ^2
  + 0.78 e0 * g0
  + 0.78 g0 ^2 ] / 2
Subject To
 r0: + 9 x0 + 9 x1 + 6 x2 <= 31
 p0: e0 + g0 + 2 x1 - 3 x2 >= -3
Bounds
 0 <= x0 <= 3
 0 <= x1 <= 1
 0 <= x2 <= 2
 0 <= e0 <= 1000
 0 <= g0 <= 1000
General
 x0 x1 x2
End
