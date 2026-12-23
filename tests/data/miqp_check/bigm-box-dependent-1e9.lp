\ T-0838: a working set that could not be factored. The optimum is -7.20625.
Minimize
 obj: -3.5 x0 -1.625 x1 -3.75 x2 -1.25 x3 -0.875 z0 +7.125 z1 + [ +0 x0 ^2 +0 x1 ^2 +1 x2 ^2 +0 x3 ^2 ] / 2
Subject To
 r0: + x1 + x3 - 1000000000 z0 <= 0
 r1: + x0 + x2 - 1000000000 z1 <= 0
 r2: + x0 + x2 + x3 + 1000000000 z1 <= 1000000000
 cap: + x0 + x1 + x2 + x3 <= 5.875
 need: + x0 + x1 + x2 + x3 >= 0.5
Bounds
 0 <= x0 <= 0.050000000000000003
 0 <= x1 <= 0.050000000000000003
 0 <= x2 <= 1
 0 <= x3 <= 5
 0 <= z0 <= 1
 0 <= z1 <= 1
Generals
 z0 z1
End
