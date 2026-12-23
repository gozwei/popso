\ T-0838: two constraints took turns in the working set up to the iteration limit. The optimum is -1.0903125.
Minimize
 obj: -4.25 x0 -2.375 x1 -4.5 x2 +1.5 z0 -0.25 z1 -2.125 z2 + [ +1 x0 ^2 +0 x1 ^2 +2.75 x2 ^2 ] / 2
Subject To
 r0: + x0 + x1 - 100000000 z0 <= 0
 r1: + x0 + x2 - 100000000 z0 <= 0
 r2: + x2 - 100000000 z1 <= 0
 r3: + x2 + 100000000 z2 <= 100000000
 cap: + x0 + x1 + x2 <= 5.3875
 need: + x0 + x1 + x2 >= 0
Bounds
 0 <= x0 <= 0.5
 0 <= x1 <= 0.050000000000000003
 0.012500000000000001 <= x2 <= 0.050000000000000003
 0 <= z0 <= 1
 0 <= z1 <= 1
 0 <= z2 <= 1
Generals
 z0 z1 z2
End
