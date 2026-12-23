\ T-0838: a step of 1.09 was taken for 0 beside a fixed binary's 1e18, and a box with points called empty. The optimum is 1.75.
Minimize
 obj: -4 x0 -4.875 x1 +0.5 z0 +0.5 z1 +4.125 z2 + [ +1.25 x0 ^2 +3.5 x1 ^2 ] / 2
Subject To
 r0: + x1 + 1000000000 z0 <= 1000000000
 r1: + x0 + x1 - 1000000000 z0 <= 0
 r2: + x0 - 1000000000 z1 <= 0
 r3: + x0 + x1 - 1000000000 z2 <= 0
 r4: + x1 + 1000000000 z2 <= 1000000000
 cap: + x0 + x1 <= 1.75
 need: + x0 + x1 >= 0.375
Bounds
 0 <= x0 <= 1
 0 <= x1 <= 0.5
 0 <= z0 <= 1
 0 <= z1 <= 1
 0 <= z2 <= 1
Generals
 z0 z1 z2
End
