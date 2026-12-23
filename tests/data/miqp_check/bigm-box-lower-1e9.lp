\ T-0838: x0 >= 0.125 makes the box of z1 = 1 empty by 0.125, less than 1e-9 times 1e9 and 1e9. The optimum is -4.125.
Minimize
 obj: -1.25 x0 +0.375 x1 -3.75 x2 +2.5 z0 -5 z1 + [ +2 x0 ^2 +0 x1 ^2 +0 x2 ^2 ] / 2
Subject To
 r0: + x1 + x2 + 1000000000 z0 <= 1000000000
 r1: + x0 + x1 + x2 + 1000000000 z1 <= 1000000000
 cap: + x0 + x1 + x2 <= 2.875
 need: + x0 + x1 + x2 >= 0
Bounds
 0.125 <= x0 <= 0.5
 0 <= x1 <= 0.050000000000000003
 0 <= x2 <= 1
 0 <= z0 <= 1
 0 <= z1 <= 1
Generals
 z0 z1
End
