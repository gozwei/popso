\ T-0838: x = -9e-9 for a bound of 0 is rounding, no proof that the box is empty exists. The optimum is 3.775.
Minimize
 obj: -0.75 x0 -5 x1 -3 x2 -4.75 x3 +3.375 z0 +4.5 z1 +4.625 z2 +4 z3 + [ +1.25 x0 ^2 +2.75 x1 ^2 +0 x2 ^2 +2.25 x3 ^2 ] / 2
Subject To
 r0: + x3 - 1000000000 z0 <= 0
 r1: + x0 + 1000000000 z0 <= 1000000000
 r2: + x1 + x2 + x3 + 1000000000 z1 <= 1000000000
 r3: + x1 + x2 + x3 - 1000000000 z2 <= 0
 r4: + x2 + 1000000000 z3 <= 1000000000
 r5: + x0 + x1 + x2 - 1000000000 z3 <= 0
 cap: + x0 + x1 + x2 + x3 <= 5.125
 need: + x0 + x1 + x2 + x3 >= 0.4375
Bounds
 0 <= x0 <= 1
 0 <= x1 <= 5
 0 <= x2 <= 0.5
 0 <= x3 <= 1
 0 <= z0 <= 1
 0 <= z1 <= 1
 0 <= z2 <= 1
 0 <= z3 <= 1
Generals
 z0 z1 z2 z3
End
