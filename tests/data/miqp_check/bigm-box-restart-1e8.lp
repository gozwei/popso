\ T-0838: a big-M row stayed in the working set after its binary was fixed. The optimum is -4.154375.
Minimize
 obj: -1.625 x0 -3.125 x1 +3.5 z0 -4 z1 + [ +3.25 x0 ^2 +1.5 x1 ^2 ] / 2
Subject To
 r0: + x1 + 100000000 z0 <= 100000000
 r1: + x0 - 100000000 z0 <= 0
 r2: + x0 + x1 - 100000000 z1 <= 0
 cap: + x0 + x1 <= 0.275
 need: + x0 + x1 >= 0
Bounds
 0 <= x0 <= 5
 0.025000000000000001 <= x1 <= 0.050000000000000003
 0 <= z0 <= 1
 0 <= z1 <= 1
Generals
 z0 z1
End
