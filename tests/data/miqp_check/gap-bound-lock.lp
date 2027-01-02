\ T-1333: m2.lp without the constant, for a run with --gap 0.1: the same rule at a larger requested gap.
\ OPTIMAL 0.41 + 0.75 = 1.16 (u = 0, k = 1, c = 2, e = g = 0.5, z1 = z3 = z6 = z7 = 1); with k = 0 the least is 1.20.
\ A bound above 1.16 is wrong.
Minimize
 cost: 0.21 k + [ 0.1 c ^2 + 2 e ^2 + 2 e * g + 2 g ^2 ] / 2
Subject To
 need: 3 u + 2 k >= 2
 load: c - 3 u - 2 k >= 0
 pair: e + g >= 1
 lock: 137 z1 + 211 z2 + 294 z3 + 368 z4 + 455 z5 + 523 z6 + 617 z7 + 742 z8 - 1571 k = 0
Bounds
 0 <= c <= 10
 0 <= e <= 10
 0 <= g <= 10
Binaries
 u k z1 z2 z3 z4 z5 z6 z7 z8
End
