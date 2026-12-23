\ T-0967: three cliques over x, implications y >= l x and b >= x over them, four rows that bound the y together.
\ MILP_VI_AGG merges rows of y0 to y3 and (=2) of b0 and b1, MILP_VI_PROP fixes three binaries. The optimum -8 is by enumeration.
Minimize
 obj: - 13 x0 - 19 x1 - 22 x2 - 23 x3 - 24 x4 - 17 x5 - 21 x6 + 1 y0 + 2 y1 + 2 y2 + 1 y3 + 3 b0 + 4 b1
Subject To
 r0: + 1 x5 + 1 x3 + 1 x6 <= 1
 r1: + 1 x0 + 1 x6 + 1 x5 <= 1
 r2: + 1 x4 + 1 x2 + 1 x0 + 1 x1 <= 1
 r3: + 1 y0 - 4 x4 >= 0
 r4: + 1 y0 - 3 x2 >= 0
 r5: + 1 y0 - 2 x5 >= 0
 r6: + 1 y0 - 7 x1 >= 0
 r7: + 1 y0 - 4 x0 >= 0
 r8: + 1 y1 - 7 x1 >= 0
 r9: + 1 y1 - 7 x6 >= 0
 r10: + 1 y1 - 4 x2 >= 0
 r11: + 1 y1 - 2 x4 >= 0
 r12: + 1 y2 - 3 x2 >= 0
 r13: + 1 y2 - 5 x5 >= 0
 r14: + 1 y2 - 4 x3 >= 0
 r15: + 1 y2 - 2 x1 >= 0
 r16: + 1 y2 - 6 x0 >= 0
 r17: + 1 y3 - 6 x0 >= 0
 r18: + 1 y3 - 3 x2 >= 0
 r19: + 1 y3 - 5 x4 >= 0
 r20: + 1 y3 - 5 x5 >= 0
 r21: + 1 b0 - 1 x4 >= 0
 r22: + 1 b0 - 1 x2 >= 0
 r23: + 1 b0 - 1 x3 >= 0
 r24: + 1 b1 - 1 x3 >= 0
 r25: + 1 b1 - 1 x1 >= 0
 r26: + 1 b1 - 1 x5 >= 0
 r27: + 1 x4 + 1 b1 + 4 x6 + 3 x0 + 2 y3 + 1 y2 <= 19
 r28: + 4 x3 + 3 x1 + 2 b1 + 3 b0 + 3 y3 + 2 y2 <= 19
 r29: + 1 b1 + 2 x3 + 3 x2 + 5 x0 + 2 y1 + 1 y0 <= 13
 r30: + 1 b0 + 3 x0 + 3 b1 + 1 x2 + 2 y2 + 1 y1 <= 21
Bounds
 0 <= y0 <= 10
 0 <= y1 <= 10
 0 <= y2 <= 10
 0 <= y3 <= 10
Generals
 y0
Binaries
 x0 x1 x2 x3 x4 x5 x6 b0 b1
End
