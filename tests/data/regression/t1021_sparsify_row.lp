\ T-1021 (MILP_INC_ORIG), a small model of what milo-v12-6-r2-40-1 meets. r - 65 e says y1 + y2 = 1.0001 + w1 + w2, so
\ the link needs z = 1: the optimum is 1. With z = 0 the sum of the rows is missed by 1e-4, and the model's own
\ tolerance (1e-6 in r, e and the link, and in the bounds of w1, w2) covers 6.9e-5 of it at most. Presolve's sparsify
\ puts (r - 65 e) / 128 in r's place: there z = 0 misses by 7.8e-7 and is taken, with the objective 0.
Minimize
 obj: z
Subject To
 e: x1 + x2 + x3 + x4 + x5 + w1 + w2 = 1000
 r: 65 x1 + 65 x2 + 65 x3 + 65 x4 + 65 x5 + 64 w1 + 64 w2 + y1 + y2 = 65001.0001
 link: y1 + y2 - 600 z <= 1
 low: x1 + 3 x3 + 5 x5 >= 300
 high: 2 x2 + 4 x4 <= 900
 demand: 0.1 x1 + 0.2 x2 + 0.3 x3 + 0.4 x4 + 0.5 x5 + 0.5 w1 + 1.5 w2 - 0.25 y1 - 0.5 y2 >= 10
Bounds
 0 <= x1 <= 400
 0 <= x2 <= 400
 0 <= x3 <= 400
 0 <= x4 <= 400
 0 <= x5 <= 400
 0 <= w1 <= 300
 0 <= w2 <= 300
 0 <= y1 <= 400
 0 <= y2 <= 400
Binary
 z
End
