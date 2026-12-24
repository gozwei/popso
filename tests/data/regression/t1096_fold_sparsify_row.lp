\ T-1096 (MILP_INC_ORIG_FOLD_LAZY): the model of t1021_sparsify_row.lp (its comment says how presolve's sparsify lets
\ z = 0 pass) beside an assignment of 8 equal items to 3 bins, which MILP_FOLD_INT folds into 3 integer columns. The
\ items cost 17; the optimum is 18 with z = 1. The folded problem holds z = 0, objective 17, within 1e-6; split back into
\ the items' columns the point misses the row r.
Minimize
 obj: z
  + 1 i0b0 + 2 i0b1 + 3 i0b2
  + 1 i1b0 + 2 i1b1 + 3 i1b2
  + 1 i2b0 + 2 i2b1 + 3 i2b2
  + 1 i3b0 + 2 i3b1 + 3 i3b2
  + 1 i4b0 + 2 i4b1 + 3 i4b2
  + 1 i5b0 + 2 i5b1 + 3 i5b2
  + 1 i6b0 + 2 i6b1 + 3 i6b2
  + 1 i7b0 + 2 i7b1 + 3 i7b2
Subject To
 e: x1 + x2 + x3 + x4 + x5 + w1 + w2 = 1000
 r: 65 x1 + 65 x2 + 65 x3 + 65 x4 + 65 x5 + 64 w1 + 64 w2 + y1 + y2 = 65001.0001
 link: y1 + y2 - 600 z <= 1
 low: x1 + 3 x3 + 5 x5 >= 300
 high: 2 x2 + 4 x4 <= 900
 demand: 0.1 x1 + 0.2 x2 + 0.3 x3 + 0.4 x4 + 0.5 x5 + 0.5 w1 + 1.5 w2 - 0.25 y1 - 0.5 y2 >= 10
 item0: i0b0 + i0b1 + i0b2 = 1
 item1: i1b0 + i1b1 + i1b2 = 1
 item2: i2b0 + i2b1 + i2b2 = 1
 item3: i3b0 + i3b1 + i3b2 = 1
 item4: i4b0 + i4b1 + i4b2 = 1
 item5: i5b0 + i5b1 + i5b2 = 1
 item6: i6b0 + i6b1 + i6b2 = 1
 item7: i7b0 + i7b1 + i7b2 = 1
 bin0: 3 i0b0 + 3 i1b0 + 3 i2b0 + 3 i3b0 + 3 i4b0 + 3 i5b0 + 3 i6b0 + 3 i7b0 <= 7
 bin1: 3 i0b1 + 3 i1b1 + 3 i2b1 + 3 i3b1 + 3 i4b1 + 3 i5b1 + 3 i6b1 + 3 i7b1 <= 11
 bin2: 3 i0b2 + 3 i1b2 + 3 i2b2 + 3 i3b2 + 3 i4b2 + 3 i5b2 + 3 i6b2 + 3 i7b2 <= 15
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
 i0b0 i0b1 i0b2
 i1b0 i1b1 i1b2
 i2b0 i2b1 i2b2
 i3b0 i3b1 i3b2
 i4b0 i4b1 i4b2
 i5b0 i5b1 i5b2
 i6b0 i6b1 i6b2
 i7b0 i7b1 i7b2
 z
End
