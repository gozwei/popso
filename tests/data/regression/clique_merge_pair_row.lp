\ T-1380: the clique merging grows a clique from each pair row of x0. The first one it adds takes x0 + x1 <= 1 with it;
\ the clique {x0, x1, x2} or {x0, x1, x3} grown from the last pair row left then replaces that row alone and is not
\ added. In whatever order it takes the rows, x0 + x2 <= 1 or x0 + x3 <= 1 is lost. Optimum 20 (x2 = x3 = 1).
Maximize
 obj: 15 x0 + x1 + 10 x2 + 10 x3 + x4 + 2 x5
Subject To
 r0: x0 + x1 <= 1
 r1: x0 + x2 <= 1
 r2: x0 + x3 <= 1
 r3: x1 + x2 + x4 <= 1
 r4: x1 + x3 + x5 <= 1
Binary
 x0 x1 x2 x3 x4 x5
End
