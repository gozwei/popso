* T-0699 (MILP_LP_RATIO_DEGEN): the private family "ratio" seed 11 #18450. Unbounded (exact): x1 down, x2 up by a fifth of
* it. The switch's =2 must not lose the ray.
NAME t0699_ratio11_18450
ROWS
 N OBJ
 G R0
COLUMNS
 X0 OBJ 4.547473508864641e-13
 X0 R0 768.0
 X1 OBJ 3.4924596548080444e-10
 X1 R0 -0.0078125
 X2 OBJ -5.960464477539063e-08
 X2 R0 -0.0390625
RHS
 b R0 -896.0
BOUNDS
 MI b X0
 UP b X0 64.0
 MI b X1
 PL b X1
 LO b X2 0.0
 PL b X2
ENDATA
