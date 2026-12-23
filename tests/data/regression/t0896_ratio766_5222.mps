* T-0896 (MILP_SAFE_CONTOBJ): the private family "ratio" seed 766 #5222. Unbounded (exact): X0 free down, at cost
* 6e-8 per unit; R0 gains 96 a unit. With the switch at --gap 1e-6 the margin's range repair must not lose the ray.
NAME t0896_ratio766_5222
ROWS
 N OBJ
 L R0
 G R1
 G R2
COLUMNS
 X0 OBJ 5.960464477539063e-08
 X0 R0 96.0
 X1 OBJ 8.0
 X1 R0 0.046875
 X1 R1 9.1552734375e-05
 X2 OBJ -2.3283064365386963e-10
 X2 R0 524288.0
 X2 R1 -1.52587890625e-05
 X2 R2 -0.01953125
 X3 OBJ 0.0
 X3 R2 -1536.0
 X4 OBJ 8.731149137020111e-11
 X4 R1 -4194304.0
 X5 OBJ 0.0
RHS
 b R0 4.0
 b R1 -32.0
 b R2 -2.0
BOUNDS
 MI b X0
 PL b X0
 LO b X1 -0.5
 UP b X1 1.5
 LO b X2 0.0
 UP b X2 16384.0
 LO b X3 0.0
 PL b X3
 LO b X4 0.0
 UP b X4 0.0625
 MI b X5
 PL b X5
ENDATA
