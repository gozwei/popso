* T-0699 (MILP_LP_RATIO_DEGEN and MILP_LP_DUAL_FLOOR_REL): the private family "ratio" seed 11 #11639, default
* settings. Optimum -152.75 (exact); -24.75 was printed, also with either switch alone.
NAME t0699_ratio11_11639
ROWS
 N OBJ
 G R0
 G R1
 G R2
 L R3
 G R4
COLUMNS
 X0 OBJ 0.0
 X0 R0 -2.0
 X0 R1 -16.0
 X0 R3 -2048.0
 X1 OBJ -2.384185791015625e-07
 X1 R1 -512.0
 X1 R2 -2.0
 X2 OBJ 22.0
 X2 R0 0.01171875
 X3 OBJ 0.0
 X3 R3 -0.0078125
 X3 R4 -1.4901161193847656e-08
RHS
 b R0 -0.25
 b R1 -2.0
 b R2 -1073741824.0
 b R3 1024.0
 b R4 -67108864.0
BOUNDS
 MI b X0
 UP b X0 0.0
 LO b X1 0.0
 PL b X1
 LO b X2 -1.125
 UP b X2 0.0
 LO b X3 0.0
 PL b X3
ENDATA
