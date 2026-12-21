* T-0699 (MILP_LP_RATIO_DEGEN=2): the private family "ratio" seed 1 #1435, without presolve. Optimum -154 (exact);
* -58.00000011 was printed: the first step of the column with the wrong sign is short, the way two pivots long.
NAME t0699_ratio1_1435
ROWS
 N OBJ
 G R0
 L R1
 G R2
 L R3
COLUMNS
 X0 OBJ 0.0
 X0 R0 256.0
 X0 R1 -128.0
 X0 R2 -32.0
 X1 OBJ 4.76837158203125e-07
 X1 R1 -4096.0
 X2 OBJ 0.0283203125
 X2 R0 1.0
 X3 OBJ 0.0
 X3 R2 -4.0
 X3 R3 -0.5
RHS
 b R0 -192.0
 b R1 0.0
 b R2 -320.0
 b R3 25769803776.0
BOUNDS
 LO b X0 0.0
 PL b X0
 LO b X1 -201326592.0
 UP b X1 -0.0625
 LO b X2 -2048.0
 UP b X2 0.0
 MI b X3
 UP b X3 0.0
ENDATA
