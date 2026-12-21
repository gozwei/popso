* T-0699 (MILP_LP_RATIO_DEGEN=2): the private family "ratio" seed 1 #6811, without presolve. Optimum
* -46.500057220458984 (exact); -46.50000031 was printed, with entries from 2^-12 to 4 and X0 = 2560, X3 = 10112.
NAME t0699_ratio1_6811
ROWS
 N OBJ
 G R0
 G R1
 L R2
 G R3
 L R4
COLUMNS
 X0 OBJ 0.0
 X0 R0 0.25
 X0 R1 0.015625
 X0 R3 -0.03125
 X1 OBJ 1.430511474609375e-06
 X1 R1 1.0
 X1 R2 -2.0
 X2 OBJ -31.0
 X2 R0 -2.5
 X3 OBJ 0.0
 X3 R3 0.0078125
 X3 R4 0.000244140625
RHS
 b R0 -0.25
 b R1 0.0
 b R2 80.0
 b R3 -1.0
 b R4 20.0
BOUNDS
 LO b X0 0.0
 PL b X0
 MI b X1
 UP b X1 0.0
 LO b X2 0.0
 UP b X2 1.5
 LO b X3 0.0
 PL b X3
ENDATA
