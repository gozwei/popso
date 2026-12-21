* T-0699 (MILP_LP_RATIO_DEGEN), found by T-0749: min -x0; x1 = 2^12 x0; x2 = 2^12 x1; x0 + x3 = x2; x2 - x3 <= 1; all >= 0.
* Optimum -1; 0 was printed without presolve.
NAME t0699_chain2_k12
ROWS
 N OBJ
 E R0
 E R1
 E R2
 L R3
COLUMNS
 X0 OBJ -1.0
 X0 R0 -4096.0
 X0 R2 1.0
 X1 OBJ 0.0
 X1 R0 1.0
 X1 R1 -4096.0
 X2 OBJ 0.0
 X2 R1 1.0
 X2 R2 -1.0
 X2 R3 1.0
 X3 OBJ 0.0
 X3 R2 1.0
 X3 R3 -1.0
RHS
 b R0 0.0
 b R1 0.0
 b R2 0.0
 b R3 1.0
BOUNDS
 LO b X0 0.0
 PL b X0
 LO b X1 0.0
 PL b X1
 LO b X2 0.0
 PL b X2
 LO b X3 0.0
 PL b X3
ENDATA
