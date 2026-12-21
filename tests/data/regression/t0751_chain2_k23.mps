* T-0751 (MILP_LP_RATIO_DEGEN with MILP_LP_DUAL_FLOOR_REL), found by T-0749: min -x0; x1 = 2^23 x0; x2 = 2^23 x1;
* x0 + x3 = x2; x2 - x3 <= 1; all >= 0. Optimum -1; 0 was called OPTIMAL without presolve with both switches on. 1 / 2^46 is
* under the noise floor of 1e-13 and under the factorization's pivot floor: NUMERIC is the answer with MILP_FIXED_LP_SAFE too.
NAME t0693
ROWS
 N OBJ
 E R0
 E R1
 E R2
 L R3
COLUMNS
 X0 OBJ -1.0
 X0 R0 -8388608.0
 X0 R2 1.0
 X1 OBJ 0.0
 X1 R0 1.0
 X1 R1 -8388608.0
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
