* T-0699 (MILP_LP_RATIO_DEGEN), found by T-0749: min -q; p >= 2^24 q; q + v <= p; p - v <= 1; all >= 0. Optimum -1; 0 was
* printed at default settings.
NAME t0699_le3_m24
ROWS
 N OBJ
 G R0
 L R1
 L R2
COLUMNS
 X0 OBJ -1.0
 X0 R0 -16777216.0
 X0 R1 1.0
 X1 OBJ 0.0
 X1 R0 1.0
 X1 R1 -1.0
 X1 R2 1.0
 X2 OBJ 0.0
 X2 R1 1.0
 X2 R2 -1.0
RHS
 b R0 0.0
 b R1 0.0
 b R2 1.0
BOUNDS
 LO b X0 0.0
 PL b X0
 LO b X1 0.0
 PL b X1
 LO b X2 0.0
 PL b X2
ENDATA
