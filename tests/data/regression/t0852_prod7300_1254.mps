* T-0852 (MILP_LP_REFUSED_BOUND=3): the adversary family prod, seed 7300 #1254. Optimum -27.5; with MILP_LP_DUAL_FLOOR_REL=1 and
* MILP_LP_REFUSED_BOUND=2 -22.0089 is called OPTIMAL without presolve: the LP of the leaf with the optimum (its integers fixed)
* reads X1's reduced cost, -8.9e-15, as 0 (its row dual is lost in a Forrest-Tomlin update).
NAME t0852b
ROWS
 N OBJ
 E R0
 G R1
 E R2
 L R3
COLUMNS
 M0 'MARKER' 'INTORG'
 X0 OBJ -3.0
 X0 R1 -3.0
 N0 'MARKER' 'INTEND'
 X1 OBJ 0.0
 X1 R0 -1.0
 X1 R3 -1.0
 X2 OBJ 0.0
 X2 R0 1.0
 X2 R2 -2.0
 X2 R3 1.0
 M3 'MARKER' 'INTORG'
 X3 OBJ -7.0
 X3 R1 -2.0
 N3 'MARKER' 'INTEND'
 M4 'MARKER' 'INTORG'
 X4 OBJ -5.0
 X4 R1 -7.0
 X4 R3 1.0
 N4 'MARKER' 'INTEND'
 X5 OBJ -2.5
 X5 R0 -1.0
 X5 R2 562949953421312.0
RHS
 b R0 0.0
 b R1 -14.0
 b R2 0.0
 b R3 3.0
BOUNDS
 LO b X0 0.0
 UP b X0 2.0
 LO b X1 0.0
 PL b X1
 LO b X2 0.0
 PL b X2
 LO b X3 0.0
 UP b X3 2.0
 LO b X4 0.0
 UP b X4 2.0
 LO b X5 0.0
 PL b X5
ENDATA
