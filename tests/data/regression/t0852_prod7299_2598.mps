* T-0852 (MILP_LP_REFUSED_BOUND=3): the adversary family prod, seed 7299 #2598. Optimum -64; with MILP_LP_DUAL_FLOOR_REL=1 and
* MILP_LP_REFUSED_BOUND=2 -45.0077 is called OPTIMAL, with and without presolve: the LP that closes the node with the optimum
* reads X2's reduced cost, -8.3e-15, as 0 (its row dual is lost in a Forrest-Tomlin update).
NAME t0852a
ROWS
 N OBJ
 L R0
 E R1
 L R2
 E R3
COLUMNS
 M0 'MARKER' 'INTORG'
 X0 OBJ -9.0
 X0 R2 7.0
 N0 'MARKER' 'INTEND'
 M1 'MARKER' 'INTORG'
 X1 OBJ -7.0
 X1 R0 1.0
 X1 R2 3.0
 N1 'MARKER' 'INTEND'
 X2 OBJ 0.0
 X2 R0 -1.0
 X2 R3 -1.0
 M3 'MARKER' 'INTORG'
 X3 OBJ -6.0
 X3 R2 5.0
 N3 'MARKER' 'INTEND'
 X4 OBJ 0.0
 X4 R0 1.0
 X4 R1 0.015625
 X4 R3 1.0
 X5 OBJ -7.0
 X5 R1 -13194139533312.0
 X5 R3 -1.0
RHS
 b R0 4.0
 b R1 0.0
 b R2 28.0
 b R3 0.0
BOUNDS
 LO b X0 0.0
 UP b X0 4.0
 LO b X1 0.0
 UP b X1 3.0
 LO b X2 0.0
 PL b X2
 LO b X3 0.0
 UP b X3 2.0
 LO b X4 0.0
 PL b X4
 LO b X5 0.0
 PL b X5
ENDATA
