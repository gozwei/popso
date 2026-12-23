* T-0852 (MILP_LP_REFUSED_BOUND=3): the adversary family prod, seed 71801 #4221. Optimum -45; -37 is called OPTIMAL without
* presolve, with no switch and with MILP_LP_REFUSED_BOUND up to 2: X2's reduced cost, -7.1e-15, is not seen.
NAME t0852c
ROWS
 N OBJ
 L R0
 G R1
 E R2
 E R3
COLUMNS
 M0 'MARKER' 'INTORG'
 X0 OBJ -9.0
 X0 R1 -5.0
 N0 'MARKER' 'INTEND'
 M1 'MARKER' 'INTORG'
 X1 OBJ -7.0
 X1 R0 1.0
 X1 R1 -2.0
 N1 'MARKER' 'INTEND'
 X2 OBJ 0.0
 X2 R0 1.0
 X2 R2 1.0
 X2 R3 -1.0
 X3 OBJ 0.0
 X3 R0 -1.0
 X3 R3 1.0
 X4 OBJ -3.0
 X4 R2 -422212465065984.0
 X4 R3 3.0
RHS
 b R0 12.0
 b R1 -13.0
 b R2 0.0
 b R3 0.0
BOUNDS
 LO b X0 0.0
 UP b X0 3.0
 LO b X1 0.0
 UP b X1 4.0
 LO b X2 0.0
 PL b X2
 LO b X3 0.0
 PL b X3
 LO b X4 0.0
 PL b X4
ENDATA
