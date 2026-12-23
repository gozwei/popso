* T-0848 (MILP_FIXED_LP_SAFE=2): as t0848_chain1174: min -x3 - 2 x2 - 6 x4; x1 = 2^43 x3, x0 = x1 - 5 x3, x1 - x0 <= 12;
* 2 x2 + 3 x4 <= 20. Optimum -20.4 (x3 = 2.4, x2 = 3, x4 = 2); -18 was called OPTIMAL.
NAME t0848_chain927
ROWS
 N OBJ
 E R0
 E R1
 E R2
 L R3
 E R4
 L R5
COLUMNS
 M1 'MARKER' 'INTORG'
 x4 OBJ -6
 x4 R3 3
 M2 'MARKER' 'INTEND'
 x5 R0 1
 x5 R1 -262144
 x6 R0 -32768
 x6 R2 0.5
 x1 R1 1
 x1 R4 -1
 x1 R5 1
 x0 R4 1
 x0 R5 -1
 M1 'MARKER' 'INTORG'
 x2 OBJ -2
 x2 R3 2
 M2 'MARKER' 'INTEND'
 x3 OBJ -1
 x3 R2 -512
 x3 R4 5
RHS
 RHS R3 20
 RHS R5 12
BOUNDS
 UP BND x2 3
 UP BND x4 2
ENDATA
