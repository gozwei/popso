* T-0848 (MILP_FIXED_LP_SAFE=2): as t0848_chain1174: min -3 x3 - 4 x2 - 3 x4; x1 = 2^37 x3, x0 = x1 - x3, x1 - x0 <= 12;
* 5 x2 + 3 x4 <= 15. Optimum -48 (x3 = 12, x2 = 3); -47 was called OPTIMAL.
NAME t0848_chain1182
ROWS
 N OBJ
 L R0
 E R1
 L R2
 E R3
 E R4
 E R5
COLUMNS
 x5 R4 -131072
 x5 R5 1
 x1 R1 -1
 x1 R2 1
 x1 R4 1
 M1 'MARKER' 'INTORG'
 x4 OBJ -3
 x4 R0 3
 M2 'MARKER' 'INTEND'
 x0 R1 1
 x0 R2 -1
 M1 'MARKER' 'INTORG'
 x2 OBJ -4
 x2 R0 5
 M2 'MARKER' 'INTEND'
 x3 OBJ -3
 x3 R1 1
 x3 R3 -512
 x6 R3 0.5
 x6 R5 -1024
RHS
 RHS R0 15
 RHS R2 12
BOUNDS
 UP BND x2 3
 UP BND x4 1
ENDATA
