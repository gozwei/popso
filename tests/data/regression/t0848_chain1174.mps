* T-0848 (MILP_FIXED_LP_SAFE=2): a variant of t0723_prod7300_5813: min -2 x3 - 4 x2 - 5 x4; x1 = 2^42 x3 by a chain of
* products, x0 = x1 - 5 x3, x1 - x0 <= 15; 5 x2 + 3 x4 <= 10. Optimum -21 (x3 = 3, x4 = 3), where x1 is 1.3e13. -15 was called
* OPTIMAL at one thread, deterministic, without presolve: a node closed on an LP that proved nothing.
NAME t0848_chain1174
ROWS
 N OBJ
 E R0
 E R1
 L R2
 E R3
 E R4
 L R5
COLUMNS
 x1 R1 1
 x1 R3 -1
 x1 R5 1
 M1 'MARKER' 'INTORG'
 x4 OBJ -5
 x4 R2 3
 M2 'MARKER' 'INTEND'
 x5 R1 -131072
 x5 R4 1
 x0 R3 1
 x0 R5 -1
 x3 OBJ -2
 x3 R0 -2048
 x3 R3 5
 M1 'MARKER' 'INTORG'
 x2 OBJ -4
 x2 R2 5
 M2 'MARKER' 'INTEND'
 x6 R0 0.5
 x6 R4 -8192
RHS
 RHS R2 10
 RHS R5 15
BOUNDS
 UP BND x2 2
 UP BND x4 3
ENDATA
