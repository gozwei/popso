* T-0806 (MILP_LP_REFUSED_BOUND): min -q + a / 2; p = 2^47 q; v = p - q; p - v <= 3; q + a >= 1; all >= 0, a binary. Optimum
* -3; 0.499995 was called OPTIMAL without presolve. With a fixed at 1 nothing blocks p (its entry 2^-47 is below the ftran's
* 1e-14), so no range repair begins that could be refused: =1 leaves it wrong, =2 ends it NUMERIC.
NAME t0806l
ROWS
 N OBJ
 E R0
 E R1
 L R2
 G K
COLUMNS
 Q OBJ -1
 Q R0 -140737488355328
 Q R1 1
 Q K 1
 P R0 1
 P R1 -1
 P R2 1
 V R1 1
 V R2 -1
 M3 'MARKER' 'INTORG'
 A OBJ 0.5
 A K 1
 M4 'MARKER' 'INTEND'
RHS
 b R2 3
 b K 1
BOUNDS
 BV b A
ENDATA
