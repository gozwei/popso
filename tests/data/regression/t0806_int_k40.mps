* T-0806 (MILP_LP_REFUSED_BOUND): min -q; p = 2^40 q; v = p - q; p - v <= 3; all >= 0, q integer. Optimum -3; 0 was called
* OPTIMAL at the root without presolve: p's reduced cost -2^-40 is charged by an estimate where no ratio step measures it.
NAME t0806i
ROWS
 N OBJ
 E R0
 E R1
 L R2
COLUMNS
 M1 'MARKER' 'INTORG'
 Q OBJ -1
 Q R0 -1099511627776
 Q R1 1
 M2 'MARKER' 'INTEND'
 P R0 1
 P R1 -1
 P R2 1
 V R1 1
 V R2 -1
RHS
 b R2 3
BOUNDS
 PL b Q
ENDATA
