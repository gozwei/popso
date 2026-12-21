* T-0781 (MILP_LP_RATIO_DEGEN with MILP_LP_DUAL_FLOOR_REL): min -x0; x1 = 2^47 x0; x0 + x2 = x1; x1 - x2 <= 1; all >= 0.
* Optimum -1; 0 was called OPTIMAL without presolve with both switches and MILP_FIXED_LP_SAFE on. At the basis where the
* range repair ended x1 is blocked by an entry of 2^-47 = 7.1e-15 only, which the ftran drops (1e-14). NUMERIC is the answer.
NAME t0781
ROWS
 N OBJ
 E R0
 E R1
 L R2
COLUMNS
 X0 OBJ -1.0
 X0 R0 -140737488355328.0
 X0 R1 1.0
 X1 R0 1.0
 X1 R1 -1.0
 X1 R2 1.0
 X2 R1 1.0
 X2 R2 -1.0
RHS
 b R2 1.0
ENDATA
