* T-0146's scaled fuzz, tight_row seed 1430003 case 4400 (T-0153). Exact optimum -41.1432952007 (SCIP exact mode,
* TOL 0). The search ends at -41.15233476 with a point 1e-7 beyond r0 (a side of -4.4e6, within the feasibility
* tolerance; av2's room is the difference of two numbers of 4.4e6); the final polish re-solves it with the integers fixed at a 1e-9 primal tolerance and finds the exact
* point at -41.14329425, a loss beyond OPTIMAL's gap tolerance but within what the incumbent's violations are worth by
* the polish LP's duals. Since 7229a46 (T-0122) the incumbent was kept: OPTIMAL -41.15233476 (with presolve) and
* -41.15194307 (without), 2.2e-4 below the optimum.
NAME
ROWS
 N  OBJ
 G  r0
 G  r1
 L  r2
 L  link3
COLUMNS
    MARKER0  'MARKER'  'INTORG'
    aj2  OBJ  -5.617717996687324e-09
    aj2  r0  -5133.125508495513
    ay2  OBJ  8.979031003187895
    ay2  r0  5133.125508495513
    ay2  link3  0.1340974773550913
    MARKER1  'MARKER'  'INTEND'
    az2  OBJ  -1e-09
    az2  r0  -1
    av2  OBJ  -0.12111813311514173
    av2  r0  -1.3372901857163177e-06
    av2  link3  0.00010182242046408022
    xj1  OBJ  6.281901626769344e-07
    xj1  r1  138.63327625465695
    xk1  OBJ  1.8678741304999285e-05
    xk1  r1  138.63327625465695
    xw1  OBJ  1149.7827668015093
    xw1  r1  138.63327625465695
    xw1  r2  -1
    xz1  OBJ  0.19470266959300173
    xz1  r2  -8.466932850917128e-05
RHS
    RHS  OBJ  0.08408637371887591
    RHS  r0  -4428045.087505335
    RHS  r1  2e+09
    RHS  r2  -0.008874393514725657
    RHS  link3  0.13409775931041926
BOUNDS
 BV BND  aj2
 BV BND  ay2
 LO BND  az2  4428045.086838421
 UP BND  az2  4428045.087505335
 UP BND  av2  1319.1655742823657
 UP BND  xj1  14422049.027267447
 LO BND  xk1  4501.715203709714
 UP BND  xk1  4540.276377382363
 UP BND  xw1  1
 UP BND  xz1  11810.652305949034
ENDATA
