* T-0107's scaled fuzz, lift_round seed 1077001 case 4624 (T-0122, W4). Optimum -26.31652057 (lb2 = 1, lw2 = 0,
* lb1 = 1, lw1 = 0; the unscaled model agrees), a point 1.2e-7 beyond a row with a side of 8.1e8 (feasible within the
* tolerance). The final polish re-solved it with the integers fixed at a 1e-9 primal tolerance and took the result
* at -24.77773004: 1 thread, opportunistic, with and without presolve, v0.7.0 to v0.15.0: OPTIMAL -24.77773004 with
* a bound of -26.31652057 (a printed gap of 6.2%).
NAME
ROWS
 N  OBJ
 L  r0
 L  r1
 L  r2
 L  r3
 G  r4
 G  r5
COLUMNS
    ly2  OBJ  -2.51729798350512e-09
    ly2  r0  -0.5555199612127605
    ly2  r1  -1.9999999409966878
    ly2  r2  2
    lz2  OBJ  5.537637084952717e-09
    lz2  r1  3.6002305599072812
    lz2  r2  -3.6002306661200483
    MARKER0  'MARKER'  'INTORG'
    lb2  OBJ  -11.655408881507123
    lb2  r0  215938051.55890954
    lb2  r1  15.426284085634116
    lw2  OBJ  1.2535081565897306
    lw2  r2  -1222573552.094006
    MARKER1  'MARKER'  'INTEND'
    ly1  OBJ  2.8017408406004697e-09
    ly1  r3  0.47934065820043653
    ly1  r4  -2.000095656635544
    ly1  r5  2.000095664714983
    lz1  OBJ  7.463168765117366e-10
    lz1  r4  -0.46384540990400663
    lz1  r5  0.4638454117777223
    MARKER2  'MARKER'  'INTORG'
    lb1  OBJ  -17.049690900335058
    lb1  r3  285145078.0660952
    lb1  r4  -14.717622845541987
    lw1  OBJ  7.849016662676188
    lw1  r5  810300027.3817964
    MARKER3  'MARKER'  'INTEND'
RHS
    RHS  OBJ  -0.0001341457490458637
    RHS  r0  555519961.2127604
    RHS  r1  2e+09
    RHS  r2  -1222573462.1867187
    RHS  r3  479317731.30336076
    RHS  r4  -2e+09
    RHS  r5  810204362.6668134
BOUNDS
 LO BND  ly2  -1e+09
 UP BND  ly2  0
 LO BND  lz2  -24.972646344621012
 UP BND  lz2  71.49326385899796
 BV BND  lb2
 BV BND  lw2
 LO BND  ly1  -47830.069666484866
 UP BND  ly1  999952169.9303335
 UP BND  lz1  47.37498710324681
 BV BND  lb1
 BV BND  lw1
ENDATA
