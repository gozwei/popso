* Fuzz case 2419 (seed 20261201, presolve_random_sparsify; T-0024). Optimum 21.1 (by enumeration):
* x7 = 1, x6 = 1.35, x5 = 10, x4 = 0, x3 = 0.35, x2 = 0, x1 = 1. Without presolve, cut probing on x7 = 0
* (infeasible, not proved) pushed the bounds of x3 and x6 to 6e307 and the stored variable bound
* x3 >= 6e307 - 6e307 x7 gave an invalid aggregated knapsack cover: 23.0333 up to v0.13.0.
NAME
ROWS
 N  OBJ
 E  r0
 E  r1
 G  r2
 G  r3
 G  r4
 G  r5
 G  r6
COLUMNS
    MARKER0  'MARKER'  'INTORG'
    x7  OBJ  -2
    x7  r2  4
    x7  r3  4
    x7  r4  3
    x7  r5  -4
    MARKER1  'MARKER'  'INTEND'
    x6  OBJ  2
    x6  r0  -3
    x6  r1  1.25
    x6  r2  -0.30000000000000004
    x6  r3  -1.25
    x6  r4  -3
    x6  r5  3
    x6  r6  -1.25
    MARKER2  'MARKER'  'INTORG'
    x5  OBJ  2
    x5  r1  -1.5
    x5  r3  1.5
    x5  r6  1.5
    x4  OBJ  -2
    x4  r1  7
    x4  r3  -7
    x4  r6  -7
    MARKER3  'MARKER'  'INTEND'
    x3  OBJ  4
    x3  r0  3
    x3  r1  -5
    x3  r2  0.30000000000000004
    x3  r3  5
    x3  r4  3
    x3  r5  -3
    x3  r6  5
    MARKER4  'MARKER'  'INTORG'
    x2  OBJ  4
    x2  r1  1.5
    x2  r3  -1.5
    x2  r6  -1.5
    x1  OBJ  -1
    x1  r0  -1
    x1  r2  -0.1
    x1  r4  -1
    x1  r5  1
    MARKER5  'MARKER'  'INTEND'
RHS
    RHS  r0  -4
    RHS  r1  -15.0625
    RHS  r2  3.6
    RHS  r3  18.0625
    RHS  r4  -4
    RHS  r6  13.0625
RANGES
    RNG  r2  1.9999999999999996
    RNG  r3  1
    RNG  r6  2
BOUNDS
 BV BND  x7
 PL BND  x5
 BV BND  x4
 BV BND  x2
 BV BND  x1
ENDATA
