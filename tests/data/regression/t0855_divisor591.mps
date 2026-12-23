* T-0855 (MILP_ACCEPT_EXACT, MILP_ACCEPT_EXACT_FIXED): the presolve fuzz's family scaled_divisor, seed 8220002 #591.
* Optimum -69.9999952; -72.9999928 was called OPTIMAL, with and without presolve: u3 = 666666668 in r5 (terms 2e9) misses
* it by 2.40e-6, within the search's rounding allowance and over 1e-6 + 4 ulp.
NAME
ROWS
 N  OBJ
 E  r0
 E  r1
 E  r2
 E  r3
 E  r4
 L  r5
 E  link6
COLUMNS
    MARKER0  'MARKER'  'INTORG'
    u0  OBJ  1
    u0  r0  10
    u0  r2  -24
    u1  OBJ  2
    u2  OBJ  1
    u2  r0  -10
    u2  r1  8
    u2  r5  2
    u3  OBJ  -3
    u3  r5  3
    w0  OBJ  1
    w0  r0  1
    w0  r1  2
    w1  OBJ  -2
    w1  r1  -2
    w1  r4  -1
    w2  OBJ  -3
    w2  r2  -2
    x0  OBJ  -2
    x0  r3  1
    x0  r4  -2
    x1  r3  1
    x1  r4  -1
    x2  OBJ  -2
    x2  r3  1
    x3  OBJ  -1
    x3  r3  1
    x3  r4  1
    x4  OBJ  1
    x4  r3  1
    x4  r4  2
    x5  OBJ  3
    x5  r3  1
    x5  r4  3
    x6  OBJ  4
    x6  r3  1
    x6  r4  4
    x6  link6  -0.10800069245017146
    x7  OBJ  2
    x7  r3  1
    x7  r4  5
    x8  OBJ  3
    x8  r3  1
    x8  r4  6
    x9  OBJ  -4
    x9  r3  1
    x9  r4  7
    x10  OBJ  2
    x10  r3  1
    x10  r4  8
    MARKER1  'MARKER'  'INTEND'
    y  OBJ  0.02794141742440007
    y  r5  0.013970708712200035
    y  link6  0.013970708712200035
RHS
    RHS  OBJ  -1973023226
    RHS  r0  -268106882
    RHS  r1  214536972
    RHS  r3  1
    RHS  r4  25722
    RHS  r5  2053621380
    RHS  link6  2.3994625482449977e-06
BOUNDS
 LO BND  u0  -2
 UP BND  u0  6
 LO BND  u1  57319
 UP BND  u1  57325
 LO BND  u2  26810685
 UP BND  u2  26810689
 LO BND  u3  666666663
 UP BND  u3  666666669
 LO BND  w0  -200
 UP BND  w0  200
 LO BND  w1  -25922
 UP BND  w1  -25522
 LO BND  w2  -11
 UP BND  w2  25
 BV BND  x0
 BV BND  x1
 BV BND  x2
 BV BND  x3
 BV BND  x4
 BV BND  x5
 BV BND  x6
 BV BND  x7
 BV BND  x8
 BV BND  x9
 BV BND  x10
 UP BND  y  71.57833010481006
ENDATA
