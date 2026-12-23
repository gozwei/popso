* T-0855 (MILP_ACCEPT_EXACT_FIXED): the presolve fuzz's family scaled_substitution, seed 8550003 #6903, optimum 7.4999997.
* Without presolve, the fixed-integer LP of node 2 fails and is re-solved over the continuous columns alone; with row 1's
* side computed exactly (1.7e-11 from the plain one) that LP failed too, the leaf was dropped and the answer NUMERIC.
NAME
ROWS
 N  OBJ
 E  r0
 E  r1
 E  r2
 L  r3
 L  r4
 L  r5
 L  r6
 L  r7
 L  r8
COLUMNS
    MARKER0  'MARKER'  'INTORG'
    x0  OBJ  -2
    x0  r0  1
    x1  OBJ  1
    x1  r1  -1.4815761384498358
    x1  r8  1
    MARKER1  'MARKER'  'INTEND'
    x2  r1  1.1653206969355784e-06
    x2  r4  8.31690935104403e-05
    x2  r5  0.17388729906264166
    x3  OBJ  4
    x3  r3  -1
    x3  r4  -52.87014326854585
    x3  r8  -3
    MARKER2  'MARKER'  'INTORG'
    x4  r1  2.9631522768996716
    x4  r3  1
    x4  r5  -55269.60813194555
    x4  r7  -194.45063694037145
    MARKER3  'MARKER'  'INTEND'
    x5  OBJ  0
    MARKER4  'MARKER'  'INTORG'
    x6  OBJ  4
    x6  r0  2
    x6  r2  -12265.9127924921
    x6  r7  129.63375796024764
    x6  r8  3
    MARKER5  'MARKER'  'INTEND'
    x7  OBJ  1
    x7  r0  -1
    x7  r2  49063.6511699684
    x7  r6  52765.750078433484
    x8  OBJ  1
    x8  r0  -1
    x8  r1  0.37039403461245896
    x8  r2  -24531.8255849842
    x8  r6  -26382.875039216742
RHS
    RHS  OBJ  -221686.37476539434
    RHS  r0  60778.874765394336
    RHS  r1  340053.3933867227
    RHS  r2  -2e+09
    RHS  r3  -0.5
    RHS  r4  26.500912441230074
    RHS  r5  83042.0700658431
    RHS  r6  -1999986808.5624802
    RHS  r7  1482750.9235493124
    RHS  r8  -195209.375
BOUNDS
 UP BND  x0  3
 LO BND  x1  -229523
 UP BND  x1  -229520
 LO BND  x2  791.6499288150337
 UP BND  x2  1590028.1390192308
 LO BND  x3  -0.5
 UP BND  x3  2
 LO BND  x4  -1
 UP BND  x4  2
 LO BND  x5  -1
 UP BND  x5  1.5
 LO BND  x6  11435
 UP BND  x6  11438
 LO BND  x7  -37903.374765394336
 UP BND  x7  -37900.874765394336
 UP BND  x8  2
ENDATA
