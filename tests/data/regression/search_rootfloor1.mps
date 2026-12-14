* T-0107's scaled fuzz, lift_round seed 1077001 case 1396 (T-0122, W3). Optimum -9.606491126 (lb2 = 1, lw2 = 0,
* lb1 = 1, lw1 = 0; the unscaled model agrees). With presolve, v0.7.0 to v0.15.0: OPTIMAL -0.7467184681. Presolve leaves
* a 2 x 4 model (search_rootfloor1_presolved.mps) whose root LP stops at -0.70, 8.9 above its own safe dual bound
* (a reduced cost of -2.9e-8, within the dual tolerance, on a column with a range of 3.1e8); the node lb2 = 1,
* lw2 = 0 is feasible only within 1.2e-7 on a row with a side of 9.6e8, its LP fails with all integers fixed and it
* is dropped; the final bound's floor (the root LP's objective, -0.70) hid it.
NAME
ROWS
 N  OBJ
 L  r0
 L  r1
 G  r2
 G  r3
 L  r4
 L  r5
 E  link6
 G  link7
 L  link8
COLUMNS
    ly2  OBJ  1.2730407341005555e-09
    ly2  r0  3.6373282771191846
    ly2  r1  1
    ly2  r2  3.6373282771191846
    lz2  OBJ  6.419882840417211e-12
    lz2  r1  0.0031795368734300828
    lz2  r2  0.011565019377870361
    MARKER0  'MARKER'  'INTORG'
    lb2  OBJ  -8.859772715500911
    lb2  r0  1035190382.3600441
    lb2  r1  3.5439207334306855
    lw2  OBJ  9.299561543441948
    lw2  r2  1125608093.8909419
    lw2  link6  57.89381059065225
    lw2  link7  -1568513646.7722983
    lw2  link8  142430505.00515977
    MARKER1  'MARKER'  'INTEND'
    ly1  OBJ  -8.817999433683415e-10
    ly1  r3  0.7351943696821528
    ly1  r4  -0.7351943696821528
    ly1  r5  2.3916971865638197
    ly1  link7  2.3916971865638197
    ly1  link8  -0.7351943696821528
    lz1  OBJ  6.973765315288554e-09
    lz1  r4  1
    lz1  r5  -3.2531494869823665
    lz1  link6  1
    MARKER2  'MARKER'  'INTORG'
    lb1  OBJ  -9.710367476397598
    lb1  r3  -196518323.26985034
    lb1  r4  4.708652481161057
    lw1  OBJ  8.569693249184319
    lw1  r5  -1351997129.5219858
    MARKER3  'MARKER'  'INTEND'
RHS
    RHS  OBJ  0.1095116776521557
    RHS  r0  2e+09
    RHS  r1  549854159.8628589
    RHS  r2  964809900.121287
    RHS  r3  -614788840.1695329
    RHS  r4  638102341.9983056
    RHS  r5  -1436538948.9367964
    RHS  link6  23313498.220052663
    RHS  link7  -2e+09
    RHS  link8  145104748.23084444
BOUNDS
 LO BND  ly2  -44207776.01547951
 UP BND  ly2  549854136.7797652
 UP BND  lz2  24425.495692399425
 BV BND  lb2
 BV BND  lw2
 LO BND  ly1  -836226262.7709256
 UP BND  ly1  -3637464.2352618035
 LO BND  lz1  23313440.326242074
 UP BND  lz1  23313540.237923916
 BV BND  lb1
 BV BND  lw1
ENDATA
