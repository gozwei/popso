NAME forced
* T-0726, reduced from presolve fuzz scaled_random 6833002 #3747 (T-0683): infeasible.
* r3: -3 x4 - x8 in [-6266416, -6266414]; r10: -3 x4 = -6266421. r3 asks x8 = -5 .. -7, x8 is binary.
ROWS
 N  OBJ
 G  r3
 E  r10
 L  r1
COLUMNS
    MARKER  'MARKER'  'INTORG'
    x4  OBJ  -5
    x4  r3  -3
    x4  r10  -3
    x8  OBJ  1
    x8  r3  -1
    MARKER  'MARKER'  'INTEND'
    y  OBJ  -1
    y  r1  1
    z  OBJ  -1
    z  r1  -1
RHS
    RHS  r3  -6266416
    RHS  r10  -6266421
    RHS  r1  5
RANGES
    RNG  r3  2
BOUNDS
 LO BND  x4  2088804
 UP BND  x4  2088807
 BV BND  x8
ENDATA
