NAME          QP
OBJSENSE
    MAX
ROWS
 N  obj
 L  r0
 L  r1
 L  r2
 G  r3
COLUMNS
    x0  obj  -3.0
    x0  r1  3.0
    x0  r2  -2.0
    x1  obj  2.0
    x1  r3  2.0
    x2  obj  2.0
    x2  r0  -2.5
    x2  r2  -1.5
    x3  obj  -2.0
    x3  r0  -4.0
    x3  r1  3.0
    x3  r3  -4.0
    x5  obj  -3.0
    x5  r0  3.5
    x5  r2  2.0
    x5  r3  -1.0
    MARKER  'MARKER'  'INTORG'
    x4  obj  -3.0
    x4  r1  -0.5
    x4  r2  -2.0
    x4  r3  4.0
    MARKER  'MARKER'  'INTEND'
RHS
    RHS  r0  15.375
    RHS  r1  40.1875
    RHS  r2  6.75
    RHS  r3  11.0
BOUNDS
 LO BND  x0  0.0
 UP BND  x0  2.0
 LO BND  x1  0.0
 UP BND  x1  10.0
 LO BND  x2  -5.0
 UP BND  x2  -3.0
 LO BND  x3  -5.0
 UP BND  x3  5.0
 LO BND  x4  -2.0
 UP BND  x4  0.0
 LO BND  x5  -2.0
 UP BND  x5  8.0
QUADOBJ
    x1  x2  2.0
    x0  x3  1.0
QCMATRIX   r0
    x5  x1  3.0
    x1  x5  3.0
    x5  x3  -3.0
    x3  x5  -3.0
QCMATRIX   r1
    x3  x3  3.0
ENDATA
