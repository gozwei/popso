NAME          QP
OBJSENSE
    MAX
ROWS
 N  obj
 L  r0
 L  r1
COLUMNS
    x0  obj  -4.0
    x0  r0  -1.5
    x1  obj  -1.0
    x5  obj  -5.0
    x5  r1  -3.0
    MARKER  'MARKER'  'INTORG'
    x2  obj  -1.0
    x2  r0  3.5
    x2  r1  -2.5
    x3  obj  -1.0
    x3  r0  3.0
    x3  r1  2.0
    x4  obj  -1.0
    x4  r0  3.0
    x4  r1  3.0
    MARKER  'MARKER'  'INTEND'
RHS
    RHS  r0  -14.625
    RHS  r1  -1.0
BOUNDS
 LO BND  x0  -5.0
 UP BND  x0  5.0
 LO BND  x1  0.0
 UP BND  x1  10.0
 LO BND  x2  0.0
 UP BND  x2  2.0
 LO BND  x3  -2.0
 UP BND  x3  3.0
 LO BND  x4  -5.0
 UP BND  x4  5.0
 LO BND  x5  -2.0
 UP BND  x5  0.0
QUADOBJ
    x2  x5  1.0
QCMATRIX   r0
    x2  x1  -1.0
    x1  x2  -1.0
ENDATA
