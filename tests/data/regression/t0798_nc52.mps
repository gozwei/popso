NAME          QP
ROWS
 N  obj
 L  r0
 L  r1
COLUMNS
    x0  obj  -2.0
    x2  obj  -5.0
    x2  r0  2.5
    x2  r1  -4.0
    x3  obj  -2.0
    x3  r0  1.5
    MARKER  'MARKER'  'INTORG'
    x1  obj  1.0
    MARKER  'MARKER'  'INTEND'
RHS
    RHS  r0  -0.875
    RHS  r1  41.1875
BOUNDS
 LO BND  x0  -2.0
 UP BND  x0  0.0
 LO BND  x1  0.0
 UP BND  x1  10.0
 LO BND  x2  0.0
 UP BND  x2  2.0
 LO BND  x3  -5.0
 UP BND  x3  -3.0
QUADOBJ
    x0  x0  1.0
    x1  x1  -3.0
    x0  x3  -2.0
QCMATRIX   r1
    x0  x0  3.0
    x3  x3  3.0
ENDATA
