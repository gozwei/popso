NAME          QP
OBJSENSE
    MAX
ROWS
 N  obj
 L  r0
COLUMNS
    x1  obj  2.0
    x1  r0  -1.0
    MARKER  'MARKER'  'INTORG'
    x0  obj  4.0
    x0  r0  -3.5
    MARKER  'MARKER'  'INTEND'
RHS
    RHS  r0  -10.25
BOUNDS
 LO BND  x0  0.0
 UP BND  x0  5.0
 LO BND  x1  0.0
 UP BND  x1  20.0
QUADOBJ
    x1  x1  -0.25
QCMATRIX   r0
    x0  x0  1.0
    x1  x0  1.5
    x0  x1  1.5
ENDATA
