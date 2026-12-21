NAME bym
ROWS
 N obj
 L u0
 L u1
 L u2
 L cap
COLUMNS
    MARKER 'MARKER' 'INTORG'
    z0 obj -6.0 u0 -100000000.0
    z1 obj -3.625 u1 100000000.0
    z2 obj 8.0 u2 -100000000.0
    MARKER 'MARKER' 'INTEND'
    x0 obj -1.1875 u0 1
    x0 cap 1
    x1 obj -0.25 u1 1
    x1 cap 1
    x2 obj -1.125 u2 1
    x2 cap 1
RHS
    rhs obj -0.0234375
    rhs u1 100000000.0
    rhs cap 0.625
BOUNDS
 UP bnd z0 1
 UP bnd z1 1
 UP bnd z2 1
 UP bnd x0 0.5
 UP bnd x1 5.0
 UP bnd x2 5.0
QUADOBJ
    x0 x0 0.75
    x2 x2 3.75
ENDATA
