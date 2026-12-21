NAME b
ROWS
 N obj
 G r0
 L r1
COLUMNS
    MARKER 'MARKER' 'INTORG'
    x0 obj -127.5
    x0 r1 2
    MARKER 'MARKER' 'INTEND'
    x1 obj 0
    x1 r0 3
    x1 r1 -3
    x2 obj 42.5
    x2 r1 2
    x3 obj -42.5
    x3 r1 -1
RHS
    rhs obj -451.5625
    rhs r0 -0.25
    rhs r1 -6.5
BOUNDS
 LO bnd x0 -10
 UP bnd x0 10
 LO bnd x1 -1000000000.0
 UP bnd x1 1000000000.0
 LO bnd x2 -1000000000.0
 UP bnd x2 1000000000.0
 LO bnd x3 0
 UP bnd x3 1000000000.0
QUADOBJ
    x0 x0 18
    x2 x0 -6
    x2 x2 2
    x3 x0 6
    x3 x2 -2
    x3 x3 2
ENDATA
