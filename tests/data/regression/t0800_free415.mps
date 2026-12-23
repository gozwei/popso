NAME b
ROWS
 N obj
COLUMNS
    MARKER 'MARKER' 'INTORG'
    x0 obj -6000.0
    MARKER 'MARKER' 'INTEND'
    x1 obj 6000.0
    MARKER 'MARKER' 'INTORG'
    x2 obj 0
    MARKER 'MARKER' 'INTEND'
    x3 obj 12000.0
    MARKER 'MARKER' 'INTORG'
    x4 obj 0
    MARKER 'MARKER' 'INTEND'
    MARKER 'MARKER' 'INTORG'
    x5 obj 0
    MARKER 'MARKER' 'INTEND'
    MARKER 'MARKER' 'INTORG'
    x6 obj 3000.0
    MARKER 'MARKER' 'INTEND'
RHS
    rhs obj -9000000.0
BOUNDS
 LO bnd x0 0
 UP bnd x0 10
 MI bnd x1
 UP bnd x1 10000.0
 LO bnd x2 -1
 UP bnd x2 1
 MI bnd x3
 UP bnd x3 1000000000.0
 LO bnd x4 0
 UP bnd x4 10
 LO bnd x5 -100
 UP bnd x5 100
 LO bnd x6 -1
 UP bnd x6 1
QUADOBJ
    x0 x0 2
    x1 x0 -2
    x1 x1 2
    x3 x0 -4
    x3 x1 4
    x3 x3 8
    x6 x0 -1.0
    x6 x1 1.0
    x6 x3 2.0
    x6 x6 0.5
ENDATA
