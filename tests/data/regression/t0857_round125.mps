NAME t
ROWS
 N OBJ
 L q
COLUMNS
 x0 q -25000.0
 x1 q 75000.0
 x2 q 70500.0
 M1 'MARKER' 'INTORG'
 x3 q -25000.0
 M2 'MARKER' 'INTEND'
 M1 'MARKER' 'INTORG'
 x4 q 12500.0
 M2 'MARKER' 'INTEND'
 M1 'MARKER' 'INTORG'
 x5 q 29500.0
 M2 'MARKER' 'INTEND'
 t OBJ 1.0
 t q -1
RHS
 RHS q -161312500.0
BOUNDS
 LO bnd x0 -1000000000.0
 UP bnd x0 1000000000.0
 FR bnd x1
 FR bnd x2
 LO bnd x3 -100.0
 UP bnd x3 100.0
 LO bnd x4 -1.0
 UP bnd x4 1.0
 LO bnd x5 -1.0
 UP bnd x5 1.0
 FR bnd t
QCMATRIX q
 x0 x0 1.0
 x0 x1 -3.0
 x0 x2 -3.0
 x0 x3 1.0
 x0 x4 -0.5
 x0 x5 -1.0
 x1 x0 -3.0
 x1 x1 9.0
 x1 x2 9.0
 x1 x3 -3.0
 x1 x4 1.5
 x1 x5 3.0
 x2 x0 -3.0
 x2 x1 9.0
 x2 x2 10.0
 x2 x3 -3.0
 x2 x4 1.5
 x2 x5 2.0
 x3 x0 1.0
 x3 x1 -3.0
 x3 x2 -3.0
 x3 x3 1.0
 x3 x4 -0.5
 x3 x5 -1.0
 x4 x0 -0.5
 x4 x1 1.5
 x4 x2 1.5
 x4 x3 -0.5
 x4 x4 0.25
 x4 x5 0.5
 x5 x0 -1.0
 x5 x1 3.0
 x5 x2 2.0
 x5 x3 -1.0
 x5 x4 0.5
 x5 x5 2.0
ENDATA
