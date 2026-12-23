NAME t
ROWS
 N OBJ
 E r0
 L r1
 E r2
 L q
COLUMNS
 x0 q 3000.0
 x0 r0 2.0
 x0 r2 1.0
 x1 q 13500.0
 x1 r0 1.0
 x1 r2 2.0
 x2 q -16500.0
 x2 r2 2.0
 x3 q 30750.0
 x3 r0 2.0
 x3 r1 2.0
 x4 r1 3.0
 t OBJ 1.0
 t q -1
RHS
 RHS r0 3.0
 RHS r1 40000.0
 RHS r2 44.0
 RHS q -73125000.0
BOUNDS
 LO bnd x0 -1.0
 UP bnd x0 1.0
 MI bnd x1
 UP bnd x1 1000000.0
 LO bnd x2 -1000000.0
 UP bnd x2 1000000.0
 LO bnd x3 -1000000000.0
 PL bnd x3
 FR bnd x4
 FR bnd t
QCMATRIX q
 x0 x0 10.0
 x0 x1 -9.0
 x0 x2 -1.0
 x0 x3 3.5
 x1 x0 -9.0
 x1 x1 9.0
 x1 x3 -1.5
 x2 x0 -1.0
 x2 x2 1.0
 x2 x3 -2.0
 x3 x0 3.5
 x3 x1 -1.5
 x3 x2 -2.0
 x3 x3 4.25
ENDATA
