NAME ray
* T-0726, built by hand: infeasible. 3 x <= 6266421 and w <= 1, so r10, 3 x + w >= 6266427, is missed by 5; without
* r10 the columns y and z are a ray.
ROWS
 N OBJ
 G r10
 L r1
COLUMNS
 M1 'MARKER' 'INTORG'
 x r10 3
 w r10 1
 M2 'MARKER' 'INTEND'
 y OBJ -1
 y r1 1
 z OBJ 0.5
 z r1 -1
RHS
 RHS r10 6266427
 RHS r1 5
BOUNDS
 LO BND x 2088804
 UP BND x 2088807
 UP BND w 1
ENDATA
