NAME QP
ROWS
 N obj
 L r0
 L r1
 L r2
COLUMNS
 x0 obj 0.5
 x0 r0 -2.25
 x1 obj -10.0
 x1 r0 1.0
 x1 r1 -1.75
 x1 r2 -3.75
 x2 obj -9.5
 x2 r2 3.5
 x3 obj 6.5
 x3 r2 -2.75
RHS
 RHS r0 4.0
 RHS r1 18.0
 RHS r2 13.0
BOUNDS
 LO BND x0 0.0
 UP BND x0 10.0
 LO BND x1 0.0
 UP BND x1 20.0
 LO BND x2 0.0
 UP BND x2 20.0
 LO BND x3 0.0
 UP BND x3 10.0
QUADOBJ
 x0 x0 5.625
 x0 x1 2.1875
 x1 x1 3.0625
 x2 x2 1.0
 x0 x3 3.0625
 x3 x3 4.0625
SOS
 S1 SOS s1 1
 x0 1
 x2 2
 x1 3
ENDATA
