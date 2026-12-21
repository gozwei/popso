NAME QP
ROWS
 N obj
 L r0
COLUMNS
 x0 obj -5.0
 x1 obj -1.0
 x2 obj -0.5
 x2 r0 -0.25
RHS
 RHS r0 5.0
BOUNDS
 LO BND x0 0.0
 UP BND x0 5.0
 LO BND x1 0.0
 UP BND x1 20.0
 LO BND x2 0.0
 UP BND x2 20.0
QUADOBJ
 x0 x0 8.0
 x0 x1 -4.0
 x1 x1 2.125
 x0 x2 1.0
 x1 x2 -0.375
 x2 x2 0.25
SOS
 S1 SOS s1 1
 x1 1
 x0 2
 x2 3
ENDATA
