NAME QP
ROWS
 N obj
 L r0
 L r1
COLUMNS
 x0 obj -7.5
 x0 r1 1.0
 x1 obj -9.25
 x1 r1 -1.0
 x2 obj -4.25
 x2 r0 2.0
 x3 obj -8.75
 x3 r0 -0.25
 x4 obj 5.0
 x5 obj -1.5
 x5 r0 0.25
 x5 r1 -1.5
RHS
 RHS r0 13.0
 RHS r1 15.0
BOUNDS
 LO BND x0 0.0
 UP BND x0 20.0
 LO BND x1 0.0
 UP BND x1 10.0
 LO BND x2 0.0
 UP BND x2 10.0
 LO BND x3 0.0
 UP BND x3 10.0
 LO BND x4 0.0
 UP BND x4 2.0
 LO BND x5 0.0
 UP BND x5 10.0
QUADOBJ
 x0 x0 1.0
 x1 x1 1.0
 x3 x3 1.25
 x3 x4 -1.25
 x4 x4 2.0625
 x3 x5 0.25
 x4 x5 -0.3125
 x5 x5 0.5625
SOS
 S2 SOS s2 1
 x1 1
 x4 2
 x0 3
 x3 4
 x5 5
 x2 6
ENDATA
