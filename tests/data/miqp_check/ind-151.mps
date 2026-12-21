NAME QP
ROWS
 N obj
 L r0
 L r1
 L i0
 L i1
COLUMNS
 x0 obj 9.75
 x0 r0 3.75
 x0 r1 -2.0
 x0 i0 -2.25
 x0 i1 -1.75
 x1 obj 5.0
 x1 r0 -3.5
 x1 r1 -3.25
 x1 i0 1.0
 x1 i1 2.5
 x2 obj 9.75
 x2 r0 -0.25
 x3 obj -5.75
 x3 r0 3.25
 x3 i0 0.75
 x3 i1 3.0
 x4 obj -2.25
 x4 i0 -2.25
 x4 i1 -0.5
 x5 obj 1.5
 x5 r0 -0.25
 x5 i0 -0.75
 x5 i1 1.75
 x6 obj -9.5
 x6 r0 -1.25
 x6 i1 1.0
 x7 obj -8.5
 x7 r0 2.75
 x7 r1 3.25
 x7 i0 2.75
 MARKER 'MARKER' 'INTORG'
 z0 obj -29.0
 z1 obj -5.0
 MARKER 'MARKER' 'INTEND'
RHS
 RHS r0 8.0
 RHS r1 1.0
 RHS i0 6.0
 RHS i1 1.0
BOUNDS
 LO BND x0 -5.0
 UP BND x0 5.0
 LO BND x1 0.0
 UP BND x1 5.0
 LO BND x2 0.0
 UP BND x2 2.0
 LO BND x3 0.0
 UP BND x3 10.0
 LO BND x4 0.0
 UP BND x4 2.0
 LO BND x5 0.0
 UP BND x5 20.0
 LO BND x6 0.0
 UP BND x6 10.0
 LO BND x7 0.0
 UP BND x7 20.0
 BV BND z0
 BV BND z1
QUADOBJ
 x0 x0 0.3125
 x0 x1 0.4375
 x1 x1 3.5625
 x0 x2 -0.4375
 x1 x2 -3.0625
 x2 x2 4.0625
 x3 x3 1.0
 x4 x4 0.5
 x0 x5 -0.3125
 x1 x5 -2.1875
 x2 x5 2.1875
 x5 x5 2.0625
 x6 x6 1.0
 x0 x7 -0.375
 x1 x7 -2.625
 x2 x7 2.625
 x5 x7 1.875
 x7 x7 3.25
INDICATORS
 IF i0 z0 1
 IF i1 z1 1
ENDATA
