NAME t1369_free_cols
ROWS
 N cost
 G t0
 G t1
 E sat
 E def
 G r1
 L r2
 G r3
COLUMNS
 M0 'MARKER' 'INTORG'
 a cost 1 t0 -2
 a t1 3
 M1 'MARKER' 'INTEND'
 f cost -99.9 t0 1
 f t1 1 sat -1
 g cost 0.3 t0 1
 g t1 1
 s cost 100.2 sat 1
 x cost 1 def 1
 x r1 1 r2 1
 y cost -0.5 def -1
 y r3 1
 w cost 2 r1 1
 w r2 -2 r3 3
 M0 'MARKER' 'INTORG'
 z cost 250 def -1000
 M1 'MARKER' 'INTEND'
RHS
 RHS t0 1 r1 10.5
 RHS r2 500.5 r3 3.5
BOUNDS
 UP BND a 3
 FR BND f
 FR BND g
 FR BND s
 FR BND x
 FR BND y
 UP BND z 1000
ENDATA
