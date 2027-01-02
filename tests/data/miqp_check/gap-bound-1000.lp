\ T-1362 (T-1333), the MIQP tree: reduced-cost tightening against the incumbent less the gap tolerance (rc_tighten, cutoff()).
\ By hand: (u, k) = (1, 0): c = 3, 0.05 * 9 = 0.45; (0, 1): c = 2, 0.2 + 0.21 = 0.41; (1, 1): c = 5, 1.25 + 0.21 = 1.46.
\ e and g stand alone: e^2 + e g + g^2 with e + g >= 1 is least at e = g = 0.5: 0.75 (e g keeps the model in the MIQP tree).
\ OPTIMAL 1000 + 0.41 + 0.75 = 1001.16 at u = 0, k = 1, c = 2, e = g = 0.5.
\ An answer of 1001.20 is within the default gap (1e-4); a bound above 1001.16 is wrong.
Minimize
 cost: 1000 + 0.21 k + [ 0.1 c ^2 + 2 e ^2 + 2 e * g + 2 g ^2 ] / 2
Subject To
 need: 3 u + 2 k >= 2
 load: c - 3 u - 2 k >= 0
 pair: e + g >= 1
Bounds
 0 <= c <= 10
 0 <= e <= 10
 0 <= g <= 10
Binaries
 u k
End
