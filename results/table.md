| data | noise | seed | selected candidate (knee of the front) | complexity | identified as | drift (new orbits) | drift (later times) | polynomial drift | search s |
|---|---|---|---|---|---|---|---|---|---|
| A | 0 | 0 | `(y * vx) - (vy * x)` | 7 | angular_momentum | 2.5e-22 | 2.7e-22 | 7.6e-19 | 168 |
| A | 0.001 | 0 | `(vx * y) - (x * vy)` | 7 | angular_momentum | 2.8e-06 | 2.5e-06 | 3.1e-06 | 142 |
| A | 0.01 | 0 | `(vy * x) - (vx * y)` | 7 | angular_momentum | 2.8e-04 | 2.5e-04 | 3.1e-04 | 149 |
| A | 0.01 | 1 | `(y * vx) - (x * vy)` | 7 | angular_momentum | 2.9e-04 | 2.9e-04 | 3.0e-04 | 155 |
| A | 0.01 | 2 | `(y * vx) - (vy * x)` | 7 | angular_momentum | 2.9e-04 | 2.9e-04 | 3.0e-04 | 195 |
| A | 0.03 | 0 | `(y * vx) - (x * vy)` | 7 | angular_momentum | 2.5e-03 | 2.2e-03 | 2.8e-03 | 164 |
| B | 0 | 0 | `vx + (y / 0.43321601951565886)` | 5 | none | 2.7e-01 | 1.4e-01 | 5.4e-02 | 170 |
| B | 0.001 | 0 | `x - (vy / 2.507635061638275)` | 5 | none | 1.7e-01 | 1.4e-01 | 6.9e-02 | 183 |
| B | 0.01 | 0 | `x - (vy * 0.3984579167677556)` | 5 | none | 1.7e-01 | 1.4e-01 | 6.7e-02 | 170 |
| B | 0.01 | 1 | `(y * 2.392906518083118) + vx` | 5 | none | 1.3e-01 | 1.5e-01 | 1.4e-02 | 182 |
| B | 0.01 | 2 | `(vx * -0.4375503473190013) - y` | 5 | none | 1.5e-01 | 1.3e-01 | 2.2e-02 | 182 |
| B | 0.03 | 0 | `(vy * 0.39733607877160504) - x` | 5 | none | 1.8e-01 | 1.4e-01 | 5.2e-02 | 176 |
| B + r | 0 | 0 | `vx + (y / (r * 0.20264236728369986))` | 7 | Runge-Lenz vector | 3.9e-21 | 5.1e-22 | 5.4e-02 | 214 |
| B + r | 0.001 | 0 | `((x / 0.20262602725763343) / r) - vy` | 7 | Runge-Lenz vector | 1.4e-05 | 1.5e-05 | 6.9e-02 | 180 |
| B + r | 0.01 | 0 | `0.9999999999999835 / (square(square(square(square(square(square(square(vy - (((x / r) + 0.6438359200241508) / 0.20067589209836775)))))))) - -0.12194213783710149)` | 20 | none | 1.2e-02 | 1.3e-17 | 6.7e-02 | 203 |
| B + r | 0.03 | 0 | `(vy / 4.957475180511724) - (x / r)` | 7 | Runge-Lenz vector | 1.3e-02 | 1.3e-02 | 5.2e-02 | 213 |