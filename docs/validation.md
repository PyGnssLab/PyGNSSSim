# Validation

Two questions have to be kept apart.

**Closure:** does a program that corrects all effects get the true position back? This shows that simulation and processing use the same conventions. If both use the same formulas,
as here with pygnsslab, it does not show that the formulas are right.

**Validation:** do the numbers agree with something independent, i.e. another program, published values or real observations?

## Version 0.1

All numbers are asserted by the tests, or can be repeated with the scripts named here.

### Closure with pygnsslab

| case | difference to the truth |
|---|---|
| point positioning, GPS + Galileo, two frequencies, without noise | < 0.1 mm at every epoch |
| the same with one frequency (L1, L2 or E1), broadcast ionosphere and group delays | < 0.1 mm at every epoch |
| the same for a moving receiver | < 0.1 mm at every epoch |
| baseline of 4 km, 30 minutes, without noise | < 1.5 mm, ambiguities fixed |
| the same with noise | < 6 mm horizontally, < 15 mm in height |

The point positioning of pygnsslab does not correct the Shapiro delay; with it 5 mm remain in height, as the error budget predicts.

### Independent programs

RTKLIB 2.4.3 reads the simulated RINEX files and the broadcast ephemerides (`tests/test_external.py`). It shares no code with this project.

| case | result |
|---|---|
| single point positioning, GPS + Galileo, one hour | mean error below 0.2 m (east), 0.3 m (north), 1 m (up); RTKLIB assumes another humidity |
| static baseline of 4 km, GPS L1 and L2 | ambiguities fixed; 6 mm horizontally, 15 mm in height |

### Not validated yet

The size of noise, multipath and clock errors against real receivers (planned for version 0.3).
