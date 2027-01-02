# How far the simulated motors are from the real ones

Written by `scripts/identify_motors.py report`; do not edit by hand.

Only the goals of a recording go in. The model predicts where every joint was for 30 seconds, and this is compared with what the real motors measured. The first 5 seconds of each window are not judged. In brackets: 95% intervals from a bootstrap over runs and windows.

|  | Runs | Windows | Minutes judged | Records |
| --- | --- | --- | --- | --- |
| Fitted to | 6 | 51 | 20.9 | 5104 |
| **Tested on** | 5 | 55 | 22.5 | 5504 |

## Result on the test recordings

| Model | Joints, mean error | RMSE | RMSE, % of span | Fingertips, median | 90% below |
| --- | --- | --- | --- | --- | --- |
| Arm is where it was told to be | 0.95 (0.91-1.01)° | 1.97 (1.84-2.08)° | 1.28 (1.17-1.40)% | 4.7 (4.2-5.3) mm | 15.7 (14.2-17.0) mm |
| Motors the simulation trains with | 0.39 (0.37-0.41)° | 0.63 (0.60-0.65)° | 0.43 (0.41-0.45)% | 3.2 (2.9-3.6) mm | 8.9 (8.0-9.7) mm |
| **Motors fitted here** | 0.34 (0.32-0.36)° | 0.56 (0.55-0.58)° | 0.39 (0.37-0.41)% | 2.5 (2.3-2.9) mm | 7.9 (7.2-8.6) mm |

The fitted motors have a 65 (62-67)% smaller mean error than no motor model, and 14 (11-16)% smaller than the motors in use.

The span of a joint is the distance between its two outermost angles in the test recordings. A percentage of it looks small even without any model, so the degrees say more.

![Errors over time and per joint](motors.png)

## Joint by joint

| Joint | Span | No motor model | Motors in use | Fitted | 95% of errors below | Bias |
| --- | --- | --- | --- | --- | --- | --- |
| shoulder pan | 104° | 0.42 (0.36-0.49)° | 0.21 (0.18-0.24)° | 0.17 (0.15-0.20)° | 0.58° | +0.01° |
| shoulder lift | 173° | 1.52 (1.45-1.60)° | 0.70 (0.66-0.76)° | 0.58 (0.55-0.62)° | 1.94° | +0.02° |
| elbow flex | 144° | 0.97 (0.84-1.12)° | 0.41 (0.38-0.44)° | 0.38 (0.35-0.41)° | 1.23° | -0.01° |
| wrist flex | 59° | 0.56 (0.49-0.63)° | 0.25 (0.23-0.27)° | 0.22 (0.20-0.24)° | 0.70° | +0.01° |
| wrist roll | 275° | 1.29 (1.18-1.40)° | 0.39 (0.36-0.42)° | 0.33 (0.30-0.37)° | 1.21° | -0.03° |

## Group by group

| Recordings | no motor model, degrees | motors in use, degrees | fitted motors, degrees | no motor model, mm | motors in use, mm | fitted motors, mm |
| --- | --- | --- | --- | --- | --- | --- |
| compare-new | 0.92 | 0.37 | 0.32 | 4.81 | 3.10 | 2.52 |
| compare-new2 | 0.98 | 0.38 | 0.32 | 4.97 | 2.87 | 2.29 |
| choices-1 | 0.95 | 0.40 | 0.35 | 4.39 | 3.27 | 2.55 |
| nets-1 | 0.97 | 0.39 | 0.35 | 4.14 | 2.93 | 2.41 |
| choices-2 | 0.95 | 0.43 | 0.36 | 5.67 | 3.89 | 3.06 |

## Which part of the model matters

Each row is a model without that part, fitted again.

| Without | Joints, mean error | Fingertips, median |
| --- | --- | --- |
| nothing | 0.337 (0.320-0.358)° | 2.52 (2.27-2.87) mm |
| delay | 0.337 (0.320-0.359)° | 2.49 (2.25-2.84) mm |
| slack | 0.418 (0.399-0.442)° | 3.18 (2.87-3.63) mm |
| sag | 0.348 (0.332-0.369)° | 2.78 (2.55-3.10) mm |
| rate | 0.342 (0.324-0.365)° | 2.53 (2.26-2.90) mm |

## Does the simulation notice a change of the controller?

The program around the motors corrects their sag, and this correction was changed twice. Here the test recordings are replayed with each version. Only the last one was really running.

| Replayed with | Joints, mean error |
| --- | --- |
| simple, 7 degrees | 0.86 (0.81-0.92)° |
| simple, 10 degrees | 0.94 (0.88-1.00)° |
| expects delay | 0.34 (0.32-0.36)° |

And the other way round: for each window, the version that explains it best. The windows with the two simple versions were also used for the fit; those of the last version were not.

| Really running | Guessed: simple, 7 degrees | Guessed: simple, 10 degrees | Guessed: expects delay |
| --- | --- | --- | --- |
| simple, 7 degrees | 39 | 0 | 0 |
| simple, 10 degrees | 2 | 10 | 0 |
| expects delay | 0 | 0 | 55 |

## The fitted parameters

In brackets: lowest and highest value in 12 fits to redrawn recordings. A wide range means that the recordings cannot settle this number. The delay counts from sending a goal until the motor begins to follow.

| Joint | slack, degrees | delay, ms | rate, 1/s | constant sag, degrees | sag, degrees per Nm |
| --- | --- | --- | --- | --- | --- |
| shoulder pan | 1.18 (1.00 to 1.44) | 24 (15 to 59) | 13 (12 to 21) | -1.07 (-2.84 to 0.67) | 0.0 (0.0 to 0.1) |
| shoulder lift | 3.83 (3.54 to 4.45) | 41 (26 to 65) | 23 (17 to 47) | 3.23 (2.74 to 4.61) | 9.5 (9.0 to 10.2) |
| elbow flex | 2.06 (1.84 to 3.05) | 5 (0 to 66) | 13 (12 to 60) | 2.42 (-0.69 to 3.28) | 12.3 (5.1 to 14.8) |
| wrist flex | 0.60 (0.55 to 0.66) | 59 (48 to 77) | 21 (17 to 38) | 0.87 (-0.14 to 4.35) | 14.3 (4.4 to 16.2) |
| wrist roll | 0.50 (0.45 to 0.57) | 55 (48 to 64) | 18 (15 to 24) | -0.08 (-0.14 to 0.12) | 0.0 (0.0 to 0.2) |
