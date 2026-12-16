| | Ours | SiamDT | Gap |
|---|---|---|---|
| **Overall mSA** (120 videos) | **71.02** | 68.19 | above by 2.83 |
| Thermal crossover (81) | 67.91 | 63.98 | +3.93 |
| Out of view (31) | 66.30 | 59.06 | +7.24 |
| Scale variation (27) | 64.41 | 60.64 | +3.77 |
| Fast motion (52) | 67.88 | 64.21 | +3.67 |
| Occlusion (12) | 55.39 | 43.94 | +11.45 |
| Dynamic background clutter (21) | 60.74 | 53.51 | +7.23 |
| Tiny size (33) | 61.36 | 55.99 | +5.37 |
| Small size (87) | 68.06 | 64.03 | +4.03 |
| Medium size (84) | 73.15 | 70.65 | +2.50 |
| Normal size (32) | 75.39 | 72.97 | +2.42 |

| Where frames went wrong | Frames |
|---|---|
| Drone visible, we said absent | 6,624 of 129,652 |
| Drone absent, we drew a box | 821 of 129,652 |
| Box on the wrong object | 6,081 of 129,652 |
| Right object, loose box (IoU < 0.5) | 2,025 of 129,652 |

| False alarms per 1,000 drone-absent frames | Value |
|---|---|
| tracker | 313.1 |
| detector at 0.5 | 131.2 |
| dbc tracker | 291.0 |
| dbc detector at 0.5 | 115.4 |
| absent frames | 2622 |
| dbc absent frames | 1629 |
