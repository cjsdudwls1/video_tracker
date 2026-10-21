
#### smoothing, 9:16, preset=normal  (n=6 runs each)

| method | cut_frames_pct | cut_mean_pct | jitter_pct | accel_rms | center_x_err_pct | center_x_err_p95 | worst cut_frames |
|---|---|---|---|---|---|---|---|
| raw | 0.073 | 0.009 | 1.329 | 1.129 | 2.488 | 15.797 | 0.44 |
| ema | 0.417 | 0.032 | 0.756 | 0.413 | 4.353 | 18.868 | 2.50 |
| one_euro | 0.100 | 0.011 | 1.099 | 0.701 | 3.620 | 17.270 | 0.60 |
| kalman | 0.200 | 0.015 | 0.680 | 0.322 | 3.380 | 17.270 | 1.20 |
| deadzone | 0.472 | 0.040 | 0.357 | 0.228 | 6.290 | 19.718 | 2.83 |
| l1 | 0.163 | 0.013 | 0.381 | 0.144 | 4.188 | 19.092 | 0.98 |

#### smoothing, 4:3, preset=normal  (n=6 runs each)

| method | cut_frames_pct | cut_mean_pct | jitter_pct | accel_rms | center_x_err_pct | center_x_err_p95 | worst cut_frames |
|---|---|---|---|---|---|---|---|
| raw | 2.988 | 0.683 | 0.802 | 1.605 | 5.850 | 18.812 | 9.38 |
| ema | 3.037 | 0.664 | 0.421 | 0.490 | 6.360 | 20.218 | 9.25 |
| one_euro | 2.935 | 0.669 | 0.634 | 1.099 | 6.095 | 19.417 | 9.25 |
| kalman | 3.023 | 0.685 | 0.360 | 0.318 | 6.095 | 19.542 | 9.38 |
| deadzone | 4.010 | 0.701 | 0.166 | 0.203 | 6.567 | 20.282 | 9.62 |
| l1 | 2.953 | 0.671 | 0.136 | 0.098 | 6.433 | 20.477 | 9.25 |

#### presets, 9:16, smoothing=l1  (n=6 runs each)

| preset | cut_frames_pct | cut_mean_pct | jitter_pct | accel_rms | center_x_err_pct | center_x_err_p95 | worst cut_frames |
|---|---|---|---|---|---|---|---|
| calm | 0.163 | 0.013 | 0.335 | 0.117 | 4.480 | 19.883 | 0.98 |
| normal | 0.163 | 0.013 | 0.381 | 0.144 | 4.188 | 19.092 | 0.98 |
| dynamic | 0.163 | 0.013 | 0.421 | 0.173 | 3.943 | 18.043 | 0.98 |

| preset | punches/run | zoom range (crop h / max) | zoom_jitter |
|---|---|---|---|
| calm | 0.0 | 0.5-0.651, 0.559-0.712, 0.904-1.0 … | 0.107 |
| normal | 17.7 | 0.5-0.605, 0.501-0.67, 0.808-1.0 … | 0.365 |
| dynamic | 35.7 | 0.5-0.578, 0.5-0.642, 0.741-1.0 … | 0.736 |
