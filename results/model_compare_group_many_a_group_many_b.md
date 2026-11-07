# 폰용 작은 모델 비교 (기준: yolo11s-pose @640)

속도 (이 서버 CPU, 순수 추론 ms/프레임): s640 64ms, n640 32ms, n480 21ms

| video | config | target_recall | extra_boxes | box_iou | id_consistency | id_switches | identities | same_targets | cam_offset_mean | cam_offset_p95 | zoom_diff_mean | cut_frames | jitter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| group_many_a | n640 | 98.9 | 5.2 | 0.932 | 96.6 | 7 | 17 (ref 17) | False | 20.95 | 65.98 | 6.18 | 69.76 (ref 28.92) | 0.613 (ref 0.456) |
| group_many_a | n480 | 98.4 | 1.6 | 0.911 | 79.1 | 9 | 16 (ref 17) | True | 17.33 | 60.8 | 1.81 | 67.06 (ref 28.92) | 0.538 (ref 0.456) |
| group_many_b | n640 | 98.6 | 1.7 | 0.947 | 93.8 | 17 | 13 (ref 12) | True | 0.46 | 2.59 | 1.31 | 0.0 (ref 0.0) | 0.072 (ref 0.054) |
| group_many_b | n480 | 97.6 | 0.3 | 0.933 | 93.7 | 10 | 11 (ref 12) | True | 0.63 | 4.14 | 1.25 | 0.0 (ref 0.0) | 0.071 (ref 0.054) |
