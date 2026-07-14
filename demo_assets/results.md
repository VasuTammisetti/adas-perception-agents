# Fast path latency (RTX 2070 laptop, 900x1600 nuScenes frames, imgsz=640)

| variant                |  mean ms |  p50 ms |    fps | dets/frame |
|------------------------|----------|---------|--------|------------|
| onnx-fp32 @ cpu        |     55.6 |    56.5 |   18.0 |        5.1 |
| onnx-int8 @ cpu        |     68.4 |    68.4 |   14.6 |        4.8 |
