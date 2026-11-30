# NAVSIM data verification

Run: 2026-11-29 23:05, data root `/home/asif-lamar-1/data/navsim`, sample seed 0.
Result: **17 of 17 checks passed.**

| Split | Logs (.pkl) | Sensor log folders | Camera images | LiDAR files |
|---|---|---|---|---|
| trainval | 1,310 | 1,192 | 1,219,960 | 152,495 |
| test | 147 | 147 | 600,976 | 75,122 |

trainval sensor folders cover only the logs that navtrain uses, so they are fewer than the trainval .pkl logs.

| Check | Result | Detail |
|---|---|---|
| maps: version file + 4 cities | pass | sg-one-north, us-ma-boston, us-nv-las-vegas-strip, us-pa-pittsburgh-hazelwood |
| logs: trainval .pkl files present | pass | 1310 files |
| logs: test .pkl files present | pass | 147 files |
| trainval: every log has 8 cameras + LiDAR | pass | 1192 logs |
| trainval: no empty sensor folders | pass | 1,219,960 images, 152,495 LiDAR files |
| trainval: camera frame counts agree within each log | pass | 0 logs differ |
| trainval: sampled images decode | pass | 300 checked |
| trainval: sampled LiDAR files readable | pass | 300 checked |
| test: every log has 8 cameras + LiDAR | pass | 147 logs |
| test: no empty sensor folders | pass | 600,976 images, 75,122 LiDAR files |
| test: camera frame counts agree within each log | pass | 0 logs differ |
| test: sampled images decode | pass | 147 checked |
| test: sampled LiDAR files readable | pass | 147 checked |
| metric cache: navtest scenes | pass | 12,146 (expected 12,146) |
| training cache: navtrain samples | pass | 103,288 (expected 103,288) |
| training cache: feature + target in every sample | pass | 0 incomplete |
| training cache: sampled .gz files decompress | pass | 200 checked |
