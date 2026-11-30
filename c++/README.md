# Colmap-odometry: C++ version

## In a terminal:

```
xhost +local:docker
docker build -t cpp_poselib .

cd path/to/pycolmap-odometry/c++
./run_dockerfile.sh
```

## Inside the docker container, run the following commands to build and run the project:
```
cmake -S . -B build
cmake --build build -j
./build/matching assets/02_set_with_trajectory/images \
    calibration/camera_calibration.yaml \
    calibration/camera_rig.yaml --scale 0.5 --pnp poselib --features 2000
```

Additional options: `--no-gui --single-core`

Local features (`--detector`):
- **`orb`** (default): OpenCV ORB, binary descriptors, Hamming matching.
- **`sift`:** OpenCV SIFT, float descriptors, L2 matching; slower.
- **`aliked`:** ALIKED (aliked-n16), learned, 128-d descriptors.
- **`xfeat`:** XFeat, learned, 64-d descriptors.
- **`superpoint`:** SuperPoint, open-source version (MIT) by Pautrat and Sarlin, learned, 256-d descriptors. These are not MagicLeap's original weights, which are for non-commercial use only.

`--features N` sets the number of features per image for every detector.

Geometric verification of the matches used for triangulation:
- **Triangulation (always):** each point must reproject within 2 px in both views and lie in front of both cameras, within the depth range in stereo.
- **Essential matrix (`--geometric-check`, off by default):** before triangulation, OpenCV `findEssentialMat` with each camera's matrix and distortion (5-point RANSAC, 2 px), on the raw keypoints. Applied to cam0 ↔ cam1 in stereo, and to frames n−2 ↔ n−1 in mono. On EuRoC MH_01 it did not help (ORB odometry 3.04 m ATE RMSE against 2.74 m without it; SIFT 0.25 m against 0.22 m), because triangulation already rejects the matches that do not fit the calibrated geometry.

The pose itself comes from RANSAC PnP, and the mono initialization from a RANSAC essential matrix.

### Learned features (ALIKED, XFeat, SuperPoint)

They run in C++ with [ONNX Runtime](https://onnxruntime.ai/), on the GPU (CUDA) when available, otherwise on the CPU. `--feature-device cpu` forces the CPU.

- **Build:** CMake enables them when it finds the ONNX Runtime C++ headers and library; otherwise only ORB and SIFT are built.
- **Code:** the networks are ONNX models. The steps around them (NMS, top-k, sub-pixel refinement, descriptor sampling) are ported from each reference implementation in [src/deep_features.h](src/deep_features.h). On the same image they give the same keypoints and descriptors as the original PyTorch code (to about 1e-5).
- **Models:** exported once into [models/](models) with `models/export_models.sh` (needs Docker). It fetches the original code and weights at pinned commits and checks ONNX Runtime against PyTorch. `--models DIR` reads them from another folder.
  - ALIKED: `aliked-n16_dense.onnx` and `aliked-n16_desc.onnx`, from [LightGlue's ALIKED](https://github.com/cvg/LightGlue) and the [ALIKED](https://github.com/Shiaoming/ALIKED) weights.
  - XFeat: `xfeat.onnx`, from [accelerated_features](https://github.com/verlab/accelerated_features).
  - SuperPoint: `superpoint_open.onnx`, from [rpautrat/SuperPoint](https://github.com/rpautrat/SuperPoint).

Times per 752×480 image on an RTX 3050 Laptop GPU (4 GB):

| Detector | GPU | CPU |
|---|---|---|
| XFeat | 13 ms | 29 ms |
| SuperPoint | 35 ms | 196 ms |
| ALIKED | 46 ms | 510 ms |

ALIKED works at full resolution, so it needs the most GPU memory: about 2 GB at 960×600. In stereo, cam0 and cam1 share the models and take turns on the GPU.

Camera models in the calibration file (COLMAP names):
- `PINHOLE` with `params: [fx, fy, cx, cy]`;
- `OPENCV` with `params: [fx, fy, cx, cy, k1, k2, p1, p2]`. The radial-tangential distortion is used in triangulation, PnP and the essential matrix.

Inside `images` folder are expected to be found images in folers `cam0` and `cam1`. Also monocular is supported.
