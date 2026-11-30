"""Export SuperPoint (open-source version) to ONNX for the C++ odometry.

SuperPoint: DeTone et al., CVPR Workshops 2018. This is the MIT-licensed
re-implementation and retraining by Remi Pautrat and Paul-Edouard Sarlin
(https://github.com/rpautrat/SuperPoint: superpoint_pytorch.py and
weights/superpoint_v6_from_tf.pth), pinned in Dockerfile.export. It is not
MagicLeap's original model, whose weights are for non-commercial use only.

The ONNX model holds the network; the sparse part of SuperPoint.forward
(NMS radius 4, borders of 4 px removed, threshold 0.005, top-k, bilinear
descriptor sampling) is done in C++ (src/deep_features.h).

ONNX model (H, W dynamic, any size; the score map covers 8 * floor(H/8) x
8 * floor(W/8), as in the original):
  input  "image":       1 x 1 x H x W, float32, grayscale, values 0-1
  output "scores":      1 x 1 x 8h x 8w, keypoint scores (softmax, 8x8 unshuffled)
  output "descriptors": 1 x 256 x h x w, L2-normalized dense descriptors

Usage (inside the export container, see export_models.sh):
  python export_superpoint.py [--reference IMAGE --top-k N]
With --reference, the original SuperPoint output (max_num_keypoints = N) for
IMAGE is written to superpoint_open.reference.txt (x y score descriptor...).
"""

import argparse
import sys

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

sys.path.insert(0, "/opt/superpoint")
from superpoint_pytorch import SuperPoint  # noqa: E402

WEIGHTS = "/opt/superpoint/weights/superpoint_v6_from_tf.pth"
NAME = "superpoint_open"


def load(**conf):
    model = SuperPoint(**conf).eval()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    return model


class SuperPointDense(torch.nn.Module):
    """SuperPoint.forward up to the dense score and descriptor maps."""

    def __init__(self, sp: SuperPoint):
        super().__init__()
        self.sp = sp

    def forward(self, image):
        features = self.sp.backbone(image)
        descriptors = F.normalize(self.sp.descriptor(features), p=2, dim=1)
        scores = F.softmax(self.sp.detector(features), 1)[:, :-1]
        # The original permute/reshape of the 8x8 cells == pixel_shuffle.
        return F.pixel_shuffle(scores, self.sp.stride), descriptors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", help="image for the C++ reference output")
    parser.add_argument("--top-k", type=int, default=2000)
    args = parser.parse_args()

    original = load(max_num_keypoints=args.top_k)
    dense = SuperPointDense(original).eval()
    path = f"{NAME}.onnx"
    with torch.no_grad():
        torch.onnx.export(dense, (torch.rand(1, 1, 480, 640),), path, opset_version=17,
                          input_names=["image"], output_names=["scores", "descriptors"],
                          dynamic_axes={"image": {2: "H", 3: "W"}, "scores": {2: "Hs", 3: "Ws"},
                                        "descriptors": {2: "h", 3: "w"}})
    print(f"Wrote {path}")

    # ONNX Runtime vs the original scores (before NMS) and dense descriptors,
    # at two sizes (one not a multiple of 8).
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for h, w in [(480, 752), (357, 501)]:
        image = torch.rand(1, 1, h, w)
        with torch.no_grad():
            features = original.backbone(image)
            desc_ref = F.normalize(original.descriptor(features), p=2, dim=1)
            s = F.softmax(original.detector(features), 1)[:, :-1]
            b, _, hc, wc = s.shape
            s = s.permute(0, 2, 3, 1).reshape(b, hc, wc, 8, 8)
            scores_ref = s.permute(0, 1, 3, 2, 4).reshape(b, 1, hc * 8, wc * 8)
        scores, desc = session.run(None, {"image": image.numpy()})
        err_s = float(np.abs(scores - scores_ref.numpy()).max())
        err_d = float(np.abs(desc - desc_ref.numpy()).max())
        print(f"{h}x{w}: max |onnx - original| scores {err_s:.2e}, descriptors {err_d:.2e}")
        assert max(err_s, err_d) < 1e-4

    if args.reference:
        gray = cv2.imread(args.reference, cv2.IMREAD_GRAYSCALE)
        image = torch.from_numpy(gray).float()[None, None] / 255.0
        with torch.no_grad():
            result = original({"image": image})
        ref_path = f"{NAME}.reference.txt"
        with open(ref_path, "w") as f:
            for k, s, d in zip(result["keypoints"][0].numpy(), result["keypoint_scores"][0].numpy(),
                               result["descriptors"][0].numpy()):
                f.write(" ".join(f"{v:.6f}" for v in [*k, s, *d]) + "\n")
        print(f"Reference: {len(result['keypoints'][0])} keypoints -> {ref_path}")


if __name__ == "__main__":
    main()
