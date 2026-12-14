"""Run the upstream GenEval evaluator with its device set to CPU."""

import argparse
from functools import partial
from pathlib import Path
import sys


ASSETS = Path(__file__).resolve().parent
REPO = ASSETS.parents[2]
EVALUATOR = REPO / "data/benchmarks/geneval/evaluation/evaluate_images.py"
DETECTOR = "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco"
CUDA_GUARD = 'DEVICE = "cuda" if torch.cuda.is_available() else "cpu"\nassert DEVICE == "cuda"'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="official GenEval image directory")
    parser.add_argument("--outfile", type=Path, required=True)
    args = parser.parse_args()

    source = EVALUATOR.read_text(encoding="utf-8")
    if source.count(CUDA_GUARD) != 1:
        parser.error("upstream GenEval device guard has changed")
    for asset in (ASSETS / f"{DETECTOR}.pth", ASSETS / "clip/ViT-L-14.pt"):
        if not asset.is_file() or not asset.stat().st_size:
            parser.error(f"missing official weight {asset}")

    try:
        import torch
        import mmdet
        import open_clip
        from clip_benchmark.metrics import zeroshot_classification
    except ImportError as exc:
        parser.error(f"GenEval dependencies are incomplete ({exc})")

    if torch.version.cuda is not None:
        parser.error("install the CPU PyTorch wheel in the GenEval environment")
    config = Path(mmdet.__file__).parent / ".mim/configs/mask2former" / f"{DETECTOR}.py"
    if not config.is_file():
        parser.error(f"missing official MMDetection config {config}")

    open_clip.create_model_and_transforms = partial(open_clip.create_model_and_transforms,
                                                    cache_dir=str(ASSETS / "clip"))
    zeroshot_classification.zero_shot_classifier = partial(zeroshot_classification.zero_shot_classifier, amp=False)
    zeroshot_classification.run_classification = partial(zeroshot_classification.run_classification, amp=False)
    namespace = {"__name__": "__main__", "__file__": str(EVALUATOR)}
    sys.argv = [str(EVALUATOR), str(args.images), "--outfile", str(args.outfile),
                "--model-path", str(ASSETS), "--model-config", str(config)]
    adapted = source.replace(CUDA_GUARD, 'DEVICE = "cpu"', 1)
    exec(compile(adapted, str(EVALUATOR), "exec"), namespace)


if __name__ == "__main__":
    main()
