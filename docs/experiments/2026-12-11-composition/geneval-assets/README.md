# Official GenEval on CPU

The scorer comes from the local upstream GenEval checkout at `af4902f24d3ca90ebbb446dd9891a59e0f82725f`. `run_cpu.py` selects CPU and keeps the OpenAI CLIP cache in this directory. It uses the upstream evaluator's scoring rules and the original Mask2Former and OpenAI CLIP models. The separate Python 3.10 environment is `.venv-composition-geneval` at the repository root.

The CPU environment uses PyTorch 2.1.2, torchvision 0.16.2, MMCV 1.7.2 with CPU operators, MMDetection 2.28.2, OpenCLIP 2.20.0, and CLIP Benchmark 1.4.0. Both checkpoints were verified using SHA-256. The Mask2Former digest is `743b7d99015f1224c6d57fd4b14d04b15cc8ec72ae7ee7831e7c71d8873b7a54`. The one-image smoke test exercised detection, and the seven-image color smoke test exercised CLIP image crops and color classification. The smoke inputs came from local generated images, with synthetic GenEval-format metadata used to exercise scoring.

## Complete setup

Run from the repository root. The output directory must be directly below `outputs/` so the wrapper can locate the pinned upstream GenEval checkout. The two checkpoints are the ones named by upstream GenEval and OpenCLIP.

```bash
assets="$PWD/outputs/composition_replay/geneval-assets"
py="$PWD/.venv-composition-geneval/bin/python"
mkdir -p "$assets"
cp docs/experiments/2026-12-11-composition/geneval-assets/run_cpu.py "$assets/"
git clone https://github.com/djghosh13/geneval.git data/benchmarks/geneval
git -C data/benchmarks/geneval checkout af4902f24d3ca90ebbb446dd9891a59e0f82725f
uv venv --python 3.10 .venv-composition-geneval
export UV_CACHE_DIR="$assets/uv-cache"

UV_HTTP_TIMEOUT=120 uv pip install --python "$py" --no-deps \
  --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.1.2+cpu' 'torchvision==0.16.2+cpu'

sed -E '/^(torch|torchvision)==/d' requirements.eval.lock.txt > "$assets/requirements-cpu.txt"
uv pip install --python "$py" --no-deps -r "$assets/requirements-cpu.txt"
uv pip install --python "$py" --no-deps 'mmdet==2.28.2' 'setuptools<82' wheel ninja
uv pip install --python "$py" yapf addict opencv-python-headless

CUDA_VISIBLE_DEVICES="" FORCE_CUDA=0 MMCV_WITH_OPS=1 MAX_JOBS=4 \
  TMPDIR="$assets" uv pip install --python "$py" --no-build-isolation --no-deps \
  --no-binary mmcv-full "mmcv-full==1.7.2"

mask2former=mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco
mkdir -p "$assets/clip"
curl -fL --retry 2 \
  "https://download.openmmlab.com/mmdetection/v2.0/mask2former/$mask2former/${mask2former}_20220504_001756-743b7d99.pth" \
  -o "$assets/$mask2former.pth.part"
mv "$assets/$mask2former.pth.part" "$assets/$mask2former.pth"
curl -fL --retry 2 \
  'https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt' \
  -o "$assets/clip/ViT-L-14.pt.part"
echo "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836  $assets/clip/ViT-L-14.pt.part" | sha256sum -c -
mv "$assets/clip/ViT-L-14.pt.part" "$assets/clip/ViT-L-14.pt"

CUDA_VISIBLE_DEVICES="" "$py" -B -c \
  'import torch, mmcv, mmdet, open_clip; from mmcv import _ext; assert torch.version.cuda is None; print(torch.__version__, mmcv.__version__, mmdet.__version__)'
```

The installation uses the EC-FLUX evaluator's PyTorch, MMCV, and MMDetection versions with CPU wheels and CPU-compiled MMCV operators. The upstream GenEval environment used PyTorch 1.12.1 with CUDA. CLIP Benchmark 1.4.0 declares `torch<2`, while EC-FLUX's evaluator and this setup use PyTorch 2.1.2.

## Score saved images

Use the official `prompts/evaluation_metadata.jsonl` and the standard GenEval layout, for example `00000/metadata.jsonl` and `00000/samples/0000.png`. Run from the same workspace with the `assets` and `py` variables above.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MPLCONFIGDIR="$assets/matplotlib" \
  "$py" -B "$assets/run_cpu.py" /path/to/geneval-images \
  --outfile "$assets/results.jsonl"
"$py" -B data/benchmarks/geneval/evaluation/summary_scores.py "$assets/results.jsonl"
```
