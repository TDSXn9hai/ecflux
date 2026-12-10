# Base64 shard format

Large artifacts in this repository use `ecflux-base64-shards-v1` so every
individual upload remains a regular Git blob below the Hub's 10 MB threshold.

Each artifact has a directory named `<path>.shards/` containing:

- `manifest.json`: source size and SHA256, chunk size, and ordered part metadata.
- `part-NNNN.b64.txt`: one Base64-encoded raw chunk per file, with no line wrapping.

The default raw chunk size is 7,499,000 bytes, producing 9,998,668-byte encoded
parts. Merge and verify one artifact with:

```bash
python _shards/merge_shards.py \
  --manifest stage5_main_long/model.safetensors.shards/manifest.json \
  --output stage5_main_long/model.safetensors
```

The merge tool verifies each shard's encoded size and SHA256, its decoded size and
SHA256, the final merged size, and the final merged SHA256. It writes to a
`.partial` file and only renames it after all checks pass.

Current sharded artifacts:

| Artifact | Parts | Merged bytes | SHA256 |
|---|---:|---:|---|
| `stage5_main_long/model.safetensors` | 772 | 5,782,715,512 | `a6e1d9557f682e7fa0a2378035ec352be2c4374689c8c6f66fa8a29b5aff93a9` |
| `stage5_main_pruned/model.safetensors` | 772 | 5,782,715,512 | `88884763b49527e80895da5232e16d52ae27738bbde3635de5dde8b5336653db` |
| `stage5_main_long/projectors.pt` | 21 | 150,997,308 | `15d38ea7f56e840e12c6dde7c4246f8b963b18e83f4ef53b8822246f30b0bc75` |

## Tools in this directory

The Hub copy lives in `_shards/` of <https://huggingface.co/TDSXn9hai/ecflux>
(`make_shards.py`, `merge_shards.py`); the GitHub copy also has the upload and
download helpers. Stage 2 v2 checkpoints in
<https://huggingface.co/TDSXn9hai/exflux> are plain LFS files and need none of this.

```bash
# Download all shards of the three artifacts above (curl, resumable, hash-checked).
# --proxy defaults to $https_proxy; add --edge a0.awsstatic.com if the proxy resets the default CDN edge.
python tools/hf_shards/download_shards.py --repo-id TDSXn9hai/ecflux --output-root hf_ecflux
python tools/hf_shards/merge_shards.py \
  --manifest hf_ecflux/stage5_main_long/model.safetensors.shards/manifest.json \
  --output hf_ecflux/stage5_main_long/model.safetensors

# Make and upload shards for a new artifact (HF_TOKEN required; uploads are serial).
python tools/hf_shards/make_shards.py --source outputs/<dir>/model.safetensors \
  --remote-path <dir>/model.safetensors --output-root /tmp/hf_stage
python tools/hf_shards/upload_shards.py --repo-id TDSXn9hai/ecflux \
  --shard-root /tmp/hf_stage --state-file /tmp/hf_stage/upload_state.json
```

The non-shard files of a checkpoint (`prune_spec.json`, `run_config.json`, ...) are
small and are uploaded directly with `huggingface_hub`.
## Restore the V4 and V4H4 confirmation checkpoints

Set `revision` to the Hub commit containing the three manifests. Download only
these artifacts and merge each one. The merge verifies the decoded bytes and
full SHA256 before publishing the output file.

```bash
revision=main  # Or pin the Hub revision containing the manifests.
root=hf_ecflux_confirmation
for artifact in \
  teacher_align_v4_step2000_seed274/model.safetensors \
  teacher_align_v4h4_step2000_seed275/model.safetensors \
  teacher_align_v4h4_step2000_seed275/projectors.pt; do
  python tools/hf_shards/download_shards.py --repo-id TDSXn9hai/ecflux \
    --revision "$revision" --output-root "$root" --artifact "$artifact"
  python tools/hf_shards/merge_shards.py \
    --manifest "$root/$artifact.shards/manifest.json" --output "$root/$artifact"
done
```

Download `prune_spec.json` and `config.yaml` from each checkpoint directory at
the same revision. The student weights require the FLUX.2 Klein 4B Base pipeline
components. The V4H4 projector is available for hidden-state distillation.
