# LaViDa-LLaDA: VCD and VIGOR

Inference adapters for image-conditioned masked diffusion, not paper benchmark
reproductions. The project-authored ports share the clean LaViDa inputs, native
vocabulary, transfer schedule and deterministic position selection; the
references and ranking algorithms are intentionally different.

| | Reference (computed once per input) | Candidate token | Commitment score |
|---|---|---|---|
| VCD | SigLIP encodes noisy **normalized image tiles** with the same any-resolution layout | argmax of `(1+a)*clean - a*noisy` logits over tokens satisfying `p_clean >= beta * max(p_clean)` | candidate probability after filtering and renormalization |
| VIGOR | Substitute LaViDa's MASK embedding at all expanded visual positions; no attention bias or noisy pixels | unchanged clean top-1 | `(p-q) + log(max(p,1e-8)) - log(max(q,1e-8))`, both probabilities for that **same** token |

Both forwards see the same current response before committing. VCD uses
alpha=1, beta=0.1, noise step 500 and a CPU generator seeded per sample;
VIGOR probes at **every** step. Method sources:

- [VCD](https://github.com/DAMO-NLP-SG/VCD/tree/d6568ff81b8fd306a49e630df44f2db5c2300191)
  (Apache-2.0): `vcd_utils/vcd_add_noise.py`, `vcd_utils/vcd_sample.py`.
  Applying the **post-filter** probability to diffusion position ordering is
  our previously documented port choice, not an autoregressive operation.
- [VIGOR](https://github.com/THU-BPM/Vigor/blob/f907674eec79bb2e30597b22564ba4f644e6256e/scripts/run_amber_lladav.py):
  LLaDA-V embedding-based reference (not the Lumina discrete-token bridge).
  No license file was identified in this pinned revision. Its source is
  neither copied into this directory nor required to run either port.

## Frozen comparison

`profile.json` is the POPE-COCO L256/S256/B128 profile, not LaViDa's official
short-answer POPE preset. The prompt is the LaViDa `llada` template with one
image, the MMaDA think instruction, then the question, no extra answer suffix.
Temperature 0, no CFG, no cache, two blocks, one position planned each step.
There is **no** CD-APC W16/K4 scheduler. The full canvas is kept, without
early stopping. Decoded text ends at the first EOS or conversation EOT.
When the schedule runs all 256 steps, the two-branch methods use 512
denoiser forwards; this is a schedule match, not a compute match.

The runner accepts a JSON list like `smoke.json`. It does **not** select rows,
add options, strip answer instructions or score the answers. Supply the frozen
question text (including already-rendered options where applicable), the
original image bytes and the correct run seed. Images are relative to
`--images`; IDs must be unique. Optional prompt/image hash fields fail closed
on mismatch. This runner requires exactly one image per row: text-only
HallusionBench rows should use the shared Native control, not a dummy image.

## Reproduce

Use the repository's `cdapc/source` runtime (Python 3.12, PyTorch 2.8 CUDA,
Transformers 4.50.3, `cdapc/source/requirements-inference.txt`). The loader
imports from that source tree without modifying it. `assets.json` pins the
LaViDa and SigLIP checkpoints including tokenizer/config/weight hashes and
the patched LaViDa code. Use the pinned LaViDa checkout with the two patches
in `cdapc/source/patches/` applied; use the HF files from the two `repo` and
`revision` entries. On launch the runner verifies assets locally; it does
not fetch weights, data or author code.

From the repository root, using an idle GPU:

```bash
python -m unittest discover -v -s baselines/lavida -p 'test_*.py'
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 \
  python baselines/lavida/run.py \
    --upstream "$LAVIDA_SOURCE" --checkpoint "$LAVIDA_CHECKPOINT" \
    --vision "$SIGLIP_CHECKPOINT" --images "$POPE_DATA_ROOT" \
    --manifest baselines/lavida/smoke.json --output "$RUN_DIR" \
    --methods native-control vcd-control vcd vigor
```

The two fixture IDs are the first COCO shard-0 input and the first subsequent
input with a different image. Expected hashes are from the separately
generated L256 Native predictions. `native-control` replays the shared loop
without a second branch; `vcd-control` uses a real noisy reference but sets
**both** alpha and beta to zero. Each must reproduce all 256 archived tokens
for **both** images, including positions after the first EOT. For normal
evaluation omit `--methods` to run just VCD and VIGOR; use a separate output
directory for each manifest/profile. Re-running an identical invocation
resumes via atomic per-sample files; a lock prevents duplicate writers.

Results include raw token IDs, full per-step commit traces (position, token,
original top-1 and ranking score), prompt/image hashes, finish status and
measured forward counts. `decode_seconds` excludes vision preparation, model
loading and disk I/O. These are smoke/engineering checks, not accuracy or
throughput estimates for an entire benchmark.

The eight real-model artifacts (four methods/controls on two images) and
their run manifest are under `acceptance/`. Verify them offline with
`python baselines/lavida/verify_smoke.py baselines/lavida/acceptance`.
Both controls matched the archived Native token buffers; each VCD output
committed three non-clean-top-1 tokens and VIGOR changed the commitment
order on both images without changing candidate identity at any step.

For optional upstream parity checks, obtain the three files named above from
their linked pins into a local directory (basenames only) and run
`python baselines/lavida/check_upstream.py "$REFERENCE_DIR"`. It verifies their
SHA-256 first. It compares exact VCD noise, token and confidence tensors,
and all normal/ablated input states and final IDs of the VIGOR author loop
on a deterministic toy model. The normal runner does not execute these files.

## Queue the three POPE datasets

`pope_queue.py` runs **one model** on COCO (5127 unique inputs), A-OKVQA
(5145), then GQA (5171). Each dataset runs VCD then VIGOR across three
fixed shards, then local scoring on the original 9000 rows. Provide the
completed **LaViDa L256/I256** workspace with its frozen manifests, data,
assets, Native/CD-APC predictions and rule reports, not the 128-token
workspace. The controller reuses their original prompt hashes and seeds
(20261105 for COCO; 42 for A-OKVQA and GQA). It credits the two accepted
COCO outputs for each new method instead of regenerating them.

```bash
python -u baselines/lavida/pope_queue.py \
  --base "$COMPLETED_LAVIDA_L256_WORKSPACE" --output "$QUEUE_DIR"
```

Use three idle GPUs (0, 1, 2). `plan.json`, `status.json`, `logs/`, `runs/`
and `reports/` under the queue directory support inspection and resumption.
The repository and base workspace must stay available at the original paths.
There is no paid judge stage. Local reports distinguish the POPE rule
(last `</think>` or full response) from trailing boxed Yes/No extraction,
and report paired image bootstrap intervals vs Native. Existing Native
and CD-APC generations are read-only; the controller never relaunches them.
