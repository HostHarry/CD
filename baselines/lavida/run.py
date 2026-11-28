"""Evaluate single-image manifests using frozen LaViDa inputs and full-schedule decoding."""
import argparse
import copy
import fcntl
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from PIL import Image

from decode import diffuse, generate, mask_visual

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1] / "cdapc/source/src"
sys.path.insert(0, str(LAB))
from cdapc_lab.evaluation.normalize import normalize_output
from cdapc_lab.io.artifacts import atomic_json, digest, file_hash, read_json, safe_id, sample_seed, source_hash
from cdapc_lab.models.lavida import LaViDaAdapter
from cdapc_lab.models.mmada import OFFICIAL_THINKING_INSTRUCTION

METHODS = ("vcd", "vigor", "native-control", "vcd-control")


def verify_assets(args):
    lock = read_json(HERE / "assets.json")
    if source_hash(args.upstream, ["."]) != lock["source"]["source_hash"]:
        raise ValueError("LaViDa Python source differs from the patched snapshot")
    for folder, name in ((args.checkpoint, "lavida"), (args.vision, "siglip")):
        for filename, expected in lock["models"][name]["files"].items():
            if file_hash(folder / filename) != expected:
                raise ValueError(f"Asset mismatch: {name}/{filename}")


@torch.inference_mode()
def inputs(adapter, row, image_path, seed, noise_step, methods):
    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import process_images, tokenizer_image_token
    conv = copy.deepcopy(conv_templates["llada"])
    conv.tokenizer = adapter.tokenizer
    conv.append_message(conv.roles[0], "<image>\n" + OFFICIAL_THINKING_INSTRUCTION + "\n" + row["question"])
    conv.append_message(conv.roles[1], None)
    ids = tokenizer_image_token(conv.get_prompt(), adapter.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
    phash = digest(ids.tolist())
    if phash != row.get("prompt_sha256", phash) or (ids == IMAGE_TOKEN_INDEX).sum() != 1:
        raise ValueError("Wrong prompt or image count")
    ids = ids[None].to(adapter.device)
    with Image.open(image_path) as src:
        image = src.convert("RGB")
    tiles, = process_images([image], adapter.image_processor, adapter.model.config)

    def encode(pixels):
        values = adapter.model.prepare_inputs_labels_for_multimodal(
            ids, None, None, None, None, [pixels.to(adapter.device, adapter.dtype)],
            ["image"], image_sizes=[image.size], return_inputs=True)
        return values[4], values[6]

    clean, expanded = encode(tiles)
    visual = expanded[0] == IMAGE_TOKEN_INDEX
    if not visual.any() or clean.shape[:2] != expanded.shape or not torch.equal(
            expanded[0, ~visual], ids[ids != IMAGE_TOKEN_INDEX]):
        raise ValueError("Missing visual positions or truncated prompt")
    positions = visual.nonzero().flatten()
    if int(positions[-1] - positions[0] + 1) != positions.numel():
        raise ValueError("Unexpected discontiguous visual span")
    references = {"native-control": None}
    if set(methods) & {"vcd", "vcd-control"}:
        noisy, noisy_ids = encode(diffuse(tiles, seed, noise_step))
        if not torch.equal(noisy_ids, expanded):
            raise ValueError("Noise changed expanded layout")
        references.update(vcd=noisy, **{"vcd-control": noisy})
    if "vigor" in methods:
        mask = adapter.denoiser.transformer.wte(ids.new_tensor([adapter.mask_id]))
        references["vigor"] = mask_visual(clean, visual, mask)
    for ref in references.values():
        if ref is not None and (not torch.equal(clean[:, ~visual], ref[:, ~visual])
                                or torch.equal(clean[:, visual], ref[:, visual])):
            raise ValueError("Reference did not selectively perturb the visual span")
    stop = list(dict.fromkeys([adapter.tokenizer.eos_token_id, *conv.stop_token_ids]))
    return clean, references, stop, dict(prompt_sha256=phash, expanded_sha256=digest(expanded[0].tolist()),
        tile_shape=list(tiles.shape), visual_span=[int(positions[0]), int(positions[-1])+1], eos_ids=stop)


def classify_run(args, profile):
    files = [HERE/f for f in ("run.py", "decode.py", "assets.json")]
    files += [LAB/"cdapc_lab"/f for f in ("models/lavida.py", "models/base.py", "models/mmada.py",
                                           "evaluation/normalize.py", "io/artifacts.py")]
    return dict(profile=profile, source={f.name:file_hash(f) for f in files},
                inputs_sha256=file_hash(args.manifest), methods=args.methods,
                device=torch.cuda.get_device_name(), torch=str(torch.__version__))


@torch.inference_mode()
def run(args):
    profile = read_json(args.profile)
    rows = read_json(args.manifest)
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Manifest must contain unique sample IDs")
    verify_assets(args)
    manifest = classify_run(args, profile)
    mpath = args.output / "manifest.json"
    if mpath.exists() and read_json(mpath) != manifest:
        raise ValueError("Output directory belongs to a different run")
    atomic_json(mpath, manifest)
    model = {"checkpoint":str(args.checkpoint), "vision_checkpoint":str(args.vision),
             "upstream_root":str(args.upstream), "dtype":"bfloat16"}
    adapter = LaViDaAdapter(dict(model=model, runtime={"device":"cuda:0"}))
    for row in rows:
        sid = row["sample_id"]
        seed = sample_seed(profile["seed"], sid)
        path = args.images / row["image"]
        ihash = file_hash(path)
        if row.get("image_sha256", ihash) != ihash:
            raise ValueError(f"Image hash mismatch: {sid}")
        fingerprint = digest([manifest, row, ihash])
        todo = {}
        for method in args.methods:
            out = args.output / method / (safe_id(sid) + ".json")
            if out.exists():
                old = read_json(out)
                if old["fingerprint"] != fingerprint or old["method"] != method:
                    raise ValueError(f"Cannot reuse {out}")
            else:
                todo[method] = out
        if not todo:
            continue
        clean, refs, stop, meta = inputs(adapter, row, path, seed, profile["noise_step"], todo)

        def forward(prefix, x, active):
            both = torch.cat((prefix, adapter.denoiser.transformer.wte(x)), 1)
            logits = adapter.denoiser(None, input_embeddings=both, use_cache=False).logits
            return logits[0, prefix.shape[1]+active]

        for method, out in todo.items():
            null = method == "vcd-control"
            torch.cuda.synchronize()
            start = time.perf_counter()
            with adapter.count_forwards() as cost:
                tokens, trace = generate(forward, clean, refs[method], method="vcd" if null else method,
                    mask_id=adapter.mask_id, length=profile["length"], block=profile["block"], steps=profile["steps"],
                    alpha=0 if null else profile["alpha"], beta=0 if null else profile["beta"])
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            raw = tokens.tolist()
            if cost.model_forward_calls != len(trace)*(1 if method == "native-control" else 2):
                raise RuntimeError("Forward accounting mismatch")
            if method == "vigor" and any(t["normal_top1"] != t["token"] for t in trace):
                raise RuntimeError("VIGOR changed candidate identity")
            if method.endswith("-control") and digest(raw) != row.get("native_ids_sha256", digest(raw)):
                raise RuntimeError(f"Control differs from frozen Native tokens: {sid}")
            normalized = normalize_output(raw, adapter.tokenizer, stop)
            atomic_json(out, dict(**normalized, **meta, method=method, fingerprint=fingerprint,
                sample_id=sid, image_sha256=ihash, seed=seed, raw_response_ids=raw, trace=trace,
                decode_seconds=elapsed, cost=asdict(cost),
                status="budget_exhausted" if adapter.mask_id in raw else "success"))
            print(method, sid, len(trace), cost.model_forward_calls, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("upstream", "checkpoint", "vision", "images", "manifest", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=HERE / "profile.json")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=["vcd","vigor"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
