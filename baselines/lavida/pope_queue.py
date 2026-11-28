"""Three POPE datasets, one model. Reuse the frozen LaViDa L256 comparison."""
import argparse
import fcntl
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

from run import HERE, atomic_json, digest, file_hash, read_json, safe_id
from verify_smoke import verify
from cdapc_lab.evaluation.normalize import normalize_output
from cdapc_lab.evaluation.scorers import load_pope_official_rule

TASKS = {"coco": ("pope_yesno", 5127), "aokvqa": ("pope_aokvqa", 5145), "gqa": ("pope_gqa", 5171)}
ARMS = ("vcd", "vigor")
SCORER_SHA = "f0371dcec5f1bdbde017d1a02f5a9a04c53cb561a2874f3fb8f0718ce3d87036"
BOX = re.compile(r"\\boxed\{\s*(yes|no)\s*\}\s*[.!]?\s*$", re.I)


def prepare(base, root):
    verify(HERE / "acceptance")
    lock = root / "plan.json"
    if lock.exists():
        plan = read_json(lock)
        if str(base) != plan["base"]:
            raise ValueError("Base comparison changed")
        for path, sha in plan["files"].items():
            if file_hash(path) != sha:
                raise ValueError(f"Queue dependency changed: {path}")
        return plan
    original = read_json(base / "reports/frozen.json")
    files = {str(base/name): sha for name, sha in original.items()}
    for path, sha in files.items():
        if file_hash(path) != sha:
            raise ValueError(f"Original workspace changed: {path}")
    for path in [*HERE.glob("*.py"), *HERE.glob("*.json"), *(HERE/"acceptance").rglob("*.json")]:
        files[str(path)] = file_hash(path)
    assert file_hash(base / "upstream/pope/evaluate.py") == SCORER_SHA
    pilots = {r["sample_id"]:r for r in read_json(HERE / "smoke.json")}
    counts = {}
    for t, (folder, total) in TASKS.items():
        data = base / "data" / folder
        rows = read_json(data / "rows.json")
        assert Counter(r["split"] for r in rows) == {"random":3000, "popular":3000, "adversarial":3000}
        assert len({r["image_sha256"] for r in rows}) == 500
        samples = {s["sample_id"]:s for s in read_json(data / "samples.json")}
        hashes = read_json(base / f"manifests/{t}-tokens.json")
        assert len(samples) == total and set(samples) == set(hashes) == {r["input_key"] for r in rows}
        image_hashes = {}
        for r in rows:
            s = samples[r["input_key"]]
            assert s["question"] == r["question"] and len(s["image_paths"]) == 1
            image = s["image_paths"][0]
            if image not in image_hashes:
                image_hashes[image] = file_hash(data/image)
            assert image_hashes[image] == r["image_sha256"]
        config = yaml.safe_load((base/f"configs/{t}-native-0.yaml").read_text())
        profile = read_json(HERE / "profile.json") | {"seed":config["run"]["seed"]}
        assert (config["native"]["steps"], config["native"]["block_length"], config["protocol"]["canvas_length"]) == (
            profile["steps"], profile["block"], profile["length"])
        assert profile["seed"] == (20261105 if t == "coco" else 42)
        pp = root / f"manifests/{t}-profile.json"
        atomic_json(pp, profile)
        files[str(pp)] = file_hash(pp)
        seen = set()
        for i in range(3):
            ids = read_json(base / f"manifests/{t}-{i}.json")
            items = []
            for sid in ids:
                assert sid not in seen
                seen.add(sid)
                s = samples[sid]
                image, = s["image_paths"]
                record = dict(sample_id=sid, image=image, image_sha256=image_hashes[image],
                              question=s["question"], prompt_sha256=hashes[sid])
                if t == "coco" and sid in pilots:
                    assert all(pilots[sid][k] == v for k,v in record.items())
                else:
                    items.append(record)
            mp = root / f"manifests/{t}-{i}.json"
            atomic_json(mp, items)
            files[str(mp)] = file_hash(mp)
        assert seen == set(samples)
        reports = [base/f"reports/{t}-{suffix}.json" for suffix in ("official","boxed")]
        for path in reports:
            files[str(path)] = file_hash(path)
        counts[t] = dict(unique_inputs=total, rows=len(rows), paired_pilot_credit=2 if t=="coco" else 0)
    plan = dict(model="lavida", order=list(TASKS), methods=list(ARMS), base=str(base), counts=counts, files=files)
    atomic_json(lock, plan)
    return plan


def paths(root, task, arm):
    yield from (root/f"runs/{task}/{arm}").glob(f"*/{arm}/*.json")
    if task == "coco":
        yield from (HERE/f"acceptance/{arm}").glob("*.json")


def score(base, root, t):
    from transformers import AutoTokenizer
    # Use precisely the paired scorer frozen by the existing comparison.
    sys.path.insert(0, str(base/"scripts"))
    from paired import metrics, bootstrap
    assert file_hash(base/"upstream/pope/evaluate.py") == SCORER_SHA
    rule = load_pope_official_rule(base/"upstream/pope/evaluate.py")
    tokenizer = AutoTokenizer.from_pretrained(base/"models/lavida", local_files_only=True)
    rows = read_json(base/"data"/TASKS[t][0]/"rows.json")
    hashes = read_json(base/f"manifests/{t}-tokens.json")
    preds, summary = {}, {}
    for arm in ("native","cdapc",*ARMS):
        existing = arm not in ARMS
        files = (base/f"runs/{t}/{arm}").glob("*/*/predictions/*.json") if existing else paths(root,t,arm)
        answers, boxes = {}, {}
        for f in files:
            r = read_json(f)
            sid = r["sample_id"]
            assert sid not in answers and f.stem == safe_id(sid)
            if existing:
                ids, v = r["prompt_ids"][0], r["visual_key_positions"]
                assert digest(ids[:v[0]] + [-200] + ids[v[-1]+1:]) == hashes[sid]
            else:
                assert r["method"] == arm and r["prompt_sha256"] == hashes[sid]
            assert r["status"] in ("success","budget_exhausted") and len(r["raw_response_ids"]) == 256
            text = normalize_output(r["raw_response_ids"],tokenizer,r["eos_ids"])["text"]
            assert existing or text == r["text"]
            ok = r["status"] == "success"
            answers[sid] = rule(text.rsplit("</think>",1)[-1].strip()) if ok else None
            m = BOX.search(text)
            boxes[sid] = m.group(1).lower() if ok and m else None
        assert set(answers) == set(hashes)
        preds[arm] = {"rule":answers,"boxed":boxes}
        summary[arm] = {k:metrics(rows,v) for k,v in preds[arm].items()}
        if existing:
            old = read_json(base/f"reports/{t}-official.json")[arm]["macro"]
            assert all(abs(summary[arm]["rule"]["mean"][m]-old[m]) < 1e-9 for m in ("accuracy","f1"))
    ci = {arm:{k:bootstrap(rows,v,preds["native"][k]) for k,v in preds[arm].items()} for arm in ARMS}
    atomic_json(root/f"reports/{t}-local.json",dict(rows=len(rows), metrics=summary,
                cdiff_ci95_vs_native=ci, note="Local rule and trailing-box scores, not DeepSeek.", per_input=preds))


def queue(base, root):
    plan = prepare(base, root)
    state = dict(pid=os.getpid(), completed=[], model="lavida")
    def save(**kwargs):
        state.update(**kwargs, at=datetime.now().astimezone().isoformat(timespec="seconds"))
        atomic_json(root/"status.json", state)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    children = []
    try:
        for t,(folder,n) in TASKS.items():
            for arm in ARMS:
                save(status="starting",dataset=t,stage=arm,workers=[],generated=sum(1 for _ in paths(root,t,arm)))
                for i in range(3):
                    dest = root/f"runs/{t}/{arm}/{i}"
                    mp = root/f"manifests/{t}-{i}.json"
                    pp = root/f"manifests/{t}-profile.json"
                    for p in (mp,pp,HERE/"run.py",HERE/"decode.py"):
                        assert file_hash(p)==plan["files"][str(p)]
                    cmd = [sys.executable,"-u",str(HERE/"run.py"),"--upstream",str(base/"upstream/lavida"),
                           "--checkpoint",str(base/"models/lavida"),"--vision",str(base/"models/siglip"),
                           "--images",str(base/"data"/folder),"--manifest",str(mp),"--profile",str(pp),
                           "--output",str(dest),"--methods",arm]
                    with (root/f"logs/{t}-{arm}-{i}.log").open("a") as log:
                        children.append(subprocess.Popen(cmd, env={**os.environ,"CUDA_VISIBLE_DEVICES":str(i),
                            "HF_HUB_OFFLINE":"1","OMP_NUM_THREADS":"8","MKL_NUM_THREADS":"8",
                            "OPENBLAS_NUM_THREADS":"1","PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True"},
                            stdout=log,stderr=subprocess.STDOUT))
                while True:
                    codes = [c.poll() for c in children]
                    if any(code not in (None,0) for code in codes):
                        raise RuntimeError(f"{t}/{arm} shard failed: {codes}")
                    save(status="running", workers=[c.pid for c in children],
                         generated=sum(1 for _ in paths(root,t,arm)), expected=n)
                    if None not in codes:
                        break
                    time.sleep(10)
                children.clear()
                assert state["generated"] == n
            save(stage="local_scoring", workers=[])
            score(base, root, t)
            state["completed"].append(t)
        save(status="complete", stage="local_scores_complete")
    except BaseException as exc:
        save(status="needs_attention", error=repr(exc))
        raise
    finally:
        for c in children:
            if c.poll() is None:
                c.terminate()
        for c in children:
            c.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Completed L256/I256 LaViDa POPE workspace")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    (root/"logs").mkdir(parents=True,exist_ok=True)
    with (root/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue(args.base.resolve(),root)
