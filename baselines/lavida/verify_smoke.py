"""Offline verification of the two-image LaViDa acceptance artifacts, no GPU."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ("native-control", "vcd-control", "vcd", "vigor")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ids_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def verify(root):
    manifest = read(root / "manifest.json")
    assert manifest["inputs_sha256"] == sha(HERE / "smoke.json")
    assert manifest["profile"] == read(HERE / "profile.json")
    assert manifest["methods"] == list(METHODS)
    for name in ("decode.py", "run.py", "assets.json"):
        assert manifest["source"][name] == sha(HERE / name)
    expected_rows = read(HERE / "smoke.json")
    assert len(expected_rows) == 2
    for method in METHODS:
        assert len(list((root / method).glob("*.json"))) == len(expected_rows)
    for row in expected_rows:
        sid = row["sample_id"]
        filename = hashlib.sha256(sid.encode()).hexdigest() + ".json"
        results = {m:read(root / m / filename) for m in METHODS}
        native = results["native-control"]
        for method, r in results.items():
            assert r["method"] == method and r["sample_id"] == sid and r["status"] == "success"
            assert r["image_sha256"] == row["image_sha256"] and r["prompt_sha256"] == row["prompt_sha256"]
            assert all(r[k] == native[k] for k in ("expanded_sha256", "visual_span", "seed", "fingerprint"))
            assert r["eos_ids"] == [126081, 126348] and len(r["raw_response_ids"]) == len(r["trace"]) == 256
            assert sorted(t["position"] for t in r["trace"]) == list(range(256))
            assert all(t["token"] == r["raw_response_ids"][t["position"]] and t["position"]//128 == i//128
                       for i, t in enumerate(r["trace"]))
            cost = r["cost"]
            assert cost["model_forward_calls"] == cost["full_sequence_branch_evaluations"] == (256 if method == "native-control" else 512)
            if method.endswith("-control"):
                assert ids_hash(r["raw_response_ids"]) == row["native_ids_sha256"]
                assert r["trace"] == native["trace"]
            if method == "vigor":
                assert all(t["token"] == t["normal_top1"] for t in r["trace"])
        print(sid, "PASS", "VCD non-clean-top1 commits:",
              sum(t["token"] != t["normal_top1"] for t in results["vcd"]["trace"]),
              "VIGOR order differs from native:",
              [t["position"] for t in results["vigor"]["trace"]] != [t["position"] for t in native["trace"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root)
