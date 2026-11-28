"""Optional numerical parity checks against separately obtained, hash-pinned author files."""
import argparse
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from decode import diffuse, generate, mask_visual, rank

PINS = {
    "run_amber_lladav.py": "cc25654efd0305b9aa72405350947ccdeae015704a320de2c09abedb67e90db7",
    "vcd_add_noise.py": "8567bf7f7878e5ff533ef28f192a314e6c9d3579d2987505de4f6c1dcb7a32f7",
    "vcd_sample.py": "bc73c6b4084a777b7407c53ae0356d0657c3d3077663f4037f13a65c9f5e51e8",
}


def check(directory):
    trees = {}
    for name, sha in PINS.items():
        data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Unexpected author file: {name}")
        trees[name] = ast.parse(data)
    env = {"torch":torch, "np":np, "F":F}
    for filename, func in (("run_amber_lladav.py","generate_with_embeds_visual_ablation"),
                           ("vcd_add_noise.py","add_diffusion_noise")):
        node, = [n for n in trees[filename].body if isinstance(n, ast.FunctionDef) and n.name == func]
        exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), env)

    torch.manual_seed(13)
    tiles = torch.randn(3, 3, 12, 12)
    torch.manual_seed(42)
    expected = env["add_diffusion_noise"](tiles, 500)
    torch.testing.assert_close(diffuse(tiles, 42), expected, rtol=0, atol=0)

    normal, reference = torch.randn(19, 256), torch.randn(19, 256)
    env.update(next_token_logits=normal, next_token_logits_cd=reference, cd_beta=0.1, cd_alpha=1.)
    for target in ("cutoff", "diffs", "cd_logits"):
        node, = [n for n in ast.walk(trees["vcd_sample.py"]) if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == target for t in n.targets)
                 and (target != "cd_logits" or (isinstance(n.value, ast.Call) and
                      isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "masked_fill"))]
        exec(compile(ast.Module(body=[node], type_ignores=[]), "vcd_sample.py", "exec"), env)
    conf, ids = env["cd_logits"].double().softmax(-1).max(-1)
    actual_ids, actual_conf = rank("vcd", normal, reference)
    assert torch.equal(actual_ids, ids) and torch.equal(actual_conf, conf)

    # Observe every clean and ablated input to the author's complete loop. The toy
    # denoiser depends on response state, so a change in commit order is observable.
    mask, length, block = 9, 8, 4
    embeddings = torch.eye(10)
    prefix = embeddings[torch.tensor([[1, 2, 3]])]
    visual = torch.tensor([False, True, False])
    ablated = mask_visual(prefix, visual, embeddings[mask])
    weight = torch.randn(10, 9)
    offsets = torch.randn(11, 9)
    ref_steps, port_steps = [], []

    def logits(x):
        return offsets + (x @ weight).sum(1, keepdim=True)

    class Model:
        def __call__(self, *, inputs_embeds):
            ref_steps.append(inputs_embeds.clone())
            return (logits(inputs_embeds),)

        def embed_tokens(self, x):
            return embeddings[x]

    wrapper = SimpleNamespace(model=Model(), lm_head=lambda x:x, add_gumbel_noise=lambda x, temperature:x,
                              get_num_transfer_tokens=lambda masked, n:torch.ones(1, n, dtype=torch.long))
    ref_ids = env["generate_with_embeds_visual_ablation"](wrapper, prefix, visual.nonzero().flatten(),
                    steps=length, gen_length=length, block_length=block, temperature=0, mask_id=mask)

    def forward(p, x, active):
        both = torch.cat((p, embeddings[x]), 1)
        port_steps.append(both)
        return logits(both)[0, p.shape[1]+active]
    ids, _ = generate(forward, prefix, ablated, method="vigor", mask_id=mask,
                      length=length, block=block, steps=length)
    assert torch.equal(ids, ref_ids[0]) and len(ref_steps) == len(port_steps) == 2*length
    assert all(torch.equal(x,y) for x,y in zip(ref_steps, port_steps))
    print("PASS VCD normalized-pixel noise, filtered token IDs and FP64 confidence;"
          " VIGOR all clean/ablated states and full canvas vs pinned author functions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
