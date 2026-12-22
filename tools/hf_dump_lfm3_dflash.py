"""Reference taps and drafts of LFM3-1.7B's DFlash2 drafter.

    tools/.venv/bin/python -I tools/hf_dump_lfm3_dflash.py DFLASH_REPO \
        hostdata/LFM3-1.7B hostdata/LFM3-1.7B-DFlash2 hostdata/lfm3/dflash-ref.safetensors [half]

DFLASH_REPO is a checkout of the drafter's authors' code (github.com/z-lab/dflash,
1a3834c): its `DFlash2DraftModel` is the reference. The checkpoint's names are
mapped to it, and the q / k rows put from interleaved rotary pairs (the
checkpoint's `rope_is_neox_style: false`) into the halves order that code
rotates; with `half` they are taken as they are (to see that this is wrong:
the accepted lengths fall).

Both run in float32 (the target in BF16 arithmetic moves its hidden states
enough to change a drafted token here and there). Nothing is cached: every
draft sees the target's hidden states of the whole prefix.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from safetensors.numpy import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config

PROMPTS = {
    "math": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did she sell altogether in April and May?",
    "code": "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "story": "Write a short story about a lighthouse keeper who finds a letter.",
}
NEW = 48


def main() -> None:
    repo, target_dir, draft_dir, out = map(Path, sys.argv[1:5])
    halves = "half" in sys.argv[5:]
    sys.path.insert(0, str(repo))
    from dflash.model import DFlash2DraftModel

    torch.set_num_threads(8)
    tok = AutoTokenizer.from_pretrained(target_dir, trust_remote_code=True, local_files_only=True)
    target = AutoModelForCausalLM.from_pretrained(
        target_dir, dtype=torch.float32, trust_remote_code=True, local_files_only=True, attn_implementation="eager"
    ).eval()
    j = json.loads((draft_dir / "config.json").read_text())
    cfg = Qwen3Config(
        hidden_size=j["hidden_size"], num_hidden_layers=j["num_hidden_layers"], intermediate_size=j["intermediate_size"],
        num_attention_heads=j["num_attention_heads"], num_key_value_heads=j["num_key_value_heads"], head_dim=j["head_dim"],
        rms_norm_eps=j["norm_eps"], vocab_size=j["vocab_size"], max_position_embeddings=j["max_position_embeddings"],
        rope_parameters={"rope_type": "default", "rope_theta": j["rope_theta"]}, attention_bias=False, hidden_act="silu",
    )
    cfg.num_target_layers = target.config.num_hidden_layers  # only the default for target_layer_ids
    cfg.dflash_config = {
        "target_layer_ids": j["target_layer_ids"], "block_size": j["block_size"], "mask_token_id": tok.pad_token_id,
        **{k: j[k] for k in ("conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k")},
    }
    names = {
        "mlp.w1.": "mlp.gate_proj.", "mlp.w2.": "mlp.down_proj.", "mlp.w3.": "mlp.up_proj.",
        "self_attn.out_proj.": "self_attn.o_proj.", "q_layernorm": "q_norm", "k_layernorm": "k_norm",
        "predecessor_codebook": "predecessor_codebook.weight", "successor_codebook": "successor_codebook.weight",
    }
    hd = j["head_dim"]
    order = torch.arange(hd) if halves else torch.cat([torch.arange(0, hd, 2), torch.arange(1, hd, 2)])
    state = {}
    for k, v in load_file(draft_dir / "model.safetensors").items():
        for a, b in names.items():
            k = k.replace(a, b)
        v = v.float()
        if ".q_proj." in k or ".k_proj." in k:
            v = v.view(-1, hd, v.shape[1])[:, order].reshape(v.shape)
        elif ".q_norm." in k or ".k_norm." in k:
            v = v[order]
        state[k] = v
    draft = DFlash2DraftModel(cfg).float().eval()
    missing, extra = draft.load_state_dict(state, strict=False)
    assert not extra and not [m for m in missing if "rotary" not in m], (missing, extra)
    draft.config._attn_implementation = "eager"

    taps = {}
    layers = target.model.layers

    def hook(i):
        def f(_m, _i, o):
            taps[i] = (o[0] if isinstance(o, tuple) else o)[0].detach().float()
        return f

    for i in j["target_layer_ids"]:
        layers[i].register_forward_hook(hook(i))
    embed = target.get_input_embeddings().weight
    head = target.get_output_embeddings().weight.float()
    block = j["block_size"]

    def run_target(ids):
        logits = target(torch.tensor([ids]), use_cache=False).logits[0]
        return logits.argmax(-1).tolist(), torch.cat([taps[i] for i in j["target_layer_ids"]], -1)

    acts, dtaps = {}, {}
    for i, layer in enumerate(draft.layers):
        layer.register_forward_hook(lambda _m, _i, o, i=i: dtaps.__setitem__(f"L{i}", (o[0] if isinstance(o, tuple) else o).detach()))
    draft.hidden_norm.register_forward_hook(lambda _m, _i, o: dtaps.__setitem__("ctx", o.detach()))
    with torch.no_grad():
        for name, text in PROMPTS.items():
            ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
            ids = tok.encode(ids, add_special_tokens=False)
            n0 = len(ids)
            after, feats = run_target(ids)
            ids.append(after[-1])
            produced = []
            while len(ids) - n0 < NEW:
                start = len(ids) - 1  # the anchor's position; features cover 0 .. start
                x = torch.tensor([[ids[-1]] + [tok.pad_token_id] * (block - 1)])
                hidden = draft(
                    position_ids=torch.arange(start + block)[None], noise_embedding=embed[x].float(), target_hidden=feats[None, :start],
                )[:, 1:]
                logits = hidden @ head.T
                path, cand, _ = draft.candidate_selector.select(hidden, logits, x[:, 0], 0.0)
                path = path[0].tolist()
                if not produced:
                    acts[f"{name}.feats"] = feats[:start].numpy()
                    acts[f"{name}.hidden"] = hidden[0].numpy()
                    acts[f"{name}.path"] = np.array(path)
                    acts[f"{name}.top1"] = logits[0].argmax(-1).numpy()
                    for k, v in dtaps.items():
                        acts[f"{name}.{k}"] = v[0].numpy()
                after, feats = run_target(ids + path)
                after = after[start:]
                ok = 0
                while ok < len(path) and path[ok] == after[ok]:
                    ok += 1
                ids += path[:ok] + [after[ok]]
                produced.append(ok)
                if tok.eos_token_id in ids[n0:]:
                    break
            acts[f"{name}.ids"] = np.array(ids)
            acts[f"{name}.n_prompt"] = np.array([n0])
            acts[f"{name}.accepted"] = np.array(produced)
            print(f"{name}: prompt {n0}, accepted {produced}, mean {np.mean(produced):.2f}: {tok.decode(ids[n0:])[:90]!r}", flush=True)
    if not halves:
        save_file({k: np.ascontiguousarray(v, dtype=np.float32) for k, v in acts.items()}, str(out))
        print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
