"""Cross-check the decision goldens against the checkpoint's own DecisionEngine.predict.

    tools/.venv/bin/python -I tools/check_decision_engine.py \
        hostdata/Intern-Decision-0.8B testdata/decision/intern-decision-0.8b.jsonl [OUT.jsonl]

Loads `inference.py` from the checkpoint directory (f32, CPU, eager attention),
runs `DecisionEngine.predict` on every request of a golden file and compares
its token count, probabilities and decisions with the golden's. With OUT, also
writes each request's `predict` response, one JSON line each (images: the
request's paths are resolved against the golden file's directory).
"""

import importlib.util
import json
import sys
from pathlib import Path


def main():
    ckpt, goldens = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    out = open(sys.argv[3], "w") if len(sys.argv) > 3 else None
    spec = importlib.util.spec_from_file_location("intern_decision_inference", ckpt / "inference.py")
    inference = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = inference
    spec.loader.exec_module(inference)
    engine = inference.DecisionEngine(ckpt, device="cpu", dtype="float32", attn_implementation="eager", media_root=str(goldens.parent.resolve()))
    worst, flips = 0.0, 0
    for n, line in enumerate(open(goldens)):
        g = json.loads(line)
        r = engine.predict(g["request"])
        if out:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
        assert r["usage"]["input_tokens"] == len(g["ids"]), (n, r["usage"]["input_tokens"], len(g["ids"]))
        for field, want in g["answers"].items():
            got = r["answers"][field]
            for k, p in want["probabilities"].items():
                worst = max(worst, abs(got["probabilities"][k] - p))
            if got["decision"] != want["decision"]:
                flips += 1
                print(f"request {n} {field}: {got['decision']} vs {want['decision']}")
    print(f"{n + 1} requests: worst probability difference {worst:.2e}, {flips} decisions differ")


main()
