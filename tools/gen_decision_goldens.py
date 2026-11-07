"""Decision goldens for Intern-Decision-0.8B (plans/new-architectures.md, B1-B3).

    tools/.venv/bin/python -I tools/gen_decision_goldens.py \
        hostdata/Intern-Decision-0.8B testdata/decision/intern-decision-0.8b.jsonl

For a fixed set of requests, writes one JSON line each: the request, the
rendered prompt, its token ids, the positions read (the token before each
`<decision>` marker), every field's option-symbol token ids, the raw logits
of those symbols, and the calibrated probabilities.

The model, its tokenizer and its chat template are the checkpoint's, run by
transformers (f32, eager attention, one forward pass, no cache). The prompt
layout (`compile_row`) and the readout (softmax over the field's symbols,
then temperature scaling, ties broken by option name) are transcribed from
the checkpoint's own `inference.py` (revision 42457fa) without importing
it; `MODEL_TEMPERATURE` is its `DEFAULT_TEMPERATURE`. A check against
`DecisionEngine.predict` itself is a separate step (it runs that file).
"""

import json
import math
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

DECISION_TOKEN = "<decision>"
ANSWER_SYMBOLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
MODEL_TEMPERATURE = 2.747760550703
SYSTEM_PROMPT = (
    "You are a careful decision assistant. Use the state and decision schema in the user message to make the requested "
    "decisions. For every field, choose exactly one answer symbol (e.g. A, B, C, ...) from its listed options and return "
    "one valid JSON object mapping each field name to its chosen symbol. Use the field names and symbols exactly as given. "
    "Do not include explanations, Markdown, or extra text."
)


def options(q):
    kind, criteria = q.get("type"), q.get("criteria")
    if kind == "choice":
        return [(str(k), str(v)) for k, v in criteria.items()]
    if kind == "score":
        if isinstance(criteria, list):
            return [(str(i), str(v)) for i, v in enumerate(criteria)]
        return [(str(k), str(v)) for k, v in criteria.items()]
    d = criteria if isinstance(criteria, dict) else {}
    yes = next((str(d[k]) for k in d if str(k).lower() in {"yes", "true", "1"}), "The answer is yes (affirmative, or align with the claim).")
    no = next((str(d[k]) for k in d if str(k).lower() in {"no", "false", "0"}), "The answer is no (negative, or disagree with the claim).")
    return [("no", no), ("yes", yes)]


def compile_row(req):
    fields, symbols, lines = [], {}, []
    for field, q in req["questions"].items():
        opts = options(q)
        syms = ANSWER_SYMBOLS[: len(opts)]
        fields.append(field)
        symbols[field] = syms
        lines.append(f"{field}: {q.get('instructions', '')}")
        for s, (value, desc) in zip(syms, opts):
            lines.append(f"    {s} = {value}: {desc}")
    state = json.dumps(req.get("state"), ensure_ascii=False, indent=2, sort_keys=False)
    user = "Return one answer for every field using the supplied answer symbols.\n\n## State\n" + state + "\n## Decision schema\n" + "\n".join(lines)
    skeleton = json.dumps(dict.fromkeys(fields, DECISION_TOKEN), ensure_ascii=False, indent=4)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}, {"role": "assistant", "content": skeleton}]
    return messages, fields, symbols


def requests():
    """Every question type, option counts 1-62, unicode, nested and odd states."""
    team = {"type": "choice", "instructions": "Which team should handle this request?", "criteria": {"billing": "Payments and refunds", "delivery": "Shipping and delivery"}}
    urgency = {"type": "score", "instructions": "Rate the priority.", "criteria": ["Low", "Medium", "High"]}
    refund = {"type": "noul", "instructions": "Is the customer asking for a refund?"}
    out = [
        {"state": "The customer was charged twice and asks for the extra payment back.", "questions": {"team": team, "urgency": urgency, "refund_requested": refund}},
        {"state": "My parcel never arrived and the tracking page has not changed in a week.", "questions": {"team": team}},
        {"state": "The app crashes every time I open the settings page.", "questions": {"angry": {"type": "noul", "instructions": "Is the user angry?"}}},
        {"state": "Great service, thank you!", "questions": {"sentiment": {"type": "choice", "instructions": "Sentiment?", "criteria": {"positive": "", "negative": "", "neutral": ""}}}},
        {"state": {"ticket": 4512, "priority": None, "tags": ["refund", "vip"], "amount": 129.99, "ratio": 1e-05, "big": 1e16, "neg": -0.5, "flag": True, "empty": {}, "list": []},
         "questions": {"team": team, "urgency": urgency}},
        {"state": ["first message", "second message", 3, 4.0], "questions": {"refund": refund}},
        {"state": 42, "questions": {"even": {"type": "noul", "instructions": "Is the number even?", "criteria": {"yes": "It is divisible by two.", "no": "It is odd."}}}},
        {"state": "Le client demande un remboursement: «je veux mon argent» — merci. 日本語も。 Emoji 🎉.", "questions": {"lang": {"type": "choice", "instructions": "Language of the message?", "criteria": {"fr": "French", "en": "English", "ja": "Japanese"}}}},
        {"state": "Quote \"inside\", backslash \\ and tab\tand newline\nand control \u0001 char.", "questions": {"refund": refund}},
        {"state": "Rate this answer: 'Paris is the capital of France.'", "questions": {"quality": {"type": "score", "instructions": "How correct is it?", "criteria": {"1": "wrong", "2": "partly", "3": "right"}}}},
        {"state": "Scale with fractional levels.", "questions": {"s": {"type": "score", "instructions": "Pick.", "criteria": {"0.5": "low", "2.5": "mid", "10": "high"}}}},
        {"state": "Only one option.", "questions": {"only": {"type": "choice", "instructions": "There is one choice.", "criteria": {"x": "the only one"}}}},
        {"state": "Pick a letter.", "questions": {"letter": {"type": "choice", "instructions": "Which symbol slot?", "criteria": {f"opt{i}": f"option number {i}" for i in range(62)}}}},
        {"state": "No instructions given.", "questions": {"q": {"type": "noul"}}},
        {"state": "Many fields at once.", "questions": {f"f{i}": {"type": "noul", "instructions": f"Is statement {i} true?"} for i in range(16)}},
        {"state": "The invoice total is $12,400 and the purchase order says $12,040.", "questions": {"action": {"type": "choice", "instructions": "What should happen to the invoice?", "criteria": {"approve": "amounts match", "hold": "needs review", "reject": "clearly wrong"}}, "mismatch": {"type": "noul", "instructions": "Do the amounts differ?"}}},
        {"state": "Unicode field names.", "questions": {"équipe": team, "優先度": urgency}},
        {"state": None, "questions": {"refund": refund}},
        {"state": "", "questions": {"refund": refund}},
        {"state": {"nested": {"deep": {"deeper": [1, [2, [3, {"x": "y"}]]]}}}, "questions": {"refund": refund}},
    ]
    # A long state, past the engine's 256-token prefill chunks.
    long_text = Path("testdata/wikitext/wikitext-2-raw/wiki.test.raw").read_text(encoding="utf-8")[:6000]
    out.append({"state": long_text, "questions": {"topic": {"type": "choice", "instructions": "What is the text mainly about?", "criteria": {"sport": "", "music": "", "history": "", "science": ""}}, "urgency": urgency}})
    return out


def main() -> None:
    model_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32, local_files_only=True, attn_implementation="eager").eval()
    marker = tok.convert_tokens_to_ids(DECISION_TOKEN)
    lines = []
    for req in requests():
        messages, fields, symbols = compile_row(req)
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False, add_vision_id=True)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        positions = [i - 1 for i, t in enumerate(ids) if t == marker]
        assert len(positions) == len(fields), (len(positions), fields)
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, positions].float()
        answers = {}
        for r, field in enumerate(fields):
            q = req["questions"][field]
            sym_ids = [tok.encode(s, add_special_tokens=False) for s in symbols[field]]
            assert all(len(x) == 1 for x in sym_ids)
            sym_ids = [x[0] for x in sym_ids]
            raw = logits[r, sym_ids]
            probs = torch.softmax(raw, dim=-1).tolist()
            values = [v for v, _ in options(q)]
            # Temperature scaling as inference.py's scale_probabilities.
            logs = [math.log(p) if p else -math.inf for p in probs]
            mx = max(logs)
            w = [math.exp((lp - mx) / MODEL_TEMPERATURE) for lp in logs]
            tot = sum(w)
            cal = dict(zip(values, [x / tot for x in w]))
            best = min(values, key=lambda v: (-cal[v], v))
            ans = {"type": q["type"], "probabilities": cal, "confidence": cal[best], "decision": best}
            if q["type"] == "noul":
                ans["noul"] = cal["yes"]
            elif q["type"] == "score":
                ans["score"] = sum(float(v) * p for v, p in cal.items())
            answers[field] = {**ans, "symbol_ids": sym_ids, "raw_logits": raw.tolist()}
        lines.append(json.dumps({"request": req, "prompt": text, "ids": ids, "positions": positions, "answers": answers}, ensure_ascii=False))
        print(f"{len(ids):5d} tokens, {len(fields):2d} fields: {', '.join(f'{f}={a['decision']}' for f, a in list(answers.items())[:3])}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} requests to {out}")


if __name__ == "__main__":
    main()
