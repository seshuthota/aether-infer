"""plans/minicpm5-moe.md M0a: the chats the routing trace runs, as token segments.

    tools/.venv/bin/python -I tools/moe_trace/chats.py hostdata/minicpm5/hf hostdata/minicpm5/trace

Writes OUT/<name>/chat.bin for tools/moe_trace/moe_trace.cpp: u32 n_segments,
then per segment u32 n_tokens and the ids. Segment 0 is the chat template
applied to the first user turn (with the generation prompt); a later segment
is the text the template adds for the next user turn after the assistant's
`<|im_end|>`, which the trace tool has already fed: the template renders
earlier assistant turns as they were generated (thinking kept), so the
conversation is append-only. Tokenized with HF `tokenizers`.
"""

import json
import struct
import sys
from pathlib import Path

from tokenizers import Tokenizer

LONG_PASSAGE_LINES = (40, 60)  # a slice of wikitext-2 test for the summarization chat

CHATS = [
    ("story", False, ["Write a short story (about 400 words) about a lighthouse keeper who finds a message in a bottle."]),
    ("fridge", True, ["Explain how a refrigerator moves heat out of its inside. Keep it at the level of a curious teenager."]),
    ("csv_py", False, ["Write a Python function that parses one line of CSV with quoted fields (quotes can be escaped by doubling them), and a few tests for it."]),
    ("lru_rs", True, ["Implement an LRU cache in Rust with O(1) get and put. Explain your design choices briefly."]),
    ("math", True, ["A train leaves at 9:40 at 72 km/h; a second one leaves the same station at 10:05 on the same track at 90 km/h. When and where does the second catch the first?"]),
    ("travel", False, [
        "I'm planning 4 days in Kyoto in April. What should I see?",
        "I don't like crowds. Can you rearrange the plan around that?",
        "Add one day trip outside the city, and suggest where to eat near each place.",
    ]),
    ("debug", True, [
        "My Python script reading a 2 GB log file gets killed with no error message. Here is the core of it:\n\n```python\nlines = open('app.log').readlines()\nerrors = [l for l in lines if 'ERROR' in l]\nprint(len(errors))\n```\nWhat is happening?",
        "Thanks. Now I also need the 5 most common error messages, ignoring the timestamps at the start of each line.",
    ]),
    ("summary", False, None),  # filled from wikitext below
    ("zh", False, ["请用中文简单介绍一下量子计算和经典计算的主要区别，并举一个生活中的比喻。"]),
    ("email", False, ["Rewrite this to be polite but firm: 'you said the invoice would be paid last week. it wasn't. pay it or we stop the work.'"]),
]


def render_first(user, think):
    # bos is added as a token id by main
    s = f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    s += "<think>\n" if think else "<think>\n\n</think>\n\n"
    return s


def render_next(user, think):
    # after the trace tool has fed the assistant's <|im_end|>
    s = f"\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    s += "<think>\n" if think else "<think>\n\n</think>\n\n"
    return s


def main():
    hf, out = Path(sys.argv[1]), Path(sys.argv[2])
    tok = Tokenizer.from_file(str(hf / "tokenizer.json"))
    cfg = json.loads((hf / "config.json").read_text())
    bos = cfg["bos_token_id"]
    wiki = Path("testdata/wikitext/wikitext-2-raw/wiki.test.raw").read_text().splitlines()
    passage = "\n".join(l for l in wiki[LONG_PASSAGE_LINES[0] : LONG_PASSAGE_LINES[1]] if l.strip())
    im_end = tok.token_to_id("<|im_end|>")
    for name, think, turns in CHATS:
        if turns is None:
            turns = [f"Summarize the following text in five bullet points.\n\n{passage}"]
        segs = []
        for i, u in enumerate(turns):
            text = render_first(u, think) if i == 0 else render_next(u, think)
            ids = tok.encode(text, add_special_tokens=False).ids
            if i == 0:
                ids = [bos] + ids
            segs.append(ids)
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "chat.bin", "wb") as f:
            f.write(struct.pack("<I", len(segs)))
            for s in segs:
                f.write(struct.pack("<I", len(s)))
                f.write(struct.pack(f"<{len(s)}I", *s))
        print(name, [len(s) for s in segs])
    print("im_end", im_end)


if __name__ == "__main__":
    main()
