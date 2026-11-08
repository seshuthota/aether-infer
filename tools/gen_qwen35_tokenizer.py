"""Golden strings for Qwen3.5's tokenizer (Intern-Decision-0.8B's copy), from HF `tokenizers`.

    tools/.venv/bin/python -I tools/gen_qwen35_tokenizer.py \
        testdata/models/Intern-Decision-0.8B/tokenizer.json testdata/qwen35

Writes corpus.txt (0x1E-separated), encoded.txt (one id list per line) and
decoded.txt (0x1E-separated), the format `crates/aether/src/tokenizer/bytelevel.rs`
checks. Qwen3.5's regex differs from Qwen2's only in `\\p{M}` (combining
marks join letter runs and leave symbol runs), so the extra strings lean on
marks that NFC does not compose away: Devanagari, Thai, Arabic harakat,
Hebrew niqqud, stacked Latin diacritics, a mark after a digit, space or
symbol, and a mark at the very start.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from gen_lfm3_tokenizer import EXTRA as LFM3_EXTRA  # noqa: E402
from gen_tokenizer_corpus import CASES, PIECES  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

MARKS = [
    "हिन्दी में लिखा गया वाक्य।",
    "किं करोमि? संस्कृतम्",
    "ภาษาไทยมีวรรณยุกต์ เช่น ก่ ก้ ก๊ ก๋",
    "مَرْحَبًا بِكُمْ",
    "שָׁלוֹם עֲלֵיכֶם",
    "á̂̃ ȫ z̵̶",
    "́leading mark",
    " ́ space then mark",
    "1́ digit then mark",
    "!́? symbol then mark",
    "(क्ष)",
    "x⃝ enclosing mark",
    "Zalgo: Z͑ͫ̓a͒͐l͗ğo̐",
    "தமிழ் எழுத்துக்கள்",
    "ქართული ენა ᐅ ᓄᓇᕗᑦ",
]

DECISION = [
    '{\n    "team": <decision>,\n    "urgency": <decision>\n}',
    "<|im_start|>assistant\n<think>\n\n</think>\n\n{\n    \"refund_requested\": <decision>\n}<|im_end|>\n",
    "## State\n\"The customer was charged twice.\"\n## Decision schema\nteam: Which team?\n    A = billing: Payments and refunds\n    B = delivery: Shipping",
    "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>Describe.",
    "A B C a b c 0 1 9 Z z",
]


def main() -> None:
    tokenizer, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(35)
    cases = list(CASES) + LFM3_EXTRA + MARKS + DECISION
    pieces = PIECES + [" ", "\n", "x", "Ω", "1", "<|im_end|>", "<decision>", "́", "ि", "่", "ि", "क", "ก"]
    for _ in range(400):
        cases.append("".join(rng.choice(pieces) for _ in range(rng.randint(1, 25))))
    tok = Tokenizer.from_file(str(tokenizer))
    enc = [tok.encode(s).ids for s in cases]
    (out / "corpus.txt").write_text("\x1e".join(cases), encoding="utf-8")
    (out / "encoded.txt").write_text("\n".join(" ".join(map(str, e)) for e in enc) + "\n")
    (out / "decoded.txt").write_text("\x1e".join(tok.decode(e, skip_special_tokens=False) for e in enc), encoding="utf-8")
    print(f"wrote {len(cases)} strings to {out}")


if __name__ == "__main__":
    main()
