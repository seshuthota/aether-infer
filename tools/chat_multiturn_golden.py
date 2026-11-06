"""Multi-turn chat-template goldens: what transformers' apply_chat_template
renders (text and token ids, add_generation_prompt=True) for whole
conversations, for crates/aether/src/chat.rs to match.

    tools/.venv/bin/python -I tools/chat_multiturn_golden.py MODEL_DIR OUT.jsonl [--thinking]

One JSON object per line: {"messages": [...], "thinking": bool|null,
"text": "...", "ids": [...]}. With --thinking each conversation is rendered
with enable_thinking false and true; without, the template's default.
"""

import json
import sys

from transformers import AutoTokenizer

CONVERSATIONS = [
    [{"role": "user", "content": "Hello!"}],
    [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "What is 2+2?"}],
    [
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "Paris."},
        {"role": "user", "content": "And of Italy?"},
    ],
    [
        {"role": "system", "content": "Answer in one word."},
        {"role": "user", "content": "Colour of the sky?"},
        {"role": "assistant", "content": "Blue."},
        {"role": "user", "content": "Of grass?"},
        {"role": "assistant", "content": "Green."},
        {"role": "user", "content": "  Of snow?  \n"},
    ],
    # Reasoning left in earlier replies, in each family's tags.
    [
        {"role": "user", "content": "Think, then answer: 3*3?"},
        {"role": "assistant", "content": "<think>\n3 times 3 is 9.\n</think>\n\n9"},
        {"role": "user", "content": "And 4*4?"},
    ],
    [
        {"role": "user", "content": "Think, then answer: 3*3?"},
        {"role": "assistant", "content": "<|channel>thought\n3 times 3 is 9.\n<channel|>9"},
        {"role": "user", "content": "And 4*4?"},
    ],
    # A conversation that ends with the assistant's message (a reply to
    # continue), and two assistant messages in a row.
    [{"role": "user", "content": "Say hi."}, {"role": "assistant", "content": "Hi"}],
    [
        {"role": "user", "content": "Count."},
        {"role": "assistant", "content": "One,"},
        {"role": "assistant", "content": " two."},
        {"role": "user", "content": "Multi-line\ninput with  spaces and émojis 🎉"},
    ],
]


def main():
    tok = AutoTokenizer.from_pretrained(sys.argv[1])
    flags = [False, True] if "--thinking" in sys.argv else [None]
    with open(sys.argv[2], "w") as f:
        n = 0
        for conv in CONVERSATIONS:
            for think in flags:
                kw = {} if think is None else {"enable_thinking": think}
                text = tok.apply_chat_template(conv, add_generation_prompt=True, tokenize=False, **kw)
                ids = tok.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, **kw)
                if isinstance(ids, dict) or hasattr(ids, "input_ids"):
                    ids = ids["input_ids"]
                f.write(json.dumps({"messages": conv, "thinking": think, "text": text, "ids": list(ids)}, ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} conversations")


if __name__ == "__main__":
    main()
