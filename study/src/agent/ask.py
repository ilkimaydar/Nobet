"""Asks a small open language model the prompts of the agent test (plans/PLAN_F3_agent.md): always all three prompts of a page, the pages in one fixed random order, greedy decoding,
until the time is over. These are the steps of our run; its machine and its 26 minutes stand in results/agent/result.json. Then: score.py RESULT.json truth.csv scored.csv

  python3 ask.py OUT.json [--minutes 28] [--stub]      --stub: no model, a rehearsal in seconds
Needs llama-cpp-python 0.3.38 on a processor, or transformers and torch on a graphics processor; the weights (Qwen/Qwen3-1.7B-GGUF, pinned revision) are fetched by llm.py."""
import argparse
import gzip
import hashlib
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(HERE, "..", "..", "results", "agent", "prompts.jsonl.gz")


class Stub:
    name, settings = "stub", {}

    def chat(self, messages, max_new=40):
        return ["" for _ in messages]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out")
    a.add_argument("--minutes", type=float, default=28)
    a.add_argument("--stub", action="store_true")
    a = a.parse_args()
    t0 = time.time()
    with gzip.open(PROMPTS, "rt", encoding="utf-8") as f:
        prompts = [json.loads(x) for x in f if x.strip()]
    blocks = {}
    for p in prompts:
        blocks.setdefault(str(p.get("block", p["id"])), []).append(p)
    order = sorted(blocks, key=lambda b: hashlib.sha256(("20261223" + b).encode()).hexdigest())
    if a.stub:
        e = Stub()
    else:
        import llm
        e = llm.LlamaCppEngine("qwen3-1.7b", os.path.join(HERE, "cache.jsonl"), max_ctx=4096)
    answers, done, slow = {}, 0, 0.0
    for b in order:
        left = a.minutes - (time.time() - t0) / 60
        if left < 2 or left * 60 < 1.5 * slow:
            break
        t = time.time()
        new = int(blocks[b][0].get("max_new", 40))
        answers.update({p["id"]: x for p, x in zip(blocks[b], e.chat([[{"role": "user", "content": p["prompt"]}] for p in blocks[b]], max_new=new))})
        done, slow = done + 1, max(slow, time.time() - t)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"model": e.name, "settings": e.settings, "blocks_done": done, "blocks": len(order), "answers": answers, "minutes": round((time.time() - t0) / 60, 1)}, f, ensure_ascii=False)
    print(done, "of", len(order), "pages,", len(answers), "answers")


if __name__ == "__main__":
    main()
