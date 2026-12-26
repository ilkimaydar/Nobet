"""Reader 2: plain transformers, as in an earlier test of ours, with the same way of working as serve.py (same SPEC, same waves, same answers). It is used in the rehearsal on a processor and if vLLM does not start.
Differences: prompts go in batches of whole pages, and the engine keeps nothing between two steps."""
from __future__ import annotations
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import words
from serve import MORE, seed_of


def main() -> None:
    a = json.load(open(sys.argv[1]))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t = time.time()
    card = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(a["dir"], trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(a["dir"], trust_remote_code=False, dtype=torch.bfloat16 if card else torch.float32, device_map={"": 0} if card else None).eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ends = model.generation_config.eos_token_id
    ends = set(ends if isinstance(ends, list) else [ends]) | {tok.eos_token_id}
    most = a.get("batch_tokens", 60_000 if card else 6_000)

    def encode(text: str) -> list[int]:
        s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, **a.get("template", {}))
        return list(tok(s, add_special_tokens=False)["input_ids"])

    def write(ids: list[list[int]], new: int, seed: int) -> list[tuple[list[int], bool]]:
        """a batch, in halves if the card is too small for it"""
        try:
            return batch(ids, new, seed)
        except torch.cuda.OutOfMemoryError:
            if len(ids) == 1:
                raise
        torch.cuda.empty_cache()
        h = len(ids) // 2
        return write(ids[:h], new, seed) + write(ids[h:], new, seed + 1)

    @torch.inference_mode()
    def batch(ids: list[list[int]], new: int, seed: int) -> list[tuple[list[int], bool]]:
        """greedy, or drawn as the settings say; (new tokens without the end mark, was it cut?)"""
        torch.manual_seed(seed)
        w = max(map(len, ids))
        x = torch.tensor([[pad] * (w - len(i)) + i for i in ids], device=model.device)
        m = torch.tensor([[0] * (w - len(i)) + [1] * len(i) for i in ids], device=model.device)
        s = a["sampling"]
        how = dict(do_sample=True, temperature=s["temperature"], top_p=s.get("top_p", 1.0), top_k=s.get("top_k", 0) or None) if s.get("temperature", 0) > 0 else dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        y = model.generate(input_ids=x, attention_mask=m, max_new_tokens=new, pad_token_id=pad, **how)[:, w:].tolist()
        out = []
        for r in y:
            k = next((i for i, v in enumerate(r) if v in ends), None)
            out.append((r if k is None else r[:k], k is None))
        return out

    print("\n@@READY " + json.dumps(dict(seconds=round(time.time() - t, 1), card=torch.cuda.get_device_name(0) if card else None, torch=torch.__version__)), flush=True)
    for line in sys.stdin:
        w = json.loads(line)
        jobs, t0, cap = [json.loads(x) for x in open(w["jobs"], encoding="utf-8")], time.time(), w.get("cap") or a["cap"]
        groups: dict[str, list[dict]] = {}
        for j in jobs:
            groups.setdefault(j["group"], []).append(j)
        stat, wait = dict(prompts=len(jobs), answered=0, read=0, written=0, closed=0, no_name=0, longest_prompt=0), list(groups.values())
        with open(w["out"], "a", encoding="utf-8") as f:
            while wait and time.time() < w["feed_until"]:
                b: list[dict] = []
                while wait:
                    for j in wait[0]:
                        j.setdefault("ids", encode(j["text"]))
                    if b and (len(b) + len(wait[0])) * (max(len(j["ids"]) for j in b + wait[0]) + cap) > most:
                        break
                    b += wait.pop(0)
                b.sort(key=lambda j: len(j["ids"]))
                first = write([j["ids"] for j in b], cap, seed_of(b[0]["id"]))
                rows, again = [], []
                for j, (ids, cut) in zip(b, first):
                    text = tok.decode(ids, skip_special_tokens=True)
                    name = words.answer(text, j["names"])
                    rows.append(dict(id=j["id"], name=name, closed=not name, cut=cut and not name, prompt=len(j["ids"]), written=len(ids), text=text))
                    if not name:
                        tail = words.closing(text)
                        again.append((rows[-1], j, j["ids"] + ids + list(tok(tail, add_special_tokens=False)["input_ids"]), tail))
                if again:
                    for (r, j, _, tail), (ids, _) in zip(again, write([x[2] for x in again], MORE, seed_of(b[0]["id"] + "/more"))):
                        r["text"] += tail + tok.decode(ids, skip_special_tokens=True)
                        r["written"] += len(ids)
                        r["name"] = words.answer(r["text"], j["names"])
                for r in rows:
                    stat["answered"] += 1
                    stat["read"] += r["prompt"]
                    stat["written"] += r["written"]
                    stat["closed"] += r["closed"]
                    stat["no_name"] += not r["name"]
                    stat["longest_prompt"] = max(stat["longest_prompt"], r["prompt"])
                    f.write(json.dumps(dict(r, second=round(time.time() - t0, 1)), ensure_ascii=False) + "\n")
                f.flush()
                s = time.time() - t0
                print(f"{stat['answered']} of {len(jobs)} answers, {s:.0f} s, per second {stat['read'] / s:.0f} tokens of prompts and {stat['written'] / s:.0f} written", flush=True)
        print("\n@@DONE " + json.dumps(dict(wave=w["wave"], **stat, waiting=sum(len(g) for g in wait), dropped=0, seconds=round(time.time() - t0, 1))), flush=True)


if __name__ == "__main__":
    main()
