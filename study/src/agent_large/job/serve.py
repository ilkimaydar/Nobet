"""Reader 1: vLLM, in its own Python environment, one process for one model. python serve.py SPEC.json
SPEC: dir (folder of the model), engine (arguments of vllm.LLM), cap (new tokens before an answer is asked for), sampling (temperature, top_p, top_k), template (arguments of the chat template).
It prints @@READY {...} when the model stands, then reads one JSON line per wave from its input: {"wave", "jobs", "out", "feed_until", "end", "cap"} (times in seconds since 1970; cap: another limit of length for this wave), and prints @@DONE {...} after each.
A job is {"id", "group", "text", "names"}; all jobs of a group (a page) begin together or not at all, in the order of the file. Every answer is written at once, so a wave that is cut keeps what it has.
An output without an answer at its cap gets a closing sentence and 40 more tokens. That second step begins at once, so that the engine still knows the prompt."""
from __future__ import annotations
import hashlib
import json
import os
import sys
import time
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import words

MORE = 40


def seed_of(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % (2 ** 31)


class Loop:
    """engine: add_request(id, {"prompt_token_ids": [...]}, params), step() -> outputs, abort_request([ids]). params: function (new tokens, seed) -> sampling settings.  encode: text of a user -> tokens of the prompt;
    more: text -> tokens without anything around them; room: tokens of memory; most: requests at a time."""

    def __init__(self, engine, params, encode, more, cap: int, room: int, most: int = 256, say=print, now=time.time, context: int = 10 ** 9) -> None:
        self.e, self.params, self.encode, self.more, self.cap, self.room, self.most, self.say, self.now, self.context = engine, params, encode, more, cap, room, most, say, now, context
        self.n = 0

    def wave(self, jobs: list[dict], out: str, feed_until: float, end: float, cap: int | None = None) -> dict:
        cap = cap or self.cap
        groups: dict[str, list[dict]] = {}
        for j in jobs:
            groups.setdefault(j["group"], []).append(j)
        wait, live, used = deque(groups.values()), {}, 0
        t0 = told = self.now()
        stat = dict(prompts=len(jobs), answered=0, read=0, known=0, written=0, closed=0, no_name=0, longest_prompt=0, dropped=0)
        with open(out, "a", encoding="utf-8") as f:
            while (wait and self.now() < feed_until) or live:
                while wait and self.now() < feed_until:
                    g = wait[0]
                    for j in g:
                        j.setdefault("ids", self.encode(j["text"]))
                    need = sum(len(j["ids"]) + cap // 2 for j in g)
                    if live and (used + need > self.room or len(live) + len(g) > self.most):
                        break
                    wait.popleft()
                    for j in g:
                        self.n += 1
                        rid = f"{self.n}"
                        self.e.add_request(rid, {"prompt_token_ids": j["ids"]}, self.params(cap, seed_of(j["id"])))
                        live[rid] = dict(j=j, first=None, cost=len(j["ids"]) + cap // 2)
                        used += live[rid]["cost"]
                for o in self.e.step():
                    if not o.finished or o.request_id not in live:
                        continue
                    r = live.pop(o.request_id)
                    j, x = r["j"], o.outputs[0]
                    stat["read"] += len(o.prompt_token_ids)
                    stat["known"] += o.num_cached_tokens or 0
                    stat["written"] += len(x.token_ids)
                    if r["first"] is None:
                        name = words.answer(x.text, j["names"])
                        if not name:                                                              # no answer yet: close the reasoning, if it is open, and ask for the name
                            tail = words.closing(x.text)
                            ids = list(x.token_ids)
                            while ids and x.finish_reason != "length" and ids[-1] in self.stop_ids:
                                ids.pop()
                            end_ = self.more(tail)
                            free = self.context - len(j["ids"]) - len(end_) - MORE - 1
                            ids = ids[-free:] if free > 0 else []                                 # never needed with our prompts; it keeps the engine from refusing a request
                            self.n += 1
                            self.e.add_request(f"{self.n}", {"prompt_token_ids": j["ids"] + ids + end_}, self.params(MORE, seed_of(j["id"] + "/more")))
                            live[f"{self.n}"] = dict(r, first=dict(text=x.text, tail=tail, tokens=len(x.token_ids), cut=x.finish_reason == "length"))
                            stat["closed"] += 1
                            continue
                        row = dict(id=j["id"], name=name, closed=False, cut=False, prompt=len(j["ids"]), written=len(x.token_ids), text=x.text)
                    else:
                        a = r["first"]
                        text = a["text"] + a["tail"] + x.text
                        row = dict(id=j["id"], name=words.answer(text, j["names"]), closed=True, cut=a["cut"], prompt=len(j["ids"]), written=a["tokens"] + len(x.token_ids), text=text)
                    used -= r["cost"]
                    stat["answered"] += 1
                    stat["no_name"] += not row["name"]
                    stat["longest_prompt"] = max(stat["longest_prompt"], row["prompt"])
                    f.write(json.dumps(dict(row, second=round(self.now() - t0, 1)), ensure_ascii=False) + "\n")
                    f.flush()
                if self.now() > end and live:
                    self.e.abort_request(list(live))
                    stat["dropped"] = len(live)
                    live.clear()
                if self.now() - told > 30:
                    told = self.now()
                    s = told - t0
                    self.say(f"{stat['answered']} of {len(jobs)} answers, {len(live)} at work, {s:.0f} s, per second {stat['read'] / s:.0f} tokens of prompts ({stat['known'] / max(1, stat['read']):.0%} of them known) and {stat['written'] / s:.0f} written")
        return dict(stat, waiting=sum(len(g) for g in wait), seconds=round(self.now() - t0, 1))

    stop_ids: frozenset = frozenset()


def main() -> None:
    a = json.load(open(sys.argv[1]))
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    from vllm.sampling_params import RequestOutputKind
    t = time.time()
    llm = LLM(model=a["dir"], tokenizer=a["dir"], trust_remote_code=False, **a["engine"])
    tok = AutoTokenizer.from_pretrained(a["dir"], trust_remote_code=False)
    room = getattr(llm.llm_engine.vllm_config.cache_config, "kv_cache_size_tokens", None) or 150_000

    def params(new: int, seed: int):
        return SamplingParams(max_tokens=new, seed=seed, output_kind=RequestOutputKind.FINAL_ONLY, **a["sampling"])

    def encode(text: str) -> list[int]:
        s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, **a.get("template", {}))
        return list(tok(s, add_special_tokens=False)["input_ids"])

    loop = Loop(llm.llm_engine, params, encode, lambda s: list(tok(s, add_special_tokens=False)["input_ids"]), a["cap"], int(0.92 * room), a["engine"].get("max_num_seqs", 256), say=lambda s: print(s, flush=True), context=a["engine"]["max_model_len"])
    loop.stop_ids = frozenset(x for x in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")) if isinstance(x, int))
    print("\n@@READY " + json.dumps(dict(seconds=round(time.time() - t, 1), memory_tokens=room, begins=tok.apply_chat_template([{"role": "user", "content": "X"}], tokenize=False, add_generation_prompt=True, **a.get("template", {})))), flush=True)
    for line in sys.stdin:
        w = json.loads(line)
        jobs = [json.loads(x) for x in open(w["jobs"], encoding="utf-8")]
        print("\n@@DONE " + json.dumps(dict(wave=w["wave"], **loop.wave(jobs, w["out"], w["feed_until"], w["end"], w.get("cap")))), flush=True)


if __name__ == "__main__":
    main()
