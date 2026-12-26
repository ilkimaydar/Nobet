"""DC-50: do language models find the faulty part better with our reading list? One run on one A100, at most 30.5 minutes by its own clock.            python3 agent_gpu.py <sha256 of PLAN.md>
Order of work (all limits in minutes after the start; PLAN.md, Section 6, holds the same numbers):
  vLLM is installed and the models are downloaded side by side; the strong model starts and has to pass a check on two development pages (with a short limit of length), else the next one of the chain takes its place;
  wave a: all five extracts of all pages; wave n: the rule's list and ours with neutral names; wave b: the five extracts once more, only if the measured speed says that it can end in time;
  then phi-4 in the same way (check, a, n). Whole pages in one random order, so a wave that is cut lacks whole pages.
The job knows no truth: it prints and keeps answers, and nothing is scored here. Every answer lies on the disk at once, and every two minutes the names given since the last look are printed in packed form
(===PARTIAL model wave count base64 of gzip of JSON rows [prompt, name, tokens written, closed, cut]), so that they stand in the saved notebook if the machine is lost."""
from __future__ import annotations
import base64
import gzip
import hashlib
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

HERE, T0 = os.path.dirname(os.path.abspath(__file__)), time.time()
sys.path.insert(0, HERE)
import prompts as P

SET = dict(total=30.5, engine=7.0, start=5.0, strong_feed=16.5, strong_end=18.7, names_feed=18.5, names_end=20.7, again_feed=19.5, again_end=21.5, late_feed=20.0, late_end=21.5, second_feed=28.0, second_end=28.7, last_feed=29.3, last_end=29.8, check=1.5, check_cap=600, worth=2.5)   # minutes
SET.update(json.loads(os.environ.get("DC50_SET", "{}")))                                           # rehearsal and tests only
REHEARSAL = os.environ.get("DC50_REHEARSAL", "")                                                  # "cpu": tiny model, development pages, plain reader; "stub": local test without any model
SAMPLE = dict(temperature=0.6, top_p=0.95, top_k=20)                                              # as the maker of Qwen3 asks for its reasoning mode
BIG = dict(seed=0, dtype="bfloat16", max_model_len=10240, gpu_memory_utilization=0.90, enforce_eager=True, max_num_seqs=256, enable_prefix_caching=True)
MODELS = {                                                                                        # licences and revisions were read from the hub by a rehearsal on 2026-12-25 : Apache 2.0 for Qwen3, MIT for phi-4, none asks for a sign-in or brings code of its own
    "qwen3-30b-a3b": dict(id="Qwen/Qwen3-30B-A3B-GPTQ-Int4", rev="9b534e4318b7ebc3c961a839f13eb18b1833f441", reader="serve.py", engine=BIG, cap=4096, sampling=SAMPLE, template=dict(enable_thinking=True)),
    "qwen3-32b": dict(id="Qwen/Qwen3-32B-AWQ", rev="0499c3ac83fdef8810b907a23894ba91e95eddd8", reader="serve.py", engine=BIG, cap=1024, sampling=SAMPLE, template=dict(enable_thinking=True)),
    "qwen3-14b": dict(id="Qwen/Qwen3-14B", rev="40c069824f4251a91eefaf281ebe4c544efd3e18", reader="plain.py", engine={}, cap=1024, sampling=SAMPLE, template=dict(enable_thinking=True)),
    "phi-4": dict(id="microsoft/phi-4", rev="2db69c1c3e91a05d2c64a3185acfbaf36f744e25", reader="serve.py", engine=BIG, cap=400, sampling=dict(temperature=0.0), template={}),
    "phi-4, plain": dict(id="microsoft/phi-4", rev="2db69c1c3e91a05d2c64a3185acfbaf36f744e25", reader="plain.py", engine={}, cap=400, sampling=dict(temperature=0.0), template={}),
    "qwen3-0.6b": dict(id="Qwen/Qwen3-0.6B", rev="c1899de289a04d12100db370d81485cdf75e47ca", reader="plain.py", engine={}, cap=90, sampling=SAMPLE, template=dict(enable_thinking=True)),
}
STRONG, SECOND, WITHOUT = ["qwen3-30b-a3b", "qwen3-32b"], ["phi-4", "phi-4, plain"], (["qwen3-14b"], ["phi-4, plain"])      # WITHOUT: if vLLM itself does not come up
if REHEARSAL == "cpu":                                                                            # vLLM is installed and asked, too; without a card it has to refuse, and the tiny model takes the place
    STRONG, SECOND, WITHOUT = ["qwen3-30b-a3b", "qwen3-0.6b"], ["qwen3-0.6b"], (["qwen3-0.6b"], ["qwen3-0.6b"])
CODE = {"our order, no cut": "O", "rule list": "R", "everything": "E", "our list": "L", "as many loudest": "F"}                    # the order of asking: long extracts first, so that the short ones find their beginning read
STATUS: dict = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(T0)), "steps": []}
ENV = os.environ.get("DC50_ENV") or ("/content/dc50_vllm" if os.path.isdir("/content") else os.path.join(HERE, "dc50_vllm"))
WORK, OUT = os.path.join(HERE, "work"), os.path.join(HERE, "out")


def now() -> float: return (time.time() - T0) / 60
def at(minute: float) -> float: return T0 + 60 * minute


def say(*a) -> None: print(f"[{now():5.1f} min]", *a, flush=True)


LOCK, OVER = threading.Lock(), threading.Event()


def note(what: str, **more) -> None:
    if OVER.is_set() and threading.current_thread().name != "curfew":                             # the last guard is at work: nothing else is begun or written
        time.sleep(3600)
    with LOCK:
        STATUS["steps"].append(dict(minute=round(now(), 2), what=what, **more))
        say(what, json.dumps(more) if more else "")
        with open(f"{OUT}/result.part", "w") as f:
            json.dump(STATUS, f, indent=1)
        os.replace(f"{OUT}/result.part", f"{OUT}/result.json")


def clean_env(**more: str) -> dict:
    """for the engine: nothing of the base environment, no network, no figures sent home, and no kernels compiled at the start (its sampler would do so for minutes if it found a compiler; its own one needs none)"""
    drop = ("PYTHONPATH", "PYTHONUSERBASE", "PYTHONHOME", "PIP_TARGET", "PIP_PREFIX", "PIP_USER", "MPLBACKEND")
    return {**{k: v for k, v in os.environ.items() if k not in drop}, "HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "TOKENIZERS_PARALLELISM": "false", "VLLM_USE_FLASHINFER_SAMPLER": "0", **more}


class Reader:
    """One process that holds one model. Its lines are read by a thread; the process and its children end together."""

    def __init__(self, name: str, folder: str) -> None:
        m = MODELS[name]
        self.name = name
        self.log, spec = f"{WORK}/{self.base()}.log", f"{WORK}/{self.base()}_{len(STATUS['steps'])}.json"
        json.dump(dict(dir=folder, engine=m["engine"], cap=m["cap"], sampling=m["sampling"], template=m["template"]), open(spec, "w"))
        python = f"{ENV}/bin/python" if m["reader"] == "serve.py" and REHEARSAL != "stub" else sys.executable
        script = os.environ.get("DC50_STUB", "stub.py") if REHEARSAL == "stub" else os.path.join(HERE, m["reader"])
        self.p = subprocess.Popen([python, script, spec], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(self.log, "a"), text=True, cwd=WORK, env=clean_env(DC50_NAME=name), start_new_session=True)
        CHILDREN.append(self.p)
        self.q: queue.Queue = queue.Queue()
        self.last = ""
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        with open(self.log[:-4] + "_says.log", "a") as f:                                         # the engine tells its state and its faults on this stream
            for x in self.p.stdout:
                self.q.put(x.rstrip("\n"))
                if not x.startswith("@@"):
                    f.write(x)
                    f.flush()
        self.q.put(None)

    def base(self) -> str:
        return re.sub("[^a-z0-9]+", "_", self.name)

    def wait(self, word: str, until: float, look=None, wave: str = "") -> dict | None:
        """the JSON behind a line that begins with the word (and belongs to the wave); None if the process ends or the time is over"""
        told = time.time()
        while time.time() < until:
            try:
                x = self.q.get(timeout=0.5)
            except queue.Empty:
                x = ""
            if x is None:
                return None
            if x.startswith(word) and (not wave or json.loads(x[len(word):])["wave"] == wave):          # the late word of an earlier wave is not taken for this one (found by a rehearsal)
                return json.loads(x[len(word):])
            if x and not x.startswith("@@"):
                self.last = x[:300]
            if look and time.time() - told > SET.get("tell", 2.0) * 60:
                told = time.time()
                say(self.name, "|", self.last)
                look()
        return None

    def wave(self, wave: str, jobs: list[dict], feed: float, end: float, cap: int | None = None) -> dict | None:
        """feed, end: minutes. The answers go to work/<model>_<wave>.jsonl."""
        base = f"{WORK}/{self.base()}_{wave}"
        with open(base + "_jobs.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs)
        try:
            self.p.stdin.write(json.dumps(dict(wave=wave, jobs=base + "_jobs.jsonl", out=base + ".jsonl", feed_until=at(feed), end=at(end), cap=cap)) + "\n")
            self.p.stdin.flush()
        except OSError:
            return None
        show = lambda: partial(self.name, wave, base + ".jsonl")                                    # noqa: E731
        r = self.wait("@@DONE ", at(end) + SET.get("grace", 45), show, wave)
        show()
        return r

    def tail(self, n: int = 1800) -> str:
        parts = [open(f, errors="replace").read() for f in (self.log[:-4] + "_says.log", self.log) if os.path.exists(f)]
        return "\n--- error stream ---\n".join(x[-n:] for x in parts)

    def close(self) -> None:
        try:
            os.killpg(self.p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        self.p.wait()
        end_readers()
        for _ in range(40):                                                                       # the card has to be empty before the next model comes
            q = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.split()
            if not q or int(q[0]) < 2000:
                break
            time.sleep(1)


def end_readers() -> None:
    """ends every process that was started for a reader, also one that has left its group: they all carry the variable DC50_NAME, this program does not"""
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if b"DC50_NAME=" in open(f"/proc/{pid}/environ", "rb").read():
                os.kill(int(pid), signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass


SEEN: dict[str, int] = {}
CHILDREN: list[subprocess.Popen] = []


def curfew() -> None:
    """the last guard: when the whole time is over, everything is ended, and what is there goes home"""
    OVER.set()
    note("ended by the clock")
    for p in CHILDREN:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
    end_readers()
    keep()
    sys.stdout.flush()
    os._exit(0)


def partial(model: str, wave: str, path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, "rb") as f:
        f.seek(SEEN.get(path, 0))
        b = f.read()
    b = b[: b.rfind(b"\n") + 1]
    if b:
        SEEN[path] = SEEN.get(path, 0) + len(b)
        rows = [[r["id"], r["name"], r["written"], int(r["closed"]), int(r["cut"])] for r in map(json.loads, b.decode().splitlines())]
        print(f"===PARTIAL {model.replace(' ', '')} {wave} {len(rows)} {base64.b64encode(gzip.compress(json.dumps(rows, separators=(',', ':')).encode(), 9)).decode()}", flush=True)


def jobs_of(pages: list[dict], wave: str) -> list[dict]:
    """every page of the list with its extracts, long ones first; the pages keep their order"""
    neutral, codes = wave == "n", "RL" if wave == "n" else "ORELF"
    say_ = {v: k for k, v in CODE.items()}
    return [dict(id=f"{p['id']}/{c}/{wave}", group=p["id"], text=P.prompt(p, say_[c], neutral), names=list(P.labels(p, neutral).values())) for p in pages for c in codes]


def start(chain: list[str], where, check: list[dict], latest: float) -> Reader | None:
    """the first model of the chain that stands in time and names a part on at least eight of the ten prompts of two development pages; latest: the minute after which it is of no use any more"""
    for name in chain:
        if now() > latest - SET["worth"]:
            return None
        folder = where(name, latest)
        if not folder:
            note("no files", model=name)
            continue
        r = Reader(name, folder)
        ready = r.wait("@@READY ", min(time.time() + 60 * SET["start"], at(latest)))
        if not ready:
            note("does not start", model=name, log=r.tail())
            r.close()
            continue
        note("stands", model=name, **ready)
        got = r.wave("check", check, now() + SET["check"], now() + SET["check"], min(SET["check_cap"], MODELS[name]["cap"]))
        ok = bool(got) and got["answered"] - got["no_name"] >= 0.8 * len(check)
        note("check on development pages", model=name, passed=ok, **(got or {}))
        if ok or REHEARSAL == "cpu":
            return r
        r.close()
    return None


def main() -> None:
    os.makedirs(WORK, exist_ok=True), os.makedirs(OUT, exist_ok=True)
    got = hashlib.sha256(open(f"{HERE}/PLAN.md", "rb").read()).hexdigest()
    if got != sys.argv[1]:
        raise SystemExit(f"PLAN.md in this folder has the hash {got[:16]}, asked for was {sys.argv[1][:16]}")
    STATUS.update(plan=got, rehearsal=REHEARSAL, clock=SET)
    guard = threading.Timer(60 * SET["total"] - (time.time() - T0), curfew)
    guard.daemon, guard.name = True, "curfew"
    guard.start()
    if not REHEARSAL:
        card = subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
        note("card", card=card)
        if "A100" not in card:
            raise SystemExit("this job is for an A100")
    main_pages, check_pages = json.load(open(f"{HERE}/pages_main.json")), json.load(open(f"{HERE}/pages_check.json"))
    check = jobs_of(check_pages, "a")

    install = None
    if REHEARSAL != "stub":
        install = subprocess.Popen(["bash", "-c", f"{sys.executable} -m pip install -q uv && {sys.executable} -m uv venv -q --python {sys.executable} {ENV} && {sys.executable} -m uv pip install -q --python {ENV}/bin/python -r {HERE}/frozen.txt "
                                    f"&& {ENV}/bin/python -c \"import vllm, torch; print(vllm.__version__, torch.__version__, torch.cuda.is_available())\""], stdout=open(f"{WORK}/install.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ) if REHEARSAL else clean_env(), start_new_session=True)       # on the shared machine pip keeps to the job's own folder
        CHILDREN.append(install)
    fetch = ("import sys, json\nfrom huggingface_hub import snapshot_download as g\nfor a in sys.argv[1:]:\n    n, i, r, w = a.split('|')\n"
             "    print('@@HAVE', json.dumps([n, g(i, revision=r, allow_patterns=['*.json', '*.txt', '*.model', '*.jinja', *w.split()])]), flush=True)")
    fetching: dict[str, subprocess.Popen] = {}

    def download(names: list[str]) -> None:
        p = subprocess.Popen([sys.executable, "-c", fetch, *[f"{n}|{MODELS[n]['id']}|{MODELS[n]['rev']}|{'' if REHEARSAL and n != 'qwen3-0.6b' else '*.safetensors'}" for n in names]], stdout=open(f"{WORK}/download.log", "a"), stderr=open(f"{WORK}/download.err", "a"), start_new_session=True)
        CHILDREN.append(p)
        fetching.update({n: p for n in names})

    def where(name: str, latest: float) -> str:
        """the folder of a model, as soon as its files are there; '' if two downloads fail or if they are not there when a start would be of no use any more"""
        if REHEARSAL == "stub":
            return HERE
        key = name.split(",")[0]
        for _ in range(2):
            if key not in fetching or fetching[key].poll() not in (None, 0):
                download([key])
            while now() < latest - SET["worth"]:
                over = fetching[key].poll() is not None
                have = [json.loads(x[7:]) for x in open(f"{WORK}/download.log").read().splitlines() if x.startswith("@@HAVE")]
                if any(n == key for n, _ in have):
                    return next(d for n, d in have if n == key)
                if over:
                    break
                time.sleep(0.5)
        return ""

    if REHEARSAL != "stub":
        download(["qwen3-30b-a3b", "qwen3-0.6b"] if REHEARSAL else ["qwen3-30b-a3b", "phi-4", "qwen3-32b"])

    strong, second = STRONG, SECOND
    if install:
        while install.poll() is None and now() < SET["engine"]:
            time.sleep(0.5)
        if install.poll() != 0:
            if install.poll() is None:
                os.killpg(install.pid, signal.SIGKILL)
            strong, second = WITHOUT
        note("vLLM", stands=install.poll() == 0, says=open(f"{WORK}/install.log").read()[-600:])

    def ask(r: Reader, wave: str, feed: float, end: float) -> tuple[Reader | None, bool, float]:
        """one wave; if the process breaks in the middle, the same model is started once more and gets the prompts that have no answer yet. (reader, is the wave whole?, its seconds)"""
        jobs, seconds = jobs_of(main_pages, wave), 0.0
        for turn in range(2):
            path = f"{WORK}/{r.base()}_{wave}.jsonl"
            done = {json.loads(x)["id"] for x in open(path, encoding="utf-8")} if os.path.exists(path) else set()
            got = r.wave(wave, [j for j in jobs if j["id"] not in done], feed, end)
            seconds += got["seconds"] if got else 0.0
            full = bool(got) and len(done) + got["answered"] == len(jobs)
            note(f"wave {wave}", model=r.name, whole=full, before=len(done), **(got or {"log": r.tail()}))
            if got:
                return r, full, seconds
            r.close()
            r = start([r.name], where, check, feed) if turn == 0 else None
            if r is None:
                break
        return None, False, 0.0

    r = start(strong, where, check, SET["late_feed"])
    if r is None and strong is STRONG:
        r = start(WITHOUT[0], where, check, SET["late_feed"])
    if r:
        STATUS["strong"] = r.name
        late = r.name != STRONG[0]                                                                # a replacement came later and reads more slowly: it gets the time of waves n and b, too
        r, whole, took = ask(r, "a", SET["late_feed" if late else "strong_feed"], SET["late_end" if late else "strong_end"])
        if whole and now() < SET["names_feed"]:
            r, whole, _ = ask(r, "n", SET["names_feed"], SET["names_end"])
            if whole and now() + 1.1 * took / 60 < SET["again_end"]:                                 # the second asking begins only if it can end
                r, _, _ = ask(r, "b", SET["again_feed"], SET["again_end"])
        if r:
            r.close()
    r = start(second, where, check, SET["second_feed"])
    if r:
        STATUS["second"] = r.name
        r, whole, _ = ask(r, "a", SET["second_feed"], SET["second_end"])
        if whole and now() < SET["last_feed"]:
            r, _, _ = ask(r, "n", SET["last_feed"], SET["last_end"])
        if r:
            r.close()
    for p in set(fetching.values()):
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
    guard.cancel()
    if OVER.is_set():                                                                             # the last guard was faster: it packs and ends
        time.sleep(3600)
    keep()
    note("end")


def keep() -> None:
    """what goes home: every answer with its name and counts; the whole text for the two lists of the main comparison, the end of it for the rest (the notebook holds about 2.5 MB)"""
    for f in sorted(os.listdir(WORK)):
        if f.endswith(".jsonl") and not f.endswith("_jobs.jsonl"):
            with open(f"{WORK}/{f}", encoding="utf-8") as src, open(f"{OUT}/{f}", "w", encoding="utf-8") as dst:
                for x in src:
                    r = json.loads(x)
                    if r["id"].split("/")[1:] not in (["R", "a"], ["L", "a"]) and len(r["text"]) > 700:
                        r["text"], r["left_out"] = r["text"][-600:], len(r["text"]) - 600
                    dst.write(json.dumps(r, ensure_ascii=False) + "\n")
        elif f.endswith(".log"):
            shutil.copy(f"{WORK}/{f}", f"{OUT}/{f}") if os.path.getsize(f"{WORK}/{f}") < 200_000 else open(f"{OUT}/{f}", "w").write(open(f"{WORK}/{f}", errors="replace").read()[-200_000:])


if __name__ == "__main__":
    main()
