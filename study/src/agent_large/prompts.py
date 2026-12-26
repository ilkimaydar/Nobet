"""The words of the agent test DC-50. One page, five extracts, two ways to name the parts; everything that a model reads is made here, from the records of pages.py.
Same head, same words per line, same question in all extracts. Only the lines shown, their order, and the half sentence that names the order differ."""
from __future__ import annotations

EXTRACTS = ("everything", "rule list", "our list", "our order, no cut", "as many loudest")
ORDER = {"time": "by the time of their first alarm, earliest first", "loud": "by their largest deviation, largest first", "ours": "by a score learned from earlier incidents of this system, highest first"}
SYSTEM = {"net26": "a company network with eight sites. A site has two border routers (br), two core routers (cr), a firewall (fw), three servers (service-vm) and a user machine (traffic-vm)",
          "rca100": "a web shop for telescopes", "sock23": "a web shop for socks",
          "a25": "an online shop", "bank": "a bank's payment platform", "isp": "a telecom company's service platform", "market1": "an online shop", "market2": "an online shop",
          "ob": "an online shop", "ss": "a web shop for socks", "tt": "a train ticket service", "ts": "a train ticket service", "hs": "a hotel booking service", "otel-demo": "a web shop for telescopes"}
TOOLS = ("chaos", "stress", "generator-mesh-demo")                                               # programs of the experimenters: their names would tell of the experiment


def shown(page: dict, extract: str) -> list[int]:
    """The lines of an extract, in the order in which they are printed."""
    n = len(page["ours_on"])
    return {"everything": page["time"], "rule list": page["loud"][: page["n_rule"]], "our list": page["ours_on"], "our order, no cut": page["ours"], "as many loudest": page["loud"][:n]}[extract]


def order_of(extract: str) -> str:
    return "time" if extract == "everything" else "loud" if extract in ("rule list", "as many loudest") else "ours"


def labels(page: dict, neutral: bool) -> dict[str, str]:
    """real name -> printed name. Named: as in the recording, but for the tools of the experimenters. Neutral: part-01, part-02, ... in the random order of the page's list of names."""
    if neutral:
        return {n: f"part-{i:02d}" for i, n in enumerate(page["names"], 1)}
    out, k = {}, 0
    for n in page["names"]:
        if any(t in n for t in TOOLS):
            k += 1
            out[n] = f"helper-{k}"
        else:
            out[n] = n
    return out


def prompt(page: dict, extract: str, neutral: bool = False) -> str:
    say, rows = labels(page, neutral), shown(page, extract)
    what = "a system of services and machines" if neutral else SYSTEM[page["system"].split()[-1]]
    return (f"You are the on-call engineer of {what}. These are all its parts: {', '.join(say[n] for n in page['names'])}.\n"
            f"At 12:00:00 you were paged, because users see slow or failing requests at {say[page['asked']]}. Exactly one part is broken and causes this. Parts that depend on it can raise alarms too, and some alarms have nothing to do with it.\n\n"
            f"It is 12:01:00 now. This is an extract of the alarms since 11:50:00, one line for each part shown: the time of its first alarm and, for every signal, by how many standard deviations it was off its normal value. The lines are sorted {ORDER[order_of(extract)]}.\n"
            + "".join(f"- {say[page['lines'][j][0]]}, {page['lines'][j][1]}\n" for j in rows)
            + f"The extract shows {len(rows)} of the {len(page['lines'])} parts that raised alarms.\n\n"
            "Which part is broken? Think it over in a few sentences. Then finish with one line of this form, with the exact name of one part:\nAnswer: <name>")
