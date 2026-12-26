"""Draws the figures of the paper from the files in results/. Run it again whenever a result changes: python3 -B figs/make_figures.py [name ...]
One function per figure; the numbers come from results/, never typed here. Blue is always our list, dark red always the faulty service."""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs       # noqa: E402

RES = os.path.join(HERE, "..", "results_nobet", "tables")
OURS, FAULT = fs.SLOTS[0]["color"], fs.SLOTS[3]["color"]
fs.SLOTS[3] = fs.SLOTS[3] | dict(color="#4a4a4a", fill="#4a4a4a", ls="-")                 # from here on the fourth series is the fixed rule: dark grey, solid, diamond; dark red stays with the faulty service (the figure check, DC-G06)
DOT = "#b9b9b9"
STATUS = os.environ.get("DC_STATUS", "trial")                      # scripts/finish.py sets "final" when the last test is in
WORD = {"processor": "processor use", "memory": "memory use", "disk": "disk traffic", "sockets": "open sockets", "latency": "response time", "errors": "error rate", "load up": "request rate", "load down": "request rate", "stopped": "processor use"}


class Marks:
    """Marks that were drawn one by one, as one series of the figure's audit file: the values are read from the finished marks, so that the audit compares what is drawn with the raw rows."""
    def __init__(self, ax, name):
        self.names, self.drawn = [], []
        fs._reg(ax)["lines"].append((name, self))

    def add(self, name, mark):
        self.names.append(name)
        self.drawn.append(mark[0] if isinstance(mark, (list, tuple)) else mark)

    get_xdata = lambda self: self.names                                                    # noqa: E731
    get_ydata = lambda self: [float(m.get_xdata()[0]) for m in self.drawn]                 # noqa: E731
    get_color, get_linestyle, get_marker = (lambda self: self.drawn[0].get_color()), (lambda self: "None"), (lambda self: self.drawn[0].get_marker())


def named(ax, name):
    """gives the last line of a panel a name of its own in the audit file; the legend keeps the plain name"""
    q = fs._reg(ax)["lines"]
    q[-1] = (name, q[-1][1])


def rows(name):
    with open(os.path.join(RES, name), newline="") as f:
        return list(csv.DictReader(f))


def case():
    return json.load(open(os.path.join(RES, "case.json")))


def plain(service):
    """ts-admin-travel-service -> admin-travel"""
    return service.removeprefix("ts-").removesuffix("-service").replace("ui-dashboard", "dashboard")


def nth(k):
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


def when(sec):
    s = int(round(float(sec)))
    return f"{-s} s before" if s < 0 else f"{s} s after" if s > 0 else "the page"


def page():
    """Fig. 1: every alarm near the page, and the lines of the list."""
    from matplotlib.patches import FancyBboxPatch
    al, c = rows("case_alarms.csv"), case()
    x = np.array([float(r["seconds_from_page"]) for r in al])
    top = 1500.0
    y = np.minimum(np.array([float(r["deviations"]) for r in al]), top)
    line = np.array([r["line"] == "True" for r in al])
    listed = np.array([r["on_list"] == "True" for r in al]) & line
    bad = np.array([r["faulty"] == "True" for r in al]) & line
    share = {r["service"]: float(r["share"]) for r in rows("case_services.csv")}
    L = sorted((al[k] for k in np.flatnonzero(listed)), key=lambda r: -share[r["service"]])            # the order in which the agent reads: largest share first (Section 4.3)
    box, plot = 0.38 + 0.18 * len(L), 1.26                                      # inches: the list, the plot
    H = box + plot + 0.51
    fs.use()
    fig = fs.plt.figure(figsize=(fs.COLUMN, H), layout="none")
    ax = fig.add_axes((0.135, (box + 0.44) / H, 0.855, plot / H))
    ax.axvspan(0, 60, color="#f1f1f1", lw=0, zorder=0)
    gone = y >= top
    shown = listed & ~gone
    ax.scatter(x[~shown & ~gone], y[~shown & ~gone], s=7, color=DOT, linewidths=0, zorder=2)
    ax.scatter(x[shown & ~bad], y[shown & ~bad], s=28, color=OURS, edgecolors="white", linewidths=0.6, zorder=5)
    ax.scatter(x[bad], y[bad], s=36, marker="D", color=FAULT, edgecolors="white", linewidths=0.6, zorder=6)
    ax.set_yscale("log")
    ax.set_ylim(3.6, 2600)
    ax.set_xlim(-612, 70)
    ax.set_yticks([4, 10, 100, 1000], ["4", "10", "100", "1000"])
    ax.minorticks_off()
    ax.set_xticks([-600, -480, -360, -240, -120, 0, 60], ["\u221210", "\u22128", "\u22126", "\u22124", "\u22122", "0", "1"])
    ax.set_xlabel("Minutes before and after the page", labelpad=1)
    for k, at in zip(sorted(np.flatnonzero(gone), key=lambda k: x[k]), (-14, 6)):                      # moved apart by a few seconds, so that both can be seen
        ax.scatter([at], [top], s=30, marker="^", color=OURS if listed[k] else "#8f8f8f", edgecolors="white", linewidths=0.6, zorder=6)
    ax.set_ylabel("Deviation (s.d.)", labelpad=1)
    w = -c["seconds_after_fault"]
    ax.plot([w, w], [3.6, 330], color=fs.INK, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.text(w - 8, 290, "fault begins", ha="right", va="center", fontsize=8)
    r = al[int(np.flatnonzero(bad)[0])]
    ax.annotate("route", (float(r["seconds_from_page"]), float(r["deviations"])), xytext=(5.5, 1), textcoords="offset points", ha="left", va="center", fontsize=8, fontweight="bold", color=FAULT, zorder=8)
    far = [plain(al[k]["service"]) for k in np.flatnonzero(gone)]
    ax.annotate("victims: errors at " + " and ".join(sorted(far)) + ",\nfar beyond the axis", (min(x[gone]), top), xytext=(-140, 1250), fontsize=8, ha="right", va="center", linespacing=1.1, arrowprops=dict(arrowstyle="-", color=fs.SOFT, lw=0.7, shrinkB=4), zorder=8)
    bx = fig.add_axes((0, 0, 1, box / H))                                       # the list, as the agent gets it
    bx.set_xlim(0, fs.COLUMN)
    bx.set_ylim(0, box)
    bx.axis("off")
    bx.add_patch(FancyBboxPatch((0.04, 0.03), 3.42, box - 0.08, boxstyle="round,pad=0,rounding_size=0.04", facecolor="#f7f8fe", edgecolor=OURS, linewidth=0.9))
    bx.text(0.12, box - 0.18, f"The reading list: {len(L)} of {c['services']} lines", fontsize=8.5, fontweight="bold", va="center")
    for i, r in enumerate(L):
        yy, f = box - 0.385 - 0.18 * i, r["faulty"] == "True"
        bx.plot([0.15], [yy], marker="D" if f else "o", ms=4.6 if f else 4.4, color=FAULT if f else OURS, mec="white", mew=0.5)
        kw = dict(fontsize=8, va="center_baseline", fontweight="bold" if f else "normal")
        d = float(r["deviations"])
        bx.text(0.27, yy, plain(r["service"]), **kw)
        bx.text(0.90, yy, f"{WORD[r['signal']]} {'up' if r['rose'] == 'True' else 'down'}", **kw)
        bx.text(2.52, yy, f"{'>1000' if d > 1000 else format(d, '.0f')} s.d.", ha="right", **kw)
        bx.text(3.38, yy, when(r["seconds_from_page"]), ha="right", **kw)
    fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "page"), status="final", label="fig:page",
            data=dict(alarms=len(al), lines=len(L), services=c["services"], written_as_larger_than=1000, points=[dict(seconds_from_page=float(r["seconds_from_page"]), deviations=float(r["deviations"]), on_list=bool(l), faulty=bool(b), service=r["service"], signal=r["signal"]) for r, l, b in zip(al, listed, bad)]),
            alt="Scatter plot of all alarms from ten minutes before the page to one minute after it, by time and by size of the deviation. Nearly all are grey, and most are older than the beginning of the fault. Four are marked as lines on the list, among them the response time of the route service, which is the faulty one. The two largest are errors of the dashboard and of the travel service, far beyond the axis. Below, the four lines of the list as text, the route service first.")


def method():
    """Fig. 2: every service once supposed to be the cause, with the numbers of the running case."""
    from matplotlib.patches import Rectangle
    al, sv, un, c = rows("case_alarms.csv"), rows("case_services.csv"), rows("case_units.csv"), case()
    n = c["units"]
    read = [r for r in sv if r["on_list"] == "True"]
    rest = [r for r in sv if r["on_list"] != "True"]
    pick = [next(r for r in rest if r["service"] == s) for s in ("ts-admin-travel-service", c["asked_by"], "ts-station-service")]
    show = sorted(read, key=lambda r: (-int(r["at_or_below"]), -float(r["share"]))) + pick
    names = {r["service"] for r in show}
    head = {"processor": "processor", "memory": "memory", "disk": "disk", "sockets": "sockets", "latency": "resp. time", "errors": "errors", "load up": "load", "load down": "load", "stopped": "stopped"}
    size = {}                                                                   # largest deviation of each service and signal
    for r in al:
        size[r["service"], r["signal"]] = max(size.get((r["service"], r["signal"]), 0.0), float(r["deviations"]))
    sig = [k for k in ("processor", "memory", "disk", "sockets", "latency", "errors", "stopped") if any((s, k) in size for s in names)]
    rankers = ("BARO", "N-Sigma", "CIE")
    rh = 0.186
    H = 0.71 + rh * (len(show) + 1)
    fs.use()
    fig = fs.plt.figure(figsize=(fs.PAGE, H), layout="none")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, fs.PAGE)
    ax.set_ylim(0, H)
    ax.axis("off")
    t = lambda x, y, z, **k: ax.text(x, y, z, **(dict(fontsize=8, va="center_baseline", ha="center", color=fs.INK, zorder=6) | k))      # noqa: E731
    x0, cw = 0.95, 0.465
    xs = [x0 + cw * i for i in range(len(sig))]
    rx = [xs[-1] + cw + 0.05 + 0.43 * i for i in range(3)]
    top = H - 0.52
    ys = [top - rh * i - (0.09 if i >= len(read) else 0) for i in range(len(show))]
    t(0.05, H - 0.09, "(a) Facts: largest deviation (s.d.), place given by published rankers", ha="left", fontsize=8.5)
    for x, k in zip(xs, sig):
        t(x + cw / 2, H - 0.29, head[k], color=fs.SOFT)
    for x, k in zip(rx, rankers):
        t(x + 0.215, H - 0.29, k, color=fs.SOFT)
    most = max(float(r[f"points {k}"]) for r in show for k in sig)
    for r, y in zip(show, ys):
        f = r["faulty"] == "True"
        t(0.05, y, plain(r["service"]) + (" (page)" if r["service"] == c["asked_by"] else ""), ha="left", fontweight="bold" if f else "normal")
        for x, k in zip(xs, sig):
            d = size.get((r["service"], k))
            u = max(0.0, float(r[f"points {k}"])) / most
            ax.add_patch(Rectangle((x + 0.012, y - rh / 2 + 0.012), cw - 0.024, rh - 0.024, facecolor="#ffffff" if d is None else str(round(0.96 - 0.36 * u, 3)), edgecolor="#e2e2e2" if d is None else "none", linewidth=0.5, zorder=2))
            if d is not None:
                t(x + cw / 2, y, ">1000" if d > 1000 else f"{d:.0f}", fontweight="bold" if f else "normal")
        for x, k in zip(rx, rankers):
            t(x + 0.215, y, nth(int(r[f"place {k} 300"])), fontweight="bold" if f else "normal")
    left = rx[-1] + 0.43 + 0.14
    right = fs.PAGE - 1.06
    lo, hi = ys[-1] - 0.14, ys[0] + 0.13
    bx = fig.add_axes((left / fs.PAGE, lo / H, (right - left) / fs.PAGE, (hi - lo) / H))
    bx.set_xscale("log")
    xmin = 6e-4
    bx.set_xlim(xmin, 1.35)
    bx.set_ylim(lo, hi)
    bx.set_yticks([])
    bx.set_xticks([0.001, 0.01, 0.1, 1], ["0.001", "0.01", "0.1", "1"])
    bx.minorticks_off()
    bx.spines["left"].set_visible(False)
    bx.set_xlabel("Share of the cause on its page (log scale)", labelpad=1)
    t(left, H - 0.09, "(b) Share, if it is the cause", ha="left", fontsize=8.5)
    t(left, H - 0.29, f"ticks: the causes of {n - 1} closed kinds", ha="left", color=fs.SOFT)
    data = []
    for r, y in zip(show, ys):
        f, on = r["faulty"] == "True", r["on_list"] == "True"
        T = [(float(u["share"]), u["unit"] == "new page") for u in un if u["supposed"] == r["service"]]
        mine = next(v for v, new in T if new)
        others = [v for v, new in T if not new]
        assert sum(v <= mine + 1e-9 for v, _ in T) == int(r["at_or_below"])
        bx.plot([xmin, 1.35], [y, y], color="#e6e6e6", lw=0.6, zorder=1)
        for v in others:
            low = v <= mine + 1e-9
            bx.plot([v, v], [y - 0.055, y + 0.055], color=fs.INK if low else "#a9a9a9", lw=1.1 if low else 0.9, zorder=3 if low else 2, solid_capstyle="butt")
        bx.plot([max(mine, xmin * 1.12)], [y], marker=("D" if f else "o") if mine > xmin else "<", ms=5.4 if f else 5.2, color=FAULT if f else OURS if on else "#8f8f8f", mec="white", mew=0.6, zorder=5)
        data.append(dict(service=r["service"], share=mine, closed=others, at_or_below=int(r["at_or_below"]), support=float(r["support_A"]), read=on, faulty=f, deviation={k: size.get((r["service"], k)) for k in sig}, places={k: int(r[f"place {k} 300"]) for k in rankers}))
    cx = right + 0.12
    t(cx, H - 0.09, "(c) Support", ha="left", fontsize=8.5)
    t(cx, H - 0.29, "shares \u2264 mark", ha="left", color=fs.SOFT)
    for r, y in zip(show, ys):
        f, on = r["faulty"] == "True", r["on_list"] == "True"
        t(cx + 0.52, y, f"{r['at_or_below']} of {n}", ha="right", fontweight="bold" if f else "normal", color=fs.INK if on else fs.SOFT)
        t(cx + 0.90, y, "read" if on else "\u2013", ha="right", fontweight="bold" if f else "normal", color=OURS if on else fs.SOFT)
    cut = (ys[len(read) - 1] + ys[len(read)]) / 2
    ax.plot([0.05, left - 0.08], [cut, cut], color=fs.INK, lw=0.8, ls=(0, (4, 2.4)), zorder=1)
    bx.axhline(cut, color=fs.INK, lw=0.8, ls=(0, (4, 2.4)), zorder=1)
    ax.plot([right + 0.02, fs.PAGE - 0.04], [cut, cut], color=fs.INK, lw=0.8, ls=(0, (4, 2.4)), zorder=1)
    t(0.05, ys[-1] - rh, f"... and {len(sv) - len(show)} more services, each with at most {max(int(r['at_or_below']) for r in rest)} of {n}", ha="left", color=fs.SOFT)
    fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "method"), status="final", label="fig:method", data=dict(services=data, units=n, closed_kinds=n - 1, not_shown=len(sv) - len(show), written_as_larger_than=1000),
            alt="A table with one row per service and three parts. The first part shows the largest deviation of every signal and the place that three published rankers give to the service. The second part shows, on a logarithmic axis, the share that the service reaches when it is supposed to be the cause, as a mark, among the shares that the causes of 26 closed kinds reach, as ticks. The third part counts how many of the 27 shares are as low. The route service and the travel service have nine, the security service four, the order service three; these four are read. All others have at most two and are not read.")


class Cells(Marks):
    """Numbers in tinted cells as one series of the audit file: the values from which tint and text were made."""
    get_ydata = lambda self: list(self.drawn)                                              # noqa: E731
    get_color, get_linestyle = (lambda self: OURS), (lambda self: "None")
    get_marker = lambda self: f"cells of column {self.column}"                             # noqa: E731


def main():
    """Fig. 3: lines of our list relative to the fixed rule on every system, and what the closed incidents teach there about the rankers."""
    R = [r for r in rows("opened_ratio.csv") if r["against"].startswith("rule: largest")]
    trust = {r["key"]: r for r in rows("opened_trust.csv")}
    fusion = {r["key"]: r for r in rows("opened_ratio.csv") if "fusion" in r["against"]}
    groups = [("Last test", [r for r in R if r["role"] == "last test"]), ("Second test", [r for r in R if r["role"] == "second test"]),
              ("Development", sorted([r for r in R if r["role"] == "development"], key=lambda r: -int(r["kinds"])))]
    rh, n = 0.127, sum(len(g) for _, g in groups)
    H = 0.60 + rh * n + 0.16 * len(groups)
    fs.use()
    fig = fs.plt.figure(figsize=(fs.PAGE, H), layout="none")
    top, bottom = H - 0.21, 0.36
    y, ys, heads = top - 0.08, [], []
    for name, g in groups:
        heads.append((y, name))
        y -= 0.142
        for r in g:
            ys.append((y, r, name))
            y -= rh
        y -= 0.018
    lo = ys[-1][0] - 0.085
    side = fig.add_axes((0, 0, 1, 1))
    side.set_xlim(0, fs.PAGE)
    side.set_ylim(0, H)
    side.axis("off")
    x1, x2, x3, wide = 2.42, 5.10, 5.44, 0.55
    three = ("BARO", "N-Sigma", "CIE")
    x4 = x3 + wide * len(three)
    ax = fig.add_axes((x1 / fs.PAGE, lo / H, (x2 - x1) / fs.PAGE, (top - lo) / H))
    bx = fig.add_axes((x3 / fs.PAGE, lo / H, (x4 - x3) / fs.PAGE, (top - lo) / H))
    t = lambda x, v, z, **k: side.text(x, v, z, **(dict(fontsize=8, va="center_baseline", ha="right", color=fs.INK) | k))      # noqa: E731
    for v, z in heads:
        t(0.05, v, z, ha="left", fontweight="bold")
    t(1.64, H - 0.09, "kinds", color=fs.SOFT)
    t(2.33, H - 0.09, "ours / rule", color=fs.SOFT)
    t(x1, H - 0.09, "(a) Our lines divided by the loudest-first rule\u2019s", ha="left", fontsize=8.5)
    t(x3, H - 0.09, "(b) Lead of the cause", ha="left", fontsize=8.5)
    for i, k in enumerate(three):
        bx.text(i + 0.5, heads[0][0], k, fontsize=8, ha="center", va="center_baseline", color=fs.SOFT)
    data, drawn, cells = [], {k: Marks(ax, k) for k in ("ours / rule", "fusion / rule")}, {k: Cells(bx, k) for k in three}
    for i, k in enumerate(three):
        cells[k].column = i + 1
    for v, r, name in ys:
        t(0.05, v, r["system"], ha="left")
        t(1.64, v, r["kinds"])
        t(2.33, v, f"{float(r['ours']):.1f} / {float(r['other']):.1f}")
        a, b, c = float(r["ratio"]), float(r["low"]), float(r["high"])
        f = a / float(fusion[r["key"]]["ratio"]) if r["key"] in fusion else None                 # lines of the fusion divided by those of the rule; none where the recording begins too late for the rankers
        if f:
            drawn["fusion / rule"].add(r["key"], ax.plot([f], [v], marker="|", ms=6.5, mew=1.4, color="#8f8f8f", zorder=3))
        ax.plot([b, c], [v, v], color=OURS, lw=1.3, zorder=4, solid_capstyle="butt")
        drawn["ours / rule"].add(r["key"], ax.plot([a], [v], marker="o", ms=4.8, color=OURS, mec="white", mew=0.6, zorder=5))
        d = dict(system=r["system"], role=name, kinds=int(r["kinds"]), ours=float(r["ours"]), rule=float(r["other"]), ratio=a, low=b, high=c, fusion_to_rule=round(f, 4) if f else "")
        w = [float(trust[r["key"]][k.replace("-", "_")]) for k in three]
        for i, (k, q) in enumerate(zip(three, w)):                                               # one decimal; the largest value of a row in bold, ties at the printed precision included
            shade = min(5, int(q / 0.5)) if q >= 0.05 else None
            bx.add_patch(fs.mpl.patches.Rectangle((i, v - rh / 2), 1, rh, facecolor="white" if shade is None else fs.RAMP[shade], edgecolor="white", lw=0.8, zorder=2))
            z = f"{q:.1f}".replace("-0.0", "0.0").replace("-", "\u2212")
            bx.text(i + 0.5, v, z, fontsize=8, ha="center", va="center_baseline", fontweight="bold" if round(q, 1) == round(max(w), 1) else "normal", color="white" if shade is not None and shade >= 4 else fs.INK, zorder=4)
            cells[k].add(r["key"], q)
            d[k] = q
        data.append(d)
    for q in (ax, bx):
        q.set_ylim(lo, top)
        q.set_yticks([])
        q.spines["left"].set_visible(False)
    for v, _, _ in ys:
        ax.axhline(v, color="#ececec", lw=0.6, zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(0.085, 5.2)
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"])
    ax.minorticks_off()
    ax.axvline(1, color=fs.INK, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.set_xlabel("Ratio, log scale (below 1: our list is shorter)", labelpad=1)
    bx.set_xlim(0, len(three))
    bx.set_xticks([])
    bx.spines["bottom"].set_visible(False)
    t((x3 + x4) / 2, 0.152, "Points above the healthy services", ha="center", fontsize=8.5)
    hand = [fs.plt.Line2D([], [], marker="o", color=OURS, lw=1.3, ms=4.8, mec="white", label="our list"), fs.plt.Line2D([], [], marker="|", color="#8f8f8f", lw=0, ms=6.5, mew=1.4, label="the three rankers fused")]
    fig.add_artist(fs.mpl.legend.Legend(fig, hand, [h.get_label() for h in hand], loc="lower left", bbox_to_anchor=(0.03 / fs.PAGE, 0.06 / H), ncols=2, columnspacing=1.0, handletextpad=0.4, handlelength=1.4, borderaxespad=0))
    fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "main"), data=data, status=STATUS, label="fig:main",
            alt="One row per system in three groups: last test, second test, development. The first part gives the number of kinds and the lines per page of our list and of the loudest-first rule. The second part shows the ratio of the two with its interval on a logarithmic axis; the ratios of the seen systems lie below one, most between 0.1 and 0.6. The third part gives in tinted cells by how many points the scores of BARO, N-Sigma and CIE put the cause above the healthy services; which ranker leads differs from system to system, and in the telecom system none of them does.")


def steps(ax, right):
    """pale lines where the bound allows one more missed cause: nineteen and twenty-nine closed kinds"""
    for K in (19, 29):
        if K < right:
            ax.axvline(K, color="#cfd3e6", lw=1.0, zorder=0.5)


def curve():
    """Fig. 4: lines against the number of closed kinds, and the forecast of the length. Train Ticket and the weights learned elsewhere stand in Fig. S2."""
    v, name, role, band = {}, {}, {}, {}
    for r in rows("opened_curve.csv"):
        v.setdefault((r["key"], r["method"]), {})[int(r["closed_kinds"])] = float(r["lines"])
        name[r["key"]], role[r["key"]] = r["system"], r["role"]
        if r["method"] == "own points":
            band[r["key"], int(r["closed_kinds"])] = float(r["low"]), float(r["high"])                       # middle 80 percent of the single records
    own, rule, start, other = "own points", "rule: largest deviation first", "equal points", "points from elsewhere"
    single, short = ["net26", "a25"], {"net26": "AIOps 2026", "a25": "AIOps 2025"}
    fig, ax = fs.new("page", 1.92, 1, 4, gridspec_kw=dict(width_ratios=[1.15, 1.15, 1.05, 1.0]))
    a, G, out = ax[0], {}, []
    for k in dict.fromkeys(k for k, _ in v):
        x = sorted(v[k, own])
        y = [v[k, own][m] / v[k, rule][m] for m in x]
        last = role[k] == "last test"                                                                        # all three systems of the last test are dashed, the seen systems are gray
        mark = "#5a5a5a" if k == "a25" else fs.INK if last else None
        a.plot(x, y, color=mark or "#c2c2c2", lw=1.1 if mark else 0.8, ls=(0, (4, 1.5)) if last else "-", marker=None if len(x) > 1 else "_", ms=5, zorder=3 if mark else 2)
        for m, w in zip(x, y):
            if 20 in v[k, own] and m <= 20 and role[k] != "last test":                            # the mean is taken over the same opened systems at every number of kinds
                G.setdefault(m, []).append(w)
        out += [dict(panel="a", system=name[k], method="our list / fixed rule", closed_kinds=m, value=round(w, 4)) for m, w in zip(x, y)]
    gx = sorted(G)
    assert len({len(G[m]) for m in gx}) == 1
    gy = [float(np.exp(np.mean(np.log(G[m])))) for m in gx]
    fs.register(start, other, rule, ours=own)
    fs.line(a, gx, gy, name=own)
    named(a, "(a) mean of the opened systems")
    t = lambda q, u, w, z, col=fs.INK, **k: q.text(u, w, z, **(dict(color=col, fontsize=8, va="center", ha="left", linespacing=1.0, zorder=8) | k))      # noqa: E731
    t(a, 22.5, gy[-1] * 0.98, f"mean of {len(G[20])}\nsystems", OURS, fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85))
    t(a, 60, 1.62, "AIOps 2025", "#5a5a5a", ha="center")
    t(a, 104, 0.40, "AIOps\n2026", ha="right")
    out += [dict(panel="a", system=f"mean of {len(G[m])}", method="our list / fixed rule", closed_kinds=m, value=round(w, 4)) for m, w in zip(gx, gy)]
    a.axhline(1, color=fs.INK, lw=0.9, ls=(0, (3, 2)), zorder=1.5)
    a.set_yscale("log")
    a.set_ylim(0.1, 2.2)
    a.set_yticks([0.125, 0.25, 0.5, 1, 2], ["1/8", "1/4", "1/2", "1", "2"])
    a.set_ylabel("Lines, ours / rule")
    fs.panel(a, "a", "All systems")
    for b, l, k in zip(ax[1:3], "bc", single):
        for m in (rule, start, own):
            x = sorted(v[k, m])
            lo, hi = zip(*[band[k, q] for q in x]) if m == own else (None, None)
            fs.line(b, x, [v[k, m][q] for q in x], lo, hi, name=m)
            named(b, f"({l}) {m}")
            out += [dict(panel=l, system=name[k], method=m, closed_kinds=q, value=round(v[k, m][q], 4)) | (dict(low=band[k, q][0], high=band[k, q][1]) if m == own else {}) for q in x]
        b.set_ylim(0, None)
        fs.panel(b, l, short[k])
    ax[1].set_ylabel("Lines per page")
    t(ax[1], 9, 3.4, "fewer is better", fs.SOFT)
    look = lambda m: fs.look(m)                                                                                            # noqa: E731
    keys = [fs.plt.Line2D([], [], color=look(m)["color"], ls=look(m)["ls"], marker=look(m)["marker"], ms=4.4, mec="white", mew=0.6, lw=1.8 if m == own else 1.3, label=s) for m, s in ((rule, "loudest first"), (start, "nothing learned"), (own, "our list"))]
    ax[2].legend(handles=keys, loc="lower left", bbox_to_anchor=(0.0, 0.0), borderaxespad=0.3, handletextpad=0.5, labelspacing=0.25, handlelength=2.0, framealpha=0.9)
    for b in ax[:3]:
        right = 100 if b is not ax[2] else 60
        b.set_xscale("log")
        b.set_xlabel("Closed kinds")
        b.set_xlim(8.2, 1.18 * right)
        b.set_xticks([9, 19, 29, 50] + ([100] if right == 100 else []), ["9", "19", "29", "50"] + (["100"] if right == 100 else []))
        b.minorticks_off()
        if b is not a:
            b.yaxis.set_major_locator(fs.mpl.ticker.MaxNLocator(nbins=4, integer=True, steps=[1, 2, 5, 10]))
        fs.grid(b)
        steps(b, 1.18 * right)
    d, by = ax[3], {}
    for r in rows("opened_ahead.csv"):
        by.setdefault((r["key"], int(r["closed_kinds"])), []).append((float(r["expected"]), float(r["came"])))
    for what, col, mk, z in (("few", "#a9a9a9", "o", 3), ("many", OURS, "o", 4), ("last", fs.INK, "^", 5)):
        P = [(float(np.exp(np.mean(np.log([e for e, _ in w])))), float(np.exp(np.mean(np.log([c for _, c in w])))), k, m) for (k, m), w in by.items() if what == ("last" if role[k] == "last test" and m >= 20 else "many" if m >= 20 else "few")]
        d.scatter([p[0] for p in P], [p[1] for p in P], s=15 if mk == "o" else 17, marker=mk, color=col, edgecolors="white", linewidths=0.4, zorder=z, label=f"forecast, {what}")
        out += [dict(panel="forecast", system=name[k], method="lines that came", closed_kinds=m, forecast=round(e, 4), value=round(c, 4)) for e, c, k, m in P]
    top = 80
    d.plot([0.8, top], [0.8, top], color=fs.INK, lw=0.9, ls=(0, (3, 2)), zorder=1)
    d.set_xscale("log")
    d.set_yscale("log")
    d.set_xlim(0.85, top)
    d.set_ylim(0.85, top)
    d.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    d.set_yticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    d.minorticks_off()
    d.set_xlabel("Lines forecast")
    d.set_ylabel("Lines that came")
    for q, (mk, col, w) in enumerate((("o", "#a9a9a9", "9 to 19 kinds"), ("o", OURS, "20 and more"), ("^", fs.INK, "20 and more,\nlast test"))):
        d.plot([0.075], [0.935 - 0.105 * q], marker=mk, ms=4.4, color=col, mec="white", mew=0.5, transform=d.transAxes, zorder=7)
        t(d, 0.13, 0.935 - 0.105 * q - 0.041 * w.count("\n"), w, transform=d.transAxes, bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.8))
    fs.panel(d, "d", "Forecast")
    fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "curve"), data=out, status=STATUS, label="fig:curve",
            alt="Four panels in a row. The first shows the lines of our list divided by those of the loudest-first rule against the number of closed kinds, one line per system, dashed for the three systems of the last test, and the mean of nine seen systems in blue. The next two show lines per page on AIOps 2026 and AIOps 2025 for our list, the start without learning and the loudest-first rule, with pale vertical lines at 19 and 29 closed kinds, where the lists become shorter in a step. The last compares forecast and actual lengths on logarithmic axes; with twenty and more closed kinds the points lie at or a little below the diagonal, with fewer kinds clearly below it.")
    print("panels 4")


def intime():
    """Fig. 5: share of the faulty services on the list in the order of time, system by system."""
    from scipy.stats import binomtest
    R = rows("opened_time.csv")
    groups = [(n, [r for r in R if r["role"] == n.lower()]) for n in ("Last test", "Second test", "Development")]
    rh, n = 0.129, len(R) + 1
    H = 0.62 + rh * n + 0.15 * len(groups)
    fs.use()
    fig = fs.plt.figure(figsize=(fs.COLUMN, H), layout="none")
    side = fig.add_axes((0, 0, 1, 1))
    side.set_xlim(0, fs.COLUMN)
    side.set_ylim(0, H)
    side.axis("off")
    top, y, ys, data = H - 0.22, H - 0.29, [], []
    t = lambda x, v, z, **k: side.text(x, v, z, **(dict(fontsize=8, va="center_baseline", ha="right", color=fs.INK) | k))      # noqa: E731
    both = [r for r in R if r["role"] != "last test"]
    total = dict(system=f"{len(both)} seen systems", **{c: sum(int(r[c]) for r in both) for c in ("new", "A_new", "pages", "both")})
    for name, g in groups:
        t(0.03, y, name, ha="left", fontweight="bold")
        y -= 0.134
        for r in g:
            ys.append((y, r))
            y -= rh
        y -= 0.018
    y -= 0.02
    ys.append((y, total))
    lo = y - 0.10
    x1, a0 = 2.02, 0.2
    ax = fig.add_axes((x1 / fs.COLUMN, lo / H, (fs.COLUMN - x1 - 0.06) / fs.COLUMN, (top - lo) / H))
    t(1.55, H - 0.10, "first", color=fs.SOFT)
    t(1.94, H - 0.10, "all", color=fs.SOFT)
    t(x1, H - 0.10, "Causes caught (%)", ha="left", fontsize=8.5)
    drawn = {"D": Marks(ax, "first incidents, first list"), "o": Marks(ax, "all pages, both lists")}
    for v, r in ys:
        big = r is total
        t(0.03, v, r["system"].replace("Online Boutique", "Boutique").replace("Train Ticket, OpenRCA 2.0", "Train Ticket"), ha="left", fontweight="bold" if big else "normal")
        for x, a, b, col, mk, up in ((1.55, int(r["A_new"]), int(r["new"]), "#8f8f8f", "D", 0.027), (1.94, int(r["both"]), int(r["pages"]), OURS, "o", -0.027)):
            t(x, v, str(b), fontweight="bold" if big else "normal")
            if b:
                ci = binomtest(a, b).proportion_ci(0.95, "exact")
                assert ci.low > a0, (r["system"], ci.low, "the axis would cut this interval")
                ax.plot([ci.low, ci.high], [v + up] * 2, color=col, lw=1.3, zorder=3, solid_capstyle="butt")
                drawn[mk].add(r["system"], ax.plot([a / b], [v + up], marker=mk, ms=3.9 if mk == "o" else 3.5, color=col, mec="white", mew=0.4, zorder=5, clip_on=False))
                data.append(dict(system=r["system"], what="first incidents, first list" if mk == "D" else "all pages, both lists", caught=a, of=b, share=round(a / b, 4), low=round(ci.low, 4), high=round(ci.high, 4)))
        ax.axhline(v, color="#efefef", lw=0.6, zorder=0)
    ax.set_ylim(lo, top)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(a0, 1.008)
    ax.set_xticks([0.2, 0.4, 0.6, 0.9], ["20", "40", "60", "90"])
    ax.axvline(0.9, color=fs.INK, lw=0.9, ls=(0, (3, 2)), zorder=1)
    hand = [fs.plt.Line2D([], [], marker="D", color="#8f8f8f", lw=1.3, ms=4.0, mec="white", label="first incidents of a kind"), fs.plt.Line2D([], [], marker="o", color=OURS, lw=1.3, ms=4.6, mec="white", label="all pages, both lists")]
    fig.legend(handles=hand, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncols=2, columnspacing=1.2, handletextpad=0.4, handlelength=1.6, borderaxespad=0)
    fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "intime"), data=data, status=STATUS, label="fig:time",
            alt="One row per system whose recordings have a clock, in three groups, with the number of first incidents of a kind and of all pages. Two marks per row show how many percent of the faulty services were on the list, with exact 95 percent intervals on an axis from 20 to 100 percent, beside a dashed line at 90 percent. Nearly all intervals contain the line; those of systems with four to eight pages reach far to the left. Over the ten seen systems together it is 89.8 percent for the first incidents and 93.5 percent for all pages.")


def signals():
    """Fig. S1: three raw signals of the running case with the moments at which alarms were raised."""
    import pandas as pd
    sys.path.insert(0, os.path.join(HERE, "..", "study", "src"))
    from homelist.alarms import alarms, robust_z
    d, c, have = pd.read_csv(os.path.join(RES, "case_signals.csv.xz")), case(), rows("case_alarms.csv")
    q = c["seconds_after_fault"]
    t = d.time.to_numpy() - q
    see = (t >= -210) & (t <= 60)
    want = [("ts-route-service_cpu", "route service: processor use", FAULT, "processor"), ("ts-route-service_latency-90", "route service: response time", FAULT, "latency"), ("ts-ui-dashboard_error", "dashboard: error rate", "#6f6f6f", "errors")]
    fig, ax = fs.new("column", 2.25, nrows=3, ncols=1, sharex=True)
    out = []
    for a, (col, name, ink, signal) in zip(ax, want):
        v, rel = d[col].to_numpy(float), signal != "errors"
        past = pd.Series(v).ffill().shift(1).rolling(300, min_periods=60)
        med = past.median().to_numpy()
        sd = np.maximum((past.quantile(.75) - past.quantile(.25)).to_numpy() / 1.349, np.maximum(0.05 * np.abs(med), 1e-9))
        k = np.median(med[see]) if rel else 1.0
        a.fill_between(t[see], (med - 4 * sd)[see] / k, (med + 4 * sd)[see] / k, color="#e9e9e9", lw=0, zorder=1)
        a.plot(t[see], v[see] / k, color=ink, lw=1.4, zorder=3)
        raised = [int(t[r["at"][0]]) for r in alarms(robust_z(v)) if -210 <= t[r["at"][0]] <= 60]
        stored = {round(float(r["seconds_from_page"])) for r in have if r["signal"] == signal and plain(r["service"]) == name.split(" ")[0].rstrip(":")}
        assert set(raised) <= stored, (name, raised, stored)                    # the same alarms as in the lines of the example
        for r in raised:
            a.plot([r], [v[np.flatnonzero(t == r)[0]] / k], marker="v", ms=5, color=fs.INK, zorder=6, mec="white", mew=0.5)
        a.axvline(0, color=fs.INK, lw=0.9, ls=(0, (3, 2)), zorder=2)
        a.axvline(-q, color=fs.AXIS, lw=0.9, ls=(0, (1.5, 1.5)), zorder=2)
        top = np.nanmax(v[see] / k)
        a.set_ylim(-0.08 * top, 1.22 * top)
        a.set_yticks([1, 5, 10] if rel else [0, 0.05], ["1", "5", "10"] if rel else ["0", "0.05"])
        a.text(-206, 1.04 * top, name, va="center", ha="left")
        a.set_ylabel("times\nnormal" if rel else "per\nsecond", linespacing=0.95)
        out += [dict(signal=col, second=int(u), value=float(w)) for u, w in zip(t[see], v[see])] + [dict(signal=col + " alarm", second=r, value=None) for r in raised]
    ax[0].text(-q - 3, 0.50 * ax[0].get_ylim()[1], "fault\nbegins", ha="right", va="center", linespacing=0.95)
    ax[0].text(-3, 0.22 * ax[0].get_ylim()[1], "page", ha="right", va="center")
    fig.align_ylabels(ax)
    ax[2].set_xticks([-180, -120, -60, 0, 60])
    ax[2].set_xlabel("Seconds before and after the page")
    ax[2].set_xlim(-210, 62)
    fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "signals"), data=out, label="fig:signals", alt="Three signals over the four minutes around the page. The processor use of the route service rises to about nine times its normal value soon after the fault begins, then its response time rises to about ten times. The error rate of the dashboard leaves zero at the page.")


def allcurves():
    """Fig. S2: lines against the number of closed kinds, one panel per system: above the three long records with an axis to 100, below the others with an axis to 32."""
    v, name = {}, {}
    for r in rows("opened_curve.csv"):
        v.setdefault((r["key"], r["method"]), {})[int(r["closed_kinds"])] = float(r["lines"])
        name[r["key"]] = r["system"]
    own, rule, other = "own points", "rule: largest deviation first", "points from elsewhere"
    order = ["net26", "a25", "ops_ts", "rca100", "sock23", "bank", "isp", "market2", "ops_hs", "inesc_ob", "inesc_ss", "re1_ob", "re2_ob", "re1_ss", "re2_ss", "re1_tt", "re2_tt"]
    keys = [k for k in order if (k, own) in v and len(v[k, own]) > 1]
    long = [k for k in keys if max(v[k, own]) > 30]
    rest = [k for k in keys if k not in long]
    assert len(long) == 3 and max(max(v[k, own]) for k in rest) <= 30
    short = lambda s: s.replace("Online Boutique", "Boutique").replace("Hotel Reservation", "Hotel")             # noqa: E731
    n, m = 5, -(-(len(rest) + 1) // 5)
    fs.use()
    fig = fs.plt.figure(figsize=(fs.PAGE, 0.45 + 1.38 + 1.2 * m), layout="constrained")
    up, down = fig.add_gridspec(2, 1, height_ratios=[1.32, 1.2 * m])
    ax = [fig.add_subplot(g) for g in up.subgridspec(1, 3)]
    ax += [fig.add_subplot(g) for g in down.subgridspec(m, n)]
    fs.register("equal points", other, rule, ours=own)                                       # the colours of Fig. 4
    out = []
    for a, k in zip(ax, long + rest):
        for s in (rule, other, own):
            x = sorted(v[k, s])
            fs.line(a, x, [v[k, s][i] for i in x], name=s)
            out += [dict(system=name[k], method=s, closed_kinds=i, value=round(v[k, s][i], 4)) for i in x]
        a.set_xscale("log")
        a.set_xlim(8.3, 118 if k in long else 33)
        ticks = [9, 19, 29] + ([50, 100] if k in long else [])
        a.set_xticks(ticks, [str(i) for i in ticks])
        a.minorticks_off()
        a.set_ylim(0, 1.1 * max(max(v[k, s].values()) for s in (rule, other, own)))
        a.yaxis.set_major_locator(fs.mpl.ticker.MaxNLocator(nbins=3, integer=True, steps=[1, 2, 5, 10]))
        a.set_title(short(name[k]), fontsize=8, pad=3)
        fs.grid(a)
        steps(a, 118 if k in long else 33)
    for a in ax[len(keys):]:
        a.axis("off")
    hand = [fs.plt.Line2D([], [], color=fs.look(s)["color"], ls=fs.look(s)["ls"], marker=fs.look(s)["marker"], ms=4.4, mec="white", mew=0.6, lw=1.8 if s == own else 1.3, label=t) for s, t in ((rule, "loudest first"), (other, "learned elsewhere"), (own, "our list"))]
    ax[len(keys)].legend(handles=hand, loc="center left", bbox_to_anchor=(-0.1, 0.5), handletextpad=0.5, borderaxespad=0)
    fig.supxlabel("Closed kinds", fontsize=8.5)
    fig.supylabel("Lines per page (fewer is better)", fontsize=8.5)
    fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "allcurves"), data=out, status=STATUS, label="fig:allcurves",
            alt="One small panel per system with the lines per page against the number of closed kinds, for our list, for weights learned elsewhere and for the loudest-first rule. The first row shows the three systems with more than thirty closed kinds up to one hundred, the rows below the fourteen others up to thirty. On most systems our list lies lowest from nine closed kinds on; on AIOps 2025 it starts highest and falls below the rule at about twenty-nine kinds, and on Telecom all three stay together.")
    print(len(keys), "panels")


if __name__ == "__main__":
    for f in sys.argv[1:] or ["page", "method", "main", "curve", "intime", "signals", "allcurves"]:
        globals()[f]()
        print(f, "drawn")
