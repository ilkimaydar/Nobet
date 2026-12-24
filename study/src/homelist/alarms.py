"""One fixed rule that turns a recording (one sample per second) into alarm events.

The rule reads only samples before the one it judges. It never sees the time or the place of a fault."""
from __future__ import annotations
import numpy as np
import pandas as pd

PAST_S, WARM_S, SEEN, GAP_S = 300, 60, 3, 10
LEVELS = (4.0, 6.0, 10.0, 20.0)                 # severities 0 to 3, in robust standard deviations
AFTER = (0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 300)   # reading times after an alarm at which its size is kept
NEVER = np.iinfo(np.int32).max


def robust_z(x: np.ndarray, floor: float = 0.05) -> np.ndarray:
    """(sample - median of the previous 300 s) / robust standard deviation of the previous 300 s,
    the latter at least `floor` times the median."""
    s = pd.Series(np.asarray(x, dtype=float)).ffill()
    past = s.shift(1).rolling(PAST_S, min_periods=WARM_S)
    med = past.median().to_numpy()
    iqr = past.quantile(0.75).to_numpy() - past.quantile(0.25).to_numpy()
    return (s.to_numpy() - med) / np.maximum(iqr / 1.349, np.maximum(floor * np.abs(med), 1e-9))


def _seen(hit: np.ndarray, start: int, stop: int) -> int:
    """Sample at which the third hit inside [start, stop] is seen."""
    c = np.cumsum(hit[start:stop + 1])
    return NEVER if c[-1] < SEEN else start + int(np.searchsorted(c, SEEN))


def alarms(z: np.ndarray) -> list[dict]:
    """One entry per alarm. at: samples at which severities 0 to 3 are reached (NEVER if not); rose: did the signal
    rise; size: largest deviation seen up to 0, 5, ..., 300 s after the alarm, so that nobody looks ahead."""
    mag = np.where(np.isfinite(z), np.abs(z), 0.0)
    hot = np.flatnonzero(mag >= LEVELS[0])
    if hot.size == 0:
        return []
    cut = np.flatnonzero(np.diff(hot) >= GAP_S)
    out = []
    for s, e in zip(np.r_[hot[0], hot[cut + 1]], np.r_[hot[cut], hot[-1]]):
        at = tuple(_seen(mag >= level, int(s), int(e)) for level in LEVELS)
        if at[0] == NEVER:
            continue
        run = np.maximum.accumulate(mag[at[0]:at[0] + AFTER[-1] + 1])
        out.append(dict(at=at, rose=int(z[at[0]] > 0), size=tuple(float(run[min(a, len(run) - 1)]) for a in AFTER)))
    return out
