"""Nobet: which services should an on-call agent read when an alarm wakes it? A list learned from a few closed incidents, with a promised miss rate.

    from nobet import Alarm, Page, ReadingList      close incidents, read new pages
    from nobet import robust_z, alarms              the alarm rule of our experiments: from a signal to alarms
    from nobet import example                       86 pages of a public system, to try it
Modules of the experiments: alarms, facts, points, reading, recordings, rivals, table. Needs numpy, pandas and scipy."""
from .alarms import alarms, robust_z
from .listing import SIGNALS, Alarm, Incident, Line, Page, ReadingList, example
from .reading import chances, least

__version__ = "0.1.0"
__all__ = ["Alarm", "Page", "Incident", "ReadingList", "Line", "SIGNALS", "example", "alarms", "robust_z", "chances", "least"]
