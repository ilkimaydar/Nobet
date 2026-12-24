"""fast_g.py: own_list and closed_view of twin_g.py through the C++ kernel. import fast_g replaces both in twin_g."""
import ctypes, os, subprocess
import numpy as np
import twin_g as g
HERE = os.path.dirname(os.path.abspath(__file__))
if not os.path.exists(os.path.join(HERE, "kernel_g.so")):
    subprocess.run(["g++", "-O3", "-march=native", "-fopenmp-simd", "-shared", "-fPIC", "-o", os.path.join(HERE, "kernel_g.so"), os.path.join(HERE, "kernel_g.cpp")], check=True)
LIB = ctypes.CDLL(os.path.join(HERE, "kernel_g.so"))
D, I = np.ctypeslib.ndpointer(np.float64, flags="C"), np.ctypeslib.ndpointer(np.int32, flags="C")
LIB.conformal.argtypes = [ctypes.c_int] * 3 + [D, I, I, D, D]
LIB.closed_view.argtypes = [ctypes.c_int] * 3 + [D, I, I, D, D, D]
slow_own_list, slow_closed_view = g.own_list, g.closed_view


def packed(d, at, facts):
    width = int(d.length[at].max())
    return width, np.ascontiguousarray(d.z[at][:, :width, :facts]), d.length[at].astype(np.int32), d.cause[at].astype(np.int32)


def own_list(d, units, page, facts=27, detail=False):
    m = int(d.length[page])
    if not len(units):
        return np.ones(m, bool)
    at = np.r_[units, page]
    width, z, length, cause = packed(d, at, facts)
    c = np.zeros(m)
    if LIB.conformal(len(at), width, facts, z, length, cause, g.W0[:facts].copy(), c) < 0:
        raise RuntimeError("no convergence")
    return c if detail else c > g.ALPHA + g.TINY


def closed_view(d, units, facts=27):
    width, z, length, cause = packed(d, units, facts)
    values, w = np.zeros((len(units), width)), np.zeros(facts)
    if LIB.closed_view(len(units), width, facts, z, length, cause, g.W0[:facts].copy(), values, w) < 0:
        raise RuntimeError("no convergence")
    return values, d.mask[units][:, :width], d.cause[units]


g.own_list, g.closed_view = own_list, closed_view
