"""Lets the tests find the programs of this package. Run all tests with: python3 -m pytest -q tests"""
import os
import sys

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
for d in (SRC, os.path.join(SRC, "study"), os.path.join(SRC, "extraction")):
    if d not in sys.path:
        sys.path.insert(0, d)
