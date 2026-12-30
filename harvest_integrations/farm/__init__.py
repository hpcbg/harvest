"""The shared farm model: one layout, read by every simulator and every viewer.

``layout``      the plantation as data -- parcels, rows, depot, equipment, ids
``routes``      where a vehicle may drive on it (lanes, headlands, tracks)
``inventory``   every placed object and the simple shapes physics collides with
``conventions`` units, axes, headings and the browser transform, in one place

Pure standard library: Isaac Sim's bundled interpreter, the dashboard container
and a bare CPU install all import the same code, so they cannot disagree about
where a row is.
"""
from .conventions import FRAME, SCHEMA                           # noqa: F401
from .layout import build_layout, layout_fingerprint, validate_layout  # noqa: F401
