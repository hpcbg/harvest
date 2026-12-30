"""Simulation-only driving datasets from HARVEST's onboard cameras.

Opt-in and local: nothing here is reachable from the web server, nothing
records unless ``python -m harvest_integrations.dataset record`` (or
``recorder.record_episode``) is called, and nothing here can command a real
tractor.  See docs/onboard-cameras-and-datasets.md.
"""
SCHEMA = "harvest-drive-dataset/1"

__all__ = ["SCHEMA"]
