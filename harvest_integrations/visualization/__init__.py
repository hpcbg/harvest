"""
harvest_integrations.visualization
==================================

The view-only browser preview of the running farm: how one camera's frames get
from the simulator process to the dashboard's own HTTP server.

    Isaac Sim (host)                         HARVEST server (host or container)
    ----------------                         ----------------------------------
    simulators/isaac/preview.py              relay.PreviewRelay
      viewport capture, sim thread             one poller thread, in-memory latest
              |                                        ^
              v                                        |
    producer.FramePublisher  -- frame.bin -->  (shared runtime directory,
      bounded worker, JPEG,     status.json     mounted READ-ONLY in the
      atomic replace                            dashboard container)

* ``frames``   -- the file format both sides agree on (pure stdlib);
* ``producer`` -- bounded encode-and-publish worker (stdlib + Pillow in the
                  process that encodes; no Kit, no HTTP);
* ``relay``    -- freshness, state and fan-out for ``server.py`` (pure stdlib).

Nothing here imports Isaac, and nothing here can command the farm: the only
thing that crosses the directory is a JPEG and a few numbers about it.
"""
