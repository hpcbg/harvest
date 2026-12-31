"""FIWARE Analytics: durable history of what the context broker published.

    Orion-LD --notification--> collector --> SQLite history --> read API --> page

* :mod:`.catalog`   -- which NGSI-LD attributes are kept, with units and meaning
* :mod:`.store`     -- the history database: schema, migrations, retention
* :mod:`.ingest`    -- one NGSI-LD entity in, validated and time-stamped rows out
* :mod:`.collector` -- the daemon: receiver, subscription, reconciliation, rules
* :mod:`.rules`     -- the anomaly rules and the framework they run in
* :mod:`.kpis`      -- formulas (integrals, durations, task statistics)
* :mod:`.queries`   -- bounded, read-only queries for ``/api/analytics/*``
* :mod:`.settings`  -- the ``analytics:`` section of config.yaml

The package only ever READS from the broker and WRITES to its own database.
It has no client for HARVEST's fleet API and no way to issue a command.
Standard library only.
"""
