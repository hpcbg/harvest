"""Host-side control of the farm simulator, for the dashboard's Start button.

Why this exists.  The dashboard runs in a container; Isaac Sim runs on the GPU
host.  A web page cannot be allowed to run commands on the host, and the
container must not get the Docker socket.  So a small unprivileged CONTROLLER
runs on the host as the user who launched HARVEST, and accepts a few
fixed operations over a Unix socket in a private directory:

    status   what is running, and which startup stage has been OBSERVED
    start    launch the one managed simulator (server-defined arguments only)
    stop     stop the managed simulator (never anything it did not start)
    camera   queue one validated camera operation for the running simulator
    ros      switch the optional, read-only ROS 2 telemetry on or off (ros.py)

::

  browser ──HTTP──► server.py (container) ──Unix socket──► controller (host)
                     authorises the request     /run/harvest-control        │ fixed argv, own
                                                                            ▼ process group
                                                              scripts/run_isaac_sim.sh → Isaac Sim

ONE OWNER.  ``SimulatorManager`` is the only code that starts or stops the
simulator.  The launcher's ``isaac`` / ``isaac-stop`` / ``isaac-restart`` and
the browser's Start button all go through it, serialised by an interprocess
lock, so two clicks, a click racing a launcher call, or a retried request
converge on one simulator.

Standard library only: it runs on the host's plain ``python3``.
"""
