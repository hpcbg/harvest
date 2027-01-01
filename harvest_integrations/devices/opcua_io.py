"""
OPC-UA backend for :class:`harvest_integrations.devices.DeviceIO`.

Adapted from TEMPO's ``OpcUaCellIO`` (tempo_adapters/cell_io.py): uses the
``asyncua.sync`` facade so callers stay synchronous and no asyncio event loop
leaks into HARVEST's threads.  Point addresses are node browse-names resolved
under ``Objects/<ns>:<object_path>``, where ``object_path`` defaults to the
device id (e.g. ``Objects/harvest:tractor_1/harvest:SoC_pct``).

Where Modbus hides meaning behind scaled integers at numbered registers,
OPC-UA carries names and types in the server -- keeping both behind the same
``DeviceIO`` seam is the whole point of the abstraction.

Requires ``asyncua`` (see requirements-integrations.txt).
"""
from __future__ import annotations

from typing import Dict, Optional

from .base import DeviceEndpoint, PointSpec


def _get_child(node, browse_names):
    """``node.get_child`` for a list of ``"ns:name"`` browse names, on every
    asyncua this project allows (``asyncua>=1.0``).  asyncua 3 takes only a
    ``ua.RelativePath`` and rejects the plain list that 1.x and 2.x take
    (measured on 3.0.1, which an unpinned image build installs)."""
    from asyncua import ua
    from_names = getattr(ua.RelativePath, "from_browse_names", None)
    if from_names is not None:
        return node.get_child(from_names(
            [ua.QualifiedName.from_string(name) for name in browse_names]))
    return node.get_child(browse_names)


class OpcUaDeviceIO:
    """One OPC-UA object (one device) on a server."""

    def __init__(self, endpoint: DeviceEndpoint):
        self._endpoint = endpoint
        self._url = str(endpoint.options.get("endpoint", "opc.tcp://127.0.0.1:4840/harvest/"))
        self._namespace = str(endpoint.options.get("namespace", "harvest"))
        self._object_path = str(endpoint.options.get("object_path", endpoint.device_id))
        self._points: Dict[str, PointSpec] = endpoint.points
        self._client = None
        self._nodes: Dict[str, object] = {}
        self._object = self._index = None
        self._texts: Dict[str, object] = {}                 # nodes for documents, by address

    # -- connection management ------------------------------------------------
    def _ensure_connected(self) -> bool:
        if self._client is not None:
            return True
        client = None
        try:
            from asyncua import ua
            from asyncua.sync import Client  # lazy: optional dep
            client = Client(self._url)
            client.connect()
            idx = client.get_namespace_index(self._namespace)
            root = client.nodes.objects
            path = [f"{idx}:{part}" for part in self._object_path.split("/")]
            obj = _get_child(root, path)
            nodes: Dict[str, object] = {}
            for spec in self._points.values():
                try:
                    nodes[spec.name] = _get_child(obj, [f"{idx}:{spec.address}"])
                except ua.uaerrors.BadNoMatch:
                    if not spec.optional:
                        raise
            self._client, self._nodes = client, nodes
            self._object, self._index = obj, idx
            return True
        except Exception:
            # Close it, whether the session is open but unusable or was refused:
            # a client has a thread, an event loop and sockets from the moment it
            # exists.  Dropping it instead leaks them on every retry, and a server
            # that is being restarted is retried many times.
            if client is not None:
                try:
                    client.disconnect()
                except Exception:
                    pass
            self._disconnect()
            return False

    def _disconnect(self) -> None:
        if self._client is not None:
            try:
                self._client.disconnect()
            except Exception:
                pass
        self._client = self._object = self._index = None
        self._nodes, self._texts = {}, {}

    # -- DeviceIO -------------------------------------------------------------
    def read(self) -> Optional[Dict[str, float]]:
        if not self._points:
            return {}
        try:
            if not self._ensure_connected():
                return None
            # One request for the whole device: its readings belong together.
            specs = [spec for spec in self._points.values() if spec.name in self._nodes]
            nodes = [self._nodes[spec.name] for spec in specs]
            read_all = getattr(self._client, "read_values", None)
            values = read_all(nodes) if read_all else [node.read_value() for node in nodes]
            return {spec.name: float(value) * spec.scale for spec, value in zip(specs, values)
                    if value is not None or not spec.optional}
        except Exception:
            # Drop the session; the next poll reconnects (TEMPO pattern).
            self._disconnect()
            return None

    def write(self, point: str, value: float) -> None:
        spec = self._points.get(point)
        if spec is None:
            raise KeyError(f"Device {self._endpoint.device_id} has no point {point!r}")
        if not spec.writable:
            raise PermissionError(
                f"Point {self._endpoint.device_id}.{point} is not writable"
            )
        if not self._ensure_connected():
            raise ConnectionError(
                f"OPC-UA device {self._endpoint.device_id} unreachable at {self._url}"
            )
        if spec.name not in self._nodes:
            # An optional point this device does not have.  Nothing is wrong with
            # the connection, and it is not dropped for it.
            raise LookupError(f"Device {self._endpoint.device_id} has no node for {point!r}")
        try:
            node = self._nodes[spec.name]
            # Preserve the server-declared type: write back what we read.
            from asyncua import ua
            current = node.read_data_value()
            vtype = current.Value.VariantType
            raw = float(value) / spec.scale
            if vtype in (ua.VariantType.Int16, ua.VariantType.Int32,
                         ua.VariantType.Int64, ua.VariantType.UInt16,
                         ua.VariantType.UInt32, ua.VariantType.UInt64):
                cast = int(round(raw))
            elif vtype == ua.VariantType.Boolean:
                cast = bool(round(raw))
            else:
                cast = raw
            node.write_value(cast, vtype)      # asyncua 3 no longer takes a DataValue here
        except Exception as exc:
            self._disconnect()
            raise ConnectionError(
                f"OPC-UA write failed: {self._endpoint.device_id}.{point}: {exc}"
            ) from exc

    def write_text(self, address: str, text: str) -> bool:
        """Writes a document to the String node ``address`` of this device.

        Never opens a connection of its own: a device that does not answer is
        found by reading it, and nobody waits for it here.  False when the device
        has no such node.
        """
        if self._client is None:
            raise ConnectionError(f"{self._endpoint.device_id} is not connected")
        from asyncua import ua
        try:
            if address not in self._texts:
                try:
                    self._texts[address] = _get_child(self._object, [f"{self._index}:{address}"])
                except ua.uaerrors.BadNoMatch:
                    self._texts[address] = None
            node = self._texts[address]
            if node is None:
                return False
            node.write_value(str(text), ua.VariantType.String)
            return True
        except Exception as exc:
            self._disconnect()
            raise ConnectionError(
                f"OPC-UA write failed: {self._endpoint.device_id}.{address}: {exc}") from exc

    def close(self) -> None:
        self._disconnect()
