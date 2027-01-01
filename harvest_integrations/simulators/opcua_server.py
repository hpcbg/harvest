"""
OPC-UA skin over :class:`FarmState` (tractor battery-management view).

Address space (namespace ``harvest``)::

    Objects/
      tractor_<n>/
        SoC_pct        Double        Pos_X          Double
        Energy_kWh     Double        Pos_Y          Double
        Available      Boolean       Charge_Request Int32   (writable; the tractor sets it
                                       to 0 when it is full and is given a task)
        Charging       Boolean       V2L_kW         Double  (writable)
        Discharging    Boolean       Charge_Target  Int32   (writable; the charger to take:
        Discharge_kW   Double                                 its number in the list of
                                                              chargers from 1, 0 for any)

        Sim_*          the simulated battery (battery.py); a real tractor has none
          Activity     String        what the tractor did, as HARVEST counts it
                                     (writable; activity.py)
          Activity_Seq Int64         the newest document that was taken
          Model        Int32         version of the energy balance
          Model_Capacity_kWh, Model_Driving_kWh_per_km, Model_Idle_kWh_per_h,
          Model_Charging_Efficiency  what it reckons with (Double)
          Exhausted    Boolean       too empty to drive or work
          Elapsed_min  Double        farm minutes since this simulator started
          Start_kWh, Driving_kWh, PTO_kWh, Standby_kWh, Charged_kWh, V2L_kWh,
          Short_kWh, Distance_m      the balance of the farm day in hand (Double)

Same information style as TEMPO's ``opcua_cell_sim.py``: names and types live
in the server's address space instead of a register map.
"""
from __future__ import annotations

from typing import Dict, Optional

from .battery import MODEL_VERSION
from .farm_state import FarmState, TractorSim

NAMESPACE = "harvest"

#: Node of the balance -> field of battery.EnergyUse, and its decimals.
_BALANCE = {"Sim_Start_kWh": ("start_kwh", 4), "Sim_Driving_kWh": ("driving_kwh", 4),
            "Sim_PTO_kWh": ("pto_kwh", 4), "Sim_Standby_kWh": ("standby_kwh", 4),
            "Sim_Charged_kWh": ("charged_kwh", 4), "Sim_V2L_kWh": ("v2l_kwh", 4),
            "Sim_Short_kWh": ("short_kwh", 4), "Sim_Distance_m": ("distance_m", 2)}


#: What the balance reckons with -> field of battery.EnergyModel.
_PARAMETERS = {"Sim_Model_Driving_kWh_per_km": "driving_kwh_per_km",
               "Sim_Model_Idle_kWh_per_h": "idle_kwh_per_h",
               "Sim_Model_Charging_Efficiency": "charging_efficiency"}


def charger_by_number(state: FarmState, number: object) -> Optional[str]:
    """The charger a tractor was told to take: its number in the list from 1.
    None for 0, for anything that is no such number, and so for "any"."""
    try:
        index = int(number)
    except (TypeError, ValueError):
        return None
    return state.chargers[index - 1].id if 0 < index <= len(state.chargers) else None


def _balance(t: TractorSim) -> Dict[str, float]:
    return {node: round(getattr(t.use, name), digits) + 0.0         # never "-0.0"
            for node, (name, digits) in _BALANCE.items()}


class OpcUaFarmServer:
    def __init__(self, state: FarmState, endpoint: str):
        self.state = state
        self.endpoint = endpoint
        self._server = None
        self._nodes: Dict[str, Dict[str, object]] = {}

    async def start(self) -> None:
        from asyncua import Server, ua

        server = Server()
        await server.init()
        server.set_endpoint(self.endpoint)
        server.set_server_name("HARVEST farm simulator")
        idx = await server.register_namespace(NAMESPACE)
        objects = server.nodes.objects

        async def var(parent, name, value, vtype, writable=False):
            node = await parent.add_variable(idx, name, value, vtype)
            if writable:
                await node.set_writable()
            return node

        for t in self.state.tractors:
            obj = await objects.add_object(idx, t.id)
            self._nodes[t.id] = {
                "SoC_pct": await var(obj, "SoC_pct", t.soc_pct, ua.VariantType.Double),
                "Energy_kWh": await var(obj, "Energy_kWh", t.energy_kwh, ua.VariantType.Double),
                "Available": await var(obj, "Available", t.available, ua.VariantType.Boolean),
                "Charging": await var(obj, "Charging", t.charging, ua.VariantType.Boolean),
                "Discharging": await var(obj, "Discharging", t.discharging, ua.VariantType.Boolean),
                "Discharge_kW": await var(obj, "Discharge_kW", 0.0, ua.VariantType.Double),
                "Pos_X": await var(obj, "Pos_X", t.pos[0], ua.VariantType.Double),
                "Pos_Y": await var(obj, "Pos_Y", t.pos[1], ua.VariantType.Double),
                "Charge_Request": await var(obj, "Charge_Request", 0, ua.VariantType.Int32, writable=True),
                "V2L_kW": await var(obj, "V2L_kW", 0.0, ua.VariantType.Double, writable=True),
                "Charge_Target": await var(obj, "Charge_Target", 0, ua.VariantType.Int32,
                                           writable=True),
                "Sim_Activity": await var(obj, "Sim_Activity", "", ua.VariantType.String,
                                          writable=True),
                "Sim_Activity_Seq": await var(obj, "Sim_Activity_Seq", 0, ua.VariantType.Int64),
                "Sim_Model": await var(obj, "Sim_Model", MODEL_VERSION, ua.VariantType.Int32),
                "Sim_Model_Capacity_kWh": await var(obj, "Sim_Model_Capacity_kWh",
                                                    t.capacity_kwh, ua.VariantType.Double),
                **{name: await var(obj, name, getattr(self.state.model, parameter),
                                   ua.VariantType.Double)
                   for name, parameter in _PARAMETERS.items()},
                "Sim_Exhausted": await var(obj, "Sim_Exhausted", t.exhausted,
                                           ua.VariantType.Boolean),
                "Sim_Elapsed_min": await var(obj, "Sim_Elapsed_min", self.state.elapsed_min,
                                             ua.VariantType.Double),
                **{name: await var(obj, name, value, ua.VariantType.Double)
                   for name, value in _balance(t).items()},
            }
        self._server = server
        await server.start()

    async def stop(self) -> None:
        if self._server is not None:
            await self._server.stop()

    async def sync(self) -> None:
        """Pull writable nodes into the state, push telemetry out."""
        from asyncua import ua
        for t in self.state.tractors:
            nodes = self._nodes[t.id]
            if t.request_over:
                await nodes["Charge_Request"].write_value(0, ua.VariantType.Int32)
                t.request_over = False
            t.charge_request = bool(await nodes["Charge_Request"].read_value())
            t.charge_target = charger_by_number(
                self.state, await nodes["Charge_Target"].read_value())
            t.v2l_kw = max(0.0, float(await nodes["V2L_kW"].read_value()))
            t.meter.offer(await nodes["Sim_Activity"].read_value())

            await nodes["SoC_pct"].write_value(round(t.soc_pct, 2))
            await nodes["Energy_kWh"].write_value(round(t.energy_kwh, 3))
            await nodes["Available"].write_value(t.available)
            await nodes["Charging"].write_value(t.charging)
            await nodes["Discharging"].write_value(t.discharging)
            await nodes["Discharge_kW"].write_value(t.v2l_kw if t.discharging else 0.0)
            await nodes["Pos_X"].write_value(t.pos[0])
            await nodes["Pos_Y"].write_value(t.pos[1])
            await nodes["Sim_Activity_Seq"].write_value(t.meter.seq, ua.VariantType.Int64)
            await nodes["Sim_Exhausted"].write_value(t.exhausted)
            await nodes["Sim_Elapsed_min"].write_value(round(self.state.elapsed_min, 4))
            for name, value in _balance(t).items():
                await nodes[name].write_value(value)
