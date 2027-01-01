"""Static checks of dashboard.html that need no browser and no server.

They pin the claims the Live Farm view makes about the 3-D scene (its colour
key must be the scene's own colours) and the rules the viewer must never break
(no embedded simulator address, no hardcoded server origin).

Run:  python -m unittest tests.test_dashboard_static
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

from harvest_integrations.simulators.isaac import scene

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "dashboard.html").read_text(encoding="utf-8")
# The two inlined Chart.js lines are enormous and not ours; leave them out.
OURS = "\n".join(line for line in HTML.splitlines() if len(line) < 5000)


def _hex(rgb) -> str:
    return "#" + "".join(f"{int(c * 255 + 0.5):02X}" for c in rgb)


class TestColourKeyMirrorsScene(unittest.TestCase):
    def test_every_task_state_uses_the_scene_colour(self):
        key = dict(re.findall(r"\{state:'(\w+)',\s*color:'(#[0-9A-Fa-f]{6})'", OURS))
        self.assertEqual(set(key), set(scene.TASK_COLORS))
        for state, rgb in scene.TASK_COLORS.items():
            self.assertEqual(key[state].upper(), _hex(rgb), state)

    def test_every_state_has_a_text_label_and_a_symbol(self):
        rows = re.findall(r"\{state:'(\w+)',\s*color:'[^']+',\s*symbol:'([^']+)',\s*label:'([^']+)'", OURS)
        self.assertEqual(len(rows), len(scene.TASK_COLORS))
        self.assertEqual(len({symbol for _s, symbol, _l in rows}), len(rows),
                         "symbols must differ: colour is never the only signal")
        self.assertEqual(dict((s, l) for s, _y, l in rows)["active"], "Working")

    def test_beacon_colours_mirror_the_simulator(self):
        source = (ROOT / "harvest_integrations/simulators/isaac/harvest_isaac.py").read_text()
        block = source.split("_ACTIVITY_COLOURS = {", 1)[1].split("}", 1)[0]
        sim = {name: tuple(float(x) for x in rgb.split(","))
               for name, rgb in re.findall(r'"(\w+)":\s*\(([^)]+)\)', block)}
        page = dict(re.findall(r"\['(\w+)','(#[0-9A-Fa-f]{6})'\]", OURS))
        self.assertEqual(set(page), set(sim))
        for name, rgb in sim.items():
            self.assertEqual(page[name].upper(), _hex(rgb), name)


class TestNoRecordedExample(unittest.TestCase):
    """Live Farm has no recorded clip or example still: the supported fallback
    is the Lightweight CPU engine drawn by the browser's own farm views."""

    def test_the_page_has_no_recorded_example_or_media_route(self):
        # "lv-rec" was the panel's id; "lv-recheck" (Recheck availability) is unrelated.
        self.assertIsNone(re.search(r"lv-rec(?![a-z])", OURS))
        for gone in ("Recorded example", "recorded example", "recorded_example",
                     "lv-example", "lv-exflag", "EXAMPLE IMAGE",
                     "isaac-sim-task-cycle", "isaac-sim-farm-overview", "/media/", "media/",
                     ".gif", "liveRecorded", "liveShowRecorded"):
            with self.subTest(gone=gone):
                self.assertNotIn(gone, OURS)

    def test_the_no_camera_copy_names_the_supported_fallback(self):
        self.assertIn("Lightweight CPU simulator", OURS)


class TestViewerRules(unittest.TestCase):
    def test_no_frame_can_embed_a_simulator(self):
        for tag in ("<iframe", "<frame", "<embed", "<object", "<video"):
            self.assertNotIn(tag, OURS.lower())

    def test_no_browser_local_simulator_or_signalling_address(self):
        self.assertNotRegex(OURS, r"wss?://")
        self.assertNotRegex(OURS, r"(127\.0\.0\.1|localhost|0\.0\.0\.0):(?!8765)\d+")
        self.assertNotIn("RTCPeerConnection", OURS)

    def test_the_only_absolute_origin_is_the_file_fallback(self):
        hits = re.findall(r"https?://[A-Za-z0-9.\-]+(?::\d+)?", OURS)
        # (the Chart.js licence banner names its own project pages)
        ours = [h for h in hits
                if not any(x in h for x in ("w3.org", "chartjs.org", "github.com"))]
        self.assertEqual(ours, ["http://localhost:8765"], ours)
        self.assertIn("const SRV = SERVED ? new URL('.', location.href)", OURS)

    @staticmethod
    def _function(source, name):
        """The text of one top-level ``function name(...) {...}``."""
        start = re.search(r"^(?:async )?function %s\(" % re.escape(name), source, re.M).start()
        end = re.search(r"^}\n", source[start:], re.M).end()
        return source[start:start + end]

    def test_live_view_writes_only_through_one_function(self):
        live = OURS.split("Live Farm view — the running simulator's own camera", 1)[1]
        live = live.split("Operations: the Start-here guide", 1)[0]
        code = re.sub(r"/\*.*?\*/", "", live, flags=re.S)
        # Exactly one place can send a mutating request, and only to the
        # simulator-control routes.
        self.assertEqual(len(re.findall(r"method\s*:", code)), 1)
        post = self._function(code, "simPost")
        self.assertIn("method:'POST'", post)
        self.assertIn("liveUrl('api/simulator/'+action)", post)
        self.assertIn("X-HARVEST-CSRF", post)
        self.assertEqual(sorted(set(re.findall(r"simPost\('([a-z-]+)'", code))),
                         ["camera", "charging", "onboard", "recheck", "restart-day", "session",
                          "start", "stop"])
        # Nothing that runs by itself -- opening, polling, rendering, leaving,
        # timers -- can reach it.  Only handlers of explicit user actions do.
        senders = ("simPost(", "fvNativeAsk(", "fvNativeToggle(", "fvOnboardPick(", "fvResetClick(",
                   "simRecheck(", "simStart(", "simNewDay(", "simSignIn(", "camSend(",
                   "camPreset(", "camSelect(", "camNudge(", "camFlush(",
                   "simStop(", "simStopClick(", "simStartWith(", "camPan(", "camPanKey(",
                   "camFocusAt(",
                   # Return to charge: the switch, and a request for one tractor
                   "chgAsk(", "chgSwitch(", "chgTractor(")
        passive = ("startLiveFarm", "stopLiveFarm", "liveSuspend", "liveResume",
                   "livePollStatus", "livePollTasks", "liveApply", "liveTick", "liveRetry",
                   "liveStartStream", "liveStartSnapshots", "simPoll", "simApply",
                   "liveRender", "liveRenderTasks", "camRender", "simRenderDay",
                   "liveTogglePause", "liveSnapshot", "liveFullscreen", "switchView",
                   # the browser's own farm views and the simulator / view bars
                   "fvInit", "fvSync", "fvMount", "fvSetView", "fvRefresh", "fvRenderBars",
                   "fvCamSelect", "fvReset", "fvSelect", "fvChoice", "fvFlags", "fvOverlays",
                   "fvLowCost", "fvRenderSel", "fvRenderList", "fvOnboard", "fvNativeStart",
                   "fvNativeStop", "fvRenderCamSelect", "liveRenderCharging")
        for name in passive:
            body = self._function(OURS, name)
            body = body.split("{", 1)[1]
            for sender in senders:
                self.assertNotIn(sender, re.sub(r'onclick="[^"]*"', "", body),
                                 f"{name} must not send a command")
        self.assertNotIn("/simulate", live)
        self.assertNotIn("diagnostics/demo", live)
        for helper in ("markRoiStale", "markRoiReady", "upd(", "runSim"):
            self.assertNotIn(helper, live)

    def test_tab_order(self):
        tabs = re.findall(r'id="vtab-(\w+)"', OURS)
        self.assertEqual(tabs, ["ops", "live", "analytics", "roi", "diag"])
        self.assertIn("const VIEWS=['ops','live','analytics','roi','diag']", OURS)

    def test_ros_is_switched_by_a_click_and_by_nothing_else(self):
        """Diagnostics may send one thing: the operator's Enable / Disable."""
        section = OURS.split("ROS 2 integration ── what was asked for", 1)[1]
        section = section.split("function protoPill(p)", 1)[0]
        self.assertEqual(len(re.findall(r"simPost\('ros',\{enabled:", OURS)), 1)
        self.assertIn("simPost('ros',", self._function(section, "rosSwitch"))
        self.assertEqual(re.findall(r'on\w+="rosSwitch\(\)"', OURS), ['onclick="rosSwitch()"'])
        self.assertNotRegex(section, r"method\s*:")
        for name in ("startDiag", "stopDiag", "fetchDiag", "fetchRosRights", "renderRos",
                     "renderRosSwitch", "switchView", "openAnalytics", "closeAnalytics"):
            body = self._function(OURS, name).split("{", 1)[1]
            for sender in ("rosSwitch(", "simPost(", "simStart(", "runDemo("):
                self.assertNotIn(sender, body, f"{name} must not send anything")

    def test_nobody_is_told_to_relaunch_for_ros(self):
        diagnostics = OURS.split('id="diag-controls"', 1)[1].split("/diag-controls", 1)[0]
        for mode in ("full", "isaac", "isaac-demo"):
            self.assertNotIn(f"run_harvest_dashboard.sh {mode}<", diagnostics)

    def test_guide_copy_is_the_agreed_text(self):
        text = re.sub(r"\s+", " ", OURS)
        for sentence in (
            "Can the farm finish today's work without overloading the grid?",
            "Tractors need time to travel, work and recharge. They share a limited grid connection.",
            "Charging now may protect a deadline, while waiting for solar power may reduce cost.",
            "Compare two strategies on the same farm day, then check how many tasks each one finished.",
            "Find an <strong>amber</strong> zone with a beam. A tractor has been assigned to it.",
            "The farm keeps running.",
        ):
            self.assertIn(sentence, text)


if __name__ == "__main__":
    unittest.main()
