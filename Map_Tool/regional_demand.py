"""Connect the desktop and browser models to the same regional demand calibration."""

import asyncio
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _desktop_fractions():
    path = Path(__file__).resolve().parents[1] / "model" / "demand.json"
    with path.open(encoding="utf-8") as source:
        return json.load(source)


async def wait_for_browser_model():
    if sys.platform == "emscripten":
        from platform import window

        while window.stPaulModelStatus == "loading":
            await asyncio.sleep(0.02)
        if window.stPaulModelStatus != "ready":
            message = f"Could not load the map model: {window.stPaulModelStatus}"
            window.infobox.innerText = message
            window.infobox.style.display = "block"
            raise RuntimeError(message)


class BrowserDemand:
    def __init__(self, service, preferences):
        from platform import window

        self.engine = window.stPaulModel
        self.service = service
        self.engine.prepare(service, json.dumps(preferences.tolist()))

    def dispatch_values(self, busy, q, arrival_rate, service_rate):
        state = json.dumps([busy.tolist(), q.tolist()])
        result = self.engine.dispatchValues(self.service, state, float(arrival_rate), float(service_rate))
        return np.asarray(json.loads(result))

    def mean_response(self, times):
        return float(self.engine.meanResponse(self.service, json.dumps(times.tolist())))


def configure_demand(system):
    for service, (name, subsystem) in enumerate((("ems", system.sub1), ("fire", system.sub2))):
        if sys.platform == "emscripten":
            subsystem.compiled_demand = BrowserDemand(service, subsystem.data_dict["pre_list"])
        else:
            subsystem.Update_Parameters(frac_j=np.asarray(_desktop_fractions()[name]))
