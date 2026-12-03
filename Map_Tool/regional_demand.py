"""Connect the map to the desktop calibration or the compiled browser model."""

import asyncio
import json
import sys
from functools import lru_cache
from pathlib import Path
from runpy import run_path

import numpy as np


MODEL_DIR = Path(__file__).resolve().parents[1] / "model"


@lru_cache(maxsize=1)
def _desktop_fractions():
    with (MODEL_DIR / "demand.json").open(encoding="utf-8") as source:
        return json.load(source)


@lru_cache(maxsize=1)
def _desktop_calibration():
    return run_path(str(MODEL_DIR / "calibration.py"))


def _browser_model():
    from platform import window

    return window.stPaulModel


def model_inputs(distances):
    if sys.platform == "emscripten":
        engine = _browser_model()
        # The utilization equations use Lambda/Mu, so the browser can use Mu = 1.
        arrivals = json.loads(engine.offeredLoads())
        services = (1.0, 1.0)
        flat_times = engine.travelTimes(json.dumps(distances.ravel().tolist()))
        times = np.asarray(json.loads(flat_times)).reshape(distances.shape)
    else:
        calibration = _desktop_calibration()
        arrivals = calibration["ARRIVAL_RATES"]
        services = calibration["SERVICE_RATES"]
        times = calibration["travel_times"](distances)
    return {
        "Lambda_1": arrivals[0], "Mu_1": services[0],
        "Lambda_2": arrivals[1], "Mu_2": services[1],
    }, times


def response_times(service, mean, by_tract):
    values = np.concatenate(([mean], by_tract))
    if sys.platform == "emscripten":
        result = _browser_model().responseTimes(service, json.dumps(values.tolist()))
        values = np.asarray(json.loads(result))
    else:
        values = _desktop_calibration()["response_times"](service, values)
    return float(values[0]), values[1:]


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
        self.engine = _browser_model()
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
