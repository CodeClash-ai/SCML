"""Port of scml.oneshot.agents NiceAgent (built-in baseline).

Offers a random valid outcome and ACCEPTS anything offered to it. The most
concessive baseline — the weakest rung.
"""

import random

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2


def decide(observation):
    try:
        event = observation.get("event")
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        if event == "propose":
            q_min, q_max = int(issues[QUANTITY]["min"]), int(issues[QUANTITY]["max"])
            t_min, t_max = int(issues[TIME]["min"]), int(issues[TIME]["max"])
            p_min, p_max = int(issues[UNIT_PRICE]["min"]), int(issues[UNIT_PRICE]["max"])
            return {"offer": [random.randint(q_min, q_max), random.randint(t_min, t_max),
                              random.randint(p_min, p_max)]}

        if event == "respond":
            return {"response": "accept"}

        return {}
    except Exception:
        return {}
