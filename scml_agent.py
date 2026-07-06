"""Port of scml.oneshot.agents.RandomOneShotAgent (built-in baseline).

Offers a random valid outcome; on responding, rarely ends, rarely accepts,
usually rejects (p_end=0.005, p_accept≈0.105 as upstream). Pure-stdlib; a weak
low rung for the ladder.
"""

import random

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
P_END = 0.005
P_ACCEPT = 0.1 + P_END  # upstream: p_accept = p_accept + p_end


def _rand_offer(awi, issues):
    q_min, q_max = int(issues[QUANTITY]["min"]), int(issues[QUANTITY]["max"])
    t_min, t_max = int(issues[TIME]["min"]), int(issues[TIME]["max"])
    p_min, p_max = int(issues[UNIT_PRICE]["min"]), int(issues[UNIT_PRICE]["max"])
    return [random.randint(q_min, q_max), random.randint(t_min, t_max), random.randint(p_min, p_max)]


def decide(observation):
    try:
        event = observation.get("event")
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        if event == "propose":
            return {"offer": _rand_offer(observation.get("awi") or {}, issues)}

        if event == "respond":
            r = random.random()
            if r < P_END:
                return {"response": "end"}
            if r < P_ACCEPT:
                return {"response": "accept"}
            return {"response": "reject", "offer": _rand_offer(observation.get("awi") or {}, issues)}

        return {}
    except Exception:
        return {}
