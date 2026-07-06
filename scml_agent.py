"""Port of SCML2023 OneShot team_poli_usp `QuantityOrientedAgent` to the CodeClash `decide()`.

Source: scml-agents/scml2023/oneshot/team_poli_usp/quantity_oriented_agent.py (class
``QuantityOrientedAgent``, an ``OneShotAgent``). A quantity-focused agent that insists on its
own-best price for the first ``p = 17`` negotiation rounds (``best_offer``), then switches to a
"quick" concession that offers the *partner's* best price to close (``quick_offer``). On the
responding side it accepts any offer whose quantity is <= its need (best outcome when equal),
and in the last rounds (step >= 18) also accepts an over-quantity offer as long as it is within
one full need of the target, to minimise losses.

Faithful core kept: propose split-then-full quantity schedule, price = own-best for step <= 17
and partner-best for step > 17 (with the step <= 3 half-split), and the quantity-tolerant
acceptance rule including the step >= 18 relaxation.

Dropped / approximated: ``secured``/``rejection`` counters and ``n_partners`` (from callbacks
that don't exist here) are unused; ``needed_sales`` / ``needed_supplies`` supply the remaining
need directly. Round index uses ``state.step`` as in the source.
Returns {} on missing inputs so the trusted greedy fallback takes over.
"""

import math

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_INSIST_ROUNDS = 17  # source: p = 17


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _clamp_offer(awi, nmi, quantity, price):
    issues = nmi["issues"]
    q_min, q_max = _issue_bounds(issues, QUANTITY)
    t_min, t_max = _issue_bounds(issues, TIME)
    up_min, up_max = _issue_bounds(issues, UNIT_PRICE)
    quantity = max(q_min, min(int(quantity), q_max))
    price = max(up_min, min(int(price), up_max))
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, price]


def _best_offer(awi, nmi):
    """Insist on own-best price; full need if <= 5 else half."""
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    quantity = needs if needs <= 5 else math.ceil(needs / 2)
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    price = up_max if _is_selling(awi, nmi) else up_min
    return _clamp_offer(awi, nmi, quantity, price)


def _quick_offer(awi, nmi, step):
    """Concede to the partner's best price to close the deal."""
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    if step <= 3:
        quantity = needs if needs <= 5 else math.ceil(needs / 2)
    else:
        quantity = needs
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    price = up_min if _is_selling(awi, nmi) else up_max  # partner-best price
    return _clamp_offer(awi, nmi, quantity, price)


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}
        state = observation.get("state") or {}
        step = int(state.get("step", 0))

        if event == "propose":
            offer = _best_offer(awi, nmi) if step <= _INSIST_ROUNDS else _quick_offer(awi, nmi, step)
            return {"offer": offer} if offer else {}

        if event == "respond":
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}
            oq = current[QUANTITY]
            if oq == needs:
                return {"response": "accept"}
            if oq < needs:
                return {"response": "accept"}
            if abs(oq - needs) < needs and step >= 18:
                return {"response": "accept"}
            return {"response": "reject"}

        return {}
    except Exception:
        return {}
