"""Port of SCML2021 OneShot team_90 `PDPSyncAgent` to the CodeClash `decide()` contract.

Source: scml_agents/scml2021/oneshot/team_90/run.py (class ``PDPSyncAgent``,
"Predictive Dynamical Programming agent based on GreedySyncAgent").
Authors: David Krongauz, Hadar Ben-Efraim (Bar-Ilan Univ.).

Upstream strategy (``counter_all``): over the *set* of simultaneous offers, it runs a
0/1 knapsack (with memoization) to pick the subset of offers whose total quantity best
fills remaining need, then ACCEPTs that subset iff its combined utility clears a
time-declining threshold ``_th(step, n_steps) * ufun.max_utility``. Rejected negotiators
get a counter of ``(max(1, needs - secured), current_step, good_price)`` where
``good_price`` conceding linearly from best->worst over time (inherited GreedySyncAgent
``_find_good_price``). The acceptance threshold itself is nudged (0.2 vs 0.4) by a
pickled sklearn model (input_model.sav / output_model.sav) predicting a price regime.

DROPPED (cannot be reproduced faithfully in the per-negotiation stateless contract):
  * the cross-negotiation KNAPSACK coordination -- ``decide`` sees one negotiation at a
    time, not the full batch of offers, so we cannot jointly optimize the accept-set.
    We instead accept greedily when a single offer's quantity fits remaining need and
    its price clears the concession threshold.
  * the pickled ML threshold model (no weights, no sklearn) -- we use a fixed concession
    threshold like the reference greedy port.
  * ``secured`` tracking via ``on_negotiation_success`` (no callback) -- we use the
    exposed ``needed_sales`` / ``needed_supplies`` instead.

Returns {} on missing inputs so the trusted greedy fallback takes over. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.4  # GreedySyncAgent default regime (upstream randomizes)


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _threshold(state):
    """Descending concession threshold in [0, 1]: 1.0 at start -> 0.0 at deadline."""
    rt = state.get("relative_time")
    if rt is None:
        return 1.0
    return (1.0 - float(rt)) ** _CONCESSION_EXPONENT


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _find_good_price(awi, nmi, state):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return int(round(up_min + th * (up_max - up_min)))   # sell high early, concede down
    return int(round(up_max - th * (up_max - up_min)))       # buy low early, concede up


def _is_good_price(awi, nmi, state, price):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    span = up_max - up_min
    if span <= 0:
        return True
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return (price - up_min) >= th * span
    return (up_max - price) >= th * span


def _best_offer(awi, nmi, state):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(needs), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, _find_good_price(awi, nmi, state)]


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        if event == "propose":
            offer = _best_offer(awi, nmi, observation.get("state") or {})
            return {"offer": offer} if offer else {}

        if event == "respond":
            state = observation.get("state") or {}
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}

            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}

            # single-offer surrogate for the upstream knapsack accept-set: accept when the
            # offered quantity fits our remaining need and the price clears the threshold.
            if current[QUANTITY] > needs:
                counter = _best_offer(awi, nmi, state)
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

            if _is_good_price(awi, nmi, state, current[UNIT_PRICE]):
                return {"response": "accept"}
            counter = _best_offer(awi, nmi, state)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
