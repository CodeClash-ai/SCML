"""Port of SCML2022 OneShot team_94 ``AdaptiveQlAgent`` (QlAgent3) to CodeClash.

Source: scml_agents/scml2022/oneshot/team_94/qlagent3.py (class ``AdaptiveQlAgent``,
LIZONGCAN, Kyoto University). Tags: Reinforcement Learning / Heuristic / Imitation.

*** FLAG: THIS IS A Q-LEARNING AGENT. Its action selection is driven by trained
Q-tables loaded from ``q_seller.txt`` / ``q_buyer.txt`` (plus epsilon-greedy
exploration, ``smart_init`` Q priors, and per-step/opponent memory). None of that is
reproducible from the observation dict alone, so those are DROPPED. ***

What IS ported (deterministically) is the agent's own rule-based fallback path -- the
``propose_greedy`` / ``respond_greedy`` methods (a LearningAgent-style time-concession
greedy, concession exponent 0.3) together with the "DIRECT RISK MANAGEMENT" guardrails
from ``_q_learning_select_action`` that veto trades which are unprofitable given the
exogenous per-unit price. This is the closest faithful, weight-free approximation.

  * ``propose``: quantity sized to remaining need; price concedes linearly
    (``th = (1 - relative_time) ** 0.3``; seller ``mn + th*(mx-mn)``, buyer
    ``mx - th*(mx-mn)``).
  * ``respond``: END if nothing left; else accept iff quantity fits need AND price
    clears the concession threshold AND passes the risk guard, else counter.
  * risk guard (approx of upstream): a seller ends/refuses if the offered price is at
    or below its exogenous input cost per unit; a buyer if the price is at or above its
    exogenous output revenue per unit (i.e. the deal would not be profitable).

DROPPED vs upstream: the entire Q-learning core (Q-tables, epsilon-greedy exploration,
smart_init priors, reward shaping, opportunistic random high/low offers), the
production-cost term of the profit calc (``awi.profile.cost`` is not exposed -- only
exogenous prices are, so the risk guard is a looser cost-free bound), and the
opponent/accepted-price memory slacks. Remaining-need uses exposed ``needed_sales`` /
``needed_supplies``. Never raises; returns {} to defer to the trusted fallback.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.3  # upstream concession_exponent default = 0.3


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _threshold(state):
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
        return int(round(up_min + th * (up_max - up_min)))
    return int(round(up_max - th * (up_max - up_min)))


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


def _unprofitable(awi, nmi, price):
    """Risk guard: True if accepting `price` would not be profitable given exogenous
    per-unit price (cost-free approximation of upstream's profit veto)."""
    if _is_selling(awi, nmi):
        q = awi.get("current_exogenous_input_quantity", 0) or 0
        if q <= 0:
            return False
        cost_per_unit = float(awi.get("current_exogenous_input_price", 0) or 0) / (q + 0.05)
        return price <= cost_per_unit
    q = awi.get("current_exogenous_output_quantity", 0) or 0
    if q <= 0:
        return False
    revenue_per_unit = float(awi.get("current_exogenous_output_price", 0) or 0) / (q + 0.05)
    return price >= revenue_per_unit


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

            price, qty = current[UNIT_PRICE], current[QUANTITY]
            # risk guard: refuse unprofitable trades outright
            if _unprofitable(awi, nmi, price):
                return {"response": "end"}
            # too much, or price below concession threshold -> counter
            if qty > needs or not _is_good_price(awi, nmi, state, price):
                counter = _best_offer(awi, nmi, state)
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}
            return {"response": "accept"}

        return {}
    except Exception:
        return {}
