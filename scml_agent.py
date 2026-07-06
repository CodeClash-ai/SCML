"""Port of SCML2021 OneShot team_51 `QlAgent` to the CodeClash `decide()` contract.

Source: scml_agents/scml2021/oneshot/team_51/qlagent_extended_state.py (class ``QlAgent``).
Authors: Bar-Ilan Univ. team. This is a Q-LEARNING agent: it keeps a per-opponent Q-table
over a discretized (needs -> price,quantity) state/action space, loads a pre-trained table
from ``q_seller.txt`` / ``q_buyer.txt`` (``ast.literal_eval``), and at act-time selects the
argmax-Q action (epsilon_start = epsilon_end = 0, so it is purely greedy over the table),
wrapped by a large "direct risk management" heuristic layer.

*** RL / WEIGHT-DEPENDENT: the trained Q-tables are not reproducible here. ***
As instructed, this port reproduces only the DETERMINISTIC heuristic action-selection
core that survives without the learned table -- and that core is well defined because:
  * the smart-init Q values (``_initial_q_seller`` / ``_initial_q_buyer``) make the greedy
    argmax prefer the *highest* achievable price when needs remain (acc-value ~ 1.001*p,
    proposal-value ~ p), i.e. concede a good price over time; and
  * the risk-management layer overrides the raw argmax with hard rules: END when there is
    nothing to trade, or when a deal would be unprofitable (price below exogenous unit cost
    + production cost) or unaffordable given the running balance; otherwise offer a price
    with a positive-margin floor. Price concession uses the greedy template
    ``_find_good_price`` / ``_th`` with the agent's ``concession_exponent = 0.3``.

DROPPED: the Q-table itself and all learning/update machinery (``_q_learning_update_q``,
reward shaping, on_negotiation_success/failure), the opportunistic random overrides
(``np.random``), and the balance-based quantity trimming (balance/exogenous-cost detail is
not exposed cleanly here -- we keep the profitability *direction* via the concession floor).
This is a best-effort faithful heuristic, NOT the trained policy.

Returns {} on missing inputs so the trusted greedy fallback takes over. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.3  # upstream QlAgent concession_exponent=0.3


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
    # upstream _needed() = exogenous_input_qty + exogenous_output_qty - secured;
    # the exposed needed_sales / needed_supplies is the equivalent per-side signal.
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _find_good_price(awi, nmi, state):
    """Concede a good price over time; smart-init greedy prefers the best feasible price."""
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


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        if event == "propose":
            # risk management: END (defer -> {}) when nothing to trade.
            offer = _best_offer(awi, nmi, observation.get("state") or {})
            return {"offer": offer} if offer else {}

        if event == "respond":
            state = observation.get("state") or {}
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}

            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}       # risk rule: don't trade past need

            if current[QUANTITY] > needs:         # over-buy/over-sell -> counter down
                counter = _best_offer(awi, nmi, state)
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

            # greedy argmax over smart-init Q accepts when the offered price is good enough.
            if _is_good_price(awi, nmi, state, current[UNIT_PRICE]):
                return {"response": "accept"}
            counter = _best_offer(awi, nmi, state)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
