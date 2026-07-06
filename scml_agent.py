"""Port of SCML2023 OneShot team_127 (AgentSAS) to the CodeClash `decide()` contract.

Source: scml_agents/scml2023/oneshot/team_127/agents.py (class ``AgentSAS`` ->
``LearningAgent`` -> ``AdaptiveAgent`` -> ``BetterAgent`` -> ``SimpleAgent``).

``AgentSAS`` is the classic greedy time-concession OneShot agent with two price-range
refinements layered on the concession:
  * AdaptiveAgent/LearningAgent: tighten the acceptable price range toward the best
    price this opponent has offered so far (seller floor rises to the highest price
    seen; buyer ceiling drops to the lowest), bounded by a ``range_slack`` of 0.04 so
    it never pins the range fully to the opposite bound.
  * AgentSAS ``History``: after >2 recorded prices for an opponent, LINEARLY
    EXTRAPOLATE the opponent's next price (next = 2*newest - previous) and further raise
    the seller floor / lower the buyer ceiling toward that prediction -- i.e. it bets the
    opponent keeps conceding at the same rate.

Then it offers/accepts a price conceding linearly over time (concession_exponent 0.2,
the BetterAgent default AgentSAS keeps), quantity sized to remaining need.

Substitutions vs upstream:
  * best-price and price-history memory kept MODULE-LEVEL keyed by
    (player, negotiator_id); there is no per-step reset callback, so the History is
    updated once per ``respond`` (per round) rather than once per day, and persists
    across days -- an approximation.
  * concession threshold uses ``state["relative_time"]`` (upstream: step/n_steps).
  * DROPPED the ``on_negotiation_success``-fed accumulators (best_acc / best_opp_acc and
    their slacks, incl. the acc_price_slack=inf term) -- no success callback in decide.
  * "Need" uses needed_sales/needed_supplies.

Returns {} on missing inputs so the trusted greedy fallback takes over. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.2
_RANGE_SLACK = 0.04

_best_selling = {}   # key -> highest price opponent offered (seller floor)
_best_buying = {}    # key -> lowest price opponent offered (buyer ceiling)
_history = {}        # key -> list of recent opponent prices (for extrapolation)


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _key(observation):
    return (observation.get("player"), observation.get("negotiator_id"))


def _threshold(state):
    rt = state.get("relative_time")
    if rt is None:
        return 1.0
    return max(0.0, 1.0 - float(rt)) ** _CONCESSION_EXPONENT


def _assume_next_price(key):
    """AgentSAS.History.assume_next_price: 2*newest - previous (linear trend)."""
    hist = _history.get(key)
    if not hist or len(hist) < 3:
        return None
    newest, previous = hist[-1], hist[-2]
    return 2 * newest - previous


def _price_range(awi, nmi, key):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    mn, mx = up_min, up_max
    pred = _assume_next_price(key)
    if _is_selling(awi, nmi):
        bs = _best_selling.get(key)
        if bs is not None:  # LearningAgent: floor rises to best seen (slack-bounded)
            mn = min(up_max * (1 - _RANGE_SLACK), max(up_min, bs))
        if pred is not None:  # AgentSAS: raise floor toward predicted next price
            mn = max(mn, pred)
        mn = max(up_min, min(mn, up_max))
    else:
        bb = _best_buying.get(key)
        if bb is not None:
            mx = max(up_min * (1 + _RANGE_SLACK), min(up_max, bb))
        if pred is not None:
            mx = min(mx, pred)
        mx = max(up_min, min(mx, up_max))
    return mn, mx


def _find_good_price(awi, nmi, state, key):
    mn, mx = _price_range(awi, nmi, key)
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return mn + th * (mx - mn)
    return mx - th * (mx - mn)


def _is_good_price(awi, nmi, state, key, price):
    mn, mx = _price_range(awi, nmi, key)
    span = mx - mn
    if span <= 0:
        return True
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return (price - mn) >= th * span
    return (mx - price) >= th * span


def _clamp(v, lo, hi):
    return max(lo, min(int(round(v)), hi))


def _best_offer(awi, nmi, state, key):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(needs), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = _clamp(awi.get("current_step", t_min), t_min, t_max)
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    price = _clamp(_find_good_price(awi, nmi, state, key), up_min, up_max)
    return [quantity, time, price]


def _record(awi, nmi, key, price):
    if _is_selling(awi, nmi):
        prev = _best_selling.get(key)
        _best_selling[key] = price if prev is None else max(prev, price)
    else:
        prev = _best_buying.get(key)
        _best_buying[key] = price if prev is None else min(prev, price)
    hist = _history.setdefault(key, [])
    hist.append(price)
    if len(hist) > 8:
        del hist[0]


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        state = observation.get("state") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}
        key = _key(observation)

        if event == "propose":
            offer = _best_offer(awi, nmi, state, key)
            return {"offer": offer} if offer else {}

        if event == "respond":
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}

            too_much = current[QUANTITY] > needs
            good = _is_good_price(awi, nmi, state, key, current[UNIT_PRICE])
            _record(awi, nmi, key, current[UNIT_PRICE])

            if not too_much and good:
                return {"response": "accept"}
            counter = _best_offer(awi, nmi, state, key)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
