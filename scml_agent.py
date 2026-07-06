"""Port of SCML2023 team_145's ForestAgent to the CodeClash `decide()` contract.

Source: scml_agents/scml2023/oneshot/team_145/forest_agent.py (class ``ForestAgent`` built
on ``AgentOneOneTwo`` from team_145/other_agents/agent_team86.py).

ForestAgent trains two online ``sklearn.RandomForestRegressor``s (warm_start) on the
running history of best selling/buying prices and uses their prediction to further tighten
its price bound. There are NO saved weights -- the forests are fit during the simulation --
but sklearn/numpy are unavailable in this runtime, so the RANDOM-FOREST refinement is
DROPPED and we port the heuristic core it inherits from ``AgentOneOneTwo``:

  * greedy quantity sized to remaining need, clamped to the QUANTITY issue;
  * ``BetterAgent`` time concession with exponent 0.6 (COMPROMISE_CONSTANT); the descending
    threshold is th = ((n_steps-step-1)/(n_steps-1))^0.6, and 0 on the final round;
  * the price range is tightened by the MEAN of the best prices seen so far this day
    (mn = max(mn, mean(best_selling)) when selling; mx = min(mx, mean(best_buying)) when
    buying). The dropped forest merely predicts a trend over this same history, so the mean
    is a faithful heuristic stand-in;
  * accept only if quantity <= needs AND the offered price clears the (adaptive) threshold.

Simplifications:
  * RandomForest online-trained price prediction dropped (no sklearn/numpy/weights).
  * best-price history kept in a MODULE-LEVEL dict keyed by player, reset when the world
    step changes (upstream reset via ``before_step``; no such callback here).
  * negotiation ``n_steps`` is not exposed, so the concession threshold uses
    ``state["relative_time"]`` as ((1 - relative_time))^0.6.

Never raises; returns {} to defer to the trusted greedy fallback.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.6  # COMPROMISE_CONSTANT upstream

# module-level per-day price memory + step marker for reset
_best_selling = {}   # player -> list of running-max prices offered while selling
_best_buying = {}    # player -> list of running-min prices offered while buying
_step_marker = {}    # player -> world step the memory was recorded for


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _threshold(state):
    rt = state.get("relative_time")
    if rt is None:
        return 1.0
    return max(0.0, 1.0 - float(rt)) ** _CONCESSION_EXPONENT


def _mean(values, default):
    return sum(values) / len(values) if values else default


def _reset_if_new_step(player, awi):
    step = awi.get("current_step")
    if _step_marker.get(player) != step:
        _step_marker[player] = step
        _best_selling[player] = []
        _best_buying[player] = []


def _price_range(awi, nmi, player):
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    if _is_selling(awi, nmi):
        mn = max(mn, _mean(_best_selling.get(player, []), mn))
    else:
        mx = min(mx, _mean(_best_buying.get(player, []), mx))
    return mn, mx


def _find_good_price(awi, nmi, state, player):
    mn, mx = _price_range(awi, nmi, player)
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return mn + th * (mx - mn)
    return mx - th * (mx - mn)


def _is_good_price(awi, nmi, state, player, price):
    mn, mx = _price_range(awi, nmi, player)
    span = mx - mn
    if span <= 0:
        return True
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return (price - mn) >= th * span
    return (mx - price) >= th * span


def _clamp(v, lo, hi):
    return max(lo, min(int(round(v)), hi))


def _best_offer(awi, nmi, state, player):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = _clamp(needs, q_min, q_max)
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = _clamp(awi.get("current_step", t_min), t_min, t_max)
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    price = _clamp(_find_good_price(awi, nmi, state, player), up_min, up_max)
    return [quantity, time, price]


def _record(awi, nmi, player, price):
    if _is_selling(awi, nmi):
        lst = _best_selling.setdefault(player, [])
        val = max(price, max(lst)) if lst else price
        if val not in lst:
            lst.append(val)
    else:
        lst = _best_buying.setdefault(player, [])
        val = min(price, min(lst)) if lst else price
        if val not in lst:
            lst.append(val)


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        state = observation.get("state") or {}
        player = observation.get("player")
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        _reset_if_new_step(player, awi)

        if event == "propose":
            offer = _best_offer(awi, nmi, state, player)
            return {"offer": offer} if offer else {}

        if event == "respond":
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}

            # decide from history recorded so far, then record this offer (upstream order)
            too_much = current[QUANTITY] > needs
            good = _is_good_price(awi, nmi, state, player, current[UNIT_PRICE])
            _record(awi, nmi, player, current[UNIT_PRICE])

            if not too_much and good:
                return {"response": "accept"}
            counter = _best_offer(awi, nmi, state, player)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
