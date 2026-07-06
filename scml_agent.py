"""Port of SCML2021 team_73's Gentle agent to the CodeClash `decide()` contract.

Source: scml_agents/scml2021/oneshot/team_73/oneshot_agents.py (class ``Gentle``,
built on ``AdaptiveAgent`` -> ``BetterAgent`` -> ``SimpleAgent``; helpers in
nego_utils.py).

``Gentle`` is a greedy time-concession negotiator (the AdaptiveAgent core) wrapped in
an elaborate end-game controller: near the last round it switches concession/accept
parameters based on a market ``environment_factor`` (buyer/seller counts), whether it
already has agreements with this opponent, the opponent's concession-rate change, an
opponent ranking by mean agreed price, and a family of "slack" variables that reshape
the acceptable price range. All of that depends on cross-day contract history,
market-structure (all_suppliers/my_consumers) and per-negotiation offer logs that are
not available to a stateless ``decide``.

This port faithfully reproduces the AdaptiveAgent core that Gentle inherits:
  * greedy quantity sized to remaining need, clamped to the QUANTITY issue and to
    ``n_lines`` (Gentle caps proposed quantity at profile.n_lines);
  * linear price concession (concession_exponent 0.1, Gentle's value) via
    ``state["relative_time"]`` (upstream used ``state.step / nmi.n_steps``);
  * the "adaptive" price-range tightening by the best price seen so far from this
    opponent -- for a seller the floor rises to the best (highest) price offered,
    for a buyer the ceiling drops to the best (lowest) price offered -- kept in
    MODULE-LEVEL state keyed by (player, negotiator_id). No per-step reset callback
    exists, so this memory persists across days (an approximation).

Dropped: every Gentle-specific end-game refinement (environment_factor, opponent
rank, opponent concession-rate detection, first_offer_price, and all slack variables)
plus the success-contract history they read. "Need" uses needed_sales/needed_supplies.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.1

# module-level best-price memory (no per-step reset callback available)
_best_selling = {}   # key -> highest price opponent offered (seller floor)
_best_buying = {}    # key -> lowest price opponent offered (buyer ceiling)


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
    return max(0.0, 1.0 - float(rt)) ** _CONCESSION_EXPONENT


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _key(observation):
    return (observation.get("player"), observation.get("negotiator_id"))


def _price_range(awi, nmi, key):
    """Base UNIT_PRICE range, tightened by the best price seen from this opponent."""
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    if _is_selling(awi, nmi):
        bs = _best_selling.get(key)
        if bs is not None:
            mn = max(mn, min(bs, mx))
    else:
        bb = _best_buying.get(key)
        if bb is not None:
            mx = min(mx, max(bb, mn))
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
    n_lines = awi.get("n_lines")
    quantity = min(int(needs), q_max)
    if n_lines:
        quantity = min(quantity, int(n_lines))
    quantity = max(q_min, quantity)
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = _clamp(awi.get("current_step", t_min), t_min, t_max)
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    price = _clamp(_find_good_price(awi, nmi, state, key), up_min, up_max)
    return [quantity, time, price]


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

            # decide using existing memory, then record this opponent's price
            too_much = current[QUANTITY] > needs
            good = _is_good_price(awi, nmi, state, key, current[UNIT_PRICE])

            if _is_selling(awi, nmi):
                prev = _best_selling.get(key)
                _best_selling[key] = current[UNIT_PRICE] if prev is None else max(prev, current[UNIT_PRICE])
            else:
                prev = _best_buying.get(key)
                _best_buying[key] = current[UNIT_PRICE] if prev is None else min(prev, current[UNIT_PRICE])

            if not too_much and good:
                return {"response": "accept"}
            counter = _best_offer(awi, nmi, state, key)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
