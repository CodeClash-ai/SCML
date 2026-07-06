"""Port of SCML2023 OneShot team_149 `Shochan` to the CodeClash `decide()` contract.

Source: scml-agents/scml2023/oneshot/team_149/agents.py (class ``Shochan``, subclass of
``AdaptiveAgent``/``BetterAgent``, concession_exponent = 0.2). Its signature behaviour is a
negotiation-round-parity quantity schedule in ``best_offer``: round 1 -> full need, round 2
-> need-1, round 6 -> full need but with the price flipped to the *concession* extreme, odd
rounds -> halve the need (only if need still exceeds half the exogenous output), even rounds
-> full need. It opens at the own-best price extreme (max for a seller, min for a buyer) and
accepts when quantity fits and price clears a linear concession threshold.

Dropped / approximated:
  * ``self.now`` (need-met flag maintained across on_negotiation_success) -> approximated by
    ``needs <= 0``; there are no success callbacks here.
  * The economic disposal-cost vs shortfall-penalty accept/reject overrides and the deadline
    (step > 6) forced accept relied on ``awi.trading_prices`` which is NOT exposed in this
    contract, so they are dropped; the price-goodness test uses the unit-price issue bounds
    (instead of trading_prices[0..2]) as the concession range.
  * ``_th`` uses ``state.relative_time`` instead of ``state.step / nmi.n_steps``.
Note: the original ``best_offer`` can leave quantity = -1 for some odd rounds; here quantity
is clamped into the issue range so the offer stays valid.
Returns {} on missing inputs so the trusted greedy fallback takes over.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.2


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _th(state):
    rt = state.get("relative_time")
    if rt is None:
        return 1.0
    return (1.0 - float(rt)) ** _CONCESSION_EXPONENT


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _best_offer(awi, nmi, state):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    issues = nmi["issues"]
    q_min, q_max = _issue_bounds(issues, QUANTITY)
    t_min, t_max = _issue_bounds(issues, TIME)
    up_min, up_max = _issue_bounds(issues, UNIT_PRICE)
    selling = _is_selling(awi, nmi)

    # own-best opener; num == 6 flips to the concession extreme
    base_price = up_max if selling else up_min
    flip_price = up_min if selling else up_max
    price = base_price

    num = int(state.get("step", 0))
    exo_out = awi.get("current_exogenous_output_quantity", 0)
    half_exo = (exo_out + 1) // 2

    quantity = None
    if num == 1:
        quantity = needs
    elif num == 2:
        quantity = max(needs - 1, 0)
    elif num == 6:
        price = flip_price
        quantity = needs
    elif num % 2 == 1:
        if needs > half_exo:
            quantity = (needs + 1) // 2
    else:
        quantity = needs

    if quantity is None:
        quantity = needs  # source could leave -1; use full need to stay valid
    quantity = max(q_min, min(int(quantity), q_max))
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, price]


def _is_good_price(awi, nmi, state, price):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    span = up_max - up_min
    if span <= 0:
        return True
    th = _th(state)
    if _is_selling(awi, nmi):
        return (price - up_min) >= th * span
    return (up_max - price) >= th * span


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}
        state = observation.get("state") or {}

        if event == "propose":
            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {}  # self.now -> propose returns None
            offer = _best_offer(awi, nmi, state)
            return {"offer": offer} if offer else {}

        if event == "respond":
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}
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
