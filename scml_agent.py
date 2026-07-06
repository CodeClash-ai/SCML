"""Port of SCML2023 OneShot team_148 `AgentVSCforOneShot` to the CodeClash `decide()` contract.

Source: scml-agents/scml2023/oneshot/team_148/agents.py (class ``AgentVSCforOneShot``,
an ``OneShotSyncAgent`` + ``BetterAgent``). ``BetterAgent`` concedes price linearly over
time (concession_exponent = 2.0); ``best_offer`` sizes quantity to remaining need split
across the still-open partners and opens at the extreme (own-best) price; ``counter_all``
accepts a chosen subset of offers when their aggregate ufun value clears a time-decaying
threshold ``0.1 + 0.8 * mean(_th)``.

Faithful core kept: extreme-price opener, quantity = need / n_partners, linear price
concession with e = 2.0, accept-if-quantity-fits-and-price-good.

Dropped / approximated (no cross-call ufun, no callbacks, one negotiation per call):
  * the multi-offer aggregate-utility acceptance of ``counter_all`` is approximated by a
    per-offer concession-threshold price check (``_is_good_price``);
  * ``has_agreed`` per-partner tracking is unavailable (no on_negotiation_success), so the
    partner-count divisor uses len(my_consumers/my_suppliers) with no agreed-count subtraction;
  * ``_th`` uses ``state.relative_time`` instead of ``state.step / nmi.n_steps``.
Returns {} on missing inputs so the trusted greedy fallback takes over.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 2.0  # BetterAgent default (AgentVSCforOneShot does not override it)


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _th(state):
    """Descending threshold in [0, 1]: ~1 early, 0 at the deadline."""
    rt = state.get("relative_time")
    if rt is None:
        return 1.0
    return (1.0 - float(rt)) ** _CONCESSION_EXPONENT


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _n_partners(awi, nmi):
    partners = awi.get("my_consumers") if _is_selling(awi, nmi) else awi.get("my_suppliers")
    n = len(partners) if partners else 1
    return max(1, n)


def _best_offer(awi, nmi, state):
    """first_proposals/best_offer: extreme own-best price, quantity split across partners."""
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    issues = nmi["issues"]
    q_min, q_max = _issue_bounds(issues, QUANTITY)
    raw = float(needs) / _n_partners(awi, nmi)
    quantity = max(q_min, min(int(round(raw)), q_max))
    if quantity < q_min:
        quantity = q_min
    t_min, t_max = _issue_bounds(issues, TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    up_min, up_max = _issue_bounds(issues, UNIT_PRICE)
    price = up_max if _is_selling(awi, nmi) else up_min
    return [quantity, time, price]


def _good_price_offer(awi, nmi, state):
    """BetterAgent.propose: like best_offer but price concedes linearly over time."""
    offer = _best_offer(awi, nmi, state)
    if offer is None:
        return None
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    th = _th(state)
    if _is_selling(awi, nmi):
        offer[UNIT_PRICE] = int(round(up_min + th * (up_max - up_min)))
    else:
        offer[UNIT_PRICE] = int(round(up_max - th * (up_max - up_min)))
    return offer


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
            offer = _good_price_offer(awi, nmi, state)
            return {"offer": offer} if offer else {}

        if event == "respond":
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}
            counter = _best_offer(awi, nmi, state)
            if current[QUANTITY] > needs:
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}
            if _is_good_price(awi, nmi, state, current[UNIT_PRICE]):
                return {"response": "accept"}
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
