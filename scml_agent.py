"""Port of SCML2021 OneShot team_72 `Agent97` to the CodeClash `decide()` contract.

Source: scml_agents/scml2021/oneshot/team_72/agent97.py (class ``Agent97``).
Agent97 is a reputation- and history-driven concession agent:
  * it maintains a per-opponent ``reputation`` (updated via a sigmoid of the gap between
    the opponent's offer and its own expected price, decayed over the negotiation), plus
    per-partner best-price history (``_selling_log`` / ``_buying_log`` / ``best_offered_*``)
    populated in ``on_negotiation_success`` / ``on_negotiation_failure``;
  * PROPOSE: price = best_price -/+ th * (best - worst), where the concession fraction
    ``th = 0.7 * |sigmoid(reputation)|`` clamped to a floor of 0.2 (so 0.2 by default,
    before any reputation is accrued); quantity = remaining need;
  * RESPOND: ACCEPT iff the offer is within ``th`` of the best price
    (seller: best - offer_price <= th*span; buyer: offer_price - worst <= th*span).
  * a tiny time factor ``get_concession`` (exponent 0.04, i.e. ~1.0) scales the price band.

DROPPED (no cross-call callbacks / persistent state in the stateless contract):
  * the reputation model and its sigmoid updates -> concession fraction fixed at its 0.2
    floor (the value used before any reputation is accumulated, which dominates early play);
  * the success/failure price-history logs and ``best_offered_*`` (no callbacks) -> the
    best/worst price band collapses to the issue's [min, max] range;
  * the ~1.0 ``get_concession`` time factor.
The result is Agent97's default (reputation-free) fixed-20%-concession behavior.

Returns {} on missing inputs so the trusted greedy fallback takes over. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_THRESHOLD = 0.2  # Agent97's concession-fraction floor (reputation-free default)


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _proposed_price(awi, nmi):
    """seller: max - th*span ; buyer: min + th*span (concede a fixed fraction from best)."""
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    span = up_max - up_min
    if _is_selling(awi, nmi):
        return int(round(up_max - _THRESHOLD * span))
    return int(round(up_min + _THRESHOLD * span))


def _is_acceptable(awi, nmi, price):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    span = up_max - up_min
    if span <= 0:
        return True
    if _is_selling(awi, nmi):
        return (up_max - price) <= _THRESHOLD * span   # within th of best sell price
    return (price - up_min) <= _THRESHOLD * span        # within th of best buy price


def _best_offer(awi, nmi):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(needs), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, _proposed_price(awi, nmi)]


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        if event == "propose":
            offer = _best_offer(awi, nmi)
            return {"offer": offer} if offer else {}

        if event == "respond":
            state = observation.get("state") or {}
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}

            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                # upstream: accept only an extreme price when over-supplied; here just end.
                return {"response": "end"}

            if _is_acceptable(awi, nmi, current[UNIT_PRICE]):
                return {"response": "accept"}
            counter = _best_offer(awi, nmi)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
