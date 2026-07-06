"""Port of SCML2022 OneShot team_123 `Neko`.

Source: scml_agents/scml2022/oneshot/team_123/neko.py (class ``Neko``), with helpers
from base_agent.py (``BaseAgent``) and utils.py (get_price / get_proposal /
simple_round / td_concession_rate).

Strategy: each partner has a *target price* = the worst price Neko is willing to
settle for. It offers its best (issue-extreme) price early and concedes toward the
target as the round deadline nears, using a time-based concession rate
``cr = 1 - ((n_steps-step-1)/(n_steps-1))**e`` (e=0.5). Offer price =
``mx - cr*(mx-mn)`` (seller) / ``mn + cr*(mx-mn)`` (buyer), where the target and the
issue extreme bracket [mn,mx]. Quantity = remaining need (capped by the last offer's
quantity if known). On respond: END if satisfied, REJECT if offered quantity exceeds
need, else ACCEPT iff the offered price is at least as good as the price it would
itself offer right now.

The target starts at ``worst_price_rate * base_price`` where base_price is the
product's market price and ``worst_price_rate = 0.95 - disposal_cost/5`` (seller) or
``0.95 - shortfall_penalty/5`` (buyer).

Dropped/approximated vs upstream (stateless observation, no step/success callbacks):
  * base_price: upstream reads awi.trading_prices/catalog_prices (NOT exposed here).
    Approximated by the midpoint of the unit-price issue range as a market proxy.
  * The dynamic target-price adaptation in ``step()`` (improve target after multiple
    contracts, worsen it after empty/low-quantity days) is DROPPED -> the target is
    the static init value. Per-negotiator ``_improve/_worsen_target_price`` refinement
    is dropped with it.
  * needs from awi.needed_sales/needed_supplies; is_seller from per-negotiation
    product (== upstream profile.level==0 for oneshot).
  * concession uses state.relative_time; last-offer quantity is remembered via a
    module-level dict keyed by negotiator_id (no per-step reset).
Returns {} on missing inputs. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_E = 0.5  # upstream: self._e = 0.5

_last_qty = {}  # negotiator_id -> last received offer quantity


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _base_price(nmi):
    """Market-price proxy: midpoint of the unit-price issue range."""
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    return (mn + mx) / 2.0


def _concession_rate(state):
    """cr in [0,1]: 0 at start (offer best price) -> 1 at deadline (offer target)."""
    rt = state.get("relative_time")
    if rt is None:
        return 0.0
    return 1.0 - (1.0 - float(rt)) ** _E


def _target_price(awi, nmi):
    is_sell = _is_selling(awi, nmi)
    base = _base_price(nmi)
    if is_sell:
        rate = 0.95 - float(awi.get("current_disposal_cost", 0) or 0) / 5.0
    else:
        rate = 0.95 - float(awi.get("current_shortfall_penalty", 0) or 0) / 5.0
    rate = min(rate, 1.0)
    if is_sell:
        return base * rate
    return base * (2 - rate)


def _offer_price(awi, nmi, state):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    is_sell = _is_selling(awi, nmi)
    target = _target_price(awi, nmi)
    limit = up_max if is_sell else up_min
    mx = max(target, limit)
    mn = min(target, limit)
    cr = _concession_rate(state)
    if is_sell:
        return mx - cr * (mx - mn)
    return mn + cr * (mx - mn)


def _is_better(awi, nmi, a, b):
    if _is_selling(awi, nmi):
        return a >= b
    return a <= b


def _make_proposal(awi, nmi, state, negotiator_id):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = int(needs)
    last = _last_qty.get(negotiator_id)
    if last is not None:
        quantity = min(quantity, last)
    quantity = max(q_min, min(quantity, q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    price = _offer_price(awi, nmi, state)
    price = max(up_min, min(int((price * 2 + 1) // 2), up_max))
    return [quantity, time, price]


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        negotiator_id = observation.get("negotiator_id")
        if len(issues) < 3:
            return {}

        if event == "propose":
            offer = _make_proposal(awi, nmi, observation.get("state") or {}, negotiator_id)
            return {"offer": offer} if offer else {}

        if event == "respond":
            state = observation.get("state") or {}
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            if negotiator_id is not None:
                _last_qty[negotiator_id] = current[QUANTITY]

            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}
            if current[QUANTITY] > needs:
                counter = _make_proposal(awi, nmi, state, negotiator_id)
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

            target = _offer_price(awi, nmi, state)
            if not _is_better(awi, nmi, current[UNIT_PRICE], target):
                counter = _make_proposal(awi, nmi, state, negotiator_id)
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}
            return {"response": "accept"}

        return {}
    except Exception:
        return {}
