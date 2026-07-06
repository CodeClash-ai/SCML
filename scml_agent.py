"""Port of SCML2024 OneShot team_172 `FairT4T` to the CodeClash `decide()` contract.

Source: scml_agents/scml2024/oneshot/team_172/fairt4t.py (class ``FairT4T``).
A tit-for-tat ``OneShotSyncAgent``:

  * Remembers each partner's last bid (``opponents_last_bid``).
  * ``first_proposals``: distributes need over partners at best price, but MIRRORS a
    partner's last bid quantity when it is "good enough" -- last_bid[QUANTITY] >=
    (threshold * cooperative_factor) * my_quantity, with threshold=0.8, cooperative_factor
    =0.4 (i.e. an adjusted factor of 0.32).
  * ``counter_all``: AC_next acceptance -- accept the best partner subset when
    ``alpha * max_util + beta >= util(my upcoming offer)`` with alpha=1.2, beta=15
    (a generous, cooperative bonus), reciprocating concessions via a moving
    ``target_utility``.

Per-negotiator adaptation (the arena calls ``decide`` per single negotiation, not the
sync ``counter_all``; and there is no ufun): the powerset utility search and the
target-utility tracking collapse to a quantity/price tit-for-tat that keeps the same
cooperative flavor. We keep a module-level ``_LAST_BID`` dict keyed by negotiator_id to
reproduce the "mirror the partner's last bid" behavior across calls.

  * propose: mirror the partner's last-seen quantity if it clears 0.32*my_share, else
    offer my share; always at best price.
  * respond: END if no need. ACCEPT generously (the beta=15 bonus makes AC_next accept
    readily): accept when the offered quantity does not over-shoot need and the price is
    no worse than the midpoint (a cooperative bar). Otherwise REJECT and counter by
    mirroring the partner's quantity (tit-for-tat) at best price.

DROPPED (no ufun / no all-partner view / no per-day callbacks): exact utility-based
AC_next and the moving target_utility; the alpha/beta acceptance is approximated by the
quantity-fit + midpoint-price bar above. Mirroring + cooperative acceptance is faithful.
Returns {} on missing inputs; never raises.
"""

import math

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_MIRROR_FACTOR = 0.8 * 0.4  # threshold * cooperative_factor = 0.32

# module-level per-negotiator memory (no cross-call state is guaranteed, but this
# approximates opponents_last_bid; harmless if reset between episodes)
_LAST_BID = {}


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _n_partners(awi, nmi):
    partners = awi.get("my_consumers") if _is_selling(awi, nmi) else awi.get("my_suppliers")
    n = len(partners) if partners else 1
    return max(1, n)


def _best_price(awi, nmi):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    return up_max if _is_selling(awi, nmi) else up_min


def _clamp_offer(awi, nmi, quantity):
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(quantity), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, _best_price(awi, nmi)]


def _price_ok(awi, nmi, price):
    """Cooperative acceptance bar: price at least as good as the midpoint for me."""
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    mid = (up_min + up_max) / 2.0
    return price >= mid if _is_selling(awi, nmi) else price <= mid


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        neg_id = observation.get("negotiator_id")
        need = _my_needs(awi, nmi)
        share = max(1, math.ceil(need / _n_partners(awi, nmi))) if need and need > 0 else 0

        if event == "propose":
            if share <= 0:
                return {}
            last = _LAST_BID.get(neg_id) if neg_id is not None else None
            if last and len(last) >= 3 and last[QUANTITY] >= _MIRROR_FACTOR * share:
                # tit-for-tat: mirror the partner's last quantity (at my best price)
                return {"offer": _clamp_offer(awi, nmi, last[QUANTITY])}
            return {"offer": _clamp_offer(awi, nmi, share)}

        if event == "respond":
            state = observation.get("state") or {}
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            if neg_id is not None:
                _LAST_BID[neg_id] = list(current)  # remember for future mirroring
            if not need or need <= 0:
                return {"response": "end"}

            offered = int(current[QUANTITY])
            # generous AC_next-like acceptance: fits need and price clears the cooperative bar
            if offered <= need and _price_ok(awi, nmi, current[UNIT_PRICE]):
                return {"response": "accept"}
            # tit-for-tat counter: mirror their quantity (bounded by need) at my best price
            counter = _clamp_offer(awi, nmi, min(offered, need) if offered > 0 else share)
            return {"response": "reject", "offer": counter}

        return {}
    except Exception:
        return {}
