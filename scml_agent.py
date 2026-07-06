"""Port of SCML2024 OneShot team_193 `AandA` to the CodeClash `decide()` contract.

Source: scml_agents/scml2024/oneshot/team_193/AandA.py (class ``AandA``).
A cost-aware ``OneShotSyncAgent`` (built on the team's BetterSyncAgent/tier1 template):

  * ``first_proposals``: best price (max if selling, min if buying), need spread over partners.
  * ``counter_all``: over the powerset of partner offers, picks the subset minimizing
        loss = 0.90 * |offered_qty - need| + 0.10 * cost
    where cost = sum(unit prices) plus a penalty on the quantity gap (disposal cost when
    over, shortfall penalty when under). Accepts that subset when the quantity gap clears a
    time-growing threshold ``th = (n_lines//2) * relative_time**4``; leftover need is
    redistributed to the other partners as REJECT counters priced at THEIR own offered
    unit price (price-matching), not the agent's best price.

Per-negotiator adaptation (the arena calls ``decide`` per single negotiation, not the sync
``counter_all``): the powerset loss search collapses to a single-offer quantity-gap test
against the same threshold, keeping the distinctive price-matching counter.

  * propose: best price, quantity = ceil(need / n_partners) clamped to the issue range.
  * respond: END if no need. Compute th = (n_lines//2) * relative_time**4. ACCEPT when
    |offered_qty - need| <= th; otherwise REJECT and counter with quantity min(offered, need)
    at the PARTNER's own unit price (upstream's price-matching redistribution).

DROPPED (no all-partner view / no ufun): the full powerset loss minimization and the
cross-partner ``distribute_goods`` leftover allocation; the disposal/shortfall term in the
cost only broke ties between subsets, so the quantity-gap threshold (the actual accept gate)
is preserved exactly. Returns {} on missing inputs; never raises.
"""

import math

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2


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


def _threshold(awi, state):
    """Time-growing acceptance gate on the quantity gap: (n_lines//2) * relative_time**4."""
    n_lines = int(awi.get("n_lines", 0) or 0)
    mx = n_lines // 2
    rt = float(state.get("relative_time") or 0.0)
    return mx * (rt ** 4.0)


def _offer(awi, nmi, quantity, price=None):
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(quantity), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    p = _best_price(awi, nmi) if price is None else max(up_min, min(int(price), up_max))
    return [quantity, time, p]


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        need = _my_needs(awi, nmi)

        if event == "propose":
            if not need or need <= 0:
                return {}
            share = max(1, math.ceil(need / _n_partners(awi, nmi)))
            return {"offer": _offer(awi, nmi, share)}

        if event == "respond":
            state = observation.get("state") or {}
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            if not need or need <= 0:
                return {"response": "end"}

            offered = int(current[QUANTITY])
            if abs(offered - need) <= _threshold(awi, state):
                return {"response": "accept"}
            # price-matching counter: partner's own unit price, quantity bounded by need
            counter = _offer(awi, nmi, min(offered, need) if offered > 0 else need,
                             price=current[UNIT_PRICE])
            return {"response": "reject", "offer": counter}

        return {}
    except Exception:
        return {}
