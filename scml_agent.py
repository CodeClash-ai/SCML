"""Port of SCML2024 OneShot team_abc `SuzukaAgent` to the CodeClash `decide()` contract.

Source: scml_agents/scml2024/oneshot/team_abc/suzuka_agent.py (class ``SuzukaAgent``).
An ``OneShotSyncAgent`` that brute-forces the accept set:

  * Offers at best price (max if selling, min if buying); quantity = need if a single
    partner else ceil(need/2) (``get_proposals``).
  * ``counter_all`` enumerates all 2^m accept subsets. EARLY (step < 19): pick the subset
    that maximizes accepted quantity WITHOUT exceeding need, subject to a "false_point"
    budget -- for buyers (level 1), quantity accepted at a non-best price counts against a
    per-day ``acceptance_level`` (sellers have no such penalty). LATE (step >= 19): switch
    to benefit maximization trading off revenue against disposal cost (sellers) / shortfall
    penalty (buyers) on the remaining gap. Non-accepted partners get REJECT counters (best
    price, need split) or END if need is met.
  * ``acceptance_level`` adapts across days from the running shortfall/surplus history.

Per-negotiator adaptation (the arena calls ``decide`` per single negotiation, not the sync
``counter_all``; no cross-day callbacks): the 2^m subset search collapses to a single-offer
accept test with the same gates, and ``needed_sales`` / ``needed_supplies`` replace the
upstream ``first_needs - secured`` (the exposed, equivalent signal).

  * propose: best price, quantity = need if 1 partner else ceil(need/2).
  * respond: END if no need. EARLY (relative_time < 0.9 ~ step<19): ACCEPT if the offered
    quantity <= need AND (selling, or the price is my best price) -- mirrors the default
    ``acceptance_level == 0`` / false_point==0 gate. LATE: relax the price bar (benefit mode)
    and ACCEPT if offered <= need, tolerating a small over-shoot in the final rounds. Else
    REJECT with a best-price counter for the remaining need.

DROPPED (no all-partner view / no per-day callbacks): the exact 2^m subset optimization, the
adaptive ``acceptance_level`` (defaulted to 0, i.e. buyers demand best price early), and the
precise late-game disposal/shortfall benefit arithmetic (approximated by relaxing the price
bar late). Returns {} on missing inputs; never raises.
"""

import math

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_LATE_TIME = 0.9    # upstream step >= 19 of ~20 rounds
_FINAL_TIME = 0.95  # near the very last round: tolerate a tiny over-shoot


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


def _propose_quantity(awi, nmi, need):
    """need if a single partner, else ceil(need/2) (upstream get_proposals)."""
    if _n_partners(awi, nmi) == 1:
        return need
    return math.ceil(need / 2)


def _offer(awi, nmi, quantity):
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(quantity), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, _best_price(awi, nmi)]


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
            return {"offer": _offer(awi, nmi, _propose_quantity(awi, nmi, need))}

        if event == "respond":
            state = observation.get("state") or {}
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            if not need or need <= 0:
                return {"response": "end"}

            offered = int(current[QUANTITY])
            price = int(current[UNIT_PRICE])
            rt = float(state.get("relative_time") or 0.0)
            selling = _is_selling(awi, nmi)

            if rt < _LATE_TIME:
                # early: accept only if it fits, and (sellers) or (best price) -> false_point==0
                if offered <= need and (selling or price == _best_price(awi, nmi)):
                    return {"response": "accept"}
            else:
                # late: benefit mode, price bar relaxed
                if offered <= need:
                    return {"response": "accept"}
                if rt >= _FINAL_TIME and (offered - need) <= 1:
                    return {"response": "accept"}

            counter = _offer(awi, nmi, _propose_quantity(awi, nmi, need))
            return {"response": "reject", "offer": counter}

        return {}
    except Exception:
        return {}
