"""Port of SCML2024 OneShot team_171 `DistRedistAgent` to the CodeClash `decide()` contract.

Source: scml_agents/scml2024/oneshot/team_171/dist_redist_agent.py (class ``DistRedistAgent``,
by Hajime Endo, TUAT). Built on the team's ``BetterSyncAgent`` template.

Upstream strategy (an ``OneShotSyncAgent`` that sees ALL partner offers at once via
``counter_all``):
  * NEVER concedes on price: always offers the best price (max if selling, min if buying).
  * Distributes ~1.35x its remaining need across partners, weighted by a learned
    per-partner reliability score (success-rate * completion-rate) built from
    ``on_negotiation_success`` / ``on_negotiation_failure`` callbacks.
  * ``counter_all`` enumerates the powerset of partner offers, sorts by ufun utility,
    and accepts the subset whose total quantity best fits need, using thresholds
    ``th=0`` (any partial fill is fine) and ``th_over=2`` (tolerate up to 2 units of
    over-acquisition) but only after round > ``th_round=16`` (late in the day).

Per-negotiator adaptation (the arena calls ``decide`` for ONE negotiation at a time,
not the sync all-at-once ``counter_all``), so the powerset/utility subset search and the
cross-partner redistribution collapse to a single-offer rule that preserves the same
accept/reject boundaries:
  * propose: best price, quantity = ceil(1.35*need / n_partners) clamped to the issue range.
  * respond: END if no need; ACCEPT if the offered quantity <= need (fills part of it);
    if it over-shoots, only ACCEPT when late (relative_time > 0.8, i.e. round > ~16 of 20)
    and the excess is <= 2, else REJECT with a best-price counter.

DROPPED (need callbacks/ufun/other partners' offers that ``decide`` never sees): the learned
per-partner reliability weighting (``all_partners_info``), the powerset utility ranking, and
the 7% random-exploration branch (made deterministic). The best-price + quantity-fit core is
faithful. Returns {} on missing inputs; never raises.
"""

import math

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_OVER_TOLERANCE = 2      # upstream th_over
_LATE_TIME = 0.8         # upstream th_round=16 of ~20 rounds -> relative_time ~0.8
_OVER_ASK = 1.35         # upstream distributes int(1.35 * needs)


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
    return up_max if _is_selling(awi, nmi) else up_min  # never concedes


def _offer(awi, nmi, quantity):
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(quantity), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, _best_price(awi, nmi)]


def _my_share(awi, nmi, need):
    """~1.35x need spread over partners -> per-partner ask (at least 1)."""
    n = _n_partners(awi, nmi)
    return max(1, math.ceil(_OVER_ASK * need / n))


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
            return {"offer": _offer(awi, nmi, _my_share(awi, nmi, need))}

        if event == "respond":
            state = observation.get("state") or {}
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            if not need or need <= 0:
                return {"response": "end"}

            offered = int(current[QUANTITY])
            if offered <= need:
                return {"response": "accept"}  # partial or exact fill: take it

            # over-acquisition: only tolerate a small excess, and only late in the day
            rt = float(state.get("relative_time") or 0.0)
            if rt > _LATE_TIME and (offered - need) <= _OVER_TOLERANCE:
                return {"response": "accept"}
            counter = _offer(awi, nmi, _my_share(awi, nmi, need))
            return {"response": "reject", "offer": counter}

        return {}
    except Exception:
        return {}
