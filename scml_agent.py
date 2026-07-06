"""Port of SCML2022 OneShot team_134 ``PatientAgent`` to the CodeClash `decide()` contract.

Source: scml_agents/scml2022/oneshot/team_134/agent119.py (class ``PatientAgent``,
the team's MAIN_AGENT; it subclasses ``AdaptiveAgent`` from that team's
tier1_agent.py). "Brown CS" (Chris Mascioli / Amy Greenwald).

Strategy (distilled patient core): hold your ideal price and refuse to concede for
almost the whole negotiation, then take what you can get right at the deadline.

  * best price = the unit-price bound in your favor: max for a seller (level 0),
    min for a buyer (level 1).
  * ``propose``: offer quantity sized to remaining need, price = best price.
  * ``respond``: ACCEPT immediately only if the offer is exactly at your best price
    (and quantity fits your need). While there is still time (relative_time below a
    near-deadline cutoff) hold firm -> REJECT and counter at best price. In the final
    stretch (near deadline, mirroring upstream's step 18/19 "final offer" phase) accept
    any offer whose quantity fits, else counter.

DROPPED / SIMPLIFIED vs upstream (not reproducible from the observation alone):
  * the ResponseType.WAIT synchronization across partners (arena has no WAIT);
  * the ufun-based combinatorial final-offer selection (``respond_best_offers``:
    it enumerates subsets of last-round offers to maximize utility, tie-broken by
    partner cash balances from ``reports_at_step``) -> approximated by "accept what fits";
  * SAA opponent detection (``is_saa``) and its 0.3-shaded first offer;
  * the ``patient`` flag from ``exogenous_contract_summary`` supply/demand imbalance
    (we always run the patient path);
  * the ``propose_final_offer`` 1.3x price nudge (needs the live opponent offer + WAIT).

Remaining-need uses exposed ``needed_sales`` / ``needed_supplies`` (upstream tracked
``needed`` via ``on_negotiation_success``, which we do not receive). Never raises;
returns {} on missing inputs so the trusted greedy fallback takes over.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_DEADLINE = 0.9  # relative_time cutoff ~ upstream step 18 of a 20-round negotiation


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _my_offer(awi, nmi, price):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(needs), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    price = max(up_min, min(int(price), up_max))
    return [quantity, time, price]


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        state = observation.get("state") or {}
        selling = _is_selling(awi, nmi)
        needs = _my_needs(awi, nmi)
        up_min, up_max = _issue_bounds(issues, UNIT_PRICE)
        best_price = up_max if selling else up_min

        if event == "propose":
            offer = _my_offer(awi, nmi, best_price)
            return {"offer": offer} if offer else {}

        if event == "respond":
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            if not needs or needs <= 0:
                return {"response": "end"}

            price, qty = current[UNIT_PRICE], current[QUANTITY]
            # patient: accept immediately only at our exact best price
            if price == best_price and qty <= needs:
                return {"response": "accept"}

            rt = state.get("relative_time")
            rt = 0.0 if rt is None else float(rt)
            if rt < _DEADLINE:  # still time -> hold firm, counter at best price
                counter = _my_offer(awi, nmi, best_price)
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

            # final stretch: take what fits, else counter at best price
            if qty <= needs:
                return {"response": "accept"}
            counter = _my_offer(awi, nmi, best_price)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
