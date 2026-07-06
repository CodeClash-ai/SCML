"""Port of SCML2023 OneShot team_151 `NegoAgent` to the CodeClash `decide()` contract.

Source: scml-agents/scml2023/oneshot/team_151/nego_agent.py (class ``NegoAgent``, subclass of
tier1 ``AdaptiveAgent``). It is a quantity-securing agent: disabled in the middle of the chain
(``_donothing``), otherwise it holds firm at its ``best_price`` (the own-best price extreme) and
only accepts an offer whose price equals ``best_price`` and whose quantity fits the remaining
need. Near the negotiation deadline it collects the "final" offers and picks, via ufun, the
subset that maximises utility (breaking ties by lowest partner cash).

Faithful core kept: middle level does nothing; hold at own-best price; accept iff price ==
best_price and quantity <= need; counter with quantity = min(need, offered_q) at best_price;
near-deadline relaxation to accept any quantity-fitting offer.

Dropped / approximated (no cross-call state, no ufun, no WAIT, no callbacks here):
  * ufun-based combinatorial ``respond_best_offers`` final-subset selection -> replaced by a
    simple accept-if-quantity-fits once ``relative_time`` is high (deadline proxy for step 18/19);
  * WAIT responses, SAA (single-agreement-agent) detection via failure callbacks, per-partner
    balance/report tracking, patient/impatient split, and the ``propose_final_offer`` price
    escalation are all dropped;
  * ``best_price`` follows the source: seller (level 0) uses the max unit price, buyer (level 1)
    uses (max unit price - 1) clamped into range (its quantity-oriented "pay to secure" stance).
Returns {} on missing inputs so the trusted greedy fallback takes over.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_DEADLINE_RT = 0.9  # source acts on its "final offers" around step 18/19 of ~20


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _best_price(awi, nmi):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    if _is_selling(awi, nmi):  # level 0 seller: max_price
        return up_max
    return max(up_min, up_max - 1)  # level 1 buyer: max_value - 1 (quantity-oriented)


def _make_offer(awi, nmi, quantity):
    issues = nmi["issues"]
    q_min, q_max = _issue_bounds(issues, QUANTITY)
    t_min, t_max = _issue_bounds(issues, TIME)
    quantity = max(q_min, min(int(quantity), q_max))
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
        if awi.get("is_middle_level"):
            return {}  # _donothing
        state = observation.get("state") or {}
        needs = _my_needs(awi, nmi)

        if event == "propose":
            if not needs or needs <= 0:
                return {}
            return {"offer": _make_offer(awi, nmi, needs)}

        if event == "respond":
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            if not needs or needs <= 0:
                return {"response": "end"}
            best_price = _best_price(awi, nmi)
            rt = state.get("relative_time")
            rt = 0.0 if rt is None else float(rt)

            # firm accept: at own-best price and quantity fits
            if current[UNIT_PRICE] == best_price and current[QUANTITY] <= needs:
                return {"response": "accept"}
            # near deadline: accept any quantity-fitting offer (final-selection proxy)
            if rt >= _DEADLINE_RT and current[QUANTITY] <= needs:
                return {"response": "accept"}
            counter = _make_offer(awi, nmi, min(needs, current[QUANTITY]))
            return {"response": "reject", "offer": counter}

        return {}
    except Exception:
        return {}
