"""Port of SCML2024 OneShot (unofficial) team_238 `QAgent` to the CodeClash `decide()` contract.

Source: scml_agents/scml2024/oneshot/_unofficial/team_238/qagent.py (class ``QAgent``,
an ``OneShotAgent`` subclass). Nominally Q-learning, but the Q-table is never populated
in the submitted code -- ``best_q_offer`` builds 10 identical candidate offers and takes
the ``argmax`` over an all-zero table, so the greedy path is *already deterministic*:
offer (min(needs, q_max), current_step, best-for-me price). The exploration branch fires
only with probability epsilon*gamma*alpha = 0.6*0.5*0.01 = 0.003 (a near-negligible
random offer). This port reproduces the deterministic greedy core and drops the
(untrained, no-op) Q-table and the ~0.3% random-offer exploration -- flag: RL machinery is
vestigial in the source, so nothing learned is lost.

  * ``propose``: quantity sized to remaining need; price = best-for-me bound
    (``_find_good_price``: max if selling, min if buying -- no concession).
  * ``respond``: END if nothing left to trade; ACCEPT if offered quantity <= my need,
    else REJECT.

Substitution: remaining need uses the exposed ``needed_sales``/``needed_supplies``
(upstream ``_needed`` used the same fields via ``is_seller``).

Returns {} on missing inputs so the trusted greedy fallback takes over. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _good_price(awi, nmi):
    """Upstream _find_good_price: best bound for me (max selling, min buying)."""
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    return up_max if _is_selling(awi, nmi) else up_min


def _best_offer(awi, nmi):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(needs), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, _good_price(awi, nmi)]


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
                return {"response": "end"}
            if current[QUANTITY] <= needs:
                return {"response": "accept"}
            return {"response": "reject"}

        return {}
    except Exception:
        return {}
