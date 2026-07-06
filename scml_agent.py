"""Port of SCML2023 team_143's KanbeAgent to the CodeClash `decide()` contract.

Source: scml_agents/scml2023/oneshot/team_143/kanbe.py (class ``KanbeAgent``, built on the
``AdaptiveAgent`` -> ``BetterAgent`` -> ``SimpleAgent`` greedy stack in the same team's
base_agent.py).

``KanbeAgent`` is a PHASE-based negotiator keyed on the negotiation ROUND (state.step,
0..~20). Its ``best_price`` is the most favourable unit price (max when selling, min when
buying) and its ``worst_price`` the least favourable. Behaviour by phase:
  * early  (step < first_target = 5): hold ``best_price``; propose a middling quantity
    (~half the QUANTITY range, at least the per-partner share);
  * middle (first_target <= step < second_target = 20 - needs): still hold ``best_price``
    while offering up toward its max acceptable quantity;
  * late   (step >= 18): concede to ``worst_price`` and shrink to its minimum quantity.
When responding it accepts a ``best_price`` offer whose quantity is within [min_q, needs]
(or once step >= 18), accepts a worse-priced offer only late in the negotiation, and
otherwise rejects (countering with its own proposal).

Simplifications / dropped features (these rely on callbacks/history not available here):
  * ``_needed`` -> exposed ``needed_sales`` / ``needed_supplies``.
  * ``min_q`` / ``max_q`` come from ``_set_quantity_range`` which uses live
    remain/contract/enemy partner counts (needs on_negotiation_success/failure). Approximated
    as min_q = needs / #partners (>= issue min), max_q = needs (<= issue max).
  * opponent-accepted-quantity memory (``_bp_/_wp_ mxq/mnq`` dicts) and within-day
    sent/received offer history are DROPPED (no callbacks / no guaranteed cross-call state).
  * the dynamic ``concession`` / ``concession_step`` scheduling and ``firstproposer`` logic
    are collapsed into the fixed step thresholds above.
  * negotiation ``n_steps`` isn't exposed; ``state["step"]`` is used directly (falling back
    to relative_time * 20).

Never raises; returns {} to defer to the trusted greedy fallback.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_FIRST_TARGET = 5
_LATE_STEP = 18
_MAX_ROUNDS = 20


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _neg_step(state):
    step = state.get("step")
    if step is not None:
        return int(step)
    rt = state.get("relative_time") or 0.0
    return int(float(rt) * _MAX_ROUNDS)


def _best_worst_price(issues, selling):
    up_min, up_max = _issue_bounds(issues, UNIT_PRICE)
    return (up_max, up_min) if selling else (up_min, up_max)


def _quantity_range(awi, nmi, needs):
    """Approximate min_q / max_q (upstream uses live partner counts we don't have)."""
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    selling = _is_selling(awi, nmi)
    partners = awi.get("my_consumers") if selling else awi.get("my_suppliers")
    n = len(partners) if partners else 1
    min_q = max(q_min, int(needs / n) if n else q_min)
    max_q = min(q_max, needs)
    if max_q < min_q:
        max_q = min_q
    return min_q, max_q


def _clamp(v, lo, hi):
    return max(lo, min(int(round(v)), hi))


def _propose_offer(awi, nmi, state, selling):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    issues = nmi["issues"]
    q_min, q_max = _issue_bounds(issues, QUANTITY)
    best_price, worst_price = _best_worst_price(issues, selling)
    min_q, max_q = _quantity_range(awi, nmi, needs)
    step = _neg_step(state)
    second_target = _MAX_ROUNDS - needs

    if step < _FIRST_TARGET:
        price = best_price
        half = q_max // 2
        quantity = min(needs, max(half, min_q))
    elif step < _LATE_STEP:
        price = best_price
        quantity = max(min(max_q, needs), min_q)
    else:  # late: concede on price and shrink quantity
        price = worst_price
        quantity = min_q

    # if we are already past the second target but not yet at the hard late step,
    # keep holding best price but stop growing quantity (mirrors upstream tapering)
    if second_target <= step < _LATE_STEP:
        quantity = max(min(quantity, max_q), min_q)

    quantity = _clamp(quantity, q_min, q_max)
    t_min, t_max = _issue_bounds(issues, TIME)
    time = _clamp(awi.get("current_step", t_min), t_min, t_max)
    return [quantity, time, price]


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        state = observation.get("state") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        selling = _is_selling(awi, nmi)

        if event == "propose":
            offer = _propose_offer(awi, nmi, state, selling)
            return {"offer": offer} if offer else {}

        if event == "respond":
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}
            if current[QUANTITY] > needs:
                return {"response": "reject"}

            best_price, _ = _best_worst_price(issues, selling)
            min_q, _max_q = _quantity_range(awi, nmi, needs)
            step = _neg_step(state)
            second_target = _MAX_ROUNDS - needs

            if current[UNIT_PRICE] == best_price:
                accept = current[QUANTITY] >= min_q or step >= _LATE_STEP
            else:  # worse-than-best price: only accept late
                if step >= _LATE_STEP:
                    accept = True
                elif step >= second_target and current[QUANTITY] >= min_q:
                    accept = True
                else:
                    accept = False

            if accept:
                return {"response": "accept"}
            counter = _propose_offer(awi, nmi, state, selling)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
