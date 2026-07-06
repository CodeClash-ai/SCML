"""Port of SCML2024 OneShot team_miyajima_oneshot `EnhancedSyncRandomOneShotAgent`.

Source: scml_agents/scml2024/oneshot/team_miyajima_oneshot/myagent.py
(class ``EnhancedSyncRandomOneShotAgent``, the final/primary agent run in ``__main__``;
an ``OneShotSyncAgent``). Its distinctive strategy vs the plain greedy template:

  * it does NOT concede on price -- it always proposes the best-for-me price bound
    (``_step_and_price(best_price=True)``: max if selling, min if buying);
  * it concedes on *quantity* two ways: (1) OVER-ORDERS early, requesting
    ``needs * (1 + overordering_fraction(t))`` where the fraction decays from
    ``overordering_max`` at t=0 to ``overordering_min`` at t=1 (max = 0.0 selling /
    0.2 buying); (2) ACCEPTS a quantity mismatch within an ASYMMETRIC, time-widening
    tolerance band ``_allowed_mismatch(r)`` = [undermismatch_min*(1-r)^exp,
    overmismatch_max*r^exp], all scaled by ``n_lines``. Defaults:
    undermismatch_min = -0.4*n_lines selling / -0.3*n_lines buying (tolerate shortfall,
    shrinking over time), overmismatch_max = 0.0*n_lines selling / 0.2*n_lines buying
    (tolerate excess, growing over time), mismatch_exp = 4.0.

Per-call this arena hands ONE negotiation, so the upstream powerset combination search
over all partners is replaced by evaluating this single offer's quantity against my
remaining need within the same tolerance band -- the faithful single-partner projection.

DROPPED (need multi-partner state / callbacks we do not receive): the powerset best-combo
search, the ``concentrated`` late-game partner-focusing (``total_agreed_quantity`` via
``on_negotiation_success``), and the ``rounds_ave_offered`` pseudo-estimation.

Substitution: remaining need uses the exposed ``needed_sales``/``needed_supplies``;
concession clock uses ``state["relative_time"]``.

Returns {} on missing inputs so the trusted greedy fallback takes over. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2

_OVERORDERING_MAX_SELLING = 0.0
_OVERORDERING_MAX_BUYING = 0.2
_OVERORDERING_MIN = 0.0
_OVERORDERING_EXP = 0.4
_MISMATCH_EXP = 4.0
_UNDERMISMATCH_MIN_SELLING = -0.4
_UNDERMISMATCH_MIN_BUYING = -0.3
_OVERMISMATCH_MAX_SELLING = 0.0
_OVERMISMATCH_MAX_BUYING = 0.2


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _rel_time(state):
    rt = state.get("relative_time")
    return 0.0 if rt is None else float(rt)


def _best_price(awi, nmi):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    return up_max if _is_selling(awi, nmi) else up_min


def _overordering_fraction(selling, t):
    mx = _OVERORDERING_MAX_SELLING if selling else _OVERORDERING_MAX_BUYING
    mn = _OVERORDERING_MIN
    return mx - (mx - mn) * (t ** _OVERORDERING_EXP)


def _allowed_mismatch(selling, awi, r):
    """Asymmetric quantity tolerance band (in units), scaled by n_lines."""
    n_lines = int(awi.get("n_lines", 0) or 0)
    under = _UNDERMISMATCH_MIN_SELLING if selling else _UNDERMISMATCH_MIN_BUYING
    over = _OVERMISMATCH_MAX_SELLING if selling else _OVERMISMATCH_MAX_BUYING
    th_min = under * n_lines * ((1.0 - r) ** _MISMATCH_EXP)
    th_max = over * n_lines * (r ** _MISMATCH_EXP)
    return th_min, th_max


def _best_offer(awi, nmi, state):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    selling = _is_selling(awi, nmi)
    want = int(round(needs * (1.0 + _overordering_fraction(selling, _rel_time(state)))))
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(want, q_max))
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

        if event == "propose":
            offer = _best_offer(awi, nmi, observation.get("state") or {})
            return {"offer": offer} if offer else {}

        if event == "respond":
            state = observation.get("state") or {}
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}

            selling = _is_selling(awi, nmi)
            diff = current[QUANTITY] - needs        # >0 excess, <0 shortfall
            th_min, th_max = _allowed_mismatch(selling, awi, _rel_time(state))
            if th_min <= diff <= th_max:
                return {"response": "accept"}
            counter = _best_offer(awi, nmi, state)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
