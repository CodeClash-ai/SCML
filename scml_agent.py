"""Port of SCML2022 OneShot team_102 `GentleS` to the CodeClash `decide()` contract.

Source: scml_agents/scml2022/oneshot/team_102/agents.py (class ``GentleS``, whose
``LearningSyncAgent`` wrapper is the actual competition entry). GentleS extends the
LearningAgent template and layers on a two-phase, "gentle" negotiation:

  1. Price (`_find_good_price`): for the first ``round_th=19`` negotiation rounds it
     HOLDS its best price (``max`` when selling, ``min`` when buying); only near the
     deadline does it concede. In the concede phase (no prior agreements) it targets
     ``std * (1 + sign * strong_degree)`` where ``std`` is the market/trading price and
     ``strong_degree`` glides from +0.1 down to -0.3 over the DAY fraction
     ``t = current_step / n_steps`` (with a knee at t=0.3).
  2. Quantity (`_find_good_quantity`): caps the offered quantity at ``n_lines`` and at
     the partner's most recent offered quantity (match-down to avoid over-committing).

DROPPED / APPROXIMATED (not reproducible stdlib-only from the observation):
  * ``std`` used ``awi.trading_prices``/``catalog_prices``; not exposed here, so we use
    the negotiation's unit-price-range midpoint ``(mn+mx)/2`` as the market proxy.
  * ``ufun.ok_to_sell_at`` / ``ok_to_buy_at`` accept gates, the ``_price_range`` best-opp
    /accepted-price slack memory (needs ``on_negotiation_success``), the opponent
    concession-rate detector, and the ``LearningSyncAgent.counter_all`` utility-combination
    optimizer are all dropped. Accept iff price is at least as good as our current target.
  * Round split uses ``state["relative_time"]`` (>= 0.95 ~= final round) instead of the
    round index (nmi.n_steps is not exposed); day fraction uses ``current_step/n_steps``.
  * Partner's last quantity is kept in module-level memory keyed by (player, step, id);
    we get no per-step reset callback so the step in the key provides natural expiry.

FLAG: heuristic core of a stateful/ufun-driven agent; market-price and accepted-price
memory approximated. Returns {} on missing inputs. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_ROUND_TH_RT = 0.95  # upstream round_th=19 of ~20 rounds -> hold best until the deadline
_STRONG_MAX, _STRONG_MIN = 0.1, -0.3  # upstream strong_range
_KNEE = 0.3  # upstream th=[0.0, 0.3] knee on the day fraction

_OPP_LAST_Q = {}  # (player, current_step, negotiator_id) -> partner's last offered quantity


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _find_good_price(awi, nmi, state):
    """Hold best price early; near the deadline concede toward std*(1 +/- strong_degree)."""
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    selling = _is_selling(awi, nmi)
    rt = state.get("relative_time")
    rt = 0.0 if rt is None else float(rt)

    if rt < _ROUND_TH_RT:
        return mx if selling else mn  # first-half: hold best possible price

    # Concede phase: strong_degree over the day fraction (upstream used awi trading price).
    n_steps = awi.get("n_steps") or 1
    time_day = (awi.get("current_step", 0) / n_steps) if n_steps else 0.0
    rng = _STRONG_MAX - _STRONG_MIN
    if time_day <= _KNEE:
        strong = _STRONG_MAX - rng * min(time_day, 1.0)
    else:
        strong = _STRONG_MIN
    std = (mn + mx) / 2.0
    sign = 1.0 if selling else -1.0
    price = std * (1.0 + sign * strong)
    return int(round(max(mn, min(price, mx))))


def _best_offer(awi, nmi, state, observation):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = min(int(needs), q_max)
    n_lines = awi.get("n_lines")
    if n_lines:
        quantity = min(quantity, int(n_lines))
    # match-down to the partner's most recent offered quantity, if known
    key = (observation.get("player"), awi.get("current_step"), observation.get("negotiator_id"))
    last_q = _OPP_LAST_Q.get(key)
    if last_q:
        quantity = min(quantity, int(last_q))
    quantity = max(q_min, quantity)
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, _find_good_price(awi, nmi, state)]


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        if event == "propose":
            offer = _best_offer(awi, nmi, observation.get("state") or {}, observation)
            return {"offer": offer} if offer else {}

        if event == "respond":
            state = observation.get("state") or {}
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}

            # remember the partner's offered quantity for later quantity match-down
            try:
                _OPP_LAST_Q[(observation.get("player"), awi.get("current_step"),
                             observation.get("negotiator_id"))] = int(current[QUANTITY])
            except Exception:
                pass

            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}

            if current[QUANTITY] > needs:  # partner wants more than I will trade
                counter = _best_offer(awi, nmi, state, observation)
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

            target = _find_good_price(awi, nmi, state)
            price = current[UNIT_PRICE]
            good = price >= target if _is_selling(awi, nmi) else price <= target
            if good:
                return {"response": "accept"}
            counter = _best_offer(awi, nmi, state, observation)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
