"""Port of SCML2021 team_61's BondAgent to the CodeClash `decide()` contract.

Source: scml_agents/scml2021/oneshot/team_61/agents.py (class ``BondAgent``, the
agent registered in that team's main.py). ``BondAgent`` extends the tutorial
``SimpleAgent``/``BetterAgent`` greedy stack with a "bond"/haggle refinement: even
when an incoming price already clears the time-based concession threshold it will
REJECT up to ``refuse_tol`` (=2) times, remembering the opponent's last good price,
and on its next proposal nudge its own price back toward that remembered price by
``refuse_delta`` (=0.1) of the remaining range -- squeezing a little more before
finally accepting.

Faithful port:
  * greedy quantity sized to remaining need, clamped to the QUANTITY issue;
  * linear time concession on price (concession_exponent 0.2) via
    ``state["relative_time"]`` (upstream used ``state.step / nmi.n_steps``; n_steps
    is not exposed here);
  * the refuse-count / last-good-price haggle, using MODULE-LEVEL state keyed by
    negotiator_id (we get no before_step/on_negotiation_success callbacks in
    ``decide``, so these dicts are never reset per step -- an approximation).

Dropped/changed vs upstream:
  * "how much I still need" uses the exposed ``needed_sales`` / ``needed_supplies``
    instead of ``exogenous_in + exogenous_out - secured`` (no secured tracking here);
  * per-step reset of the haggle counters (no callback) -> counters persist.

Returns {} whenever inputs are missing so the trusted greedy fallback takes over.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.2
_REFUSE_TOL = 2
_REFUSE_DELTA = 0.1

# module-level haggle memory (no per-step reset callback available)
_refuse_count = {}
_last_good_price = {}


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _threshold(state):
    rt = state.get("relative_time")
    if rt is None:
        return 1.0
    return max(0.0, 1.0 - float(rt)) ** _CONCESSION_EXPONENT


def _price_range(nmi):
    return _issue_bounds(nmi["issues"], UNIT_PRICE)


def _find_good_price(awi, nmi, state):
    mn, mx = _price_range(nmi)
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return mn + th * (mx - mn)
    return mx - th * (mx - mn)


def _is_good_price(awi, nmi, state, price):
    mn, mx = _price_range(nmi)
    span = mx - mn
    if span <= 0:
        return True
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return (price - mn) >= th * span
    return (mx - price) >= th * span


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _clamp(v, lo, hi):
    return max(lo, min(int(round(v)), hi))


def _best_offer(awi, nmi, state, nid):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = _clamp(needs, q_min, q_max)
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = _clamp(awi.get("current_step", t_min), t_min, t_max)
    up_min, up_max = _price_range(nmi)

    my_good_price = _find_good_price(awi, nmi, state)
    last_offer = _last_good_price.get(nid)
    if last_offer is not None:
        if _is_selling(awi, nmi):
            my_offer = last_offer + _REFUSE_DELTA * (up_max - last_offer)
            my_offer = max(my_good_price, my_offer)
        else:
            my_offer = last_offer - _REFUSE_DELTA * (last_offer - up_min)
            my_offer = min(my_good_price, my_offer)
    else:
        my_offer = my_good_price

    return [quantity, time, _clamp(my_offer, up_min, up_max)]


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        state = observation.get("state") or {}
        nid = observation.get("negotiator_id")
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        if event == "propose":
            offer = _best_offer(awi, nmi, state, nid)
            return {"offer": offer} if offer else {}

        if event == "respond":
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}
            if current[QUANTITY] > needs:
                counter = _best_offer(awi, nmi, state, nid)
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

            if _is_good_price(awi, nmi, state, current[UNIT_PRICE]):
                if _refuse_count.get(nid, 0) > _REFUSE_TOL:
                    _refuse_count[nid] = 0
                    _last_good_price[nid] = None
                    return {"response": "accept"}
                _refuse_count[nid] = _refuse_count.get(nid, 0) + 1
                _last_good_price[nid] = current[UNIT_PRICE]
                counter = _best_offer(awi, nmi, state, nid)
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

            counter = _best_offer(awi, nmi, state, nid)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
