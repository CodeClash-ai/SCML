"""Port of SCML2021 team_62's UcOneshotAgent3_4 to the CodeClash `decide()` contract.

Source: scml_agents/scml2021/oneshot/team_62/uc_oneshot_agent_v3_4.py
(class ``UcOneshotAgent3_4`` by Yuchen Liu).

The upstream agent is a heavily ADAPTIVE negotiator: it keeps per-partner concession
rates / upper-lower price limits, updates them every day from ``on_negotiation_success``
/ ``on_negotiation_failure`` results (who accepted, how many steps it took), tilts the
whole threshold matrix by a partner/competitor ratio and a rolling
secured/exogenous-quantity ratio, and pulls target prices toward the catalog price.
NONE of that machinery is reproducible in a stateless ``decide`` (no success/failure
callbacks, no catalog_prices, no all_consumers structure, no cross-day quantity
history), so this port reproduces the agent's DEFAULT / first-encounter path -- the
exact formula it uses for a partner it has not yet modelled -- which is the heuristic
core every negotiation starts from.

Faithful pieces:
  * default per-step concession threshold (upstream ``default_th_value``):
        th(step) = ((19 - step) / 19) ** 0.35 * (1 - 0.15 - 0.15) + 0.15
    over the game's fixed 20 negotiation rounds (upstream hard-codes 20);
  * seller target = min + th*(max-min); buyer target = max - th*(max-min);
  * respond: accept iff quantity fits remaining need AND price beats target; if the
    price is on the wrong side of target -> reject; if price is acceptable but the
    quantity overshoots need, the upstream over-quantity penalty is applied
    (target += round((over_ratio*10)**1.9) for a seller, -= for a buyer) before the
    final accept/reject.

Dropped (all require callbacks / market structure unavailable here): the per-partner
adaptive concession-rate learning, p_c_ratio greed tilt, rolling quantity-ratio
adjustment, and catalog-price pull. "Need" uses exposed needed_sales/needed_supplies.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2

_N_ROUNDS = 20
_CONC = 0.35
_LOWER = 0.15
_UPPER = 0.15


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _default_th(step):
    a = max(0, min(int(step), _N_ROUNDS - 1))
    return ((_N_ROUNDS - 1 - a) / (_N_ROUNDS - 1)) ** _CONC * (1.0 - _LOWER - _UPPER) + _LOWER


def _target_price(awi, nmi, step):
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    th = _default_th(step)
    if _is_selling(awi, nmi):
        return round(mn + th * (mx - mn))
    return round(mx - th * (mx - mn))


def _clamp(v, lo, hi):
    return max(lo, min(int(round(v)), hi))


def _propose(awi, nmi, step):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = _clamp(needs, q_min, q_max)
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = _clamp(awi.get("current_step", t_min), t_min, t_max)
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    price = _clamp(_target_price(awi, nmi, step), up_min, up_max)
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
        step = state.get("step", 0)

        if event == "propose":
            offer = _propose(awi, nmi, step)
            return {"offer": offer} if offer else {}

        if event == "respond":
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            required = _my_needs(awi, nmi)
            if not required or required <= 0:
                return {"response": "end"}

            offer_q = current[QUANTITY]
            offer_p = current[UNIT_PRICE]
            target = _target_price(awi, nmi, step)
            selling = _is_selling(awi, nmi)

            if selling:
                if offer_q <= required and offer_p >= target:
                    return {"response": "accept"}
                if offer_p < target:
                    return {"response": "reject"}
                # price ok but quantity overshoots -> penalize target upward
                over_ratio = (offer_q - required) / required
                target += round((over_ratio * 10) ** 1.9)
                return {"response": "accept"} if offer_p >= target else {"response": "reject"}
            else:
                if offer_q <= required and offer_p <= target:
                    return {"response": "accept"}
                if offer_p > target:
                    return {"response": "reject"}
                over_ratio = (offer_q - required) / required
                target -= round((over_ratio * 10) ** 1.9)
                return {"response": "accept"} if offer_p <= target else {"response": "reject"}

        return {}
    except Exception:
        return {}
