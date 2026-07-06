"""Port of SCML2022 OneShot team_131 `AgentRM`.

Source: scml_agents/scml2022/oneshot/team_131/agentrm.py (class ``AgentRM``).

Strategy: greedy quantity to remaining need + linear price concession over time
(``th = ((n_steps-step-1)/(n_steps-1))**e``, e=0.2), but the price range is bounded
by a break-even floor/ceiling derived from exogenous prices rather than the raw
issue extreme, and it tracks the best price it REJECTED today to concede toward:
  * Selling: floor = per-unit exogenous INPUT price (cost basis), raised to the best
    rejected sell price so far; cap = issue max. Offer/accept = floor + th*(cap-floor).
  * Buying: cap = per-unit exogenous OUTPUT price (resale value), lowered to the best
    rejected buy price so far; floor = issue min. Buying floor is nudged up 10%
    (mn*1.1). Offer = cap - th*(cap-floor).
Respond: END if satisfied; ACCEPT iff price clears the threshold AND quantity<=need,
else REJECT (recording the rejected price). Bankruptcy guard: as a buyer, reject /
shrink any offer whose total cost exceeds current_balance.

Dropped/approximated vs upstream (stateless observation, no callbacks / missing awi):
  * ``self.awi.profile.cost`` (production cost) is NOT exposed -> treated as 0 in the
    break-even and bankruptcy formulas.
  * ``self.awi.trading_prices`` is NOT exposed -> the entire last-negotiation-round
    special-case accept/reject block (which weights disposal/shortfall by trading
    price) is DROPPED, along with the ``first_proposer`` seller-stubbornness branch
    (offering order is not observable). Core concession is preserved.
  * ``on_negotiation_success`` opponent-best-agreement memory (``_opp_best_success_*``)
    is DROPPED (no success callback) -> cap/floor are not blended with past agreement
    prices.
  * needs from awi.needed_sales/needed_supplies; concession from state.relative_time.
  * ``_rjc_best_price_*`` (best rejected price today) kept in module-level dicts with
    NO per-step reset.
Returns {} on missing inputs. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_E = 0.2  # upstream: concession_exponent=0.2

# best price we rejected on quality grounds (module-level, no per-step reset)
_rjc_best_selling = {}  # negotiator_id -> highest sell price we rejected
_rjc_best_buying = {}   # negotiator_id -> lowest buy price we rejected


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
    return (1.0 - float(rt)) ** _E


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _per_unit(price, quantity):
    try:
        if quantity and quantity > 0:
            return float(price) / float(quantity)
    except Exception:
        pass
    return None


def _price_range(awi, nmi, negotiator_id):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    if _is_selling(awi, nmi):
        mx = up_max
        mn = _per_unit(awi.get("current_exogenous_input_price", 0),
                       awi.get("current_exogenous_input_quantity", 0))
        if mn is None:
            mn = up_min
        rjc = _rjc_best_selling.get(negotiator_id, 0)
        mn = max(min(max(mn, rjc), up_max), up_min)
        if mx < mn:
            mx = up_max
        return mn, mx
    else:
        mn = up_min
        mx = _per_unit(awi.get("current_exogenous_output_price", 0),
                       awi.get("current_exogenous_output_quantity", 0))
        if mx is None:
            mx = up_max
        rjc = _rjc_best_buying.get(negotiator_id, float("inf"))
        mx = max(min(min(mx, rjc), up_max), up_min)
        if mx < mn:
            mn = up_min
        return mn, mx


def _find_good_price(awi, nmi, state, negotiator_id):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    mn, mx = _price_range(awi, nmi, negotiator_id)
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return mn + th * (mx - mn)
    mn = min(mn * 1.1, up_max)
    return mx - th * (mx - mn)


def _is_good_price(awi, nmi, state, negotiator_id, price):
    mn, mx = _price_range(awi, nmi, negotiator_id)
    span = mx - mn
    if span <= 0:
        return True
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return (price - mn) >= th * span
    return (mx - price) >= th * span


def _best_offer(awi, nmi, state, negotiator_id):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(needs), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    price = _find_good_price(awi, nmi, state, negotiator_id)
    price = max(up_min, min(int(round(price)), up_max))

    # bankruptcy guard (buyer): shrink quantity to fit current balance (cost approx 0)
    if not _is_selling(awi, nmi):
        balance = awi.get("current_balance")
        if balance is not None and price > 0 and quantity * price > balance:
            quantity = int(balance // price)
            quantity = max(q_min, min(quantity, q_max))
            if quantity <= 0:
                return None
    return [quantity, time, price]


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        negotiator_id = observation.get("negotiator_id")
        if len(issues) < 3:
            return {}

        if event == "propose":
            offer = _best_offer(awi, nmi, observation.get("state") or {}, negotiator_id)
            return {"offer": offer} if offer else {}

        if event == "respond":
            state = observation.get("state") or {}
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}

            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}

            is_sell = _is_selling(awi, nmi)
            price = current[UNIT_PRICE]
            good = _is_good_price(awi, nmi, state, negotiator_id, price)

            if good:
                response = "accept" if current[QUANTITY] <= needs else "reject"
            else:
                response = "reject"
                if negotiator_id is not None:
                    if is_sell:
                        _rjc_best_selling[negotiator_id] = max(
                            _rjc_best_selling.get(negotiator_id, 0), price)
                    else:
                        _rjc_best_buying[negotiator_id] = min(
                            _rjc_best_buying.get(negotiator_id, float("inf")), price)

            # bankruptcy guard (buyer): reject if total cost exceeds balance
            if not is_sell and response == "accept":
                balance = awi.get("current_balance")
                if balance is not None and current[QUANTITY] * price > balance:
                    response = "reject"

            if response == "accept":
                return {"response": "accept"}
            counter = _best_offer(awi, nmi, state, negotiator_id)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
