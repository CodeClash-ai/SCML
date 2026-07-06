"""Port of SCML2021 OneShot team_50 `Agent74` (SagiAgent) to the CodeClash `decide()` contract.

Source: scml_agents/scml2021/oneshot/team_50/sagiagent.py (class ``Agent74``).
Unlike the plain concession templates, Agent74 reasons about a *profit margin*:
it concedes on price from a cost-derived floor/ceiling toward the market extreme,
rather than across the whole price range.

  * Selling: it holds out for at least a profitable price, then concedes from that
    floor up to ``max_price`` as the deadline nears
    (``MinAcceptableSellPrice = floor + th * (max - floor)``). It also snap-accepts
    prices above ``0.9 * max``, and dumps stock at ``min`` on the very last round.
  * Buying: it caps its willingness at a cost-derived ceiling and concedes down
    toward ``min_price`` (``MaxAcceptableBuyPrice = ceil - th * (ceil - min)``),
    snap-accepting prices below ``1.1 * min``.
  * ``respond``: END if nothing left to trade, REJECT if offered quantity exceeds
    need, else ACCEPT iff price clears the acceptable bound (or the snap band).
  * threshold ``th = ((n_steps - step - 1)/(n_steps - 1)) ** 0.4``.

Upstream computes the cost floor/ceiling from running averages of secured buy/sell
prices, ``profile.cost`` (production cost), and ``secured`` quantities maintained
via ``on_negotiation_success``. NONE of those are available in the stateless
observation, so the cost basis is APPROXIMATED from the exposed exogenous prices:
  * sell floor  ~= per-unit current exogenous INPUT price (my input cost basis);
  * buy ceiling ~= per-unit current exogenous OUTPUT price (my resale value).
Dropped/approximated: running average prices, production cost, secured tracking,
middle-level in-stock buffer logic, and the last-negotiation-round stock dump
(no round index is exposed; we use relative_time only). The margin-aware conceding
shape is preserved.

Returns {} on missing inputs. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.4  # upstream: self._e = 0.4
_SELL_SNAP = 0.9            # accept sell price above 0.9 * max
_BUY_SNAP = 1.1            # accept buy price below 1.1 * min


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _threshold(state):
    """Descending threshold in [0, 1]: 1.0 at start -> 0.0 at deadline."""
    rt = state.get("relative_time")
    if rt is None:
        return 1.0
    return (1.0 - float(rt)) ** _CONCESSION_EXPONENT


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _per_unit(price, quantity):
    try:
        if quantity and quantity > 0:
            return float(price) / float(quantity)
    except Exception:
        pass
    return None


def _min_acceptable_sell_price(awi, nmi, state):
    """Concede up from a cost floor (approx input cost basis) toward max price."""
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    floor = _per_unit(awi.get("current_exogenous_input_price", 0),
                      awi.get("current_exogenous_input_quantity", 0))
    if floor is None:
        floor = mn
    floor = max(mn, min(int(round(floor)), mx))
    th = _threshold(state)
    return floor + th * (mx - floor)


def _max_acceptable_buy_price(awi, nmi, state):
    """Concede down from a cost-derived ceiling (approx resale value) toward min price."""
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    ceil = _per_unit(awi.get("current_exogenous_output_price", 0),
                     awi.get("current_exogenous_output_quantity", 0))
    if ceil is None:
        ceil = mx
    ceil = max(mn, min(int(round(ceil)), mx))
    th = _threshold(state)
    return ceil - th * (ceil - mn)


def _best_offer(awi, nmi, state):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(needs), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    if _is_selling(awi, nmi):
        price = _min_acceptable_sell_price(awi, nmi, state)
    else:
        price = _max_acceptable_buy_price(awi, nmi, state)
    price = max(mn, min(int(round(price)), mx))
    return [quantity, time, price]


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

            if current[QUANTITY] > needs:  # partner wants more than I will trade
                counter = _best_offer(awi, nmi, state)
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

            mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
            price = current[UNIT_PRICE]
            if _is_selling(awi, nmi):
                ok = price > _min_acceptable_sell_price(awi, nmi, state) or price > _SELL_SNAP * mx
            else:
                ok = price < _max_acceptable_buy_price(awi, nmi, state) or price < _BUY_SNAP * mn

            if ok:
                return {"response": "accept"}
            counter = _best_offer(awi, nmi, state)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
