"""Port of SCML2021 team_86's Agent112 to the CodeClash `decide()` contract.

Source: scml_agents/scml2021/oneshot/team_86/agent112.py (class ``Agent112``, built on
the tutorial ``BetterAgent`` -> ``SimpleAgent`` greedy stack).

``Agent112`` is a greedy time-concession negotiator that, within a production day,
remembers every unit price it has been offered (the running max for sales, running
min for purchases) and tightens its acceptable price range toward the MEAN of those
recorded prices: as a seller its price floor rises to ``mean(best_selling)``; as a
buyer its ceiling drops to ``mean(best_buying)``. This makes it hold out for prices in
line with what the market has actually been offering.

Faithful port:
  * greedy quantity sized to remaining need, clamped to the QUANTITY issue;
  * linear price concession (concession_exponent 0.2) via ``state["relative_time"]``
    (upstream used ``state.step / nmi.n_steps``);
  * the mean-of-offered-prices range tightening, using MODULE-LEVEL lists keyed by
    (player, is_selling). Upstream resets these lists every day in before_step; we get
    no such callback, so the lists persist across days (an approximation). Decision is
    made from the means recorded BEFORE the current offer, then the offer is recorded
    (matching upstream, which calls super().respond first, then appends).

"Need" uses the exposed needed_sales / needed_supplies.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.2

# module-level per-day price memory (no before_step reset callback available)
_best_selling = {}   # (player) -> list of prices offered while selling
_best_buying = {}    # (player) -> list of prices offered while buying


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


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _mean(values, default):
    return sum(values) / len(values) if values else default


def _price_range(awi, nmi, player):
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    if _is_selling(awi, nmi):
        mn = max(mn, _mean(_best_selling.get(player, []), mn))
    else:
        mx = min(mx, _mean(_best_buying.get(player, []), mx))
    return mn, mx


def _find_good_price(awi, nmi, state, player):
    mn, mx = _price_range(awi, nmi, player)
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return mn + th * (mx - mn)
    return mx - th * (mx - mn)


def _is_good_price(awi, nmi, state, player, price):
    mn, mx = _price_range(awi, nmi, player)
    span = mx - mn
    if span <= 0:
        return True
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return (price - mn) >= th * span
    return (mx - price) >= th * span


def _clamp(v, lo, hi):
    return max(lo, min(int(round(v)), hi))


def _best_offer(awi, nmi, state, player):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = _clamp(needs, q_min, q_max)
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = _clamp(awi.get("current_step", t_min), t_min, t_max)
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    price = _clamp(_find_good_price(awi, nmi, state, player), up_min, up_max)
    return [quantity, time, price]


def _record(awi, nmi, player, price):
    if _is_selling(awi, nmi):
        lst = _best_selling.setdefault(player, [])
        val = max(price, max(lst)) if lst else price
        if val not in lst:
            lst.append(val)
    else:
        lst = _best_buying.setdefault(player, [])
        val = min(price, min(lst)) if lst else price
        if val not in lst:
            lst.append(val)


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        state = observation.get("state") or {}
        player = observation.get("player")
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        if event == "propose":
            offer = _best_offer(awi, nmi, state, player)
            return {"offer": offer} if offer else {}

        if event == "respond":
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}

            # decide from memory recorded so far, then record this offer (upstream order)
            too_much = current[QUANTITY] > needs
            good = _is_good_price(awi, nmi, state, player, current[UNIT_PRICE])
            _record(awi, nmi, player, current[UNIT_PRICE])

            if not too_much and good:
                return {"response": "accept"}
            counter = _best_offer(awi, nmi, state, player)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
