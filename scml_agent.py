"""Port of SCML2022 OneShot team_105 `AdaptivePercentile` to the CodeClash `decide()` contract.

Source: scml_agents/scml2022/oneshot/team_105/agent.py (class ``AdaptivePercentile``,
a ``BetterAgent`` subclass). It is the standard time-based linear-concession greedy
agent (concession exponent 0.2) with an ADAPTIVE price band: instead of conceding
across the full unit-price issue range, it recenters the range on the average of the
best prices it has seen this step.

  * While responding it collects, per step, the running list of best prices offered:
    when selling it tracks the ascending best (``max``) offered prices; when buying it
    tracks the descending best (``min``) offered prices.
  * ``_price_range`` then replaces the floor/ceiling with the MEAN of that list nudged
    by 1 in its favour: sell floor ``mn = mean(best_selling) + 1``;
    buy ceiling ``mx = mean(best_buying) - 1`` (falling back to the issue bound when
    no offers have been seen yet, per upstream ``average(list, default)``).
  * ``_find_good_price`` / ``_is_good_price`` then concede/accept within that adapted band.

DROPPED / APPROXIMATED:
  * The best-price lists reset each step in upstream ``before_step``; here they live in
    module-level memory keyed by (player, current_step, is_selling) so the step in the
    key gives the same per-day expiry (no reset callback is delivered).
  * The sibling ``MMMAgentPercentile`` (numpy ``np.percentile``) variant is NOT the
    exported class and is not ported; ``AdaptivePercentile`` uses ``statistics.mean``
    which is re-expressed here in stdlib.
  * Concession threshold uses ``state["relative_time"]``; need uses ``needed_*``.

Returns {} on missing inputs. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.2  # upstream: concession_exponent=0.2
_P = 1                      # upstream: p = 1 nudge

_BEST = {}  # (player, current_step, is_selling) -> list of running best offered prices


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
    return (1.0 - float(rt)) ** _CONCESSION_EXPONENT


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _mean(vals):
    return sum(vals) / len(vals) if vals else None


def _price_range(awi, nmi, observation):
    """Recenter the price band on the mean of best prices seen this step (+/- 1)."""
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    selling = _is_selling(awi, nmi)
    seen = _BEST.get((observation.get("player"), awi.get("current_step"), selling))
    if selling:
        base = _mean(seen)
        mn = (base if base is not None else mn) + _P
    else:
        base = _mean(seen)
        mx = (base if base is not None else mx) - _P
    return mn, mx


def _find_good_price(awi, nmi, state, observation):
    mn, mx = _price_range(awi, nmi, observation)
    th = _threshold(state)
    if _is_selling(awi, nmi):
        price = mn + th * (mx - mn)
    else:
        price = mx - th * (mx - mn)
    lo, hi = _issue_bounds(nmi["issues"], UNIT_PRICE)
    return int(round(max(lo, min(price, hi))))


def _is_good_price(awi, nmi, state, observation, price):
    mn, mx = _price_range(awi, nmi, observation)
    span = mx - mn
    th = _threshold(state)
    if _is_selling(awi, nmi):
        if span <= 0:
            return price >= mn
        return (price - mn) >= th * span
    if span <= 0:
        return price <= mx
    return (mx - price) >= th * span


def _record_best(awi, nmi, observation, price):
    """Track the running best (max for sell, min for buy) offered price this step."""
    selling = _is_selling(awi, nmi)
    key = (observation.get("player"), awi.get("current_step"), selling)
    lst = _BEST.setdefault(key, [])
    if not lst:
        lst.append(price)
        return
    if selling:
        val = max(price, max(lst))
    else:
        val = min(price, min(lst))
    if val not in lst:
        lst.append(val)


def _best_offer(awi, nmi, state, observation):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(needs), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, _find_good_price(awi, nmi, state, observation)]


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

            try:
                _record_best(awi, nmi, observation, int(current[UNIT_PRICE]))
            except Exception:
                pass

            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}

            if current[QUANTITY] > needs:
                counter = _best_offer(awi, nmi, state, observation)
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

            if _is_good_price(awi, nmi, state, observation, current[UNIT_PRICE]):
                return {"response": "accept"}
            counter = _best_offer(awi, nmi, state, observation)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
