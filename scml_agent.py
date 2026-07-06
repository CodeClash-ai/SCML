"""Port of SCML2022 OneShot team_124 `LearningAdaptiveAgent`.

Source: scml_agents/scml2022/oneshot/team_124/agent.py (class ``LearningAdaptiveAgent``),
subclass chain SimpleAgent -> BetterAgent -> AdaptiveAgent -> LearningAdaptiveAgent.

Strategy: greedy quantity to remaining need + linear price concession over time
(``th = ((n_steps-step-1)/(n_steps-1))**e``, e=0.2), with a price range that adapts
to observed opponent prices:
  * AdaptiveAgent: floor by best sell price seen / cap by best buy price seen.
  * LearningAdaptiveAgent: also pull the range toward a time-weighted average
    (t=0.95) of this partner's prices, weighted by a "greed level" classifier that
    compares the partner's average to the global average and picks a weight from
    GreedynessWeight=[-0.15,-0.075,0.075,0.15]. Selling floor is raised toward the
    partner average; buying cap is lowered toward it.
Offer price = floor + th*(cap-floor) (sell) / cap - th*(cap-floor) (buy).
Respond: END if satisfied, else ACCEPT iff quantity<=need AND price clears the
threshold, else REJECT. Decision uses history-so-far; the current price is recorded
afterward (matching upstream call order).

Dropped/approximated vs upstream (stateless observation, no callbacks):
  * needs from awi.needed_sales/needed_supplies; concession from state.relative_time.
  * upstream reset ALL price history each step (before_step); here module-level dicts
    persist with NO per-step reset -> the running averages/records accumulate across
    days. Per-negotiator history is keyed by the single exposed negotiator_id.
Returns {} on missing inputs. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_E = 0.2  # upstream: concession_exponent=0.2
_GREED_W = [-0.15, -0.075, 0.075, 0.15]  # GreedynessWeight; levels 1..4 -> idx 0..3
_TIME_FACTOR = 0.95  # upstream average() t

# module-level price memory (no per-step reset)
_best_selling = []          # running max of sell prices seen (agent-global)
_best_buying = []           # running min of buy prices seen
_selling = []               # all sell prices (running-best sequence, global)
_buying = []                # all buy prices
_selling_by_id = {}         # negotiator_id -> sell price history
_buying_by_id = {}          # negotiator_id -> buy price history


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


def _average(items, default):
    """Time-weighted mean; recent items weigh more (weight t**(len-i))."""
    if not items:
        return default
    total = 0.0
    divider = 0.0
    n = len(items)
    for i, item in enumerate(items):
        w = _TIME_FACTOR ** (n - i)
        total += w * item
        divider += w
    return total / divider if divider else default


def _greed_level(negotiator_avg, is_selling):
    """Return greed level 0..3 (GreedynessWeight index) or -1 for no adjustment."""
    if negotiator_avg == 0:
        return -1
    total_avg = _average(_selling if is_selling else _buying, 0)
    if total_avg == 0:
        return -1
    if is_selling:
        if negotiator_avg < total_avg:
            return 3 if (negotiator_avg / total_avg) < 0.5 else 2
        return 0 if (total_avg / negotiator_avg) < 0.5 else 1
    else:
        if negotiator_avg < total_avg:
            return 0 if (negotiator_avg / total_avg) < 0.5 else 1
        return 3 if (total_avg / negotiator_avg) < 0.5 else 2


def _price_range(awi, nmi, negotiator_id):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    mn, mx = up_min, up_max
    if _is_selling(awi, nmi):
        # AdaptiveAgent: floor by best selling price seen
        mn = max(mn, _average(_best_selling, mn))
        # LearningAdaptiveAgent: pull toward this partner's weighted average
        hist = _selling_by_id.get(negotiator_id)
        if hist:
            avg = _average(hist, mn)
            lvl = _greed_level(avg, True)
            w = _GREED_W[lvl] if lvl != -1 else 0
            mn = max(max((1 - w) * mn + w * avg, avg), up_min)
    else:
        mx = min(mx, _average(_best_buying, mx))
        hist = _buying_by_id.get(negotiator_id)
        if hist:
            avg = _average(hist, mx)
            lvl = _greed_level(avg, False)
            w = _GREED_W[lvl] if lvl != -1 else 0
            mx = min(min((1 - w) * mx + w * avg, avg), up_max)
    return mn, mx


def _find_good_price(awi, nmi, state, negotiator_id):
    mn, mx = _price_range(awi, nmi, negotiator_id)
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return mn + th * (mx - mn)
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


def _record(negotiator_id, is_selling, price):
    """Update running-best global sequences and per-id history (upstream respond)."""
    if is_selling:
        by_id = _selling_by_id.setdefault(negotiator_id, [])
        val_global = max(price, max(_selling, default=0))
        val_id = max(price, max(by_id, default=0))
        by_id.append(val_id)
        _selling.append(val_global)
        if _best_selling:
            _best_selling.append(max(price, max(_best_selling)))
        else:
            _best_selling.append(price)
    else:
        by_id = _buying_by_id.setdefault(negotiator_id, [])
        by_id.append(price)
        val_global = min(price, min(_buying, default=float("inf")))
        val_id = min(price, min(by_id, default=float("inf")))
        by_id.append(val_id)
        _buying.append(val_global)
        if _best_buying:
            _best_buying.append(min(price, min(_best_buying)))
        else:
            _best_buying.append(price)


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
            good = _is_good_price(awi, nmi, state, negotiator_id, current[UNIT_PRICE])
            accept = good and current[QUANTITY] <= needs
            _record(negotiator_id, is_sell, current[UNIT_PRICE])

            if accept:
                return {"response": "accept"}
            counter = _best_offer(awi, nmi, state, negotiator_id)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
