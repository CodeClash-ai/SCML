"""Port of SCML2022 OneShot team_106 `AdamAgent` (moving-average agent) to the CodeClash
`decide()` contract.

Source: scml_agents/scml2022/oneshot/team_106/moving_average_agent.py (class ``AdamAgent``,
a ``LearningAgent`` subclass). It is the LearningAgent price-range concession template
(concession exponent 0.2, ``range_slack=0.03``, opp/opp-acc price slacks) whose distinctive
feature is estimating the "best" reference prices with an EXPONENTIALLY-WEIGHTED MOVING
AVERAGE of observed offer prices instead of the plain running best. The upstream helper
``mean(list)`` used pandas ``ewm`` and, when it has >= 2 samples, GRID-SEARCHES the smoothing
factor ``alpha in {0.1..0.9}`` to best predict the most recent value, then returns the EWMA
of the full history at that alpha.

This port re-expresses the EWMA and the alpha grid-search in pure stdlib and feeds them into
the LearningAgent ``_price_range``:
  * selling: ``mn = min(mx*(1-0.03), max(mn, ewma(all_sell), ewma(opp_sell[partner])))``
  * buying:  ``mx = max(mn*(1+0.03), min(mx, ewma(all_buy),  ewma(opp_buy[partner])))``
where ``all_*`` are all offered prices seen this step and ``opp_*`` are those from this
specific partner (default = the issue bound when empty).

DROPPED / APPROXIMATED:
  * The accepted-price memory (``_best_acc_*`` uses ``acc_price_slack=inf`` upstream, so it
    already drops out of the max/min; the per-partner ``_best_opp_acc_*`` term would need
    ``on_negotiation_success``, which is not delivered, so it is dropped too).
  * Price histories reset each step (upstream ``before_step`` / ``step``); emulated with
    module-level memory keyed by (player, current_step[, negotiator_id]) for natural expiry.
  * pandas EWM replaced by stdlib EWMA (adjust=False recursion) with the same alpha search.
  * Concession threshold uses ``state["relative_time"]``; need uses ``needed_*``.

FLAG: stateful learned-smoothing agent; accepted-price memory dropped, EWMA reimplemented.
Returns {} on missing inputs. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.2  # upstream: concession_exponent=0.2
_RANGE_SLACK = 0.03        # upstream: range_slack=0.03
# opp_price_slack=0.0 and step_price_slack=0.0 upstream -> price terms enter unscaled.

_ALL = {}  # (player, current_step, is_selling) -> [offered prices this step]
_OPP = {}  # (player, current_step, negotiator_id, is_selling) -> [prices from this partner]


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


def _ewma_last(vals, alpha):
    """EWMA with adjust=False: s_i = alpha*x_i + (1-alpha)*s_{i-1}; return last."""
    s = vals[0]
    for x in vals[1:]:
        s = alpha * x + (1.0 - alpha) * s
    return s


def _adaptive_mean(vals, default):
    """Upstream `mean`: grid-search alpha in {0.1..0.9} to best predict the last value."""
    if not vals:
        return default
    alpha = 0.1
    if len(vals) >= 2:
        train, test = vals[:-1], vals[-1]
        best_err = None
        for i in range(1, 10):
            a = i * 0.1
            err = -abs(_ewma_last(train, a) - test)
            if best_err is None or err > best_err:
                best_err = err
                alpha = a
    return _ewma_last(vals, alpha)


def _price_range(awi, nmi, observation):
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    selling = _is_selling(awi, nmi)
    player, step = observation.get("player"), awi.get("current_step")
    neg = observation.get("negotiator_id")
    all_vals = _ALL.get((player, step, selling), [])
    opp_vals = _OPP.get((player, step, neg, selling), [])
    if selling:
        best_all = _adaptive_mean(all_vals, mx)
        best_opp = _adaptive_mean(opp_vals, mx)
        mn = min(mx * (1 - _RANGE_SLACK), max(mn, best_all, best_opp))
    else:
        best_all = _adaptive_mean(all_vals, mn)
        best_opp = _adaptive_mean(opp_vals, mn)
        mx = max(mn * (1 + _RANGE_SLACK), min(mx, best_all, best_opp))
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


def _record(awi, nmi, observation, price):
    selling = _is_selling(awi, nmi)
    player, step = observation.get("player"), awi.get("current_step")
    neg = observation.get("negotiator_id")
    _ALL.setdefault((player, step, selling), []).append(price)
    _OPP.setdefault((player, step, neg, selling), []).append(price)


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
                _record(awi, nmi, observation, int(current[UNIT_PRICE]))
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
