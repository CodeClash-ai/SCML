"""Port of SCML2022 OneShot team_107 `EVEAgent` (a.k.a. LinearRegressionAgent).

Source: scml_agents/scml2022/oneshot/team_107/regression_agent.py (class ``EVEAgent``),
which subclasses ``AgentOneOneTwo`` (from .other_agents.agent_team86 ->
BetterAgent -> SimpleAgent). team_107/myagent.py is a do-nothing skeleton; the
real submitted agent (metadata NAME='LinearRegressionAgent', MAIN_AGENT=EVEAgent)
is EVEAgent, so that is what is ported here.

Strategy: greedy quantity sizing to remaining need + linear concession on price
over time (``th = ((n_steps-step-1)/(n_steps-1))**e``, e=0.2). AgentOneOneTwo
narrows the price range using the mean of the best opponent prices seen so far
(seller: floor = max(min, mean(best_selling)); buyer: ceil = min(max,
mean(best_buying))). EVEAgent additionally fits a LinearRegression to the running
sequence of record-best opponent prices and predicts the NEXT one, using it as a
further floor (selling) / ceiling (buying). Both the mean and the regression
prediction are applied. Price = floor + th*(ceil-floor) (selling) or
ceil - th*(ceil-floor) (buying).

STDLIB-only: the sklearn LinearRegression is re-expressed as an ordinary
least-squares fit (slope/intercept) predicting at index n+1 (matching upstream's
``predict(len(x)+1)``).

Dropped/approximated vs upstream:
  * upstream reset ``_best_selling``/``_best_buying`` every step (before_step) and
    kept them agent-global; here we keep module-level lists keyed by negotiator_id
    with NO per-step reset (no before_step callback in decide) -> the record-price
    history slowly accumulates across days. Keyed per-negotiator instead of merged
    across all partners to avoid cross-partner pollution.
  * needs come from awi.needed_sales/needed_supplies (exposed) rather than the
    exogenous-quantity minus secured formula.
  * concession threshold from state.relative_time instead of step/n_steps.
Returns {} on missing inputs. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.2  # upstream: concession_exponent=0.2

# module-level record-price history keyed by negotiator_id (no per-step reset)
_best_selling = {}
_best_buying = {}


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


def _mean(values, default):
    if not values:
        return default
    return sum(values) / float(len(values))


def _linreg_predict_next(values):
    """OLS fit of values against index 0..n-1; predict at index n+1.

    Mirrors sklearn LinearRegression().fit(x, y).predict([len(x)+1]).
    Returns None when there is no usable trend (n < 2 or zero variance)."""
    n = len(values)
    if n < 2:
        return None
    xs = list(range(n))
    mean_x = sum(xs) / float(n)
    mean_y = sum(values) / float(n)
    var_x = sum((x - mean_x) ** 2 for x in xs)
    if var_x == 0:
        return None
    cov = sum((xs[i] - mean_x) * (values[i] - mean_y) for i in range(n))
    slope = cov / var_x
    intercept = mean_y - slope * mean_x
    return slope * (n + 1) + intercept


def _record(negotiator_id, is_selling, price):
    """Append a new record-best price (max for selling, min for buying)."""
    if negotiator_id is None:
        return
    if is_selling:
        hist = _best_selling.setdefault(negotiator_id, [])
        if hist:
            val = max(price, max(hist))
            if val not in hist:
                hist.append(val)
        else:
            hist.append(price)
    else:
        hist = _best_buying.setdefault(negotiator_id, [])
        if hist:
            val = min(price, min(hist))
            if val not in hist:
                hist.append(val)
        else:
            hist.append(price)


def _price_range(awi, nmi, negotiator_id):
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    if _is_selling(awi, nmi):
        hist = _best_selling.get(negotiator_id, [])
        mn = max(mn, _mean(hist, mn))
        pred = _linreg_predict_next(hist)
        if pred is not None:
            mn = max(mn, pred)
        mn = min(mn, mx)
    else:
        hist = _best_buying.get(negotiator_id, [])
        mx = min(mx, _mean(hist, mx))
        pred = _linreg_predict_next(hist)
        if pred is not None:
            mx = min(mx, pred)
        mx = max(mx, mn)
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

            # decide using history-so-far, THEN record this offer (matches upstream)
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
