"""Port of SCML2021 OneShot team_corleone "Godfather" to the CodeClash `decide()` contract.

Source: scml_agents/scml2021/oneshot/team_corleone/godfather/godfather.py
(submitted agent ``GoldfishParetoEmpiricalGodfatherAgent``) together with its strategy
``StrategyGoldfishParetoAspiration`` in .../godfather/strategy.py.

The full Godfather is a large opponent-modeling agent: each round it (1) estimates a
bilateral utility function per opponent (``_est_bilat_ufun``), (2) runs an empirical
opponent model + consistency iteration to predict simultaneous outcomes across all
negotiations (``_models``, ``initial_outcome_distr``, ``BilatUFunAvg``), (3) computes a
Nash bargaining point over the joint pareto frontier (``NashCalcGodfather``), and (4)
picks moves with a *pareto-aspiration* strategy that concedes from its best utility toward
a target between the Nash point and its reservation value.

*** As instructed, this port keeps ONLY the CORE aspiration offer/response heuristic and
DROPS all the opponent-model / Nash / pareto-frontier / empirical-ufun machinery. ***
The surviving core (``StrategyGoldfishParetoAspiration``: ASPIRATION_EXPONENT = 0.5,
PCT = 0.75):
  * aspiration level ``asp = 1 - relative_time ** 0.5`` (1.0 -> hold best, 0.0 -> concede);
  * PROPOSE: the outcome whose (own) utility is nearest above the aspiration target;
    since our own utility is monotone in price (seller: higher price better; buyer: lower
    price better) and best-quantity == remaining need, this is price =
    worst + asp*(best - worst), quantity = need;
  * RESPOND: ACCEPT iff the standing offer's utility clears the aspiration target
    (i.e. the offered price is within the conceded band), else counter with our offer.

SIMPLIFICATION / caveat from dropping the Nash machinery: upstream concedes only down to
``end_util = 0.75*nash_util + 0.25*reserve_util`` -- a Nash-anchored floor above the raw
reservation. Without the opponent model we cannot compute the Nash point, so we concede
toward the reservation (issue-range worst price). This makes late-negotiation concession
somewhat more generous than the real Godfather. Also dropped: the "goldfish" per-step
opponent-model reset, the empirical model, and all visualization/training hooks.

Returns {} on missing inputs so the trusted greedy fallback takes over. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_ASPIRATION_EXPONENT = 0.5  # StrategyGoldfishParetoAspiration.ASPIRATION_EXPONENT


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _aspiration(state):
    """Aspiration level asp = 1 - t^0.5 (upstream _get_target_utility): 1.0 -> 0.0."""
    rt = state.get("relative_time")
    if rt is None:
        return 1.0
    rt = min(1.0, max(0.0, float(rt)))
    return 1.0 - rt ** _ASPIRATION_EXPONENT


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _target_price(awi, nmi, state):
    """Price at the current aspiration target (best when asp=1, reserve/worst when asp=0)."""
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    asp = _aspiration(state)
    if _is_selling(awi, nmi):
        return int(round(up_min + asp * (up_max - up_min)))   # best sell = high price
    return int(round(up_max - asp * (up_max - up_min)))       # best buy  = low price


def _clears_aspiration(awi, nmi, state, price):
    """True iff the offered price's own-utility clears the aspiration target."""
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    span = up_max - up_min
    if span <= 0:
        return True
    asp = _aspiration(state)
    if _is_selling(awi, nmi):
        return (price - up_min) >= asp * span
    return (up_max - price) >= asp * span


def _best_offer(awi, nmi, state):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(needs), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, _target_price(awi, nmi, state)]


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
                return {"response": "end"}          # best util below reserve -> END

            if current[QUANTITY] > needs:
                counter = _best_offer(awi, nmi, state)
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

            if _clears_aspiration(awi, nmi, state, current[UNIT_PRICE]):
                return {"response": "accept"}
            counter = _best_offer(awi, nmi, state)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
