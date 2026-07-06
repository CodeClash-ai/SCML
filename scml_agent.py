"""Port of SCML2021 OneShot team_55 `Zilberan` to the CodeClash `decide()` contract.

Source: scml_agents/scml2021/oneshot/team_55/agent.py (class ``Zilberan``).
Upstream is a BetterAgent-style time-based-concession greedy agent (concession
exponent 0.2) wrapped in three learned/stateful refinements:

  1. a LinearRegression (sklearn) trained on per-step trading prices that nudges
     the "good price" band once current_step > 5;
  2. an opponent price-slack memory (``_best_opp_acc_*`` / ``_price_range``) that
     tightens the acceptable range using best-accepted prices from prior
     successful negotiations;
  3. a dynamic slack controller (``adjust_slack``) driven by partner cash reports
     and per-partner accept/reject history, plus a "reject if
     profile.cost * 1.15 > offered price" rule on sells.

All three depend on data unavailable in the stateless observation (trained
regression weights + numpy, ``on_negotiation_success`` history, partner financial
reports, and ``profile.cost``). They are DROPPED. What remains is faithfully the
agent's fallback path (the ``current_step <= 5`` branch of ``_is_good_price`` and
the unslacked ``_price_range``), i.e. the plain concession core -- equivalent to
the team_54 template with exponent 0.2.

  * concession threshold uses ``state["relative_time"]`` (upstream used
    ``step / nmi.n_steps``);
  * remaining-need uses ``needed_sales`` / ``needed_supplies`` (upstream tracked
    ``secured`` via callbacks we do not receive).

FLAG: partially learned agent; the regression/slack/report machinery is not
reproducible stdlib-only and is intentionally simplified to the heuristic core.
Returns {} on missing inputs. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.2  # upstream: concession_exponent=0.2


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _threshold(state):
    """Descending concession threshold in [0, 1]: 1.0 at start -> 0.0 at deadline."""
    rt = state.get("relative_time")
    if rt is None:
        return 1.0
    return (1.0 - float(rt)) ** _CONCESSION_EXPONENT


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _find_good_price(awi, nmi, state):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return int(round(up_min + th * (up_max - up_min)))
    return int(round(up_max - th * (up_max - up_min)))


def _is_good_price(awi, nmi, state, price):
    # Faithful to the current_step <= 5 branch (regression band dropped).
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    span = up_max - up_min
    if span <= 0:
        return True
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return (price - up_min) >= th * span
    return (up_max - price) >= th * span


def _best_offer(awi, nmi, state):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(needs), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, _find_good_price(awi, nmi, state)]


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

            if current[QUANTITY] > needs:
                counter = _best_offer(awi, nmi, state)
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

            if _is_good_price(awi, nmi, state, current[UNIT_PRICE]):
                return {"response": "accept"}
            counter = _best_offer(awi, nmi, state)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
