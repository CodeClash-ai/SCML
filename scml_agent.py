"""Port of SCML2022 OneShot team_126 ``AgentSAS`` to the CodeClash `decide()` contract.

Source: scml_agents/scml2022/oneshot/team_126/agents_learning.py (class ``AgentSAS``,
Shiraz Nave / Sariel Tutay / Amit Dayan, Bar-Ilan University). MAIN_AGENT = AgentSAS.

*** FLAG: learning-flavored agent. AgentSAS extends the LearningAgent chain and adds a
per-negotiator price-``History`` that linearly EXTRAPOLATES the opponent's next price
(``assume_next_price = p0 - (p1 - p0)``) from the last two offers seen, tightening its
price range once it has >2 samples. That extrapolation needs cross-round per-opponent
offer history and step callbacks, which ``decide`` does not provide, so it is DROPPED.
The faithful, portable core is the underlying LearningAgent/BetterAgent time-concession
greedy (concession exponent 0.2). ***

  * ``propose``: quantity sized to remaining need; price concedes linearly
    (``th = (1 - relative_time) ** 0.2``; seller ``mn + th*(mx-mn)``, buyer
    ``mx - th*(mx-mn)``).
  * ``respond``: END if nothing left to trade; REJECT if the offered quantity exceeds
    need; ACCEPT iff the price clears the concession threshold, else REJECT/counter.

DROPPED vs upstream: the ``History`` next-price extrapolation and its ``_price_range``
tightening; the LearningAgent opponent/accepted-price memory slacks
(``_best_opp_*``, ``_best_acc_*``, range/step/opp slacks) -- all require the
success/step callbacks and cross-round memory we do not receive, so the price range
falls back to the raw issue bounds. Remaining-need uses exposed ``needed_sales`` /
``needed_supplies``. Never raises; returns {} to defer to the trusted greedy fallback.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.2  # upstream concession_exponent default = 0.2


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


def _find_good_price(awi, nmi, state):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return int(round(up_min + th * (up_max - up_min)))
    return int(round(up_max - th * (up_max - up_min)))


def _is_good_price(awi, nmi, state, price):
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
