"""Port of SCML2022 OneShot team_96 ``Agent125`` to the CodeClash `decide()` contract.

Source: scml_agents/scml2022/oneshot/team_96/agent125.py (class ``Agent125``,
Ben Boren / Ariel Vetzler, Bar-Ilan University).

Strategy: the standard time-based-concession greedy template (BetterAgent lineage)
with a fixed concession exponent 0.2 -- offer/accept a price that concedes linearly
from your best toward your worst over the negotiation.

  * ``propose``: quantity sized to remaining need, price = ``find_good_price``
    (concession threshold ``th = (1 - relative_time) ** 0.2``; seller offers
    ``mn + th*(mx-mn)``, buyer offers ``mx - th*(mx-mn)``).
  * ``respond``: END if nothing left to trade; otherwise it uses a distinctive
    (and apparently INVERTED vs the usual greedy) acceptance rule -- see below.

NOTE ON THE FAITHFULLY-REPRODUCED QUIRK: upstream ``respond`` rejects when the offered
quantity is <= needs and only accepts when quantity is *greater* than needs and the
price clears the threshold:

    if quantity <= agent_needs: return REJECT_OFFER
    if not is_good_price(...): return REJECT_OFFER
    return ACCEPT_OFFER

This is the opposite of the canonical "reject if quantity > needs" and looks like a
bug, but it is what the submitted code does, so it is reproduced verbatim here and
flagged rather than "fixed".

DROPPED vs upstream: the per-step ``best_selling`` / ``best_buying`` price memory that
``price_range`` averages (``np.mean``) to tighten the range. Those lists are only
appended on ACCEPT, and we get no success/accept callback in ``decide``, so the price
range falls back to the raw issue bounds. Remaining-need uses exposed
``needed_sales`` / ``needed_supplies``. Never raises; returns {} to defer to fallback.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.2  # upstream EXPONENT = 0.2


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

            # faithfully reproduced (inverted-looking) acceptance rule:
            # reject when the quantity fits within need ...
            if current[QUANTITY] <= needs:
                counter = _best_offer(awi, nmi, state)
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}
            # ... only accept oversized offers whose price clears the threshold
            if not _is_good_price(awi, nmi, state, current[UNIT_PRICE]):
                counter = _best_offer(awi, nmi, state)
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}
            return {"response": "accept"}

        return {}
    except Exception:
        return {}
