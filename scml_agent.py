"""Port of SCML2022 OneShot team_103 `MMMPersonalized` to the CodeClash `decide()` contract.

Source: scml_agents/scml2022/oneshot/team_103/agent.py (class ``MMMPersonalized``,
a ``BetterAgent`` subclass). On top of the standard time-based linear-concession
greedy core (concession exponent 0.2) it adds two "personalized" twists:

  1. Per-partner price memory (`propose`): the first time it deals with a partner it
     offers a slightly sweeter price (``new_discount = 2``: sell ``price - 2`` /
     buy ``price + 2``) to entice a first agreement; once a deal with that partner
     exists it anchors to that partner's last deal price nudged in its own favour by
     ``increase_rate = 1`` (sell ``last + 1`` / buy ``last - 1``).
  2. Squeeze-on-accept (`respond`): even when the base agent would accept, it first
     REJECTS up to ``nrejections = 2`` times per partner (per step) to extract a
     better price, only accepting on the following good offer.

DROPPED / APPROXIMATED:
  * ``on_negotiation_success`` is not delivered, so "a deal exists with partner X"
    and its last price are approximated from the accepts THIS port itself issues,
    recorded in module-level memory keyed by (player, negotiator_id, side).
  * The per-step reset of the reject counter (upstream ``before_step``) is emulated by
    keying it on (player, current_step, negotiator_id) so it expires each day.
  * Concession threshold uses ``state["relative_time"]``; remaining need uses
    ``needed_sales`` / ``needed_supplies``.

FLAG: stateful agent; deal memory approximated from own accepts (no success callback).
Returns {} on missing inputs. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_CONCESSION_EXPONENT = 0.2  # upstream: concession_exponent=0.2
_NREJECTIONS = 2            # upstream: self.nrejections
_NEW_DISCOUNT = 2           # upstream: self.new_discount
_INCREASE_RATE = 1         # upstream: self.increase_rate

_REJECT_COUNT = {}  # (player, current_step, negotiator_id) -> times rejected a good offer
_LAST_DEAL = {}     # (player, negotiator_id, is_selling) -> last accepted unit price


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
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return mn + th * (mx - mn)
    return mx - th * (mx - mn)


def _is_good_price(awi, nmi, state, price):
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    span = mx - mn
    if span <= 0:
        return True
    th = _threshold(state)
    if _is_selling(awi, nmi):
        return (price - mn) >= th * span
    return (mx - price) >= th * span


def _personalized_price(awi, nmi, state, observation):
    """BetterAgent price, then per-partner discount / last-deal anchoring."""
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    selling = _is_selling(awi, nmi)
    price = _find_good_price(awi, nmi, state)
    key = (observation.get("player"), observation.get("negotiator_id"), selling)
    last_deal = _LAST_DEAL.get(key)
    if selling:
        price = (price - _NEW_DISCOUNT) if last_deal is None else (last_deal + _INCREASE_RATE)
    else:
        price = (price + _NEW_DISCOUNT) if last_deal is None else (last_deal - _INCREASE_RATE)
    return int(round(max(mn, min(price, mx))))


def _best_offer(awi, nmi, state, observation):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(needs), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, _personalized_price(awi, nmi, state, observation)]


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

            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}

            selling = _is_selling(awi, nmi)
            would_accept = (current[QUANTITY] <= needs
                            and _is_good_price(awi, nmi, state, current[UNIT_PRICE]))

            if would_accept:
                rkey = (observation.get("player"), awi.get("current_step"),
                        observation.get("negotiator_id"))
                rejects = _REJECT_COUNT.get(rkey, 0)
                if rejects < _NREJECTIONS:  # squeeze: reject a good offer a few times first
                    _REJECT_COUNT[rkey] = rejects + 1
                    counter = _best_offer(awi, nmi, state, observation)
                    return {"response": "reject", "offer": counter} if counter else {"response": "reject"}
                # accept and remember this partner's deal price for future anchoring
                _LAST_DEAL[(observation.get("player"), observation.get("negotiator_id"),
                            selling)] = int(current[UNIT_PRICE])
                return {"response": "accept"}

            counter = _best_offer(awi, nmi, state, observation)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
