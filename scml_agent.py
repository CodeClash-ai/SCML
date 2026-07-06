"""Best-effort port of SCML2021 OneShot staghunter `StagHunterTough`.

Source: scml_agents/scml2021/oneshot/staghunter/myagent.py (class ``StagHunterTough``,
subclass of ``StagHunter``).

FLAG -- LEARNED / RL-STYLE AGENT, NO STDLIB HEURISTIC CORE.
StagHunter learns a per-opponent ``EstimatedUtility`` function: a numpy
gradient-descent regression whose features are opponent breach reports, market
exogenous summaries, disposal/shortfall costs, and balance, evaluated via a
softmax-weighted nearest-neighbour over a per-step history of observed offers.
That learned ufun is then handed to a negmas negotiator -- ``AspirationNegotiator``
in the base ``StagHunter``, overridden to ``ToughNegotiator`` in ``StagHunterTough``.
None of this is reproducible stdlib-only: it needs numpy, the trained weights, the
negmas negotiator machinery, and per-step ``on_negotiation_success`` history that
the stateless observation does not provide.

Since the *distinguishing* behavior of the "Tough" variant is that its negotiator
essentially never concedes -- it proposes the outcome that maximises its own utility
and accepts only offers at (near) that best outcome -- this port approximates that
tough, no-concession stance directly on price:

  * PROPOSE: quantity sized to remaining need; price pinned to the best-for-me
    extreme (max unit price when selling, min when buying) -- no time concession.
  * RESPOND: END if nothing left to trade; REJECT if offered quantity exceeds need;
    ACCEPT only if the price is at (or beyond) the best-for-me extreme; otherwise
    REJECT and counter with the tough offer.

The learned utility estimation is DROPPED entirely; this is a faithful reproduction
of the "tough negotiator" envelope only, not of the learned preference ordering.

Returns {} on missing inputs. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _tough_price(awi, nmi):
    """Tough: always demand the best-for-me price, never concede over time."""
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    return up_max if _is_selling(awi, nmi) else up_min


def _best_offer(awi, nmi):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(needs), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, _tough_price(awi, nmi)]


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        if event == "propose":
            offer = _best_offer(awi, nmi)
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
                counter = _best_offer(awi, nmi)
                return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

            up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
            price = current[UNIT_PRICE]
            if _is_selling(awi, nmi):
                accept = price >= up_max   # tough: only the best sell price
            else:
                accept = price <= up_min   # tough: only the best buy price

            if accept:
                return {"response": "accept"}
            counter = _best_offer(awi, nmi)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
