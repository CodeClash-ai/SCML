"""Port of SCML2024 OneShot team_164 `RTAgent` to the CodeClash `decide()` contract.

Source: scml_agents/scml2024/oneshot/team_164/rt_agent.py (class ``RTAgent``,
extending a tutorial greedy ``SimpleAgent``). On top of the greedy core
(offer/accept quantity sized to remaining need at the best self-price) RTAgent
keeps a per-partner history of "deal-value" evaluations and uses it as a
concession detector: each offered price is weighted by a Gaussian on how close
the offered quantity is to the need
(``q_eval = exp(-(q-need)^2 / 2 * DIST) / sqrt(2*pi*DIST^2)``, DIST=0.5, and
``q_eval = 0`` when ``q-need > 1``); for sales it stores ``q_eval * price`` and for
purchases ``-(1-q_eval) * price``. When an offer would normally be REJECTED
(quantity exceeds need) but the partner's running average value has *improved*
versus its previous average, RTAgent treats that as a concession and ACCEPTS.
Proposals to a known cooperative seller-side partner are nudged down by 1-2 units
(again via the Gaussian) and priced by remaining time (best price while
relative_time < 0.7, else worst).

Faithful stdlib port (module-level per-partner history keyed by negotiator_id):
  * greedy propose/respond core;
  * the Gaussian deal-value evaluation and concession-detecting acceptance;
  * the sell-side proposal quantity/price nudge (the buy-side nudge is a no-op
    upstream -- it compares a ``Set_List`` object to ``float`` and returns the base
    offer -- so it is preserved as base here);
  * ``n_steps`` proxied by ``state["relative_time"] < 0.7`` (nmi.n_steps not exposed).

Dropped / changed vs upstream:
  * ``q_need`` (upstream initialized from the exogenous quantity and decremented in
    ``on_negotiation_success``) uses the exposed ``needed_sales`` /
    ``needed_supplies`` instead -- we get no success callback;
  * ``before_step`` clears the history each step; with no callback the module-level
    history persists across steps (an approximation).

Returns {} on missing inputs. Never raises.
"""

import math

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_DIST = 0.5

# module-level per-partner (negotiator_id) deal-value history; no before_step reset
_buyer_evals = {}   # partners I sell to
_seller_evals = {}  # partners I buy from


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _best_price(awi, nmi):
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    return mx if _is_selling(awi, nmi) else mn


def _q_eval(q, need):
    # Gaussian closeness of quantity to need; 0 when overshooting by > 1
    if q - need > 1:
        return 0.0
    return math.exp(-((q - need) ** 2) / 2 * _DIST) / math.sqrt(2 * math.pi * (_DIST ** 2))


def _base_offer(awi, nmi, needs):
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(needs), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, _best_price(awi, nmi)]


def _sell_nudge(offer, nmi, needs, avg, early):
    """RTAgent sell-side proposal nudge from partner history."""
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    if avg == 0:
        q = needs + 1
        price = up_max if early else up_min
    else:
        q = offer[QUANTITY]
        price = offer[UNIT_PRICE]
        for i in (-2, -1):
            new_q = needs + i
            if new_q >= up_min:  # faithful to upstream (compares q to price min)
                qe = _q_eval(new_q, needs)
                if qe * up_max > avg:
                    q = new_q
                    price = up_max if early else up_min
                    break
    q = max(q_min, min(int(q), q_max))
    price = max(up_min, min(int(price), up_max))
    return [q, offer[TIME], price]


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        state = observation.get("state") or {}
        nid = observation.get("negotiator_id")
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        needs = _my_needs(awi, nmi)
        selling = _is_selling(awi, nmi)
        early = float(state.get("relative_time") or 0.0) < 0.7

        if event == "propose":
            if not needs or needs <= 0:
                return {}
            offer = _base_offer(awi, nmi, needs)
            # sell-side history nudge (buy-side nudge is a no-op upstream)
            if selling and nid in _buyer_evals and _buyer_evals[nid]:
                avg = sum(_buyer_evals[nid]) / len(_buyer_evals[nid])
                offer = _sell_nudge(offer, nmi, needs, avg, early)
            return {"offer": offer}

        if event == "respond":
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            if not needs or needs <= 0:
                return {"response": "end"}

            up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
            price = current[UNIT_PRICE]
            good_price = _best_price(awi, nmi)
            hist = _buyer_evals if selling else _seller_evals

            # greedy base: accept if quantity fits, else reject
            if current[QUANTITY] <= needs:
                # record deal value for the accepted offer, then accept
                qe = _q_eval(current[QUANTITY], needs)
                val = qe * good_price if selling else -1 * (1 - qe) * good_price
                hist.setdefault(nid, []).append(val)
                return {"response": "accept"}

            # would reject (quantity too large): concession detection
            qe = _q_eval(current[QUANTITY], needs)
            val = qe * price if selling else -1 * (1 - qe) * price
            if nid not in hist or not hist[nid]:
                hist[nid] = [val]
                return {"response": "reject"}
            last_avg = sum(hist[nid]) / len(hist[nid])
            hist[nid].append(val)
            new_avg = sum(hist[nid]) / len(hist[nid])
            if new_avg > last_avg:   # partner conceded -> accept
                return {"response": "accept"}
            return {"response": "reject"}

        return {}
    except Exception:
        return {}
