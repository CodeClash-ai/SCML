"""Port of SCML2024 OneShot ozug4 `PeakPact` to the CodeClash `decide()` contract.

Source: scml_agents/scml2024/oneshot/ozug4/peak_pact.py (class ``PeakPact``,
an ``OneShotSyncAgent``). PeakPact is a quantity-matching agent: it opens by
over-ordering (distributes ``needs * 1.5`` over partners at the best self-price),
then in ``counter_all`` searches the powerset of incoming offers for the subset
whose total quantity is nearest its need, accepting that subset when the mismatch
is <= 1; otherwise it accepts the partners offering more than the per-partner
average and counters the rest with a slightly over-ordered quantity at a price
midway between the offered price and its own best price
(``(offer_price + best_price) / 2``), with the over-order fraction scaled by the
live partner count (0 / 0.05 / 0.15 / 0.2).

Faithful per-negotiator stdlib port:
  * direction via ``is_selling`` (== upstream ``is_first_level`` for OneShot);
  * open with quantity ``round(needs * 1.5)`` clamped to the QUANTITY issue, at
    the best self-price (max when selling, min when buying);
  * accept offers whose quantity still fits the need (0 < q <= needs) --
    PeakPact is quantity-driven and price-lenient on accept;
  * over-quantity offers are rejected with a counter: quantity nudged up by an
    over-order fraction (fixed 0.1, since the true partner count is not visible)
    and price = round((offer_price + best_price) / 2).

Dropped (needs the full offer set / partner count, not available per-negotiator):
the powerset best-subset search, the per-partner-average acceptance split, and
the partner-count-tuned over-order schedule (approximated by a fixed 0.1).

Returns {} on missing inputs. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_OVERORDER = 1.5   # first-proposal over-ordering factor
_COUNTER_OVERORDER = 0.1  # counter over-order fraction (partner-count schedule dropped)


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


def _clamp(v, lo, hi):
    return max(lo, min(int(round(v)), hi))


def _first_offer(awi, nmi):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = _clamp(needs * _OVERORDER, q_min, q_max)
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = _clamp(awi.get("current_step", t_min), t_min, t_max)
    return [quantity, time, _best_price(awi, nmi)]


def _counter(awi, nmi, current):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    quantity = _clamp(current[QUANTITY] * (1 + _COUNTER_OVERORDER), q_min, q_max)
    price = _clamp((current[UNIT_PRICE] + _best_price(awi, nmi)) / 2.0, up_min, up_max)
    time = _clamp(awi.get("current_step", t_min), t_min, t_max)
    return [quantity, time, price]


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        state = observation.get("state") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        if event == "propose":
            offer = _first_offer(awi, nmi)
            return {"offer": offer} if offer else {}

        if event == "respond":
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}
            # quantity-matching acceptance: take offers that still fit the need
            if 0 < current[QUANTITY] <= needs:
                return {"response": "accept"}
            counter = _counter(awi, nmi, current)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
