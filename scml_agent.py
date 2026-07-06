"""Port of SCML2024 OneShot coyoteteam `Group2` to the CodeClash `decide()` contract.

Source: scml_agents/scml2024/oneshot/coyoteteam/group2.py (class ``Group2``,
extending ``SyncRandomStdAgent``). The upstream agent randomly distributes its
needs over partners and prices with a time-based power-law concession using
separate "today" and "future" exponents, then ``Group2`` overrides the
price/acceptance helpers with a fixed multiplier (default 1) and odd scaling
factors (``sell_price * mult * 0.1``, ``buy_price / mult * 1.2``,
``good2sell >= sell_price * mult * 0.1``, ``good2buy <= buy_price / mult * 2``),
plus a "fear/stubbornness" dynamic-multiplier tuned from partner cash reports.

Faithful stdlib port:
  * per-negotiator direction via ``is_selling`` (product == my_output_product);
  * today concession using ``today_concession_exp = 2.0`` over
    ``state["relative_time"]``;
  * the ``buy_price`` / ``sell_price`` concession curves and the ``Group2``
    lenient ``good2buy`` / ``good2sell`` acceptance (very permissive, its
    hallmark) with the odd 0.1 / 2.0 / 1.2 scaling, multiplier fixed at 1;
  * proposal quantity sized to remaining need (clamped to the issue range) at the
    best self-price (first_proposals path); rejected offers get a ``good_price``
    counter, clamped valid.

Dropped (not reproducible stdlib-only / no callbacks): the random distribution
over multiple partners and multi-step future-needs estimation (``distribute`` /
``estimate_future_needs`` / ``distribute_future_offers``), the cash-report driven
"fear/stubbornness" dynamic multiplier (needs ``AWI.reports_of_agent``), and the
future concession exponent / ``future_min_price`` (single-step per-negotiator view).

FLAG: the ``Group2`` overrides make acceptance near-unconditional and its
counters concede fully; that (arguably degenerate) behavior is preserved
faithfully. Returns {} on missing inputs. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_TODAY_EXP = 2.0        # today_concession_exp
_MULTIPLIER = 1.0       # dynamic fear/stubbornness multiplier dropped -> fixed 1
_EPS = 0.0001


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _rt(state):
    rt = state.get("relative_time")
    return 0.0 if rt is None else max(0.0, min(1.0, float(rt)))


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _buy_price(t, mn, mx):
    # buyer concedes upward: mn early -> mx late
    return max(mn, min(mx, int(mn + (mx - mn) * (t ** _TODAY_EXP) + 0.5)))


def _sell_price(t, mn, mx):
    # seller concedes downward: mx early -> mn late
    return max(mn, min(mx, int(0.5 + mx - (mx - mn) * (t ** _TODAY_EXP))))


def _good2buy(p, t, mn, mx):
    # Group2 override: accept if offered price <= buy_price/mult*2 (very lenient)
    return p - _EPS <= _buy_price(t, mn, mx) / _MULTIPLIER * 2


def _good2sell(p, t, mn, mx):
    # Group2 override: accept if offered price >= sell_price*mult*0.1 (very lenient)
    return p + _EPS >= _sell_price(t, mn, mx) * _MULTIPLIER * 0.1


def _best_self_price(awi, nmi):
    # first_proposals uses the best price for us: max when selling, min when buying
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    return mx if _is_selling(awi, nmi) else mn


def _good_counter_price(awi, nmi, state):
    # Group2 good_price override (counter offers), multiplier fixed at 1
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    t = _rt(state)
    if _is_selling(awi, nmi):
        raw = _sell_price(t, mn, mx) * _MULTIPLIER * 0.1
    else:
        raw = _buy_price(t, mn, mx) / _MULTIPLIER * 1.2
    return max(mn, min(mx, int(round(raw))))


def _offer(awi, nmi, price):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(needs), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, int(price)]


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
            offer = _offer(awi, nmi, _best_self_price(awi, nmi))
            return {"offer": offer} if offer else {}

        if event == "respond":
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}

            mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
            t = _rt(state)
            price = current[UNIT_PRICE]
            selling = _is_selling(awi, nmi)
            # accept only offers whose quantity is still needed (0 < q <= needs)
            fits = 0 < current[QUANTITY] <= needs
            good = _good2sell(price, t, mn, mx) if selling else _good2buy(price, t, mn, mx)
            if fits and good:
                return {"response": "accept"}
            counter = _offer(awi, nmi, _good_counter_price(awi, nmi, state))
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
