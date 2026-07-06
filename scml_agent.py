"""Port of SCML2024 OneShot (unofficial) team_174 `AgentOZ` to the CodeClash `decide()` contract.

Source: scml_agents/scml2024/oneshot/_unofficial/team_174/agentoz.py (class ``AgentOZ``,
an ``OneShotAgent`` subclass). One negotiation at a time, so it maps directly onto
``decide``:

  * ``propose``: for the first ``average_negotiation_round_count`` (=10) rounds it makes
    a "best" offer (price favouring me); afterwards it switches to an "alternative" offer
    that flips the price direction (conceding to the opponent's side) -- a two-phase,
    round-triggered concession. Quantity is always sized to remaining need.
  * ``respond``: END if nothing left to trade; ACCEPT if the offered quantity is <= my
    need (exact fit or under-fill both accepted); REJECT if it exceeds my need.

Faithful port. Substitutions vs upstream:
  * remaining need uses the exposed ``needed_sales``/``needed_supplies`` (upstream used
    ``exogenous_input+output - secured`` tracked via ``on_negotiation_success``, which we
    do not receive) -- a cleaner equivalent signal.
  * the price uses the upstream time-concession formula verbatim
    (``max_negotiation_rounds`` = 100000, so the per-round concession is effectively
    negligible and price stays at the best-for-me bound -- reproduced exactly).
  * round index uses ``state["step"]`` (the negotiation-round counter, as upstream).

Returns {} on missing inputs so the trusted greedy fallback takes over. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_AVG_ROUNDS = 10            # upstream average_negotiation_round_count
_MAX_ROUNDS = 100000.0      # upstream max_negotiation_rounds


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _price_seller(nmi, step):
    """Upstream _find_good_price_according_to_time_for_seller: start high, drift down."""
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    return int(round(mx - (step * ((mx - mn) / _MAX_ROUNDS))))


def _price_buyer(nmi, step):
    """Upstream _find_good_price_according_to_time_for_buyer: start low, drift up."""
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    return int(round(mn + (step * ((mx - mn) / _MAX_ROUNDS))))


def _clamp_qty(needs, nmi):
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    return max(q_min, min(int(needs), q_max))


def _clamp_time(awi, nmi):
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    return max(t_min, min(int(awi.get("current_step", t_min)), t_max))


def _offer(awi, nmi, state, alternative):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    step = int(state.get("step", 0) or 0)
    selling = _is_selling(awi, nmi)
    # best offer keeps price on my side; alternative offer flips the direction (concede)
    if selling != alternative:
        price = _price_seller(nmi, step)
    else:
        price = _price_buyer(nmi, step)
    return [_clamp_qty(needs, nmi), _clamp_time(awi, nmi), price]


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        if event == "propose":
            state = observation.get("state") or {}
            step = int(state.get("step", 0) or 0)
            offer = _offer(awi, nmi, state, alternative=(step >= _AVG_ROUNDS))
            return {"offer": offer} if offer else {}

        if event == "respond":
            state = observation.get("state") or {}
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}
            if current[QUANTITY] <= needs:
                return {"response": "accept"}
            return {"response": "reject"}

        return {}
    except Exception:
        return {}
