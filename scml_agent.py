"""Port of SCML2024 OneShot team_144 `CPDistAgent` to the CodeClash `decide()` contract.

Source: scml_agents/scml2024/oneshot/team_144/cpdist_agent.py (class
``CPDistAgent``, a ``SyncRandomOneShotAgent`` with ``equal=False``). It overrides
``propose`` to (a) cap its offered quantity at ``min(q_opp_offer[opponent], q)``
and (b) always price at the best self-price (max when selling, min when buying);
its ``counter_all`` is the stock random-distribution logic: search the powerset of
incoming offers for the subset whose total quantity is nearest the need, accept it
when the mismatch is within a time-decaying threshold ``_allowed_mismatch`` (tight
late, loose early), otherwise randomly distribute the remaining need over partners
and counter at the best self-price.

Faithful per-negotiator stdlib port:
  * direction via ``is_selling`` (product == my_output_product);
  * quantity sized to remaining need, clamped to the QUANTITY issue;
  * price ALWAYS at the best self-price (its hallmark: no time concession -- it
    holds max-sell / min-buy on both proposals and counters);
  * accept offers whose quantity still fits the need (0 < q <= needs), else reject
    and counter at the best self-price.

Dropped / notes:
  * ``q_opp_offer`` is a no-op upstream (declared ``defaultdict(inf)`` in
    ``before_step`` but never written), so ``min(inf, q) == q`` -- capping omitted;
  * the powerset best-subset search and the time-decaying ``_allowed_mismatch``
    acceptance threshold are simplified to a per-partner quantity-fit test (no
    access to the full offer set per-negotiator).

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


def _best_price(awi, nmi):
    mn, mx = _issue_bounds(nmi["issues"], UNIT_PRICE)
    return mx if _is_selling(awi, nmi) else mn


def _best_offer(awi, nmi):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(needs), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    return [quantity, time, _best_price(awi, nmi)]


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
            offer = _best_offer(awi, nmi)
            return {"offer": offer} if offer else {}

        if event == "respond":
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            needs = _my_needs(awi, nmi)
            if not needs or needs <= 0:
                return {"response": "end"}
            if 0 < current[QUANTITY] <= needs:
                return {"response": "accept"}
            counter = _best_offer(awi, nmi)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
