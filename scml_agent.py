"""Port of SCML2023 OneShot team_123 (AgentNeko23) to the CodeClash `decide()` contract.

Source: scml_agents/scml2023/oneshot/team_123/neko23.py (class ``AgentNeko23``, a
``OneShotSyncAgent`` via team_123/base_oneshot.py ``BaseAgent``).

Strategy (from ``get_proposals`` / ``get_acceptable`` / ``_counter_all``):
  * A "bullish" price (best for me: seller->max, buyer->min) when the market is
    *advantageous*, else a "bearish" price (seller->min, buyer->max).
  * Advantageous = my exogenous supply is scarce vs demand. Upstream computes it from
    ``exogenous_contract_summary`` (whole-market exo input vs output). That market
    summary is NOT exposed to ``decide`` and cannot be reconstructed from a single
    agent's own exogenous quantities, so this is DROPPED and we default to the
    advantageous/bullish stance (hold my best price) -- the competitive default.
  * Proposals distribute the needed quantity across all partners (weighted by a learned
    per-partner agreement rate). ``decide`` sees one negotiator, so we approximate the
    share as ceil(need / n_partners) using awi.my_consumers/my_suppliers, clamped to the
    QUANTITY issue.
  * Acceptance: END if need met. When advantageous, accept only offers at my *best*
    price (seller: price>=max, buyer: price<=min) whose quantity fits my need. When not
    advantageous, accept any fitting offer whose quantity is >= 0.7*need (the
    QUANTITY_THRESHOLD; the ``has_conclusion`` relaxation is dropped -- no success
    callback), rejecting/countering otherwise.

Dropped: the exact powerset subset-selection across simultaneous offers (sync-only), the
learned per-partner ``own_opinion_rate`` weighting (needs success/failure callbacks),
the last-round "ultimatum" utility maximisation, and ``has_conclusion``. "Need" uses
needed_sales/needed_supplies.

Returns {} on missing inputs so the trusted greedy fallback takes over. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_QUANTITY_THRESHOLD = 0.7


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _is_advantageous(awi, selling):
    """Upstream reads whole-market exogenous_contract_summary (not observable here);
    default to the advantageous/bullish stance (hold best price)."""
    return True


def _price(awi, nmi, selling, advantageous):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    if advantageous:  # bullish: best price for me
        return up_max if selling else up_min
    return up_min if selling else up_max  # bearish: concede to opponent's side


def _n_partners(awi, selling):
    partners = awi.get("my_consumers") if selling else awi.get("my_suppliers")
    try:
        return max(1, len(partners))
    except Exception:
        return 1


def _proposal(awi, nmi):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    selling = _is_selling(awi, nmi)
    n = _n_partners(awi, selling)
    share = -(-int(needs) // n)  # ceil(need / n_partners)
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(share, min(int(needs), q_max)))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    price = _price(awi, nmi, selling, _is_advantageous(awi, selling))
    return [quantity, time, price]


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        if event == "propose":
            offer = _proposal(awi, nmi)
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
            advantageous = _is_advantageous(awi, selling)
            up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
            q, p = current[QUANTITY], current[UNIT_PRICE]
            accept = False
            if q <= needs:
                if advantageous:
                    accept = (p >= up_max) if selling else (p <= up_min)  # only my best price
                else:
                    accept = q >= needs * _QUANTITY_THRESHOLD
            if accept:
                return {"response": "accept"}
            counter = _proposal(awi, nmi)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
