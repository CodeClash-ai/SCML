"""Port of SCML2024 OneShot teamyuzuru `EpsilonGreedyAgent` to the CodeClash `decide()` contract.

Source: scml_agents/scml2024/oneshot/teamyuzuru/epsilon_greedy_agent.py (class
``EpsilonGreedyAgent``, an ``OneShotSyncAgent``). The upstream agent is an
epsilon-greedy over two proposal-distribution policies and uses a utility/powerset
combination search plus cross-step first-proposal acceptance-ratio learning.

DETERMINISTIC PORT (flagged): the epsilon-greedy exploration is collapsed to the
exploit/greedy arm. Because the "smart" distribution depends on per-partner
acceptance-ratio memory learned via ``on_negotiation_success`` (no callback here) and on
the per-day ``current_step/n_steps`` mixing probability, and because per-call we see one
negotiation rather than the full offer set, this port keeps only the faithful heuristic
core:

  * ``propose``: distribute my need to this partner (single negotiation -> full remaining
    need, clamped to the quantity range). Upstream ``first_proposals`` used a *random*
    unit price via ``_step_and_price``; the deterministic port uses the best-for-me price
    bound instead (flag: pricing was random upstream, made deterministic here).
  * ``respond`` (mirrors ``counter_all``'s two-regime accept logic): END if nothing left;
    early in the negotiation (``relative_time`` <= 0.2, the upstream ``time_threshold``)
    prefer the smallest non-negative shortfall -- ACCEPT only if the offer does not
    overshoot my need (quantity <= need), else REJECT/counter; once past the time
    threshold, upstream accepts/ends everything on the table -- so ACCEPT if quantity <=
    need, else REJECT with a counter.

DROPPED: ufun-based utility scoring, the powerset combination search, first-proposal
acceptance-ratio learning, and the smart/even/needs-multiplier distribution split (all
require multi-partner state and callbacks we do not have).

Returns {} on missing inputs so the trusted greedy fallback takes over. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_TIME_THRESHOLD = 0.2  # upstream counter_all time_threshold


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _best_price(awi, nmi):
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
    return [quantity, time, _best_price(awi, nmi)]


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

            rt = state.get("relative_time")
            rt = 0.0 if rt is None else float(rt)

            # Late (past the time threshold): close the deal on the table, even if it
            # overshoots (upstream accepts the best combo under time pressure).
            if rt > _TIME_THRESHOLD:
                return {"response": "accept"}
            # Early: minimize shortfall -> accept only if the offer does not overshoot.
            if current[QUANTITY] <= needs:
                return {"response": "accept"}
            counter = _best_offer(awi, nmi)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
