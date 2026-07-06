"""Port of SCML2023 team_144's CCAgent to the CodeClash `decide()` contract.

Source: scml_agents/scml2023/oneshot/team_144/cc_agent.py (class ``CCAgent`` built on
the greedy ``SimpleAgent``).

``CCAgent`` is a *cooperative* greedy negotiator. It always offers its BEST price
(the max unit price when selling, the min when buying) with NO time concession, but it
sizes the quantity to cooperate with the opponent: it proposes ``min(last quantity the
opponent offered, quantity I still need)`` (the opponent quantity defaults to +inf until
one is seen). When responding it records the opponent's latest quantity and accepts any
offer whose quantity is ``<= needs + 1`` (a one-unit tolerance), otherwise rejects; if it
needs nothing more it ends the negotiation.

Faithful port:
  * ``q_need`` (exogenous quantity minus secured) -> exposed ``needed_sales`` /
    ``needed_supplies``.
  * ``q_opp_offer`` (last quantity each opponent proposed) kept in a MODULE-LEVEL dict
    keyed by (player, world-step, opponent-id). Upstream reset it each day in
    ``before_step``; keying on the world step gives the same per-day scoping without a
    callback. No cross-call refinement is otherwise dropped.
  * fixed best-price offering (no concession) exactly as upstream.

Never raises; returns {} to defer to the trusted greedy fallback when inputs are missing.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2

# module-level per-day memory: (player, world_step, opponent_id) -> last opp quantity
_LAST_OPP_Q = {}


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    return product == awi.get("my_output_product")


def _opponent_id(awi, nmi):
    ann = nmi.get("annotation", {})
    return ann.get("buyer") if _is_selling(awi, nmi) else ann.get("seller")


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _clamp(v, lo, hi):
    return max(lo, min(int(v), hi))


def _key(observation, awi, nmi):
    return (observation.get("player"), awi.get("current_step"), _opponent_id(awi, nmi))


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        state = observation.get("state") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}

        selling = _is_selling(awi, nmi)
        q_need = _my_needs(awi, nmi)
        q_min, q_max = _issue_bounds(issues, QUANTITY)
        up_min, up_max = _issue_bounds(issues, UNIT_PRICE)

        if event == "propose":
            if not q_need or q_need <= 0:
                return {}
            last_opp = _LAST_OPP_Q.get(_key(observation, awi, nmi))
            target_q = q_need if last_opp is None else min(last_opp, q_need)
            quantity = _clamp(target_q, q_min, q_max)
            t_min, t_max = _issue_bounds(issues, TIME)
            time = _clamp(awi.get("current_step", t_min), t_min, t_max)
            price = up_max if selling else up_min
            return {"offer": [quantity, time, price]}

        if event == "respond":
            current = observation.get("current_offer") or state.get("current_offer")
            if not current or len(current) < 3:
                return {}
            # record the opponent's latest quantity (used by our next proposal)
            _LAST_OPP_Q[_key(observation, awi, nmi)] = current[QUANTITY]

            if not q_need or q_need <= 0:
                return {"response": "end"}
            if current[QUANTITY] <= q_need + 1:
                return {"response": "accept"}
            return {"response": "reject"}

        return {}
    except Exception:
        return {}
