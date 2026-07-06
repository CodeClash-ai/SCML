"""Port of SCML2023 OneShot team_102 (RLIndAgent) to the CodeClash `decide()` contract.

Source: scml_agents/scml2023/oneshot/team_102/sources/agent.py (class ``RLIndAgent``,
an ``OneShotAgent`` subclass built on the tutorial ``SimpleAgent``). The submitted
MAIN_AGENT is ``RLIndAgent`` and the sibling ``sources/agents/miyazima.py``
(PPOTrainAgent/PPOTestAgent) is likewise learned.

*** RL-WEIGHT-DEPENDENT AGENT -- NOT FAITHFULLY REPRODUCIBLE ***
Every accept/counter decision in RLIndAgent is produced by ``self.ppo.select_action``
on a trained PPO network (``OneshotPPO`` loaded from ``Ind_PPO_..._BEST.pth``) via
per-negotiator MultiDiscrete action/observe managers under torch. Without the trained
weights and torch/negmas there is no way to reproduce the learned policy, and there is
no rule-based fallback path inside the RL agent.

What IS ported here is the ONLY non-learned scaffolding present: the greedy
``SimpleAgent`` base that RLIndAgent inherits and that gates its RL actions --
  * propose: quantity sized to remaining need, extreme price (max for a seller, min for
    a buyer), no time concession (SimpleAgent proposes its best price every round);
  * respond: END if nothing left to trade, ACCEPT iff offered quantity <= my need
    (the ``offer[QUANTITY] <= my_needs * needs_coef`` gate, needs_coef=1.0), else REJECT.
The learned price/accept policy is dropped. Treat this port as a greedy stand-in, not a
reproduction of the submitted agent.

Returns {} on missing inputs so the trusted greedy fallback takes over. Never raises.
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


def _best_offer(awi, nmi):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(int(needs), q_max))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    price = up_max if _is_selling(awi, nmi) else up_min   # SimpleAgent: extreme (best) price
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
            if current[QUANTITY] <= needs:
                return {"response": "accept"}
            counter = _best_offer(awi, nmi)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
