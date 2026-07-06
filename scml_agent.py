"""Port of SCML2023 OneShot team_134 (MatchingAgent) to the CodeClash `decide()` contract.

Source: scml_agents/scml2023/oneshot/team_134/matching_agent.py (class ``MatchingAgent``,
an ``OneShotAgent`` that behaves synchronously via WAIT-batching).

``MatchingAgent`` gathers all partner offers, then runs a subset-sum
(``best_combination``) to ACCEPT the combination of offers whose total quantity best
matches its remaining need (maximising/minimising total price by level), and distributes
any residual need EQUALLY across the still-open partners, favouring partners ranked by
cash balance. It has two regimes:
  * patient (default): only accept offers at its *best* price (seller: the max unit
    price; buyer: the min), rejecting off-price offers until late in the session
    (step >= 18), then relaxing to accept quantity-fitting combinations; proposes at the
    best price.
  * impatient: accept any combination whose quantity fits the need; proposes at the
    worst (concede) price. Chosen only when the exogenous market is imbalanced.

Per-negotiator approximation (``decide`` sees one offer, not the full batch):
  * ACCEPT branch replaces the cross-partner subset-sum with a single-offer test:
    patient -> accept iff quantity <= need AND (price == my best price OR step >= 18);
    impatient -> accept iff quantity <= need.
  * PROPOSE distributes the need equally: quantity ~ round(need / n_partners) using
    awi.my_consumers/my_suppliers (the balance-ranked preference bonus is dropped),
    price = best price if patient else worst price.

Dropped: the subset-sum ``best_combination`` matching, the WAIT/queue batching, the
per-partner cash-balance preference ranking, and the exogenous-market imbalance test that
selects patient vs impatient -- that test needs the whole-market
``exogenous_contract_summary`` which is NOT exposed to decide, so we default to PATIENT.
"Need" uses needed_sales/needed_supplies; is-seller uses awi.is_first_level.

Returns {} on missing inputs so the trusted greedy fallback takes over. Never raises.
"""

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2
_PATIENT_RELAX_STEP = 18   # upstream: patient regime relaxes off-price rejection at step 18


def _issue_bounds(issues, idx):
    issue = issues[idx]
    return int(issue["min"]), int(issue["max"])


def _is_selling(awi, nmi):
    product = nmi.get("annotation", {}).get("product")
    if product is not None and awi.get("my_output_product") is not None:
        return product == awi.get("my_output_product")
    return bool(awi.get("is_first_level"))  # level 0 == seller


def _my_needs(awi, nmi):
    return awi.get("needed_sales", 0) if _is_selling(awi, nmi) else awi.get("needed_supplies", 0)


def _best_price(nmi, selling):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    return up_max if selling else up_min


def _worst_price(nmi, selling):
    up_min, up_max = _issue_bounds(nmi["issues"], UNIT_PRICE)
    return up_min if selling else up_max


def _n_partners(awi, selling):
    partners = awi.get("my_consumers") if selling else awi.get("my_suppliers")
    try:
        return max(1, len(partners))
    except Exception:
        return 1


def _proposal(awi, nmi, patient):
    needs = _my_needs(awi, nmi)
    if not needs or needs <= 0:
        return None
    selling = _is_selling(awi, nmi)
    n = _n_partners(awi, selling)
    share = max(1, int(round(int(needs) / n)))
    q_min, q_max = _issue_bounds(nmi["issues"], QUANTITY)
    quantity = max(q_min, min(share, min(int(needs), q_max)))
    t_min, t_max = _issue_bounds(nmi["issues"], TIME)
    time = max(t_min, min(int(awi.get("current_step", t_min)), t_max))
    price = _best_price(nmi, selling) if patient else _worst_price(nmi, selling)
    return [quantity, time, price]


def decide(observation):
    try:
        event = observation.get("event")
        awi = observation.get("awi") or {}
        nmi = observation.get("nmi") or {}
        issues = nmi.get("issues") or []
        if len(issues) < 3:
            return {}
        patient = True  # market-imbalance test not observable -> default patient

        if event == "propose":
            offer = _proposal(awi, nmi, patient)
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
            q, p = current[QUANTITY], current[UNIT_PRICE]
            step = int(state.get("step", 0) or 0)
            fits = q <= needs
            if patient:
                accept = fits and (p == _best_price(nmi, selling) or step >= _PATIENT_RELAX_STEP)
            else:
                accept = fits
            if accept:
                return {"response": "accept"}
            counter = _proposal(awi, nmi, patient)
            return {"response": "reject", "offer": counter} if counter else {"response": "reject"}

        return {}
    except Exception:
        return {}
