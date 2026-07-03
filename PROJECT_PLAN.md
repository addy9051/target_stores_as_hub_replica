# Master's Project Plan

## Omnichannel Order Fulfillment: A Comparative Study of Order-Sourcing Policies in a Stores-as-Hubs Retail Network

**Author:** Ankit
**Version:** 1.0 (2026-07-02)
**Status:** Proposal draft for supervisor review

---

## 1. Problem Statement

### 1.1 Context

Large omnichannel retailers (Target, Walmart, Zara) increasingly fulfill online orders
from physical stores rather than dedicated e-commerce warehouses. Target reports
fulfilling ~95% of digital orders through its stores, using stores as forward-deployed
inventory hubs and aggregating parcels at local **sortation centers** to reduce
last-mile cost. This "stores-as-hubs" model trades cheaper, faster last-mile delivery
against higher in-store picking labor cost, inventory record inaccuracy, and the risk
of **cannibalizing** stock that walk-in customers would otherwise buy.

Every incoming online order therefore poses a real-time decision: **which node
(store, distribution center, or none) should fulfill each line of this order?**
This is the *order-sourcing problem* (also called the online order fulfillment
problem in the operations research literature — see Acimovic & Graves, M&SOM 2015).
Industry solves it with commercial Order Management Systems (Manhattan Associates,
Blue Yonder) whose logic is proprietary. The academic question is: **how much of the
cost benefit comes from the network design itself (stores-as-hubs), and how much
from the sophistication of the sourcing policy?**

### 1.2 Problem Definition (formal)

Given:

- A fulfillment network `N = S ∪ D` of stores `S` and distribution centers `D`,
  each with location, per-SKU inventory `I[n, k, t]`, picking capacity `C[n, t]`
  (units/day), and per-unit pick-labor cost `L[n]`.
- A set of sortation centers `Z`, each serving a subset of stores, offering a reduced
  last-mile rate for parcels injected through them.
- A stochastic stream of online orders `o = (t, customer_location, {(k, q)})`
  arriving over a horizon `T`, alongside stochastic **in-store (walk-in) demand**
  that consumes the same store inventory.
- A cost model: shipping cost (zone/distance + weight based), pick-labor cost,
  a per-package fixed cost (so **split shipments** — one order fulfilled from
  multiple nodes — cost more), and a lost-sale penalty for unfillable demand
  (both online and walk-in).

Decide, for each order at arrival time (online, irrevocable decisions):

- An assignment of each order line to a node with sufficient stock (or rejection),
  respecting capacity.

Objective: minimize expected total cost over the horizon:

```
TotalCost = Shipping + PickLabor + PackageFixed + LostSales(online) + LostSales(walk-in)
```

The tension that makes this non-trivial: the myopically cheapest node for an online
order is often a nearby store, but depleting that store's stock causes future walk-in
lost sales and future expensive fulfillments. Good policies must weigh **immediate
cost vs. inventory displacement**.

### 1.3 Research Questions

- **RQ1 (network effect):** Under what network conditions — store density, share of
  inventory held at stores vs. DCs, demand geographic skew — does ship-from-store
  fulfillment reduce total cost versus DC-only fulfillment, and by how much?
- **RQ2 (policy effect):** How much of the remaining cost gap does optimization-based
  sourcing close over a myopic nearest-node heuristic? Specifically, what is the
  marginal value of (a) batch cost-minimizing assignment, and (b) inventory-aware
  sourcing that protects store stock for expected walk-in demand?
- **RQ3 (aggregation effect):** What is the incremental benefit of sortation-center
  parcel aggregation, and does it change *which* sourcing policy is best?
- **RQ4 (robustness):** How sensitive are these results to demand forecast error,
  inventory record inaccuracy, and store picking-capacity limits?

### 1.4 Hypotheses

- **H1:** Ship-from-store dominates DC-only when average customer–store distance is
  below a threshold that depends on the last-mile rate structure; the crossover point
  is identifiable from the simulation.
- **H2:** The inventory-aware policy outperforms myopic routing most strongly when
  store inventory is scarce relative to combined online + walk-in demand (high
  utilization); under abundant inventory the policies converge.
- **H3:** Sortation aggregation amplifies the value of consolidation-aware policies
  (fewer split shipments) more than it helps the myopic baseline.

### 1.5 Contribution and Scope

**Contribution:** an open, reproducible simulation testbed for omnichannel order
sourcing, plus a controlled empirical comparison of four sourcing policies across a
designed experiment grid, with a hindsight-optimal bound quantifying the remaining
optimality gap. The contribution is the *comparative evidence and testbed*, not a new
algorithm (though the inventory-aware policy is a novel-enough combination for a
master's level).

**Explicitly out of scope (write this in the thesis too):** multi-echelon
replenishment optimization, vehicle routing, returns, pricing, and real retailer
data (Target is motivating context only; no claim of replicating their actual
system).

---

## 2. Literature Anchors (starting reading list)

Read these first; follow their citation trails for the related-work chapter.

1. Acimovic, J., & Graves, S. C. (2015). *Making Better Fulfillment Decisions on the
   Fly in an Online Retail Environment.* M&SOM 17(1). — canonical formulation; the
   "opportunity cost of depleting inventory" idea behind Policy P3.
2. Jasin, S., & Sinha, A. (2015). *An LP-Based Correlated Rounding Scheme for
   Multi-Item E-Commerce Order Fulfillment.* Operations Research. — split-shipment
   minimization.
3. Acimovic, J., & Farias, V. (2019). *The Fulfillment-Optimization Problem.*
   INFORMS TutORials. — survey; use to structure related work.
4. DeValve, L., Wei, Y., Wu, D., & Yuan, R. (2021+). *Understanding the Value of
   Fulfillment Flexibility in an Online Retailing Environment.* M&SOM.
5. Gallino, S., & Moreno, A. (2014). *Integration of Online and Offline Channels in
   Retail.* Management Science. — omnichannel context, BOPIS/cannibalization.
6. Bayram, A., & Cesaret, B. (2020). *Order fulfillment policies for ship-from-store
   implementation in omni-channel retailing.* EJOR. — closest to this project;
   position against it.

---

## 3. Simulation Design

### 3.1 Overall architecture

A **discrete-event / event-stream simulation** in plain Python (no SimPy needed —
events are just a time-sorted order stream; a priority queue suffices). Determinism
via seeded `numpy.random.Generator` everywhere. One simulation run =
`(network instance, demand trace, policy) → metrics row`.

```
+------------------+     +-------------------+     +------------------+
| Network Generator|---->|  Demand Generator |---->|  Simulation Core |
| (stores, DCs,    |     | (online orders +  |     |  (event loop,    |
|  sortation, inv.)|     |  walk-in demand)  |     |   inventory state)|
+------------------+     +-------------------+     +--------+---------+
                                                            |
                                    +-----------------------+----------+
                                    |        Policy interface          |
                                    |  P0 DC-only | P1 Myopic |        |
                                    |  P2 Batch-MILP | P3 Inv-aware    |
                                    |  P4 Hindsight bound (offline)    |
                                    +-----------------------+----------+
                                                            |
                                                   +--------v---------+
                                                   |  Metrics / Cost  |
                                                   |  Accounting      |
                                                   +--------+---------+
                                                            |
                                                   +--------v---------+
                                                   | Experiment Runner|
                                                   | (grid x seeds)   |
                                                   +------------------+
```

Key design rule: **policies see only information available at decision time**
(current inventory, order, cost parameters, and optionally a demand *forecast* —
never the future demand trace). Only P4 sees the future.

### 3.2 Network generator

- **Geography:** a synthetic 200 km × 200 km region. Customers are drawn from a
  mixture of `n_city` 2-D Gaussians (city centers) plus a uniform rural background;
  mixture weight `urban_share` controls demand skew (RQ1 factor).
- **Stores:** `|S| ∈ {20, 50, 100}` placed by sampling from the *customer* density
  (stores follow population), with a minimum-separation rule.
- **DCs:** 2 DCs placed at weighted centroids of the region halves.
- **Sortation centers:** `|Z| ∈ {0, 3}` (off/on — RQ3 factor), placed at k-means
  centroids of store locations; each store maps to its nearest sortation center.
- **SKUs:** 1,000 SKUs with weight `w[k]` (lognormal, 0.1–15 kg) and demand
  popularity following a Zipf distribution (80/20 concentration).
- **Initial inventory:** total system stock sized to `inventory_cover` days of
  expected demand (experiment factor: {tight = 7, ample = 21}); split across
  store/DC tiers by `store_inventory_share ∈ {0.5, 0.8}` (RQ1 factor); allocated to
  individual stores proportional to local expected demand with multiplicative
  lognormal noise (imbalance). **No replenishment during the horizon** (deliberate:
  isolates sourcing effects; state this as a scope decision and relax in future work).
- Distances: Euclidean × 1.3 circuity factor (document this approximation).

### 3.3 Demand generator

- **Horizon:** 28 simulated days.
- **Online orders:** non-homogeneous Poisson arrivals (day-of-week + intraday
  profile), customer location from the geographic mixture, basket of 1–5 lines
  (truncated geometric), SKUs by Zipf popularity, line quantity 1–3.
  Target volume: ~2,000 orders/day at the 50-store scale.
- **Walk-in demand:** per store per day, Poisson with rate proportional to local
  population density, consuming the same inventory. Walk-in sales are realized at
  end of each day (simplification; document it). Unmet walk-in demand = lost sale.
- **Forecast provided to policies:** the true expected walk-in rate perturbed by
  multiplicative noise with error level `forecast_error ∈ {0%, 25%, 50%}` (RQ4
  factor). This *replaces* fitting Prophet — forecasting quality becomes a controlled
  input, not a modeling task. (Cut Prophet from scope.)
- **Inventory record inaccuracy (RQ4):** with probability `p_err ∈ {0, 0.05}` a
  store's on-hand record for a SKU overstates truth by 1–2 units; a fulfillment
  attempt against phantom stock fails and is re-routed at extra cost.

### 3.4 Cost model (single source of truth: `costs.py`, parameters in `config.yaml`)

| Component | Model | Default |
|---|---|---|
| Shipping (parcel) | `base + rate_per_km * dist + rate_per_kg * weight`, per package | base $4.50; $0.015/km; $0.35/kg |
| Sortation discount | packages injected via sortation center: higher fixed part (injection fee + aggregated carrier base) but reduced per-km rate priced from the sortation center → cheaper only beyond a break-even distance (~30 km at defaults) | fee $0.90/pkg; base $3.90; $0.005/km |
| Pick labor | per unit picked; **stores 2–3× DC cost** | store $1.25/unit, DC $0.45/unit |
| Package fixed | per physical package (drives split-shipment penalty) | $1.80/pkg |
| Lost sale (online) | per unit rejected | 1.5 × item margin (margin ~ $8 avg) |
| Lost sale (walk-in) | per unit of unmet store demand | 1.0 × item margin |

Calibrate defaults against public figures (carrier rate cards, retail labor studies);
cite sources in the thesis; run sensitivity on the store-labor and last-mile rates
(they drive H1's crossover).

### 3.5 Sourcing policies (the heart of the project)

All policies implement one interface:

```python
class SourcingPolicy(Protocol):
    def assign(self, order: Order, state: NetworkState,
               forecast: Forecast) -> Assignment:
        """Map each order line to a node (or REJECT). Called at order arrival.
        Must not read future demand."""
```

- **P0 — DC-only (control):** every line from the nearest DC with stock.
  Establishes the "no stores-as-hubs" counterfactual for RQ1.
- **P1 — Myopic nearest-node (baseline):** each line independently to the nearest
  in-stock node, stores preferred within a radius. This is the original POC's
  if-else logic, now serving its proper role as baseline.
- **P2 — Batch cost-minimizing MILP:** buffer orders for 30 simulated minutes,
  then solve an assignment MILP (PuLP/CBC or OR-Tools): minimize shipping +
  labor + package-fixed cost, with binary "node n used for order o" variables so
  consolidation (fewer packages) is rewarded; inventory and capacity constraints.
  Keep batches solvable: ≤ ~200 orders × ≤ 30 candidate nodes per order
  (prune to nearest 10 stores + 2 DCs).
- **P3 — Inventory-aware MILP (the interesting one):** P2 plus an opportunity-cost
  term: picking unit of SKU k at store n incurs a penalty
  `π[n,k] = walkin_lost_margin × P(remaining walk-in demand ≥ current stock)`
  computed from the (noisy) forecast — i.e., protect units likely to be sold
  in-store. This is the Acimovic-Graves idea in simple form.
- **P4 — Hindsight-optimal bound (offline, not a policy):** after the trace is
  known, solve the full-horizon assignment LP/MILP (or a relaxation) to get a lower
  bound on cost. Report each policy's **optimality gap**. If full-horizon MILP is
  too big, use day-by-day hindsight with actual demand, and clearly label it a
  heuristic bound.

### 3.6 Experimental design

Factors (full factorial where feasible, else fractional):

| Factor | Levels | RQ |
|---|---|---|
| Policy | P0, P1, P2, P3 | RQ2 |
| Store count | 20 / 50 / 100 | RQ1 |
| Store inventory share | 0.5 / 0.8 | RQ1 |
| Inventory cover | tight (7d) / ample (21d) | H2 |
| Sortation | off / on | RQ3 |
| Forecast error | 0 / 25% / 50% (P3 only) | RQ4 |
| Record inaccuracy | 0 / 5% | RQ4 |

- **Replications:** ≥ 10 seeds per cell (raise to 30 for headline comparisons).
  **Common random numbers:** the same seed produces the same network + demand trace
  across policies, so policy comparisons are paired — report paired differences
  with 95% CIs (t-based; check normality, else bootstrap). Generators use one
  independent RNG stream per component (geography, stores, DCs, sortation, SKUs,
  inventory; orders, walk-in, phantom records, forecast), so toggling one factor
  leaves every other component's draws unchanged — factor-level comparisons
  (e.g. sortation on/off) are paired at the same seed too.
- **Warm-up:** discard day 1–2 from metrics.
- Headline grid ≈ 3×2×2×2 network cells × 4 policies × 10 seeds ≈ 960 runs;
  budget ~1–2 min/run for MILP policies → run overnight; cache network/demand
  traces to disk (Parquet) so policies re-run without regeneration.

### 3.7 Metrics (per run, written to one tidy Parquet/CSV row)

Primary: **total cost per order** (and its decomposition: shipping / labor /
package / lost-sales). Secondary: split-shipment rate, online fill rate, walk-in
fill rate, average delivery distance, share of units shipped from stores,
store pick-capacity utilization, MILP solve time, optimality gap vs. P4.

### 3.8 Validation of the simulator itself (before any experiments — thesis needs this section)

1. **Unit tests** for cost accounting (hand-computed toy cases), inventory
   conservation (units picked + remaining + lost = initial), and policy legality
   (never ships without stock, respects capacity).
2. **Degenerate-case checks:** zero demand → zero cost; single node → all policies
   identical; infinite inventory + zero labor-cost difference → P1 ≈ P2.
3. **Face validity:** plot cost vs. distance curves, order maps; confirm monotone
   sanity (more stores → shorter average delivery distance).
4. **Little's-law style sanity** on arrival counts vs. configured rates.

---

## 4. Software Architecture & Repository Layout

```
omnifulfill/
  config/
    default.yaml            # all parameters; experiments override via YAML
    experiments/*.yaml
  src/omnifulfill/
    network.py               # network generator (dataclasses: Node, Network)
    demand.py                # order + walk-in generators, forecasts
    costs.py                 # cost model (only place costs are computed)
    state.py                 # NetworkState: inventory, capacity ledgers
    policies/
      base.py                # SourcingPolicy protocol, Assignment types
      p0_dc_only.py  p1_myopic.py  p2_milp.py  p3_inventory_aware.py
      p4_hindsight.py
    simulate.py              # event loop; returns MetricsRow
    experiment.py            # grid runner, seeding, parallelism, Parquet output
    analysis.py              # paired CIs, plots (matplotlib)
  dashboard/app.py           # Streamlit demo (thin; reads Parquet results only)
  tests/                     # pytest: costs, conservation, policy legality, determinism
  notebooks/                 # exploratory analysis for thesis figures
  results/                   # gitignored Parquet outputs
  PROJECT_PLAN.md            # this file
```

Stack: Python 3.12, numpy, pandas, PuLP (CBC) or OR-Tools, pyarrow, matplotlib,
pytest, Streamlit (demo only), ruff. No paid services. Everything runs locally.

**Non-negotiable engineering rules** (these make results defensible):

- Every random draw goes through a seeded `Generator` passed explicitly.
  `pytest` includes a determinism test (same seed → identical metrics).
- Policies cannot mutate state or read the future; the simulator applies
  assignments and owns the ledger.
- One config file → one experiment; results carry the config hash + git commit.

---

## 5. Work Plan (16 weeks, adjust to your calendar)

| Weeks | Milestone | Definition of done |
|---|---|---|
| 1–2 | Literature review + proposal sign-off | Annotated bibliography (≥12 papers); supervisor approves this plan |
| 3–4 | Network + demand generators + cost model | Generators produce plotted, sane instances; cost unit tests pass |
| 5 | Simulation core + P0 + P1 | End-to-end run on 20-store network; conservation tests pass |
| 6–7 | P2 batch MILP | Solves 200-order batches < 30 s; beats P1 on cost in tight-inventory smoke test |
| 8–9 | P3 inventory-aware + P4 hindsight bound | P3 ≥ P2 on walk-in fill rate in smoke tests; gap reporting works |
| 10 | Simulator validation chapter material | All §3.8 checks documented with figures |
| 11–12 | Full experiment grid + analysis | 960-run grid complete; paired-CI tables; H1–H3 verdicts |
| 13 | Sensitivity runs (RQ4) + Streamlit demo | Forecast-error and record-inaccuracy sweeps done; demo reads results |
| 14–16 | Thesis writing + buffer | Draft → supervisor feedback → final |

**Descope order if behind schedule** (decide now, not in week 12): drop record
inaccuracy (RQ4b) → drop 100-store level → drop sortation (RQ3) → shrink seeds to
10 everywhere. Never drop: P1 vs P3 comparison, paired CIs, simulator validation.

---

## 6. Building with AI-Assisted Coding Tools

This plan is written to be the **spec you paste into the tool**. Practices that keep
AI-generated code thesis-grade:

1. **One module per session/prompt**, in dependency order: `costs.py` → `network.py`
   → `demand.py` → `state.py` → `simulate.py` → policies → `experiment.py`.
   Give the tool this file plus the interface(s) it must implement.
2. **Tests are the contract.** For each module, have the AI write pytest tests from
   §3.8 *first*, review the tests yourself (this is where you exercise judgment —
   examiners ask), then let it implement until green.
3. **You own the math.** Derive P3's opportunity-cost formula and the MILP
   formulation on paper before prompting; put the formulation in the thesis
   appendix. AI writes the PuLP code *from your formulation*, not the reverse.
4. **Guard against silent spec drift:** after each module, diff the AI's parameter
   choices against `default.yaml`; AI tools love inventing magic numbers.
5. **Keep a build log** (`docs/buildlog.md`): date, what was generated, what you
   changed and why. Doubles as material for the methodology chapter and covers you
   on academic-integrity questions about AI use — also **check your university's
   AI-assistance disclosure policy in week 1** and follow it.
6. Commit after every green test run; tag the commit used for each experiment batch.

---

## 7. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| MILP batches too slow at 100 stores | Medium | Candidate-node pruning (§3.5); fall back to LP relaxation + greedy rounding (Jasin-Sinha style — a finding in itself) |
| Results show "no policy difference" | Low-Med | That's a valid finding *if* the experiment had power: tight-inventory cells exist precisely to create the regime where H2 predicts separation |
| Synthetic-data credibility challenge | High (in viva) | §3.8 validation + sensitivity analysis + explicit scope statement; never claim to model Target's actuals |
| Scope creep (forecasting, replenishment, RL) | High | Out-of-scope list in §1.5; "future work" chapter is where those live |
| AI-generated code with subtle bugs | Medium | Test-first workflow (§6), conservation invariants, determinism tests |

---

## 8. Thesis Deliverables

1. Thesis document: intro/motivation → related work → problem formulation (§1.2
   formalized) → simulation design & validation → policies (with MILP formulations)
   → experimental results (H1–H3, RQ4) → discussion & limitations → future work
   (replenishment, RL-based sourcing, real data).
2. Open-source repository (this codebase), reproducible via
   `python -m omnifulfill.experiment config/experiments/headline.yaml`.
3. Streamlit demo for the defense: network map, per-policy cost decomposition,
   an "route this order" interactive that shows P1 vs P3 choosing differently.
4. Defense slide deck.
