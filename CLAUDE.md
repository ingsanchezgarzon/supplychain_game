# Supply Chain Game — Project Brief for Claude

> **Current playable build:** `supply_chain_of_life.html` — a single-file, 10-level
> campaign ("The Supply Chain of Life"). This is the file to edit for gameplay/UI work.
> The role/tier model, node mechanics, and UI layout are documented in:
> - [docs/NODES.md](docs/NODES.md) — the five node roles and their state.
> - [docs/DASHBOARD.md](docs/DASHBOARD.md) — dashboard + bottom metrics-bar layout rules.
>
> **Roles (tiers), left → right:** Supplier (blue) · Factory (purple) · Warehouse (yellow)
> · Retailer (green) · Market (pink). Goods flow right, money flows left.

### UI layout rules (must hold)

- The **bottom metrics bar** (`#metricsBar`, built by `updateBanner()`) is a **5-column
  grid, one column per role**, aligned with the canvas tier bands above. A node's info
  card must sit **under the column of the role it belongs to**.
- **All nodes of a role stack in that role's column** (all Suppliers together, etc.).
  New nodes (birth or manual placement) go into the same column.
- **When a node dies, its card disappears** from the bar. Per-role numbering stays
  stable so surviving cards keep their labels.
- On large networks (`cells.length > 30`) each column collapses to one per-tier
  aggregate card. Keep `updateBanner()` cheap — it runs every frame from `draw()`.
- Keep the column index in sync with `TIERS` / `TIER_TINT` (`0=Supplier … 4=Market`).

## What this project is

A **supply chain simulation game** built on a grid-based canvas (squares), with a **live dashboard**.
It is adapted from a two-team Conway's Game of Life RTS. The architecture is preserved:
- `index.html` — standalone frontend (Canvas + vanilla JS, no build step, no CDN)
- `supplier_agent.py` — Flask server on port **5001** (was green captain)
- `buyer_agent.py` — Flask server on port **5000** (was orange captain)
- `agents.py` — AI brain registry (Q-Learning, SARSA, Expected SARSA, Claude API via `ApiBrain`)
- `rl_common.py` — RL utilities: state discretization, reward, action planning
- `requirements.txt` — flask, flask-cors, numpy

## Your job: adapt these files into a supply chain game

### Grid / Visual concept

Replace the Game of Life cellular automaton with a **supply chain network grid**.
Each cell on the canvas is a **node** — one of:

| Node type | Color | Role |
|-----------|-------|------|
| **Supplier** 🏭 | Blue `#3b82f6` | Produces raw goods |
| **Warehouse** 📦 | Yellow `#eab308` | Stores inventory |
| **Distributor** 🚛 | Purple `#a855f7` | Routes goods |
| **Retailer** 🏪 | Green `#22c55e` | Sells to end customer |
| **Empty** | Dark `#1e1e2e` | No node |
| **Flow** | Animated arrow | Goods moving between nodes |

Each node has an **inventory level** (0–100) shown as fill intensity (brighter = fuller).
Nodes can be **stressed** (red glow) when inventory = 0 (stockout) or >90 (overstock).

### Two competing AI agents

- **Supplier Agent** (`supplier_agent.py`, port 5001): controls the upstream side of the chain
  (suppliers + warehouses). Goal: maximize throughput, minimize overstock.
- **Buyer Agent** (`buyer_agent.py`, port 5000): controls the downstream side
  (distributors + retailers). Goal: meet demand, minimize stockouts.

They interact via the shared grid state serialized as JSON (same `/rl_move` + `/rl_feedback` pattern).

### Game loop (replace `computeNextGeneration`)

Each **tick** (generation):
1. **Demand** spawns randomly at retailer nodes (Poisson-distributed)
2. Each node tries to pull inventory from upstream neighbors
3. Goods flow along edges (animated on canvas)
4. Nodes update inventory levels
5. **Score**: Supplier Agent earns points for fulfilled orders; Buyer Agent earns points for low stockout rate
6. Both agents get called every 50 ticks for a new movement/decision plan

### Live Dashboard (NEW — add to index.html)

Add a **right-side panel** (300px wide) alongside the canvas with:
- **Inventory chart**: sparkline per node type (last 100 ticks)
- **Demand vs Supply** line chart (real-time)
- **Stockout events** counter (red badge)
- **Overstock events** counter (yellow badge)
- **Agent decisions log**: last 5 decisions from each agent
- **Score tracker**: Supplier pts vs Buyer pts
- KPIs: fill rate %, avg delivery delay, waste %

Implement charts as simple SVG sparklines drawn inline — no external library.

### Changes to `agents.py`

- Keep all brain classes unchanged
- Update `SYSTEM_PROMPT` in `ApiBrain` to describe supply chain context:
  "You are an AI managing a supply chain node network. Your goal is to optimize inventory flow,
  minimize stockouts, and reduce overstock. You receive the current grid state and must choose
  which nodes to prioritize replenishing."
- The model used for `ApiBrain` should be `claude-fable-5`

### Changes to `rl_common.py`

Replace game-of-life specific functions with supply chain equivalents:

```python
# State for RL: (inventory_bucket, demand_bucket, neighbor_supply_bucket, stress_level)
def compute_state(node_data):
    inv = inventory_bucket(node_data['inventory'])      # 0=empty,1=low,2=ok,3=full
    dem = demand_bucket(node_data['pending_demand'])    # 0=none,1=low,2=high,3=surge
    sup = supply_bucket(node_data['upstream_stock'])    # 0=dry,1=scarce,2=ok,3=abundant
    return (inv, dem, sup)

# Reward: filling orders = positive, stockout = negative, overstock = small negative
def compute_reward(prev_state, curr_state):
    filled = curr_state['orders_filled'] - prev_state['orders_filled']
    stockouts = curr_state['stockout_events']
    overstock = max(0, curr_state['inventory'] - 90)
    return filled * 2.0 - stockouts * 5.0 - overstock * 0.1
```

Actions for each agent: `['replenish_high', 'replenish_medium', 'hold', 'reroute', 'emergency_order']`

### Changes to `supplier_agent.py` / `buyer_agent.py`

- Same Flask structure and routes (`/rl_move`, `/rl_feedback`, `/set_algorithm`, `/health`)
- Update state parsing to use supply chain fields instead of AOE2 board fields
- Add route `/dashboard_data` → returns JSON with current KPIs for the dashboard

### Constraints (inherited from original project)

- `index.html` must be a **single file** (all CSS and JS inline, no external deps, no build)
- Use Canvas for the grid (not DOM elements)
- Dark mode aesthetic
- Must work by opening `index.html` directly in the browser
- Python agents use `flask` + `flask-cors` + `numpy` only

## Running the project

```bash
# Terminal 1
python supplier_agent.py   # port 5001

# Terminal 2
python buyer_agent.py      # port 5000

# Then open index.html in browser
```

## File checklist

- [ ] `index.html` — supply chain grid canvas + live dashboard panel
- [ ] `supplier_agent.py` — Flask agent for upstream (supplier/warehouse side)
- [ ] `buyer_agent.py` — Flask agent for downstream (distributor/retailer side)
- [ ] `agents.py` — update SYSTEM_PROMPT and default model to `claude-fable-5`
- [ ] `rl_common.py` — replace state/reward with supply chain logic
- [ ] `requirements.txt` — no changes needed
