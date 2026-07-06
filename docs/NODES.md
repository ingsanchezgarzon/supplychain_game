# Node Roles — The Supply Chain of Life

The game (`supply_chain_of_life.html`) is a grid network of **nodes**. Every node
belongs to exactly one of **five roles (tiers)**. Goods flow **left → right**
(Supplier to Customer); money flows **right → left** (payment back upstream).

Tiers are defined in code as:

```js
const TIERS     = ['Supplier','Factory','Warehouse','Retailer','Market'];
const TIER_TINT = ['#3b82f6','#a855f7','#eab308','#22c55e','#f472b6'];
```

The canvas is divided into **five vertical bands by role** (each 20% wide on
non-spatial levels), tinted with that role's color. The bottom metrics bar mirrors
this exactly — see [DASHBOARD.md](DASHBOARD.md).

## The five roles

| # | Role | Color | Emoji | What it does |
|---|------|-------|-------|--------------|
| 0 | **Supplier** | Blue `#3b82f6` | 🏭 | Sources raw goods from outside the chain (pays `cost`, waits `lead` ticks for the pipeline to arrive). Some levels offer several suppliers with different cost/lead-time/reliability profiles. |
| 1 | **Factory** | Purple `#a855f7` | ⚙️ | Buys from suppliers, produces/holds stock, sells to warehouses. On capacity levels a factory has a `factoryCap` max throughput per tick; excess orders queue as **backlog**. |
| 2 | **Warehouse** | Yellow `#eab308` | 📦 | Buys from factories, holds inventory, sells to retailers. The main buffering/allocation tier in multi-echelon levels. |
| 3 | **Retailer** | Green `#22c55e` | 🏪 | Buys from warehouses and sells to the Market. On pricing levels (L7+) each retailer sets a `price` multiplier that flexes customer demand. |
| 4 | **Market** | Pink `#f472b6` | 🛒 | The end customer. Generates **demand** each tick (fixed, random, or price-elastic). Not a company: has no cash/inventory — only `demand`, `served`, `unmet`. |

## Per-node state (each living node tracks)

- **cash** — working capital. Selling adds it; buying, holding inventory, and fixed
  costs subtract it. **A node dies when cash ≤ 0.**
- **inv** — on-hand inventory (0…`CAPACITY` = 60). Over `CAPACITY` incurs heavy
  holding costs (overstock); below `forecast × 0.5` risks stockouts.
- **forecast** — the node's smoothed demand estimate, used to size replenishment orders.
- **pipeline** — goods ordered but still in transit (arrive after the lead time).
- **backlog** — unfilled orders carried to the next tick (capacity-constrained levels).
- **price** — retailer price multiplier (dynamic-pricing levels).

## Health & color coding

A node's fill color on the canvas reflects health (`healthColor`):

- 🟢 **Green** — healthy.
- 🟡 **Yellow** — caution: overstocked (`inv > CAPACITY`) or thin (`inv < forecast × 0.5`).
- 🔴 **Red** — near bankruptcy (`cash < 15% of MAX_CASH`).
- **Pink** — Market node (opacity scales with demand; red outline when demand is unmet).

## Birth & death

- **Death:** cash hits 0 (or a Black Swan event on disruption levels). The node goes
  dark on the canvas **and its card is removed from the bottom metrics bar**.
- **Birth (L3+):** a node that holds max cash for 5 straight ticks reinvests, spawning
  a new node of the **same role** in an adjacent empty cell. Its card appears in the
  **same role column** in the metrics bar.

Players can also click an empty cell (non-orchestration levels) to build a new node,
or click a dead node to rebuild it.
