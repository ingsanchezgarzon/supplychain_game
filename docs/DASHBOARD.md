# Dashboard & Bottom Metrics Bar

The UI has three live surfaces: the **canvas grid** (center), the **right side panel**
(`#side` — simulation controls, AI toolbox, network KPIs, sparklines), and the
**bottom metrics bar** (`#metricsBar` — per-node live metrics).

## Bottom metrics bar — column layout rule

The bottom bar is a **5-column grid, one column per role**, in the same left-to-right
order as the canvas tier bands:

```
Supplier | Factory | Warehouse | Retailer | Market
 (blue)   (purple)   (yellow)    (green)    (pink)
```

Design rules (enforced in `updateBanner()` + the `#metricsBar` / `.tierGrid` CSS):

1. **Alignment.** The grid uses `grid-template-columns: repeat(5, 1fr)` and spans the
   full canvas width, so each column's center lines up with its role's canvas band
   (each band is 20% wide on non-spatial levels). A node's info card sits **under the
   node it describes**.
2. **Grouping.** Every node of a role stacks vertically inside that role's column, so
   all Suppliers are together, all Factories together, etc. Adding a node (birth or
   manual placement) inserts a new card into the **same** column.
3. **Death removes the card.** When a node dies (`alive === false`), it is skipped
   entirely — its card disappears from the column. (Per-role numbering, e.g.
   "Retailer 2", stays stable across deaths so surviving nodes keep their labels.)
4. **Large networks.** When `cells.length > 30` (mega/spatial levels), each column
   collapses to a single **per-tier aggregate card** (`Warehouses 6/8 alive`, summed
   cash/inv/forecast/pipeline) so the bar stays readable.

Each card shows, per role:

- **Supplier / Factory / Warehouse / Retailer:** 💰 cash · 📦 inv (`/CAPACITY`, `⏳backlog`) · 🔮 forecast/t · 🚚 pipeline.
  - cash turns red (`warn`) below 15% of `MAX_CASH`.
  - inv turns yellow (`caution`) when overstocked, red when thin.
- **Market:** 🛒 demand/t · ✅ served · ❌ unmet (red when > 0).

## If you change the metrics bar

- Keep the 5-column, role-aligned structure — it is the whole point of the layout.
- The column index maps directly to the tier index (`0=Supplier … 4=Market`); keep it
  in sync with `TIERS` / `TIER_TINT` in the script.
- `updateBanner()` is called every animation frame from `draw()`, so keep it cheap.

## Right side panel (`#side`)

- **Simulation** — Step / Auto-play / speed / Explain / Flow-arrows toggle.
- **AI Toolbox** — per-level AI subsystems (forecast, IMARL, GNN, DRL scheduler,
  digital twin, pricing, finance, logistics, orchestration).
- **Network KPIs** — tick, total working capital, living cells, fill rate, bullwhip
  ratio, deaths.
- **Sparklines** — demand vs upstream orders, and total working capital over time.
