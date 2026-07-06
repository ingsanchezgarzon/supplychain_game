"""
rl_common.py — Utilidades compartidas por los agentes RL (verde y naranja).

Contiene:
- Definición de acciones (9 movimientos: quieto + 8 direcciones).
- Análisis del tablero (clusters, celdas aisladas, comida) a partir del ASCII.
- Discretización (buckets) para mantener el espacio de estados manejable.
- Función de recompensa dependiente de la ESTRATEGIA.
- Heurística de dirección hacia un objetivo (fallback cuando la Q-table no sabe).

El tablero llega serializado desde el frontend (index.html → serializeBoard()):
  board_state = {
    "generation": int,
    "board": { "width": cols, "height": rows, "grid": "ascii con \\n" },
    "status": {
      "blue_pop", "orange_pop", "blue_score", "orange_score",
      "blue_captain_pos", "orange_captain_pos", "food_blocks",
      "orange_strategy"  # solo para el naranja (elegida por el humano)
    }
  }

Caracteres del grid ASCII:
  '.' vacío | '1' verde | '2' naranja | 'C' capitán verde | 'E' capitán naranja
"""

import random

# 9 acciones: (dr, dc)
ACTIONS = [
    (0, 0),   # stay
    (-1, 0),  # ↑
    (1, 0),   # ↓
    (0, -1),  # ←
    (0, 1),   # →
    (-1, -1), # ↖
    (-1, 1),  # ↗
    (1, -1),  # ↙
    (1, 1),   # ↘
]
ACTION_MAP = {
    (0, 0): "stay", (-1, 0): "↑", (1, 0): "↓", (0, -1): "←", (0, 1): "→",
    (-1, -1): "↖", (-1, 1): "↗", (1, -1): "↙", (1, 1): "↘"
}

# Vocabulario "brújula" (compass) usado por los cerebros LLM (Fase 2). Es más
# robusto y barato en tokens que las flechas unicode: el modelo emite N/S/E/W…
COMPASS_TO_DELTA = {
    "N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1),
    "NE": (-1, 1), "NW": (-1, -1), "SE": (1, 1), "SW": (1, -1),
    ".": (0, 0), "STAY": (0, 0),
}
DELTA_TO_COMPASS = {
    (-1, 0): "N", (1, 0): "S", (0, 1): "E", (0, -1): "W",
    (-1, 1): "NE", (-1, -1): "NW", (1, 1): "SE", (1, -1): "SW",
    (0, 0): ".",
}

# ──────────────────────────────────────────────────────────────────────────────
# FASE 3 — RTS (estilo Age of Empires): unidades y construcción
# ──────────────────────────────────────────────────────────────────────────────
# Caracteres del grid ASCII en modo RTS (serializeBoard los emite así):
#   Verde (Team A): '1'=infantería 'r'=arquero 'h'=caballo 'C'=capitán
#   Naranja(Team B): '2'=infantería 'R'=arquero 'H'=caballo 'E'=capitán
#   'F'=comida/recurso   '.'=vacío
GREEN_CHARS = {"1", "r", "h", "C"}
ORANGE_CHARS = {"2", "R", "H", "E"}

# Acciones de construcción que aprende el capitán (Q-learning sobre construcción).
# Índice 0 = no construir; el resto = tipo de unidad a crear (si hay recursos).
BUILD_ACTIONS = [None, "infantry", "archer", "cavalry"]
BUILD_ACTION_IDX = {a: i for i, a in enumerate(BUILD_ACTIONS)}
UNIT_ORDER = ["infantry", "archer", "cavalry"]


def resource_bucket(r):
    """Discretiza los recursos disponibles del equipo."""
    if r < 20:  return 0
    if r < 50:  return 1
    if r < 120: return 2
    return 3


def _dominant_unit(units):
    """0=ninguna, 1=infantería, 2=arquero, 3=caballo (la más numerosa)."""
    if not units:
        return 0
    counts = [units.get(u, 0) for u in UNIT_ORDER]
    if sum(counts) == 0:
        return 0
    return 1 + max(range(len(UNIT_ORDER)), key=lambda i: counts[i])


def build_state(status, keys):
    """
    Estado discreto para decidir la CONSTRUCCIÓN (independiente del de movimiento).
    `keys` = {my_res, rival_res, my_units, rival_units} con los nombres reales en status.
    Captura: recursos propios, qué unidad domina cada bando y la ventaja numérica.
    """
    my_res = status.get(keys["my_res"], 0)
    my_units = status.get(keys["my_units"], {}) or {}
    rival_units = status.get(keys["rival_units"], {}) or {}
    my_total = sum(my_units.values()) if my_units else 0
    rival_total = sum(rival_units.values()) if rival_units else 0
    return (
        resource_bucket(my_res),
        _dominant_unit(my_units),
        _dominant_unit(rival_units),
        ratio_bucket(my_total, rival_total),
    )

# Estrategias posibles
STRATEGIES = ["defensive", "balanced", "aggressive"]
STRATEGY_IDX = {s: i for i, s in enumerate(STRATEGIES)}


def parse_grid(board_state):
    """Devuelve (matriz 2D de chars, rows, cols)."""
    raw = board_state["board"]["grid"].split("\n")
    grid = [list(row) for row in raw if row != ""]
    rows = board_state["board"]["height"]
    cols = board_state["board"]["width"]
    return grid, rows, cols


def analyze_board(board_state, my_chars, rival_chars):
    """
    Analiza el tablero desde la perspectiva de un equipo.
    my_chars / rival_chars: conjuntos de caracteres (p.ej. {'1','C'} para verde).

    Devuelve un dict con métricas:
      my_pop, rival_pop, isolated, num_clusters, biggest_cluster,
      isolation_ratio, nearest_food (dist desde el capitán o None),
      nearest_rival (dist), nearest_my_cluster (dist).
    """
    grid, rows, cols = parse_grid(board_state)

    def neighbors(r, c):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < rows and 0 <= cc < cols:
                    yield rr, cc

    my_cells = []
    isolated = 0
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] in my_chars:
                my_cells.append((r, c))
                if not any(grid[rr][cc] in my_chars for rr, cc in neighbors(r, c)):
                    isolated += 1

    # Clusters por BFS (conectividad de Moore)
    visited = set()
    clusters = []
    cellset = set(my_cells)
    for cell in my_cells:
        if cell in visited:
            continue
        stack = [cell]
        visited.add(cell)
        size = 0
        while stack:
            r, c = stack.pop()
            size += 1
            for rr, cc in neighbors(r, c):
                if (rr, cc) in cellset and (rr, cc) not in visited:
                    visited.add((rr, cc))
                    stack.append((rr, cc))
        clusters.append(size)

    my_pop = len(my_cells)
    rival_pop = sum(1 for r in range(rows) for c in range(cols) if grid[r][c] in rival_chars)

    return {
        "grid": grid, "rows": rows, "cols": cols,
        "my_pop": my_pop,
        "rival_pop": rival_pop,
        "isolated": isolated,
        "num_clusters": len(clusters),
        "biggest_cluster": max(clusters) if clusters else 0,
        "isolation_ratio": (isolated / my_pop) if my_pop else 0.0,
    }


def pop_bucket(p):
    if p == 0: return 0
    if p < 10: return 1
    if p < 30: return 2
    if p < 60: return 3
    return 4


def ratio_bucket(my, rival):
    """Ventaja poblacional discretizada."""
    if rival == 0:
        return 2
    r = my / rival
    if r < 0.6: return -2
    if r < 0.9: return -1
    if r <= 1.1: return 0
    if r <= 1.5: return 1
    return 2


def score_bucket(diff):
    if diff <= -50: return -2
    if diff < 0:    return -1
    if diff == 0:   return 0
    if diff < 50:   return 1
    return 2


def isolation_bucket(ratio):
    if ratio < 0.15: return 0   # bien agrupado
    if ratio < 0.35: return 1   # algo disperso
    return 2                    # muy fragmentado


def choose_strategy_auto(metrics):
    """
    Selección AUTOMÁTICA de estrategia (usada por el agente verde).
    Decide segun fuerza relativa y fragmentación.
    """
    ratio = ratio_bucket(metrics["my_pop"], metrics["rival_pop"])
    iso = isolation_bucket(metrics["isolation_ratio"])

    # Si vamos perdiendo o estamos muy fragmentados → defensivo (reagrupar/crecer)
    if ratio <= -1 or iso == 2:
        return "defensive"
    # Si dominamos y estamos compactos → agresivo (tomar territorio, destruir)
    if ratio >= 1 and iso == 0:
        return "aggressive"
    return "balanced"


def compute_reward(strategy, old_stats, new_stats):
    """
    Recompensa dependiente de la estrategia.
    old_stats / new_stats: dict con my_pop, rival_pop, my_score, rival_score.
    """
    d_my_pop    = new_stats["my_pop"]    - old_stats["my_pop"]
    d_rival_pop = new_stats["rival_pop"] - old_stats["rival_pop"]
    d_my_score    = new_stats["my_score"]    - old_stats["my_score"]
    d_rival_score = new_stats["rival_score"] - old_stats["rival_score"]

    base = (d_my_score - d_rival_score)

    if strategy == "defensive":
        # Premia crecer y conservar células propias
        reward = d_my_pop * 2.0 + base * 0.5
    elif strategy == "aggressive":
        # Premia reducir al rival (más territorio/destrucción)
        reward = (-d_rival_pop) * 2.0 + base * 0.5
    else:  # balanced
        reward = base

    # Bonus/castigo terminal
    if new_stats["rival_pop"] == 0 and new_stats["my_pop"] > 0:
        reward += 100.0
    if new_stats["my_pop"] == 0:
        reward -= 100.0

    return round(reward, 2)


def heuristic_direction(metrics, captain_pos, strategy, my_chars, rival_chars):
    """
    Fallback cuando la Q-table no tiene información (estado nuevo).
    Devuelve (dr, dc) coherente con la estrategia:
      - defensive: hacia comida o hacia el cluster propio más cercano (reagrupar/crecer)
      - aggressive: hacia la celda rival más cercana (atacar)
      - balanced: hacia comida si existe, si no hacia rival
    """
    if not captain_pos:
        return (0, 0)
    grid, rows, cols = metrics["grid"], metrics["rows"], metrics["cols"]
    cr, cc = captain_pos

    def nearest(targets):
        best, bestd = None, 1e9
        for (tr, tc) in targets:
            d = abs(tr - cr) + abs(tc - cc)
            if 0 < d < bestd:
                bestd = d; best = (tr, tc)
        return best

    foods, rivals, mine = [], [], []
    for r in range(rows):
        for c in range(cols):
            ch = grid[r][c]
            if ch == 'F' or ch == 'f':   # comida (si se serializa en el futuro)
                foods.append((r, c))
            elif ch in rival_chars:
                rivals.append((r, c))
            elif ch in my_chars and (r, c) != (cr, cc):
                mine.append((r, c))

    target = None
    if strategy == "aggressive":
        target = nearest(rivals)
    elif strategy == "defensive":
        target = nearest(foods) or nearest(mine)
    else:  # balanced
        target = nearest(foods) or nearest(rivals)

    if not target:
        return (0, 0)
    tr, tc = target
    dr = 0 if tr == cr else (1 if tr > cr else -1)
    dc = 0 if tc == cc else (1 if tc > cc else -1)
    return (dr, dc)


# ---------------------------------------------------------------------------
# Planificación de movimientos (plan de N pasos para el capitán)
# ---------------------------------------------------------------------------
# El agente RL ya no devuelve UN solo movimiento, sino un PLAN de N movimientos
# (las "tácticas" para las próximas N jugadas del capitán). El frontend ejecuta
# uno de estos movimientos cada cierto número de generaciones, de modo que:
#   - El capitán SIEMPRE se mueve (nunca queda estático → juego no aburrido).
#   - El plan refleja la dirección APRENDIDA (la mejor acción según la Q-table),
#     así que el aprendizaje del agente se ve en el comportamiento del capitán.
#   - Se inyecta exploración (epsilon) para que el capitán siga explorando.

def build_move_plan(qrow, primary_idx, n=10, epsilon=0.25):
    """
    Construye un plan de `n` movimientos (índices de acción).

    qrow        : fila de la Q-table para el estado actual {action_idx: q_value}.
    primary_idx : acción principal elegida (greedy/heurística) para este estado.
    epsilon     : probabilidad de desviarse a una dirección aleatoria (exploración).

    Nunca planifica "quieto" (stay): el capitán debe desplazarse en cada paso.
    El esqueleto del plan es la mejor dirección aprendida; las desviaciones
    aleatorias mantienen la exploración y evitan una línea recta predecible.
    """
    move_indices = [i for i in range(len(ACTIONS)) if ACTIONS[i] != (0, 0)]
    # Si la acción principal es "quieto", la sustituimos por la mejor dirección
    # de movimiento aprendida (garantiza desplazamiento).
    if ACTIONS[primary_idx] == (0, 0):
        primary_idx = max(move_indices, key=lambda i: qrow.get(i, 0.0))

    plan = []
    for _ in range(n):
        if random.random() < epsilon:
            plan.append(random.choice(move_indices))   # explorar (sigue moviéndose)
        else:
            plan.append(primary_idx)                    # explotar dirección aprendida
    return plan


def moves_payload(action_indices):
    """Convierte una lista de índices de acción en payload JSON para el frontend."""
    out = []
    for a in action_indices:
        dr, dc = ACTIONS[a]
        out.append({
            "direction": ACTION_MAP[(dr, dc)],
            "dr": dr, "dc": dc,
            "action_idx": a,
        })
    return out


def deltas_to_action_indices(deltas):
    """Mapea una lista de (dr,dc) a índices de ACTIONS (descarta deltas inválidos)."""
    out = []
    for d in deltas:
        d = (d[0], d[1])
        if d in ACTIONS:
            out.append(ACTIONS.index(d))
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Observación compacta (token-efficient) para los cerebros LLM (Fase 2)
# ──────────────────────────────────────────────────────────────────────────────
# El objetivo es enviar al modelo el MÍNIMO de información útil para decidir un
# plan de movimientos locales del capitán: unos pocos agregados + una ventana
# local alrededor del capitán + las direcciones a los objetivos más cercanos.

def _unit_dir(dr, dc):
    s = lambda x: (x > 0) - (x < 0)
    return DELTA_TO_COMPASS.get((s(dr), s(dc)), ".")


def nearest_targets(board_state, cap, my_chars, rival_chars):
    """
    Para el capitán en `cap`, devuelve el objetivo más cercano de cada tipo como
    (token_de_dirección, distancia_manhattan):  {"food":(...), "rival":(...), "ally":(...)}.
    Sólo incluye los que existan. Barato y suficiente para orientar al LLM.
    """
    if not cap:
        return {}
    grid, rows, cols = parse_grid(board_state)
    cr, cc = cap
    best = {}
    bestd = {"food": 1e9, "rival": 1e9, "ally": 1e9}
    for r in range(rows):
        for c in range(cols):
            ch = grid[r][c]
            if ch == '.':
                continue
            d = abs(r - cr) + abs(c - cc)
            if d == 0:
                continue
            if ch in ('F', 'f'):
                key = "food"
            elif ch in rival_chars:
                key = "rival"
            elif ch in my_chars:
                key = "ally"
            else:
                continue
            if d < bestd[key]:
                bestd[key] = d
                best[key] = (_unit_dir(r - cr, c - cc), d)
    return best


def local_window(board_state, cap, my_chars, rival_chars, radius=4):
    """
    Ventana ASCII (2·radius+1)² centrada en el capitán. Leyenda compacta:
      @ = tú (capitán)   o = célula aliada   x = célula rival
      F = comida         . = vacío           # = fuera del tablero
    """
    if not cap:
        return ""
    grid, rows, cols = parse_grid(board_state)
    cr, cc = cap
    lines = []
    for r in range(cr - radius, cr + radius + 1):
        row = []
        for c in range(cc - radius, cc + radius + 1):
            if r < 0 or r >= rows or c < 0 or c >= cols:
                row.append('#')
            elif r == cr and c == cc:
                row.append('@')
            else:
                ch = grid[r][c]
                if ch in ('F', 'f'):
                    row.append('F')
                elif ch in rival_chars:
                    row.append('x')
                elif ch in my_chars:
                    row.append('o')
                else:
                    row.append('.')
        lines.append("".join(row))
    return "\n".join(lines)
