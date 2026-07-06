"""
agents.py — Cerebros intercambiables para los capitanes (arquitectura de "brains").

Este módulo es el corazón de la nueva arquitectura. Define una interfaz común
(`BaseBrain`) y varias implementaciones de algoritmos de aprendizaje por refuerzo
que pueden enfrentarse entre sí. El objetivo doble del juego es:

  1. Divertirse viendo competir a dos IAs.
  2. Entender los algoritmos de RL EN ACCIÓN (comparándolos lado a lado).

──────────────────────────────────────────────────────────────────────────────
FASES DEL PROYECTO
──────────────────────────────────────────────────────────────────────────────
  • FASE 1 (offline, AHORA): cerebros locales pre-creados — algoritmos clásicos
    de RL tabular implementados aquí. No requieren red ni claves API.
        - QLearningBrain      (off-policy TD control)
        - SarsaBrain          (on-policy TD control)
        - ExpectedSarsaBrain  (on-policy con valor esperado)
    Todos comparten la MISMA representación de estado e idéntica recompensa, así
    que la única diferencia observable es el ALGORITMO DE APRENDIZAJE → ideal
    para comparar comportamientos.

  • FASE 2 (online, FUTURO): cerebros basados en claves API (Anthropic, Gemini…).
    Se implementará una subclase `ApiBrain` que, en vez de aprender una Q-table,
    consultará a un LLM. La interfaz `BaseBrain` ya está pensada para ello: el
    servidor llama siempre a `decide_plan()` y `learn()`, sin importar si por
    debajo hay una Q-table o una llamada HTTP a un modelo. Ver `ApiBrain` (stub).

──────────────────────────────────────────────────────────────────────────────
INTERFAZ COMÚN
──────────────────────────────────────────────────────────────────────────────
  brain.encode_state(board_state, strategy) -> tuple        (estado discreto)
  brain.decide_plan(board_state, strategy, n) -> dict       (plan de N movimientos)
  brain.learn(old_state, action_idx, reward, new_state)     (actualización)
  brain.stats() -> dict                                     (introspección/UI)
"""

import json
import random
import re
import urllib.request
import numpy as np

from rl_common import (
    ACTIONS, analyze_board, heuristic_direction, build_move_plan, moves_payload,
    pop_bucket, ratio_bucket, score_bucket, isolation_bucket,
    STRATEGY_IDX, STRATEGIES,
    COMPASS_TO_DELTA, nearest_targets, local_window, deltas_to_action_indices,
    BUILD_ACTIONS, BUILD_ACTION_IDX, build_state, UNIT_ORDER,
)


# ──────────────────────────────────────────────────────────────────────────────
# Cerebro base
# ──────────────────────────────────────────────────────────────────────────────
class BaseBrain:
    """
    Interfaz común a todos los cerebros (Fase 1 tabular y Fase 2 API).

    `pop_keys` mapea los nombres genéricos a las claves reales del `status`
    serializado, de modo que un mismo cerebro sirva para el verde o el naranja:
        {"my_pop": "blue_pop", "rival_pop": "orange_pop",
         "my_score": "blue_score", "rival_score": "orange_score",
         "my_cap": "blue_captain_pos"}
    """
    name = "base"
    label = "Base"
    phase = 1            # 1 = offline (local), 2 = online (API)
    family = "abstract"  # categoría para la UI/documentación

    def __init__(self, my_chars, rival_chars, pop_keys,
                 alpha=0.15, gamma=0.9, epsilon=0.15):
        self.my_chars = set(my_chars)
        self.rival_chars = set(rival_chars)
        self.pk = pop_keys
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.updates = 0  # nº de actualizaciones de aprendizaje (para la UI)

    # --- Estado -------------------------------------------------------------
    def encode_state(self, board_state, strategy):
        """Representación discreta y hashable del estado (común a todos)."""
        s = board_state["status"]
        m = analyze_board(board_state, self.my_chars, self.rival_chars)
        if strategy not in STRATEGY_IDX:
            strategy = "balanced"
        return (
            pop_bucket(s[self.pk["my_pop"]]),
            ratio_bucket(s[self.pk["my_pop"]], s[self.pk["rival_pop"]]),
            score_bucket(s.get(self.pk["my_score"], 0) - s.get(self.pk["rival_score"], 0)),
            isolation_bucket(m["isolation_ratio"]),
            STRATEGY_IDX[strategy],
            s.get("food_blocks", 0) > 0,
        )

    # --- Decisión (debe implementarla cada cerebro) -------------------------
    def decide_plan(self, board_state, strategy, n=10):
        raise NotImplementedError

    # --- Aprendizaje (debe implementarlo cada cerebro) ----------------------
    def learn(self, old_state, action_idx, reward, new_state):
        raise NotImplementedError

    # --- Construcción RTS (Fase 3) — por defecto: no construir ---------------
    # Los cerebros que sepan construir (tabular: aprendido; API: vía LLM) lo
    # sobreescriben. Devuelve qué unidad crear (o None) + el estado/acción para
    # poder aprender luego en `learn_build`.
    def decide_build(self, board_state):
        return {"build": None, "build_state": None, "build_action_idx": 0}

    def learn_build(self, old_build_state, build_action_idx, reward, new_build_state):
        return None

    def current_build_state(self, board_state):
        """Estado de construcción del tablero dado (para el feedback). None si no-RTS."""
        return None

    # --- Introspección para la UI ------------------------------------------
    def stats(self):
        return {"algorithm": self.name, "label": self.label,
                "phase": self.phase, "family": self.family, "updates": self.updates}


# ──────────────────────────────────────────────────────────────────────────────
# FASE 1 — Cerebros tabulares (RL clásico)
# ──────────────────────────────────────────────────────────────────────────────
class TabularBrain(BaseBrain):
    """
    Base para los algoritmos de control TD tabular. Comparten:
      - Q-table {estado: {accion_idx: valor}}
      - política epsilon-greedy (con heurística para estados nuevos)
      - construcción del plan de N movimientos (rl_common.build_move_plan)

    Lo ÚNICO que cambia entre Q-Learning / SARSA / Expected SARSA es el objetivo
    TD (`_td_target`). Por eso son perfectos para comparar: misma representación,
    misma recompensa, distinta regla de actualización.
    """
    family = "tabular"

    def __init__(self, *args, plan_epsilon=0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.Q = {}          # Q-table de MOVIMIENTO {estado: {accion_idx: q}}
        self.Qb = {}         # Q-table de CONSTRUCCIÓN {build_state: {build_idx: q}}
        self.plan_epsilon = plan_epsilon
        self.last_strategy = "balanced"
        self.last_metrics = None
        self.last_cap = None

    def _ensure(self, state):
        if state not in self.Q:
            self.Q[state] = {i: 0.0 for i in range(len(ACTIONS))}

    def _ensure_build(self, state):
        if state not in self.Qb:
            self.Qb[state] = {i: 0.0 for i in range(len(BUILD_ACTIONS))}

    # --- Construcción aprendida (Q-learning sobre BUILD_ACTIONS) -------------
    def _build_keys(self):
        return {"my_res": self.pk.get("my_res"), "rival_res": self.pk.get("rival_res"),
                "my_units": self.pk.get("my_units"), "rival_units": self.pk.get("rival_units")}

    def decide_build(self, board_state):
        # Sin claves RTS en el estado (modo no-RTS) → no construir.
        if not self.pk.get("my_res"):
            return {"build": None, "build_state": None, "build_action_idx": 0}
        bstate = build_state(board_state["status"], self._build_keys())
        self._ensure_build(bstate)
        if random.random() < self.epsilon:
            idx = random.randint(0, len(BUILD_ACTIONS) - 1)
        else:
            qb = self.Qb[bstate]
            idx = max(range(len(BUILD_ACTIONS)), key=lambda i: qb[i])
        return {"build": BUILD_ACTIONS[idx], "build_state": list(bstate), "build_action_idx": idx}

    def current_build_state(self, board_state):
        if not self.pk.get("my_res"):
            return None
        return list(build_state(board_state["status"], self._build_keys()))

    def learn_build(self, old_build_state, build_action_idx, reward, new_build_state):
        if old_build_state is None or new_build_state is None:
            return None
        old_bs = tuple(old_build_state)
        new_bs = tuple(new_build_state)
        self._ensure_build(old_bs)
        self._ensure_build(new_bs)
        # Construcción usa Q-learning (off-policy) en todos los cerebros.
        target = reward + self.gamma * max(self.Qb[new_bs].values())
        old_q = self.Qb[old_bs][build_action_idx]
        new_q = old_q + self.alpha * (target - old_q)
        self.Qb[old_bs][build_action_idx] = new_q
        return {"old_q": round(old_q, 4), "new_q": round(new_q, 4)}

    def _policy_action(self, state, metrics=None, cap_pos=None, strategy="balanced"):
        """Epsilon-greedy; ante un estado sin información usa la heurística."""
        self._ensure(state)
        if random.random() < self.epsilon:
            return random.randint(0, len(ACTIONS) - 1)
        qvals = [self.Q[state][a] for a in range(len(ACTIONS))]
        if all(v == 0.0 for v in qvals):
            if metrics is not None:
                dr, dc = heuristic_direction(metrics, cap_pos, strategy,
                                             self.my_chars, self.rival_chars)
                return ACTIONS.index((dr, dc)) if (dr, dc) in ACTIONS else 0
            return random.randint(0, len(ACTIONS) - 1)
        return int(np.argmax(qvals))

    def decide_plan(self, board_state, strategy, n=10):
        s = board_state["status"]
        metrics = analyze_board(board_state, self.my_chars, self.rival_chars)
        state = self.encode_state(board_state, strategy)
        cap = s.get(self.pk["my_cap"])
        primary = self._policy_action(state, metrics, cap, strategy)

        # Recordamos el contexto para que SARSA pueda elegir la "siguiente acción".
        self.last_strategy = strategy
        self.last_metrics = metrics
        self.last_cap = cap

        self._ensure(state)
        plan_idx = build_move_plan(self.Q[state], primary, n=n, epsilon=self.plan_epsilon)
        out = {
            "state": list(state),
            "action_idx": primary,
            "moves": moves_payload(plan_idx),
        }
        out.update(self.decide_build(board_state))   # build + build_state + build_action_idx
        return out

    # Objetivo TD: lo define cada algoritmo concreto.
    def _td_target(self, reward, new_state):
        raise NotImplementedError

    def learn(self, old_state, action_idx, reward, new_state):
        old_state = tuple(old_state)
        new_state = tuple(new_state)
        self._ensure(old_state)
        self._ensure(new_state)
        target = self._td_target(reward, new_state)
        old_q = self.Q[old_state][action_idx]
        new_q = old_q + self.alpha * (target - old_q)
        self.Q[old_state][action_idx] = new_q
        self.updates += 1
        return {"old_q": round(old_q, 4), "new_q": round(new_q, 4),
                "target": round(target, 4)}

    def stats(self):
        d = super().stats()
        d["states_learned"] = len(self.Q)
        return d


class QLearningBrain(TabularBrain):
    """
    Q-Learning (off-policy). Aprende el valor de la política GREEDY óptima,
    independientemente de lo que realmente explore:  target = r + γ·max_a' Q(s',a')
    Tiende a ser más agresivo/optimista (asume jugar siempre lo mejor después).
    """
    name = "qlearning"
    label = "Q-Learning (off-policy)"

    def _td_target(self, reward, new_state):
        return reward + self.gamma * max(self.Q[new_state].values())


class SarsaBrain(TabularBrain):
    """
    SARSA (on-policy). Aprende el valor de la política que REALMENTE sigue
    (incluida su exploración):  target = r + γ·Q(s', a')  con a' ~ política.
    Tiende a ser más "prudente": valora el riesgo de explorar.
    """
    name = "sarsa"
    label = "SARSA (on-policy)"

    def _td_target(self, reward, new_state):
        next_action = self._policy_action(
            new_state, self.last_metrics, self.last_cap, self.last_strategy)
        return reward + self.gamma * self.Q[new_state][next_action]


class ExpectedSarsaBrain(TabularBrain):
    """
    Expected SARSA (on-policy). Como SARSA pero usa el VALOR ESPERADO de la
    política epsilon-greedy en s' en vez de muestrear una sola acción → menor
    varianza:  target = r + γ·Σ_a' π(a'|s')·Q(s',a').
    """
    name = "expected_sarsa"
    label = "Expected SARSA"

    def _td_target(self, reward, new_state):
        qvals = self.Q[new_state]
        n = len(ACTIONS)
        best = max(qvals.values())
        best_actions = [a for a, v in qvals.items() if v == best]
        expected = 0.0
        for a in range(n):
            # política epsilon-greedy: prob uniforme epsilon + reparto del greedy
            p = self.epsilon / n
            if a in best_actions:
                p += (1 - self.epsilon) / len(best_actions)
            expected += p * qvals[a]
        return reward + self.gamma * expected


# ──────────────────────────────────────────────────────────────────────────────
# FASE 2 — Cerebro basado en API (LLM como piloto)
# ──────────────────────────────────────────────────────────────────────────────
DEFAULT_MODELS = {
    "anthropic": "claude-haiku-4-5-20251001",  # rápido y barato
    "gemini": "gemini-2.0-flash",
}

# Prompt de SISTEMA (estático → cacheable). Describe las reglas, el vocabulario de
# acciones y el CONTRATO DE SALIDA una sola vez. Mantenerlo corto = menos tokens.
SYSTEM_PROMPT = """Eres el CAPITÁN (general) de un equipo en un juego de ESTRATEGIA por turnos (estilo
Age of Empires) sobre una grilla. Cada equipo empieza en una esquina. Controlas UNA pieza
inmune, el capitán, que EXPLORA y DECIDE qué unidades crear. Las unidades se mueven y luchan
solas; tú solo decides hacia dónde explorar y QUÉ construir.

UNIDADES (cadena de contraataque, NO es un triángulo simétrico):
- Infantería: melé; captura comida (F) para ganar recursos. NUNCA ataca a otra infantería
  (no pueden matarse entre sí, solo recolectan comida); puede dañar arqueros (normal) y
  caballería (daño parcial: hacen falta DOS infantes para matar un caballo).
- Arquero: ataca a distancia 2..5; BONO (mata) vs Infantería; débil en cuerpo a cuerpo.
- Caballo: se mueve 3 casillas/turno; BONO (mata) vs Arquero.
Construir cuesta recursos. Los recursos vienen de capturar comida (infantería) + goteo pasivo.

OBJETIVO: ELIMINAR todas las unidades enemigas. No hay puntaje; gana quien aniquila al rival.

Recibirás un estado COMPACTO: recursos, composición de ejércitos, costos, una VENTANA local
alrededor de tu capitán (@=tú, o=aliado, x=enemigo, F=comida, .=vacío, #=borde) y direcciones.

DEBES responder SOLO con JSON, sin texto extra, con esta forma exacta:
{"strategy":"defensive|balanced|aggressive","moves":["S","E",...],"build":"infantry|archer|cavalry|none"}
- "moves": EXACTAMENTE N tokens de {N,S,E,W,NE,NW,SE,SW} para EXPLORAR (el capitán debe desplazarse,
  hacia comida o territorio sin explorar). N=arriba S=abajo E=derecha W=izquierda; combina diagonales.
- "build": qué crear AHORA según recursos y para CONTRA-RESTAR al rival (arquero vence infantería,
  caballo vence arquero, dos infantes juntos vencen a un caballo; infantería NUNCA vence infantería).
  Usa "none" si conviene ahorrar recursos."""


class ApiBrain(BaseBrain):
    """
    [FASE 2] Cerebro que delega la decisión en un LLM (Anthropic o Gemini).

    No aprende una Q-table. En `decide_plan`:
      1. Construye una observación COMPACTA (token-efficient) del tablero.
      2. Llama al LLM (system cacheado + mensaje dinámico mínimo).
      3. Parsea su JSON a un plan de N movimientos; si falla, usa heurística local.
    `learn` sólo guarda la última recompensa para realimentarla en el próximo prompt.

    Llamadas vía urllib (stdlib) → sin SDKs pesados. Las claves API se quedan en
    el servidor local (no viajan al navegador).
    """
    name = "api"
    label = "API LLM (Fase 2)"
    phase = 2
    family = "api"

    def __init__(self, *args, provider="anthropic", api_key=None, model=None,
                 window_radius=4, max_tokens=200, timeout=20, **kwargs):
        super().__init__(*args, **kwargs)
        self.provider = provider
        self.api_key = api_key
        self.model = model or DEFAULT_MODELS.get(provider)
        self.window_radius = window_radius
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.last_reward = None
        self.last_source = "init"   # "llm" | "fallback" — de dónde salió el último plan

    def configure(self, provider=None, api_key=None, model=None):
        if provider:
            self.provider = provider
            if not model:
                self.model = DEFAULT_MODELS.get(provider, self.model)
        if api_key is not None:
            self.api_key = api_key
        if model:
            self.model = model
        return self

    # --- Construcción de la observación compacta ----------------------------
    def _build_user_message(self, board_state, strategy, n):
        s = board_state["status"]
        cap = s.get(self.pk["my_cap"])
        metrics = analyze_board(board_state, self.my_chars, self.rival_chars)
        near = nearest_targets(board_state, cap, self.my_chars, self.rival_chars)
        win = local_window(board_state, cap, self.my_chars, self.rival_chars, self.window_radius)

        def fmt(t):
            return f"{t[0]}@{t[1]}" if t else "-"

        gen = board_state["generation"]
        lines = [
            f"GEN {gen}  STRATEGY {strategy}  N {n}",
            f"ARMY me {s.get(self.pk['my_pop'],0)} rival {s.get(self.pk['rival_pop'],0)}",
            f"CAP {cap}  NEAR food {fmt(near.get('food'))} rival {fmt(near.get('rival'))} ally {fmt(near.get('ally'))}",
        ]
        # Información RTS (Fase 3): recursos, composición de ejércitos y costos.
        if self.pk.get("my_res"):
            my_u = s.get(self.pk["my_units"], {}) or {}
            rv_u = s.get(self.pk["rival_units"], {}) or {}
            def comp(u):
                return f"inf{u.get('infantry',0)}/arc{u.get('archer',0)}/cav{u.get('cavalry',0)}"
            costs = s.get("unit_costs", {}) or {}
            lines.append(f"RES me {s.get(self.pk['my_res'],0)} rival {s.get(self.pk['rival_res'],0)}")
            lines.append(f"COMP me {comp(my_u)} rival {comp(rv_u)}")
            lines.append(f"COST inf{costs.get('infantry','?')} arc{costs.get('archer','?')} cav{costs.get('cavalry','?')}")
        if self.last_reward is not None:
            lines.append(f"LAST_REWARD {self.last_reward}")
        lines.append("WINDOW:")
        lines.append(win)
        lines.append(f'Responde JSON con {n} moves y un build.')
        return "\n".join(lines)

    # --- Llamadas a proveedores (stdlib urllib) -----------------------------
    def _post(self, url, body, headers):
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     method="POST", headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def _call_anthropic(self, system, user):
        data = self._post(
            "https://api.anthropic.com/v1/messages",
            {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "system": [{"type": "text", "text": system,
                            "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": user}],
            },
            {"content-type": "application/json", "x-api-key": self.api_key,
             "anthropic-version": "2023-06-01"},
        )
        return "".join(b.get("text", "") for b in data.get("content", []))

    def _call_gemini(self, system, user):
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{self.model}:generateContent?key={self.api_key}")
        data = self._post(
            url,
            {
                "system_instruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"maxOutputTokens": self.max_tokens, "temperature": 0.7},
            },
            {"content-type": "application/json"},
        )
        return "".join(p.get("text", "")
                       for p in data["candidates"][0]["content"]["parts"])

    def _call_llm(self, system, user):
        if self.provider == "gemini":
            return self._call_gemini(system, user)
        return self._call_anthropic(system, user)

    # --- Parseo de la respuesta a deltas + build ----------------------------
    @staticmethod
    def _parse_moves(text, n):
        strat, build = None, None
        deltas = []
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                strat = obj.get("strategy")
                b = obj.get("build")
                if b is not None:
                    b = str(b).strip().lower()
                    build = b if b in ("infantry", "archer", "cavalry") else None
                for tok in obj.get("moves", []):
                    d = COMPASS_TO_DELTA.get(str(tok).strip().upper())
                    if d is not None:
                        deltas.append(d)
            except Exception:
                pass
        return strat, deltas[:n], build

    def _heuristic_deltas(self, board_state, strategy, n):
        """Plan de respaldo (sin LLM): heurística direccional + algo de exploración."""
        s = board_state["status"]
        cap = s.get(self.pk["my_cap"])
        metrics = analyze_board(board_state, self.my_chars, self.rival_chars)
        base = heuristic_direction(metrics, cap, strategy, self.my_chars, self.rival_chars)
        move_deltas = [a for a in ACTIONS if a != (0, 0)]
        if base == (0, 0):
            base = random.choice(move_deltas)
        out = []
        for _ in range(n):
            out.append(random.choice(move_deltas) if random.random() < 0.3 else base)
        return out

    def decide_plan(self, board_state, strategy, n=10):
        state = self.encode_state(board_state, strategy)
        deltas, source, build = [], "fallback", None
        if self.api_key:
            try:
                user = self._build_user_message(board_state, strategy, n)
                text = self._call_llm(SYSTEM_PROMPT, user)
                _strat, deltas, build = self._parse_moves(text, n)
                if deltas:
                    source = "llm"
            except Exception as e:
                self.last_error = str(e)
        # Rellenar / respaldar con heurística para garantizar N movimientos válidos.
        if len(deltas) < n:
            deltas = deltas + self._heuristic_deltas(board_state, strategy, n - len(deltas))
        self.last_source = source
        idxs = deltas_to_action_indices(deltas[:n]) or [0]
        # Construcción: la decide el LLM (vía "build"); si no la dio, heurística simple.
        if build is None and self.pk.get("my_res"):
            build = self._heuristic_build(board_state)
        return {
            "state": list(state),
            "action_idx": idxs[0],
            "moves": moves_payload(idxs),
            "source": source,
            "build": build,
            "build_state": None,            # los cerebros API no aprenden Q de construcción
            "build_action_idx": BUILD_ACTION_IDX.get(build, 0),
        }

    def _heuristic_build(self, board_state):
        """Respaldo de construcción (sin LLM): contrarresta la unidad dominante rival."""
        s = board_state["status"]
        rv = s.get(self.pk["rival_units"], {}) or {}
        counter = {"infantry": "archer", "archer": "cavalry", "cavalry": "infantry"}
        if rv and sum(rv.values()) > 0:
            dom = max(UNIT_ORDER, key=lambda u: rv.get(u, 0))
            return counter.get(dom, "infantry")
        return "infantry"

    def learn(self, old_state, action_idx, reward, new_state):
        # Los cerebros LLM no actualizan una Q-table; realimentan la recompensa
        # en el siguiente prompt para que el modelo pueda adaptarse.
        self.last_reward = round(reward, 2)
        self.updates += 1
        return {"reward": self.last_reward, "source": self.last_source}

    def stats(self):
        d = super().stats()
        d.update({"provider": self.provider, "model": self.model,
                  "configured": bool(self.api_key), "last_reward": self.last_reward,
                  "last_source": self.last_source})
        return d


# ──────────────────────────────────────────────────────────────────────────────
# Registro de cerebros disponibles + fábrica
# ──────────────────────────────────────────────────────────────────────────────
BRAIN_REGISTRY = {
    cls.name: cls for cls in (QLearningBrain, SarsaBrain, ExpectedSarsaBrain)
}

# Proveedores de cerebros API (Fase 2). El nombre se usa como clave de algoritmo.
API_PROVIDERS = {"anthropic", "gemini"}

# Cerebros expuestos en la UI de Fase 1 (offline, RL tabular).
PHASE1_ALGORITHMS = [
    {"name": QLearningBrain.name,     "label": QLearningBrain.label},
    {"name": SarsaBrain.name,         "label": SarsaBrain.label},
    {"name": ExpectedSarsaBrain.name, "label": ExpectedSarsaBrain.label},
]

# Cerebros expuestos en la UI de Fase 2 (online, LLM vía API).
PHASE2_PROVIDERS = [
    {"name": "anthropic", "label": "Anthropic (Claude)"},
    {"name": "gemini",    "label": "Google Gemini"},
]


def make_brain(name, my_chars, rival_chars, pop_keys, **kwargs):
    """
    Crea un cerebro por nombre:
      - algoritmo tabular (Fase 1) si está en BRAIN_REGISTRY,
      - cerebro API (Fase 2) si el nombre es un proveedor de API_PROVIDERS,
      - si no, cae a Q-Learning.
    """
    if name in API_PROVIDERS:
        return ApiBrain(my_chars, rival_chars, pop_keys, provider=name, **kwargs)
    cls = BRAIN_REGISTRY.get(name, QLearningBrain)
    return cls(my_chars, rival_chars, pop_keys, **kwargs)


def is_api_brain(name):
    return name in API_PROVIDERS
