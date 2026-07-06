"""
green_captain_rl_agent.py — Servidor del CAPITÁN VERDE (Fase 1, offline).

Servidor Flask "delgado": la lógica de RL vive en `agents.py` (cerebros
intercambiables). Este archivo solo expone las rutas HTTP, mapea el estado del
tablero a las claves del equipo verde y calcula la recompensa.

Diferencia con el naranja:
  - La ESTRATEGIA (defensive/balanced/aggressive) la elige AUTOMÁTICAMENTE el
    propio agente según el estado del tablero (rl_common.choose_strategy_auto).
  - El ALGORITMO por defecto es Q-Learning (off-policy), distinto del naranja
    (SARSA), para enfrentar dos algoritmos de RL. Cambiable con /set_algorithm.

Ejecutar:
    pip install flask flask-cors numpy
    python green_captain_rl_agent.py        # http://127.0.0.1:5001
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import csv
import os
from datetime import datetime

from rl_common import compute_reward, choose_strategy_auto, analyze_board, GREEN_CHARS, ORANGE_CHARS
from agents import (make_brain, BRAIN_REGISTRY, API_PROVIDERS,
                    PHASE1_ALGORITHMS, PHASE2_PROVIDERS)

app = Flask(__name__)
CORS(app)

# --- Configuración del equipo verde -----------------------------------------
# Caracteres RTS: verde = {1,r,h,C}; naranja = {2,R,H,E} (incluyen tipos de unidad).
MY_CHARS = GREEN_CHARS
RIVAL_CHARS = ORANGE_CHARS
POP_KEYS = {
    "my_pop": "blue_pop", "rival_pop": "orange_pop",
    "my_score": "blue_score", "rival_score": "orange_score",
    "my_cap": "blue_captain_pos",
    # Claves RTS (Fase 3) para la decisión de construcción aprendida:
    "my_res": "blue_resources", "rival_res": "orange_resources",
    "my_units": "blue_units", "rival_units": "orange_units",
}
DEFAULT_ALGO = "qlearning"   # off-policy (distinto del naranja, que usa SARSA)
PLAN_LENGTH = 10

# --- Cerebros (uno por algoritmo) -------------------------------------------
BRAINS = {}
current_algo = DEFAULT_ALGO


def get_brain(name=None):
    name = name or current_algo
    if name not in BRAIN_REGISTRY and name not in API_PROVIDERS:
        name = DEFAULT_ALGO
    if name not in BRAINS:
        BRAINS[name] = make_brain(name, MY_CHARS, RIVAL_CHARS, POP_KEYS)
    return BRAINS[name]


# ───────────────────────────── Logging (sin cambios) ────────────────────────
LOGS_DIR = "rl_logs"
OUTPUT_DIR = "output"
for d in (LOGS_DIR, OUTPUT_DIR):
    if not os.path.exists(d):
        os.makedirs(d)

CURRENT_SESSION_ID = None
COMMUNICATION_LOG_FILE = None


def get_communication_log_file():
    global CURRENT_SESSION_ID, COMMUNICATION_LOG_FILE
    if COMMUNICATION_LOG_FILE is None:
        CURRENT_SESSION_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
        COMMUNICATION_LOG_FILE = os.path.join(LOGS_DIR, f"green_communication_{CURRENT_SESSION_ID}.csv")
        with open(COMMUNICATION_LOG_FILE, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(['timestamp', 'generation', 'msgType', 'message', 'status', 'sessionId'])
    return COMMUNICATION_LOG_FILE


def log_communication(generation, msg_type, message, status):
    log_file = get_communication_log_file()
    with open(log_file, 'a', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow([datetime.now().isoformat(), generation, msg_type, message, status, CURRENT_SESSION_ID])


# ─────────────────────────────────── Rutas ──────────────────────────────────
@app.route("/rl_move", methods=["POST"])
def rl_move():
    board_state = request.json["board_state"]
    generation = board_state["generation"]
    try:
        log_communication(generation, 'REQUEST', f'Board state ({current_algo})', 'RECEIVED')

        # El VERDE decide su estrategia automáticamente.
        metrics = analyze_board(board_state, MY_CHARS, RIVAL_CHARS)
        strategy = choose_strategy_auto(metrics)

        brain = get_brain()
        plan = brain.decide_plan(board_state, strategy, n=PLAN_LENGTH)
        moves = plan["moves"]

        plan_str = " ".join(m["direction"] for m in moves)
        log_communication(generation, 'RESPONSE', f"[{current_algo}/{strategy}] Plan: {plan_str}", 'SUCCESS')

        return jsonify({
            "recommended_moves": moves,
            "recommended_move": moves[0],
            "reason": f"[{current_algo} · {strategy}] plan de {len(moves)} pasos · build={plan.get('build')}",
            "strategy": strategy,
            "algorithm": current_algo,
            "action_idx": plan["action_idx"],
            "old_state_tuple": plan["state"],
            # Construcción (Fase 3): qué crear + estado/acción para aprender luego.
            "build": plan.get("build"),
            "build_state": plan.get("build_state"),
            "build_action_idx": plan.get("build_action_idx", 0),
        })
    except Exception as e:
        log_communication(generation, 'ERROR', str(e), 'FAILED')
        raise


@app.route("/rl_feedback", methods=["POST"])
def rl_feedback():
    data = request.json
    old_state = data["old_state_tuple"]
    action_idx = data["action_idx"]
    strategy = data.get("strategy", "balanced")
    algorithm = data.get("algorithm", current_algo)
    old_stats = data["old_stats"]
    new_board = data["new_board_state"]
    ns = new_board["status"]
    generation = new_board["generation"]
    try:
        new_stats = {
            "my_pop": ns[POP_KEYS["my_pop"]], "rival_pop": ns[POP_KEYS["rival_pop"]],
            "my_score": ns.get(POP_KEYS["my_score"], 0), "rival_score": ns.get(POP_KEYS["rival_score"], 0),
        }
        reward = compute_reward(strategy, old_stats, new_stats)
        brain = get_brain(algorithm)
        new_state = brain.encode_state(new_board, strategy)
        info = brain.learn(old_state, action_idx, reward, list(new_state))

        # Aprendizaje de CONSTRUCCIÓN (Fase 3): misma recompensa, Q-table separada.
        binfo = brain.learn_build(data.get("build_state"), data.get("build_action_idx", 0),
                                  reward, brain.current_build_state(new_board))

        msg = f"[{algorithm}] reward={reward:.2f}"
        if info and "old_q" in info:
            msg += f" Q:{info['old_q']}→{info['new_q']}"
        if binfo:
            msg += f" Qb:{binfo['old_q']}→{binfo['new_q']}"
        log_communication(generation, 'FEEDBACK', msg, 'SUCCESS')
        return jsonify({"status": "ok", "reward": reward, "strategy": strategy,
                        "algorithm": algorithm, "update": info, "build_update": binfo})
    except Exception as e:
        log_communication(generation, 'FEEDBACK_ERROR', str(e), 'FAILED')
        raise


@app.route("/set_algorithm", methods=["POST"])
def set_algorithm():
    """
    Cambia el cerebro en caliente (preserva lo aprendido por cada algoritmo).
    Acepta cerebros de Fase 1 (tabular) y Fase 2 (API: anthropic/gemini).
    Para API: body opcional {api_key, model}.
    """
    global current_algo
    body = request.json or {}
    name = body.get("algorithm", DEFAULT_ALGO)
    if name not in BRAIN_REGISTRY and name not in API_PROVIDERS:
        return jsonify({"status": "error", "message": f"Cerebro desconocido: {name}",
                        "available": list(BRAIN_REGISTRY) + list(API_PROVIDERS)}), 400
    current_algo = name
    brain = get_brain(name)
    if name in API_PROVIDERS:
        brain.configure(provider=name, api_key=body.get("api_key"), model=body.get("model"))
    log_communication(0, 'CONFIG', f'Brain -> {name}', 'SUCCESS')
    return jsonify({"status": "ok", "algorithm": name, "stats": brain.stats()})


@app.route("/analyse", methods=["POST", "GET"])
def analyse():
    """Run analytics on output CSVs and return AI teacher report."""
    try:
        from analyser_agent import run_analysis
    except ImportError as e:
        return jsonify({"status": "error", "message": f"analyser_agent not found: {e}"}), 500
    no_ai = request.args.get("no_ai", "false").lower() == "true"
    session_filter = request.args.get("session", None)
    result = run_analysis(no_ai=no_ai, session_filter=session_filter)
    return jsonify(result)


@app.route("/health", methods=["GET"])
def health():
    brain = get_brain()
    return jsonify({
        "agent": "green",
        "phase": 2 if current_algo in API_PROVIDERS else 1,
        "algorithm": current_algo,
        "available_algorithms": PHASE1_ALGORITHMS,
        "available_providers": PHASE2_PROVIDERS,
        "brain": brain.stats(),
    })


@app.route("/save_communication_log", methods=["POST"])
def save_communication_log():
    return _save("rl_communication")


@app.route("/save_game_stats", methods=["POST"])
def save_game_stats():
    return _save("game_stats")


def _save(prefix):
    data = request.json
    session_id = data.get("sessionId", "unknown")
    csv_content = data.get("csv", "")
    if not csv_content:
        return jsonify({"status": "error", "message": "No CSV content"}), 400
    filepath = os.path.join(OUTPUT_DIR, f"{prefix}_{session_id}.csv")
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(csv_content)
        return jsonify({"status": "ok", "filename": os.path.basename(filepath), "path": filepath})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == "__main__":
    print(f"[Green] Capitán Verde — Fase 1 · algoritmo por defecto: {DEFAULT_ALGO}")
    print("[Green] http://127.0.0.1:5001")
    app.run(port=5001, threaded=True)
