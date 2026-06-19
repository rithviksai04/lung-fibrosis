#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-3000}"
BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
    echo ""
    echo "Shutting down..."
    [[ -n "$FRONTEND_PID" ]] && kill "$FRONTEND_PID" 2>/dev/null && echo "  Frontend stopped"
    [[ -n "$BACKEND_PID" ]]  && kill "$BACKEND_PID"  2>/dev/null && echo "  Backend stopped"
    wait 2>/dev/null
    exit 0
}
trap cleanup SIGINT SIGTERM EXIT

# ── Check weights ────────────────────────────────────────
if [[ ! -f "$ROOT/backend/weights/best.pth" ]]; then
    echo "ERROR: No model weights found at backend/weights/best.pth"
    echo "Run:  cd ml && source .venv/bin/activate && python train.py"
    exit 1
fi

# ── Check Python venv ────────────────────────────────────
VENV="$ROOT/ml/.venv"
if [[ ! -f "$VENV/bin/activate" ]]; then
    echo "ERROR: Python venv not found at ml/.venv"
    echo "Run:  cd ml && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
    exit 1
fi

# ── Check node_modules ───────────────────────────────────
if [[ ! -d "$ROOT/frontend/node_modules" ]]; then
    echo "Installing frontend dependencies..."
    (cd "$ROOT/frontend" && npm install)
fi

# ── Start backend ────────────────────────────────────────
echo "Starting backend on http://localhost:$BACKEND_PORT ..."
(
    source "$VENV/bin/activate"
    cd "$ROOT/backend"
    pip install -q -r requirements.txt 2>/dev/null
    uvicorn app.main:app --host 0.0.0.0 --port "$BACKEND_PORT"
) &
BACKEND_PID=$!

# Wait for backend to be ready
echo -n "  Waiting for backend"
for i in $(seq 1 30); do
    if curl -sf "http://localhost:$BACKEND_PORT/health" > /dev/null 2>&1; then
        echo " ready!"
        break
    fi
    echo -n "."
    sleep 1
done

# ── Start frontend ───────────────────────────────────────
echo "Starting frontend on http://localhost:$FRONTEND_PORT ..."
(
    cd "$ROOT/frontend"
    npm run dev -- --port "$FRONTEND_PORT"
) &
FRONTEND_PID=$!

echo ""
echo "============================================"
echo "  Backend:  http://localhost:$BACKEND_PORT"
echo "  API docs: http://localhost:$BACKEND_PORT/docs"
echo "  Frontend: http://localhost:$FRONTEND_PORT"
echo "  Press Ctrl+C to stop both"
echo "============================================"
echo ""

wait
