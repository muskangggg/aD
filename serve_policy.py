"""
serve_policy.py  (v1.0 -- small HTTP server so the DefiLend app can ask policy.py for a decision)

Why a server:
  The DefiLend backend is TypeScript; the agent is PyTorch. Instead of
  re-writing the agent in TypeScript (risk of small differences), the app
  asks THIS server, which runs the SAME policy.py that test_policy.py
  checked against evaluate.py (0 mismatches). Like ordering from the same
  kitchen instead of copying the recipe into another kitchen.

Run (from the auto_defi folder, venv active):
    python serve_policy.py                         # cs_only_seed42_env4, shield ON, port 8765
    python serve_policy.py --run full_seed42_env4 --port 8765

Endpoints:
  GET  /health   -> {"ok": true, "run": ..., "shield": {...}, "users": N}
  POST /decide   -> one decision for one user (JSON in, JSON out)
      {
        "user": "0xabc...",                  # wallet address (one LivePolicy per user)
        "date": "2026-11-23",                # UTC day; a NEW date = a new day for the agent
        "eth_price": 3000.0,
        "position": {"wallet_ETH": 0, "wallet_USDC": 400, "collat_ETH": 0.333,
                     "collat_USDC": 0, "debt_ETH": 0, "debt_USDC": 400},   # TOKEN amounts
        "credit_score": 0.72,
        "price_history": [ ... daily closes, oldest first, WITHOUT today ... ]   # used once (warm_up)
      }

Rule 2 of the README (one decide per day) is handled here: the app may ask
many times a day (every page refresh); only the FIRST call of a new UTC date
moves the volatility and the shield's 5-day clock (new_day=True). Later calls
on the same date use new_day=False.

The per-user memory (volatility, start price, shield ON/OFF, last alarm day)
is saved to agent_state.json after every new day, so a restart does not
forget an active shield.
"""

import argparse
import json
import os
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from policy import (  # same folder as policy.py
    CHECKPOINT_DIR,
    DEFAULT_RUN,
    HERE,
    POSITION_KEYS,
    SHIELD_DAYS,
    SHIELD_OFF_R,
    SHIELD_ON_R,
    LivePolicy,
)

STATE_FIELDS = ("var_daily", "start_price", "last_price", "episode_day", "day", "shield_on", "last_alarm")
MIN_WARM_UP_CLOSES = 2


class AgentPool:
    """One LivePolicy per wallet; the network and the TRAIN sigma are loaded ONCE and shared."""

    def __init__(self, run: str, state_path: str, sigma_daily_init: float | None = None, q_function=None):
        self.run = run
        self.state_path = state_path
        self.lock = threading.Lock()
        first = LivePolicy(run=run, sigma_daily_init=sigma_daily_init, q_function=q_function)
        self._q = first.q_function
        self._sigma = first.sigma_daily_init
        self.users: dict[str, dict] = {}          # address -> {"pol": LivePolicy, "date": str}
        self._load_state()

    # ---------- memory on disk ----------
    def _new_policy(self) -> LivePolicy:
        return LivePolicy(run=self.run, sigma_daily_init=self._sigma, q_function=self._q)

    def _load_state(self):
        if not os.path.exists(self.state_path):
            return
        with open(self.state_path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("run") != self.run:
            print(f"[serve_policy] {self.state_path} belongs to run {saved.get('run')}, ignored")
            return
        for addr, u in saved.get("users", {}).items():
            pol = self._new_policy()
            for k in STATE_FIELDS:
                setattr(pol, k, u["state"][k])
            self.users[addr] = {"pol": pol, "date": u["date"]}
        print(f"[serve_policy] restored memory of {len(self.users)} user(s)")

    def _save_state(self):
        data = {"run": self.run, "users": {
            a: {"date": u["date"], "state": {k: getattr(u["pol"], k) for k in STATE_FIELDS}}
            for a, u in self.users.items()}}
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, self.state_path)

    # ---------- one decision ----------
    def decide(self, req: dict) -> dict:
        user = str(req["user"]).lower()
        date = str(req["date"])
        price = float(req["eth_price"])
        cs = float(req["credit_score"])
        position = {k: float(req["position"][k]) for k in POSITION_KEYS}
        if price <= 0:
            raise ValueError("eth_price must be > 0")
        if not 0.0 <= cs <= 1.0:
            raise ValueError("credit_score must be in [0, 1]")

        with self.lock:
            u = self.users.get(user)
            warmed = False
            if u is None:
                pol = self._new_policy()
                hist = [float(p) for p in req.get("price_history") or [] if float(p) > 0]
                if len(hist) >= MIN_WARM_UP_CLOSES:
                    pol.warm_up(hist)
                    warmed = True
                u = self.users[user] = {"pol": pol, "date": None}
            new_day = u["date"] != date
            d = u["pol"].decide(price, position, cs, new_day=new_day)
            if new_day:
                u["date"] = date
                self._save_state()
            out = asdict(d)
            out.update({"run": self.run, "new_day": new_day, "warmed_up": warmed,
                        "agent_day": u["pol"].day,
                        "shield_rule": {"on_R": SHIELD_ON_R, "off_R": SHIELD_OFF_R, "days": SHIELD_DAYS}})
            return out


def make_handler(pool: AgentPool):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict):
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.rstrip("/") == "/health":
                self._send(200, {"ok": True, "run": pool.run, "users": len(pool.users),
                                 "shield": {"on_R": SHIELD_ON_R, "off_R": SHIELD_OFF_R, "days": SHIELD_DAYS}})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path.rstrip("/") != "/decide":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n) or b"{}")
                self._send(200, pool.decide(req))
            except (KeyError, ValueError, TypeError) as e:
                self._send(400, {"error": f"bad request: {e}"})
            except Exception as e:  # noqa: BLE001 -- report, keep serving
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, fmt, *args):
            print("[serve_policy]", fmt % args)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="HTTP server around policy.py for the DefiLend app")
    ap.add_argument("--run", default=DEFAULT_RUN, help=f"checkpoint folder in {CHECKPOINT_DIR}")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--state", default=os.path.join(HERE, "results", "agent_state.json"))
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.state), exist_ok=True)
    pool = AgentPool(args.run, args.state)
    print(f"[serve_policy] {args.run} loaded, shield ON>{SHIELD_ON_R:.0%} OFF<={SHIELD_OFF_R:.0%} "
          f"+ {SHIELD_DAYS} days; listening on http://{args.host}:{args.port}")
    ThreadingHTTPServer((args.host, args.port), make_handler(pool)).serve_forever()


if __name__ == "__main__":
    main()