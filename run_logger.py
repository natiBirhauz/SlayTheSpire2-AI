import os
import sqlite3
import json
import math
import time
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "runs.db")
METRICS_JSON_PATH = os.path.join(os.path.dirname(__file__), "data", "metrics.json")
RUNS_JSON_PATH = os.path.join(os.path.dirname(__file__), "data", "runs.json")
RUN_TRACES_DIR = os.path.join(os.path.dirname(__file__), "data", "run_traces")
CRASHES_DIR = os.path.join(os.path.dirname(__file__), "data", "crashes")
ELO_STATE_PATH = os.path.join(os.path.dirname(__file__), "data", "elo_state.json")

def get_benchmark_stage(elo: float) -> Dict[str, Any]:
    """Returns scientific AI benchmark stage, stage descriptor, and metrics."""
    if elo < 900:
        return {
            "stage_id": "L0",
            "title": "רמת בסיס (Exploration / Baseline Policy)",
            "short_name": "שלב 0: בסיס התחלתי",
            "badge": "L0: Baseline Policy",
            "color": "#94a3b8",
            "min_elo": 500,
            "next_target": 900,
            "description": "דגימת פעולות ראשונית, למידת מכניקות בסיסיות"
        }
    elif elo < 1200:
        return {
            "stage_id": "L1",
            "title": "כיול טקטי ראשוני (Act I Emergent Competence)",
            "short_name": "שלב 1: שרידות במערכה 1",
            "badge": "L1: Act I Competence",
            "color": "#38bdf8",
            "min_elo": 900,
            "next_target": 1200,
            "description": "הבנת יחסי תקיפה/חסימה והישרדות במפגשי קרב מוקדמים"
        }
    elif elo < 1500:
        return {
            "stage_id": "L2",
            "title": "תכנון אסטרטגי מתקדם (Mid-Game Policy Optimization)",
            "short_name": "שלב 2: תכנון מסלול מערכה 2",
            "badge": "L2: Strategic Pathing",
            "color": "#818cf8",
            "min_elo": 1200,
            "next_target": 1500,
            "description": "הערכת מסלולי מפה מורכבים ואיזון ניהול משאבי HP"
        }
    elif elo < 1800:
        return {
            "stage_id": "L3",
            "title": "שליטה בסינרגיות וחיזוק חפיסה (Deep Synergy & Scaling)",
            "short_name": "שלב 3: סינרגיות עמוקות",
            "badge": "L3: Deep Synergy Scaling",
            "color": "#a855f7",
            "min_elo": 1500,
            "next_target": 1800,
            "description": "בניית חפיסות סינרגטיות המסוגלות להביס בוסים במערכה 2 ו-3"
        }
    elif elo < 2100:
        return {
            "stage_id": "L4",
            "title": "רמת מומחה תחרותית (High-Ascension Frontier)",
            "short_name": "שלב 4: מומחה תחרותי",
            "badge": "L4: Expert Frontier",
            "color": "#ec4899",
            "min_elo": 1800,
            "next_target": 2100,
            "description": "התמודדות עם תנאי קושי מחמירים ועמידות במפגשי עילית מורכבים"
        }
    else:
        return {
            "stage_id": "L5",
            "title": "מדיניות עילאית (Superhuman Benchmark / Spire Summit)",
            "short_name": "שלב 5: ביצועים עילאיים",
            "badge": "L5: Superhuman Benchmark",
            "color": "#10b981",
            "min_elo": 2100,
            "next_target": 2600,
            "description": "שיעור ניצחון גבוה ומיצוי אופטימלי של כל משאב בחפיסה"
        }

# Backward compatibility alias
get_elo_tier = get_benchmark_stage

def _atomic_write_json(path: str, payload: Any):
    """Writes JSON atomically via a temp file + os.replace to prevent partial reads during polling."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


class RunLogger:
    """
    Persists and documents games, ELO progression, map paths, choices, and learning curves.
    All output artifacts are scoped to the directory of db_path so tests never pollute production data.
    """
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.data_dir = os.path.dirname(os.path.abspath(self.db_path))
        self.metrics_json_path = os.path.join(self.data_dir, "metrics.json")
        self.runs_json_path = os.path.join(self.data_dir, "runs.json")
        self.run_traces_dir = os.path.join(self.data_dir, "run_traces")
        self.crashes_dir = os.path.join(self.data_dir, "crashes")
        self.elo_state_path = os.path.join(self.data_dir, "elo_state.json")

        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.run_traces_dir, exist_ok=True)
        os.makedirs(self.crashes_dir, exist_ok=True)
        self.current_elo = self._load_elo()
        self._init_db()

    def _load_elo(self) -> float:
        if os.path.exists(self.elo_state_path):
            try:
                with open(self.elo_state_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return float(data.get("current_elo", 1000.0))
            except Exception:
                pass
        return 1000.0

    def _save_elo(self, new_elo: float):
        self.current_elo = new_elo
        stage_info = get_benchmark_stage(new_elo)
        payload = {
            "current_elo": round(new_elo, 1),
            "stage_id": stage_info["stage_id"],
            "title": stage_info["title"],
            "short_name": stage_info["short_name"],
            "badge": stage_info["badge"],
            "color": stage_info["color"],
            "min_elo": stage_info["min_elo"],
            "next_tier_elo": stage_info["next_target"],
            "description": stage_info["description"],
            "updated_at": datetime.now().isoformat()
        }
        try:
            _atomic_write_json(self.elo_state_path, payload)
        except Exception as e:
            print(f"[RunLogger] Warning saving ELO state: {e}")

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    agent_id INTEGER,
                    character TEXT,
                    floor INTEGER,
                    act INTEGER,
                    hp_lost INTEGER,
                    combats_won INTEGER,
                    victory INTEGER,
                    relics TEXT,
                    total_reward REAL,
                    ascension INTEGER DEFAULT 0,
                    path TEXT,
                    choices TEXT,
                    cards TEXT,
                    hp_history TEXT,
                    elo REAL DEFAULT 1000.0,
                    elo_change REAL DEFAULT 0.0
                )
            """)
            
            # Ensure columns exist for existing databases
            existing_columns = [col[1] for col in cursor.execute("PRAGMA table_info(runs)").fetchall()]
            new_cols = {
                "ascension": "INTEGER DEFAULT 0",
                "path": "TEXT",
                "choices": "TEXT",
                "cards": "TEXT",
                "hp_history": "TEXT",
                "elo": "REAL DEFAULT 1000.0",
                "elo_change": "REAL DEFAULT 0.0"
            }
            for col_name, col_type in new_cols.items():
                if col_name not in existing_columns:
                    try:
                        cursor.execute(f"ALTER TABLE runs ADD COLUMN {col_name} {col_type}")
                    except sqlite3.OperationalError:
                        pass

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS training_metrics (
                    step INTEGER PRIMARY KEY,
                    timestamp TEXT,
                    episode_return REAL,
                    win_rate REAL,
                    avg_floor REAL,
                    hp_lost_avg REAL,
                    policy_loss REAL,
                    value_loss REAL,
                    entropy REAL,
                    elo REAL DEFAULT 1000.0
                )
            """)
            metric_cols = [col[1] for col in cursor.execute("PRAGMA table_info(training_metrics)").fetchall()]
            if "elo" not in metric_cols:
                try:
                    cursor.execute("ALTER TABLE training_metrics ADD COLUMN elo REAL DEFAULT 1000.0")
                except sqlite3.OperationalError:
                    pass

            conn.commit()

    def calculate_run_elo(self, current_elo: float, floor: int, combats_won: int, hp_lost: int, victory: bool, ascension: int) -> Tuple[float, float]:
        """
        Calculates new Spire-ELO rating based on performance vs expected floor benchmark.
        """
        # Expected Floor benchmark for current ELO
        expected_floor = max(1.0, min(50.0, 1.0 + (current_elo - 850.0) * 0.042))

        # Actual score: Floor reached + combats won bonus + victory bonus
        actual_score = float(floor) + 0.5 * float(combats_won) + (15.0 if victory else 0.0)
        hp_factor = max(-5.0, min(5.0, (60.0 - hp_lost) * 0.05))
        actual_score += hp_factor
        actual_score *= (1.0 + 0.04 * float(ascension))

        # Performance delta vs expected benchmark
        delta = actual_score - expected_floor

        # K-factor sigmoid
        k = 22.0
        try:
            sigmoid_val = 1.0 / (1.0 + math.exp(-delta / 5.0))
        except OverflowError:
            sigmoid_val = 1.0 if delta > 0 else 0.0

        elo_change = round(k * (sigmoid_val - 0.5) * 2.0, 1)

        # Milestone bonuses
        if floor >= 16 and current_elo < 1400:
            elo_change += 10.0
        if floor >= 33 and current_elo < 1700:
            elo_change += 20.0
        if victory:
            elo_change += 35.0

        new_elo = max(500.0, round(current_elo + elo_change, 1))
        real_change = round(new_elo - current_elo, 1)
        return new_elo, real_change

    def log_run(self, agent_id: int, character: str, floor: int, act: int, 
                hp_lost: int, combats_won: int, victory: bool, relics: List[str], 
                total_reward: float, ascension: int = 0,
                path: Optional[List[Dict[str, Any]]] = None,
                choices: Optional[List[Dict[str, Any]]] = None,
                cards: Optional[List[str]] = None,
                hp_history: Optional[List[Dict[str, Any]]] = None,
                actions: Optional[List[Dict[str, Any]]] = None) -> int:
        """Records run completion, updates Spire-ELO, and saves individual trace."""
        ts = datetime.now().isoformat()
        path = path or []
        choices = choices or []
        cards = cards or []
        hp_history = hp_history or []
        actions = actions or []

        # Update Spire-ELO rating
        new_elo, elo_change = self.calculate_run_elo(self.current_elo, floor, combats_won, hp_lost, victory, ascension)
        self._save_elo(new_elo)

        path_json = json.dumps(path, ensure_ascii=False)
        choices_json = json.dumps(choices, ensure_ascii=False)
        cards_json = json.dumps(cards, ensure_ascii=False)
        hp_history_json = json.dumps(hp_history, ensure_ascii=False)
        relics_json = json.dumps(relics, ensure_ascii=False)

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO runs (timestamp, agent_id, character, floor, act, hp_lost, combats_won, victory, relics, total_reward, ascension, path, choices, cards, hp_history, elo, elo_change)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (ts, agent_id, character, floor, act, hp_lost, combats_won, 1 if victory else 0, 
                  relics_json, total_reward, ascension, path_json, choices_json, cards_json, hp_history_json, new_elo, elo_change))
            conn.commit()
            run_id = cursor.lastrowid

        # Save dedicated individual detailed trace file
        tier_info = get_elo_tier(new_elo)
        trace_payload = {
            "run_id": run_id,
            "timestamp": ts,
            "agent_id": agent_id,
            "character": character,
            "ascension": ascension,
            "floor": floor,
            "act": act,
            "combats_won": combats_won,
            "victory": bool(victory),
            "hp_lost": hp_lost,
            "total_reward": total_reward,
            "elo": new_elo,
            "elo_change": elo_change,
            "rank": tier_info["badge"],
            "relics": relics,
            "cards": cards,
            "path": path,
            "choices": choices,
            "hp_history": hp_history,
            "actions": actions
        }
        trace_path = os.path.join(RUN_TRACES_DIR, f"run_{run_id}.json")
        try:
            with open(trace_path, "w", encoding="utf-8") as f:
                json.dump(trace_payload, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[RunLogger] Warning writing trace file {trace_path}: {e}")

        # Update JSON export for live dashboard
        self._export_recent_runs()
        return run_id

    def log_training_step(self, step: int, episode_return: float, win_rate: float, 
                          avg_floor: float, hp_lost_avg: float, policy_loss: float, value_loss: float, entropy: float):
        """Records an RL optimization step with loss and current ELO metrics."""
        ts = datetime.now().isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO training_metrics (step, timestamp, episode_return, win_rate, avg_floor, hp_lost_avg, policy_loss, value_loss, entropy, elo)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (step, ts, episode_return, win_rate, avg_floor, hp_lost_avg, policy_loss, value_loss, entropy, self.current_elo))
            conn.commit()

        # Update JSON export for live dashboard
        self._export_recent_metrics()

    def _export_recent_runs(self, limit: int = 100):
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,))
            rows = []
            for r in cursor.fetchall():
                d = dict(r)
                for json_col in ["relics", "path", "choices", "cards", "hp_history"]:
                    val = d.get(json_col)
                    if isinstance(val, str) and val.strip():
                        try:
                            d[json_col] = json.loads(val)
                        except Exception:
                            pass
                    elif val is None:
                        d[json_col] = []
                # Ensure ELO fields exist
                d["elo"] = round(float(d.get("elo") or 1000.0), 1)
                d["elo_change"] = round(float(d.get("elo_change") or 0.0), 1)
                d["tier_badge"] = get_elo_tier(d["elo"])["badge"]
                rows.append(d)
        _atomic_write_json(self.runs_json_path, rows)

    def _export_recent_metrics(self, limit: int = 500):
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM training_metrics ORDER BY step ASC LIMIT ?", (limit,))
            rows = []
            for r in cursor.fetchall():
                d = dict(r)
                d["elo"] = round(float(d.get("elo") or self.current_elo), 1)
                rows.append(d)
        _atomic_write_json(self.metrics_json_path, rows)
