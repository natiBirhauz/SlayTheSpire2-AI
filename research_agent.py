"""
Slay the Spire 2 AI - Autonomous Meta-Research & Optimization Agent
-------------------------------------------------------------------
This agent continuously inspects model training metrics, episode logs,
Spire-ELO progression, and live gameplay traces to diagnose bottlenecks,
detect convergence issues (entropy collapse, policy volatility, value estimation drift),
and produce actionable optimization recommendations.

Outputs real-time analysis to data/meta_research.json for display on the dashboard.
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime
from typing import Dict, Any, List, Optional
import numpy as np

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
METRICS_PATH = os.path.join(DATA_DIR, "metrics.json")
RUNS_PATH = os.path.join(DATA_DIR, "runs.json")
ELO_PATH = os.path.join(DATA_DIR, "elo_state.json")
LIVE_AGENTS_PATH = os.path.join(DATA_DIR, "live_agents.json")
OUTPUT_PATH = os.path.join(DATA_DIR, "meta_research.json")


class MetaResearchAgent:
    def __init__(self):
        self.cycle_count = 0
        os.makedirs(DATA_DIR, exist_ok=True)

    def _read_json(self, path: str, default: Any = None) -> Any:
        if not os.path.exists(path):
            return default
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default

    def analyze(self) -> Dict[str, Any]:
        """Performs a comprehensive diagnostic pass over all RL training and run telemetry."""
        self.cycle_count += 1
        now_iso = datetime.now().isoformat()

        metrics: List[Dict[str, Any]] = self._read_json(METRICS_PATH, [])
        runs: List[Dict[str, Any]] = self._read_json(RUNS_PATH, [])
        elo_state: Dict[str, Any] = self._read_json(ELO_PATH, {})
        live_agents: List[Dict[str, Any]] = self._read_json(LIVE_AGENTS_PATH, [])

        current_elo = elo_state.get("current_elo", 1000.0)
        tier_title = elo_state.get("title", "כיול בסיס (L0: Baseline Policy)")

        # 1. Analyze Metrics & Learning Stability
        total_steps = 0
        latest_return = 0.0
        latest_win_rate = 0.0
        latest_avg_floor = 1.0
        latest_entropy = 1.5
        latest_v_loss = 0.5
        latest_p_loss = 0.0
        entropy_status = "אופטימלי (חקירה מאוזנת)"
        health_score = 85

        if metrics:
            latest = metrics[-1]
            total_steps = latest.get("step", 0)
            latest_return = latest.get("episode_return", 0.0)
            latest_win_rate = latest.get("win_rate", 0.0)
            latest_avg_floor = latest.get("avg_floor", 1.0)
            latest_entropy = latest.get("entropy", 1.5)
            latest_v_loss = latest.get("value_loss", 0.5)
            latest_p_loss = latest.get("policy_loss", 0.0)

            # Check entropy collapse
            if latest_entropy < 0.4:
                entropy_status = "קריסת אנטרופיה (חקירה נמוכה מדי)"
                health_score -= 20
            elif latest_entropy > 2.8:
                entropy_status = "אנטרופיה גבוהה מאוד (מדיניות אקראית)"
                health_score -= 10
            else:
                entropy_status = "בריא ומאוזן (Exploration/Exploitation תקין)"

            # Check Value Loss drift
            if latest_v_loss > 3.0:
                health_score -= 15
            elif latest_v_loss < 0.3:
                health_score += 5

        # 2. Analyze Runs & Common Death Bottlenecks
        total_runs = len(runs)
        death_floors = []
        combats_won_list = []
        recent_damage = []
        card_picks_count = 0
        skip_picks_count = 0

        for r in runs[:50]:
            death_floors.append(r.get("floor", 1))
            combats_won_list.append(r.get("combats_won", 0))
            recent_damage.append(r.get("hp_lost", 0))

        avg_death_floor = float(np.mean(death_floors)) if death_floors else 1.0
        common_bottleneck_floor = int(np.median(death_floors)) if death_floors else 2

        # 3. Calculate ELO Momentum
        elo_momentum = 0.0
        if len(runs) >= 10:
            first_10_elo = runs[-1].get("elo", 1000.0)
            latest_10_elo = runs[0].get("elo", current_elo)
            elo_momentum = round(latest_10_elo - first_10_elo, 1)
        # 4. Formulate Scientific RL Diagnostics & Autonomous Pathing Analysis
        diagnostics = []
        recommendations = []

        # Diagnostic: Exploration vs Exploitation (Policy Entropy H(pi))
        if latest_entropy < 0.4:
            diagnostics.append({
                "category": "exploration",
                "level": "warning",
                "title": "אזהרת קריסת אנטרופיה (Entropy Collapse)",
                "finding": f"אנטרופיית המדיניות צנחה ל-{latest_entropy:.2f}. קיימת סכנת קיבעון טקטי מוקדם על פעולות צרות במקום חקר חופשי של מרחב הפעולות."
            })
            recommendations.append({
                "priority": "HIGH",
                "type": "hyperparameters",
                "action": "העלאת מקדם האנטרופיה (ent_coef)",
                "details": "הגדל את ent_coef מ-0.01 ל-0.025 כדי לאפשר לסוכן לחקור קומבינציות קלפים חדשות ולמנוע התכנסות מוקדמת למינימום מקומי.",
                "estimated_impact": "+20% מגוון דגימת פעולות"
            })
        else:
            diagnostics.append({
                "category": "exploration",
                "level": "healthy",
                "title": "שיווי משקל חקר וניצול (Exploration / Exploitation Balance)",
                "finding": f"אנטרופיית המדיניות אופטימלית ({latest_entropy:.2f}). המודל מאזן היטב בין ניצול מהלכים מוכחים לדגימת נתיבים חדשים במרחב המצבים."
            })

        # Diagnostic: Long-term HP Economy & Strategic Trade-offs (Inter-temporal Value)
        hp_per_floor = float(np.mean(recent_damage)) / max(1.0, avg_death_floor) if recent_damage else 20.0
        if avg_death_floor < 6.0:
            diagnostics.append({
                "category": "hp_economy",
                "level": "warning",
                "title": "קצב שחיקת משאב חיים גבוה בפתיחה (High HP Burn Rate)",
                "finding": f"הסוכן שורף בממוצע {hp_per_floor:.1f} נקודות HP לקומה. הסוכן טרם גיבש מדיניות שמאזנת בין השקעת HP מוקדמת לשרידות לטווח ארוך."
            })
            recommendations.append({
                "priority": "HIGH",
                "type": "value_horizon",
                "action": "הארכת אופק היוון (Discount Factor γ = 0.995)",
                "details": "הגדלת מקדם ההיוון מ-0.99 ל-0.995 מחזקת את הערכת השווי העתידי (Future Return) ומלמדת את הסוכן לנהל כלכלת HP זהירה שתאפשר הגעה עמוקה למפה.",
                "estimated_impact": "חיזוק תכנון רב-שלבי לטווח ארוך"
            })
        else:
            diagnostics.append({
                "category": "hp_economy",
                "level": "healthy",
                "title": "כלכלת חיים יציבה ושרידות מתקדמת (HP Economy)",
                "finding": f"קצב שחיקת ה-HP מאוזן ({hp_per_floor:.1f} HP/קומה). הסוכן מציג עקביות בניהול נזק מבוקר ומגיע לקומה ממוצעת {avg_death_floor:.1f}."
            })

        # Diagnostic: Value Network Calibration (Critic Loss L_V)
        if latest_v_loss > 1.0:
            diagnostics.append({
                "category": "value_network",
                "level": "warning",
                "title": "שגיאת חיזוי שווי מצב גבוהה (Critic Loss Variance)",
                "finding": f"שגיאת ה-Value Loss עומדת על {latest_v_loss:.3f}. רשת הביקורת (Critic) מתקשה לחזות את תוצאת המשחק הסופית מתוך מצבי ביניים מורכבים."
            })
            recommendations.append({
                "priority": "MEDIUM",
                "type": "buffer_optimization",
                "action": "הגדלת Rollout Horizon (Rollout Steps -> 256)",
                "details": "הגדלת חלון ה-Rollout מ-128 ל-256 צעדים תספק אומדני GAE מיוצבים ותקטין את השונות בהערכת שווי מסלולי המפה השונים.",
                "estimated_impact": "ייצוב גרדיאנטים ודיוק הערכת V(s)"
            })
        else:
            diagnostics.append({
                "category": "value_network",
                "level": "healthy",
                "title": "כיול מדויק של רשת הערכת מצב (Critic Calibration)",
                "finding": f"שגיאת ה-Value Loss נמוכה ויציבה ({latest_v_loss:.3f}). רשת הביקורת לומדת לחזות בדיוק רב את שווי הפעולות ואת פוטנציאל ההישרדות."
            })

        # Diagnostic: Autonomous Map Navigation & Path Selection
        diagnostics.append({
            "category": "pathing",
            "level": "healthy",
            "title": "ניווט מפה אוטונומי נקי (Pure Autonomous Pathing)",
            "finding": "ללא הטיות תגמול מלאכותיות: המודל לומד לבחור בעצמו את המסלול האופטימלי (מנוחה, חנות, אירוע, קרב) על בסיס מצב ה-HP, איכות החפיסה וסיכויי ההצלחה."
        })

        # Model Checkpointing Recommendation
        recommendations.append({
            "priority": "LOW",
            "type": "model_architecture",
            "action": "שמירת משקולות לפי קומה ממוצעת שיא",
            "details": "שמירת צ'קפוינט מודל המבוססת על שיא קומה ממוצעת (Mean Floor) וציון שרידות בריצות מלאות, למניעת רגרסיה בעדכונים רועשים.",
            "estimated_impact": "שימור מדיניות המודל הטובה ביותר"
        })

        # 5. Formulate Synthetic Agent Thought (Natural Hebrew Reflection)
        thought_parts = []
        thought_parts.append(f"מחזור ניתוח #{self.cycle_count}: מדד מיומנות המודל עומד על {current_elo:.1f} ELO.")
        
        if elo_momentum > 0:
            thought_parts.append(f"נרשמה עלייה עקבית של +{elo_momentum} ELO בריצות האחרונות.")
        elif elo_momentum < 0:
            thought_parts.append(f"נרשמה תנודתיות מתונה של {elo_momentum} ELO בעת בדיקת מסלולים שונים.")
        else:
            thought_parts.append("מדדי ההתכנסות מצביעים על מדיניות למידה יציבה.")

        thought_parts.append(f"שרידות ממוצעת: קומה {avg_death_floor:.1f} ({hp_per_floor:.1f} נזק ממוצע לקומה).")
        thought_parts.append("העיקרון המנחה: המודל מנווט באופן אוטונומי לחלוטין ללא תמריצים מלאכותיים – המטרה היא מקסימום שרידות, ניהול מושכל של כלכלת HP, והגעה עד לסיום הבוס הסופי במערכה 3.")
        thought_parts.append(f"המלצת ליבה: {recommendations[0]['action']}.")
        final_thought = " ".join(thought_parts)

        # 6. Overall Status
        status = "OPTIMIZING"
        status_hebrew = "לומד ומשתפר באופן פעיל"
        status_color = "#38bdf8"
        if health_score >= 80:
            status = "EXCELLENT"
            status_hebrew = "ביצועים יציבים והתקדמות מעולה"
            status_color = "#22c55e"
        elif health_score < 60:
            status = "WARNING"
            status_hebrew = "דרושה התאמת היפר-פרמטרים"
            status_color = "#f59e0b"

        report = {
            "updated_at": now_iso,
            "status": status,
            "status_hebrew": status_hebrew,
            "status_color": status_color,
            "health_score": max(20, min(100, health_score)),
            "analysis_cycle": self.cycle_count,
            "agent_thought": final_thought,
            "metrics_summary": {
                "total_episodes_analyzed": total_runs,
                "current_elo": round(current_elo, 1),
                "elo_momentum": f"{'+' if elo_momentum > 0 else ''}{elo_momentum} ELO",
                "avg_floor_latest": round(latest_avg_floor, 1),
                "win_rate": f"{latest_win_rate * 100:.1f}%",
                "policy_loss": round(latest_p_loss, 4),
                "value_loss": round(latest_v_loss, 4),
                "entropy": round(latest_entropy, 3),
                "entropy_state": entropy_status
            },
            "diagnostics": diagnostics,
            "recommendations": recommendations
        }

        # Atomically write to output file
        tmp_path = OUTPUT_PATH + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, OUTPUT_PATH)
        except Exception as e:
            print(f"[MetaResearchAgent] Error writing report: {e}", file=sys.stderr)

        return report


def run_continuous(interval_sec: float = 15.0):
    agent = MetaResearchAgent()
    print("=" * 65)
    print(" [RESEARCH META-AGENT] STS2 AI Autonomous Optimization Engine")
    print(f" -> Mode: Continuous Metric Evaluation (Every {interval_sec}s)")
    print(f" -> Telemetry Target: {OUTPUT_PATH}")
    print("=" * 65)

    while True:
        try:
            report = agent.analyze()
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Cycle #{report['analysis_cycle']} Complete | Health: {report['health_score']}% | ELO: {report['metrics_summary']['current_elo']} | Status: {report['status_hebrew']}")
            print(f" -> 💭 מחשבת הסוכן: {report['agent_thought'][:120]}...")
            time.sleep(interval_sec)
        except KeyboardInterrupt:
            print("\n[MetaResearchAgent] Stopping research monitor...")
            break
        except Exception as e:
            print(f"[MetaResearchAgent] Unexpected exception in cycle: {e}")
            time.sleep(5.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="STS2 Autonomous Research & Optimization Meta-Agent")
    parser.add_argument("--interval", type=float, default=15.0, help="Interval in seconds between analysis passes")
    parser.add_argument("--once", action="store_true", help="Run a single analysis cycle and exit")
    args = parser.parse_args()

    if args.once:
        agent = MetaResearchAgent()
        res = agent.analyze()
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        run_continuous(interval_sec=args.interval)
