import socket
import json
import subprocess
import time
import os
import sys
import concurrent.futures
from datetime import datetime
import numpy as np
from typing import Dict, Any, Tuple, List, Optional

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _load_dotenv_game_dir() -> str:
    env_val = os.getenv("STS2_GAME_DIR", "").strip()
    if env_val:
        return env_val
    dotenv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(dotenv_path):
        try:
            with open(dotenv_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("STS2_GAME_DIR="):
                        return line.split("=", 1)[1].strip().strip('"').strip("'")
        except Exception:
            pass
    return ""


GAME_DIR = _load_dotenv_game_dir()
GAME_EXE_PATH = os.path.join(GAME_DIR, "SlayTheSpire2.exe") if GAME_DIR else ""
MOD_DLL_PATH = os.path.join(GAME_DIR, "mods", "RLAgentMod", "RLAgentMod.dll") if GAME_DIR else ""

TOTAL_ACTIONS = 111
OBS_DIM = 211
LIVE_AGENTS_PATH = os.path.join(os.path.dirname(__file__), "data", "live_agents.json")

def ensure_mod_installed():
    """Validates that RLAgentMod.dll exists in the game directory; auto-builds it via dotnet if missing."""
    if not os.path.exists(MOD_DLL_PATH):
        print(f"[Guardian Watchdog] RLAgentMod.dll not found at {MOD_DLL_PATH}. Auto-compiling...", flush=True)
        proj_dir = os.path.join(os.path.dirname(__file__), "RLAgentMod", "RLAgentMod.csproj")
        try:
            res = subprocess.run(["dotnet", "build", proj_dir], capture_output=True, text=True, timeout=30)
            if res.returncode == 0:
                print("[Guardian Watchdog] RLAgentMod built and deployed successfully.", flush=True)
            else:
                print(f"[Guardian Watchdog] Warning: dotnet build returned {res.returncode}:\n{res.stderr}", flush=True)
        except Exception as e:
            print(f"[Guardian Watchdog] Warning building mod: {e}", flush=True)

class STS2Env:
    """
    Interface to a single Slay the Spire 2 instance via TCP socket.
    """
    def __init__(self, port: int = 5100, agent_id: int = 0, ascension: int = 0, headless: bool = True, launch_game: bool = True):
        self.port = port
        self.agent_id = agent_id
        self.ascension = ascension
        self.headless = headless
        self.launch_game = launch_game
        self.proc: Optional[subprocess.Popen] = None
        self.sock: Optional[socket.socket] = None
        self.file_stream = None
        
        self.last_player_hp = 80
        self.last_enemy_hp = 0
        self.current_floor = 0
        self.total_damage_taken = 0
        self.combats_won = 0

        # Detailed Run History & Trace Tracking
        self.current_run_path: List[Dict[str, Any]] = []
        self.current_run_choices: List[Dict[str, Any]] = []
        self.current_run_cards: List[str] = []
        self.current_run_actions: List[Dict[str, Any]] = []
        self.current_run_hp_history: List[Dict[str, Any]] = []
        self.last_raw_state: Optional[Dict[str, Any]] = None

    def start_game_process(self):
        """Launches SlayTheSpire2.exe with custom flags."""
        if not self.launch_game:
            return

        ensure_mod_installed()

        cmd = [
            GAME_EXE_PATH,
            "--rl-port", str(self.port),
            "--rl-agent-id", str(self.agent_id),
            "--rl-ascension", str(self.ascension),
            "--rl-mute",
            "--audio-driver", "Dummy"
        ]
        if self.headless:
            cmd.extend(["--headless", "--rendering-driver", "dummy"])

        print(f"[Env {self.agent_id}] Launching game process on port {self.port} (Headless: {self.headless}, Muted: True, Ascension: {self.ascension})...")
        self.proc = subprocess.Popen(
            cmd,
            cwd=GAME_DIR,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

    def connect(self, timeout: float = 180.0):
        """Connects to the C# mod's TCP server (generous 180s timeout for multi-instance startup)."""
        start_time = time.time()
        print(f"[Env {self.agent_id}] Connecting to mod on 127.0.0.1:{self.port}...")
        while time.time() - start_time < timeout:
            try:
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.sock.settimeout(120.0) # Generous timeout for game loading
                self.sock.connect(("127.0.0.1", self.port))
                self.file_stream = self.sock.makefile("r", encoding="utf-8-sig")
                print(f"[Env {self.agent_id}] Successfully connected to mod!")
                return True
            except (ConnectionRefusedError, socket.timeout, OSError):
                time.sleep(1.0)
        raise TimeoutError(f"[Env {self.agent_id}] Could not connect to mod on port {self.port} within {timeout}s.")

    def receive_observation(self) -> Dict[str, Any]:
        """Reads a JSON state observation from the mod."""
        if self.file_stream is None:
            raise ConnectionError("Not connected to game mod.")
        
        line = self.file_stream.readline()
        if not line:
            raise ConnectionResetError(f"[Env {self.agent_id}] Connection lost with mod.")
        clean_line = line.lstrip('\ufeff').strip()
        return json.loads(clean_line)


    def send_action(self, action_id: int):
        """Sends an action ID (0..110) to the mod."""
        if self.sock is None:
            raise ConnectionError("Not connected to game mod.")

        payload = {
            "action_id": int(action_id),
            "action_type": "auto"
        }
        data = (json.dumps(payload) + "\n").encode("utf-8")
        self.sock.sendall(data)

    def format_obs(self, raw_state: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Converts the JSON observation into:
        1. A normalized 211-dim float vector for the neural network.
        2. A 111-dim boolean action mask of legal actions.
        """
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        action_mask = np.zeros(TOTAL_ACTIONS, dtype=bool)

        # 1. Action Mask
        legal_list = raw_state.get("legalActions", [])
        for i, val in enumerate(legal_list):
            if i < TOTAL_ACTIONS:
                action_mask[i] = bool(val)

        # Fallback if no actions marked legal (e.g. end turn)
        if not np.any(action_mask):
            action_mask[100] = True # Default to end turn

        # 2. Player Features (10 dims: idx 0..9)
        player = raw_state.get("player", {})
        curr_hp = player.get("currentHp", 0)
        max_hp = max(1, player.get("maxHp", 1))
        obs[0] = curr_hp / max_hp
        obs[1] = min(1.0, player.get("block", 0) / 100.0)
        obs[2] = min(1.0, player.get("energy", 0) / 10.0)
        obs[3] = min(1.0, player.get("gold", 0) / 500.0)
        obs[4] = min(1.0, raw_state.get("floor", 0) / 50.0)

        # Screen type one-hot (idx 5..9)
        stype = raw_state.get("screenType", "")
        screen_map = {"combat": 5, "card_reward": 6, "rest_site": 7, "shop": 8}
        idx = screen_map.get(stype, 9)
        obs[idx] = 1.0

        # 3. Hand Cards (10 cards x 8 features = 80 dims: idx 10..89)
        hand = raw_state.get("hand", [])
        type_map = {"Attack": 0, "Skill": 1, "Power": 2}
        for i in range(min(10, len(hand))):
            card = hand[i]
            base = 10 + i * 8
            obs[base + 0] = min(1.0, card.get("cost", 0) / 5.0)
            obs[base + 1] = min(1.0, card.get("damage", 0) / 30.0)
            obs[base + 2] = min(1.0, card.get("block", 0) / 20.0)
            obs[base + 3] = 1.0 if card.get("canPlay", False) else 0.0
            obs[base + 4] = 1.0 if card.get("isUpgraded", False) else 0.0
            t_idx = type_map.get(card.get("type", ""), 3)
            if t_idx < 3:
                obs[base + 5 + t_idx] = 1.0

        # 4. Potions (10 slots x 3 features = 30 dims: idx 90..119)
        potions = raw_state.get("potions", [])
        for i in range(min(10, len(potions))):
            pot = potions[i]
            base = 90 + i * 3
            obs[base + 0] = 1.0 if pot.get("canUse", False) else 0.0
            obs[base + 1] = 1.0 # Has potion
            obs[base + 2] = 1.0 if pot.get("targetType") == "AnyEnemy" else 0.0

        # 5. Enemies (5 enemies x 8 features = 40 dims: idx 120..159)
        enemies = raw_state.get("enemies", [])
        for j in range(min(5, len(enemies))):
            en = enemies[j]
            base = 120 + j * 8
            e_max = max(1, en.get("maxHp", 1))
            obs[base + 0] = en.get("currentHp", 0) / e_max
            obs[base + 1] = min(1.0, en.get("block", 0) / 100.0)
            obs[base + 2] = 1.0 if en.get("isAlive", False) else 0.0
            obs[base + 3] = 1.0 if en.get("isHittable", False) else 0.0
            obs[base + 4] = 1.0 if en.get("intendsToAttack", False) else 0.0
            obs[base + 5] = min(1.0, en.get("intentDmg", 0) / 30.0)
            obs[base + 6] = min(1.0, en.get("intentHits", 1) / 5.0)
            obs[base + 7] = min(1.0, en.get("totalIncomingDmg", 0) / 50.0)

        # 6. Choices / Card Reward / Rest / Shop (10 choices x 5 features = 50 dims: idx 160..209)
        choices = raw_state.get("choices", [])
        for k in range(min(10, len(choices))):
            ch = choices[k]
            base = 160 + k * 5
            obs[base + 0] = 1.0 if ch.get("isEnabled", False) else 0.0
            obs[base + 1] = min(1.0, ch.get("cost", 0) / 5.0)
            obs[base + 2] = min(1.0, ch.get("damage", 0) / 30.0)
            obs[base + 3] = min(1.0, ch.get("block", 0) / 20.0)
            c_id = str(ch.get("cardId", "")).upper()
            txt = str(ch.get("text", "")).lower()
            obs[base + 4] = 1.0 if ("SKIP" in c_id or "leave" in txt or "skip" in txt) else 0.0

        # 7. Relics (1 dim: idx 210)
        relics = raw_state.get("relics", [])
        obs[210] = min(1.0, len(relics) / 20.0)

        return obs, action_mask

    def calculate_reward(self, raw_state: Dict[str, Any]) -> Tuple[float, bool]:
        """
        Pure, survival-focused reward function requested by the user:
        1. Floor advancement: +1.0 per new floor reached.
        2. Combat won: +1.0 for winning a combat.
        3. HP loss penalty: -0.1 per HP lost.
        4. Death penalty: -10.0 on death.
        The bot learns organically which cards, blocks, and choices lead to deeper runs.
        """
        player = raw_state.get("player", {})
        curr_hp = player.get("currentHp", 80)
        combat_status = raw_state.get("combatStatus", {})
        is_game_over = raw_state.get("isGameOver", False) or (curr_hp <= 0)

        reward = 0.0

        # 1. Floor Progression (Primary Goal: Advance as many floors as possible)
        floor = raw_state.get("floor", 0)
        if floor > self.current_floor:
            reward += 1.0 * (floor - self.current_floor)
            self.current_floor = floor

        # 2. Combat Won
        if "combatsWon" in raw_state and raw_state["combatsWon"] > self.combats_won:
            diff = raw_state["combatsWon"] - self.combats_won
            reward += 1.0 * diff
            self.combats_won = raw_state["combatsWon"]
        elif combat_status.get("combatWon", False):
            reward += 1.0
            self.combats_won += 1

        # 3. Health Loss Penalty (Learn to preserve HP and block incoming damage)
        hp_delta = combat_status.get("hpDelta", 0)
        if hp_delta < 0:
            reward += hp_delta * 0.1
            self.total_damage_taken += abs(hp_delta)

        # 4. Death Penalty
        if is_game_over or combat_status.get("combatLost", False):
            reward -= 10.0

        done = is_game_over
        return reward, done

    def _init_run_tracking(self, initial_state: Dict[str, Any]):
        """Initializes run tracking data structures for a new episode."""
        floor = initial_state.get("floor", 1)
        hp = initial_state.get("player", {}).get("currentHp", 80)
        stype = initial_state.get("screenType", "combat")
        self.current_run_path = [{
            "floor": floor,
            "room": stype,
            "hp": hp
        }]
        self.current_run_choices = []
        self.current_run_cards = []
        self.current_run_actions = []
        self.current_run_hp_history = [{"floor": floor, "hp": hp}]
        self.last_raw_state = initial_state

    def _interpret_and_record_action(self, action_id: int, state: Optional[Dict[str, Any]]):
        """Interprets an action and appends it to choices or combat action history."""
        if not state:
            return
        stype = state.get("screenType", "unknown")
        floor = state.get("floor", 0)

        player = state.get("player", {})
        curr_hp = player.get("currentHp", 80)
        max_hp = player.get("maxHp", 80)
        block = player.get("block", 0)
        energy = player.get("energy", 0)
        enemies = state.get("enemies", [])

        if stype == "combat":
            if action_id == 100:
                threat = sum(e.get("intentDmg", 0) for e in enemies if e.get("intendsToAttack", False) and e.get("isAlive", True))
                if threat > block:
                    thought = f"זיהוי איום התקפה ({threat} נזק) מול {block} מגן. מיציתי אנרגיה ({energy}) ומסיים תור לספיגה."
                else:
                    thought = f"הגנה יציבה ({block} מגן). נוצלה האנרגיה ומסיים תור בבטחה ללא נזק."
                self.current_run_actions.append({
                    "floor": floor,
                    "type": "end_turn",
                    "action": "End Turn",
                    "details": "Ended player turn",
                    "thought": thought
                })
            elif action_id < 50:
                card_idx = action_id // 5
                target_idx = action_id % 5
                hand = state.get("hand", [])
                card_name = hand[card_idx].get("name", f"Card #{card_idx}") if card_idx < len(hand) else f"Card #{card_idx}"
                c_card = hand[card_idx] if card_idx < len(hand) else {}
                target_name = enemies[target_idx].get("name", f"Enemy #{target_idx}") if target_idx < len(enemies) else f"Target #{target_idx}"
                t_enemy = enemies[target_idx] if target_idx < len(enemies) else {}

                c_type = c_card.get("type", "Attack")
                dmg = c_card.get("damage", 0)
                blk = c_card.get("block", 0)
                e_hp = t_enemy.get("currentHp", 99)

                if c_type == "Attack":
                    if e_hp <= dmg and dmg > 0:
                        thought = f"חיסול קריטי: משחק {card_name} ({dmg} נזק) כדי להפיל את {target_name} מיד."
                    else:
                        thought = f"התקפה ממוקדת: משחק {card_name} להורדת {dmg} נזק ל-{target_name} (נותרו {max(0, e_hp - dmg)} HP)."
                elif c_type == "Skill":
                    if blk > 0:
                        thought = f"תמרון הגנתי: משחק {card_name} להעלאת מגן מ-{block} ל-{block + blk} לספיגת התקפות אויב."
                    else:
                        thought = f"מיומנות טקטית: משחק {card_name} לשיפור עמדה וקומבו."
                else:
                    thought = f"העצמת כוח: משחק {card_name} לשדרוג ויכולת מתמשכת לאורך הקרב."

                self.current_run_actions.append({
                    "floor": floor,
                    "type": "play_card",
                    "action": f"Play {card_name}",
                    "card": card_name,
                    "target": target_name,
                    "details": f"Played {card_name} -> {target_name}",
                    "thought": thought
                })
            elif action_id < 100:
                pot_idx = (action_id - 50) // 5
                target_idx = (action_id - 50) % 5
                potions = state.get("potions", [])
                pot_name = potions[pot_idx].get("name", f"Potion #{pot_idx}") if pot_idx < len(potions) else f"Potion #{pot_idx}"
                target_name = enemies[target_idx].get("name", f"Enemy #{target_idx}") if target_idx < len(enemies) else f"Target #{target_idx}"
                thought = f"שימוש בשיקוי חירום: מפעיל {pot_name} על {target_name} להשגת יתרון מיידי."
                self.current_run_actions.append({
                    "floor": floor,
                    "type": "use_potion",
                    "action": f"Use {pot_name}",
                    "potion": pot_name,
                    "target": target_name,
                    "details": f"Used {pot_name} -> {target_name}",
                    "thought": thought
                })
        elif stype == "card_reward":
            choice_idx = action_id - 101 if action_id >= 101 else 0
            choices = state.get("choices", [])
            opts = [c.get("cardId") or c.get("text", f"Card {i}") for i, c in enumerate(choices)]
            chosen = "SKIP"
            if 0 <= choice_idx < len(choices):
                chosen = choices[choice_idx].get("cardId") or choices[choice_idx].get("text", "Unknown")
            if chosen != "SKIP" and "SKIP" not in chosen.upper() and chosen not in self.current_run_cards:
                self.current_run_cards.append(chosen)

            if "SKIP" not in chosen.upper():
                thought = f"בניית חפיסה: הוצעו [{', '.join(opts)}]. בחרתי ב-'{chosen}' לחיזוק הסינרגיה של החפיסה."
            else:
                thought = f"דילוג מחושב: הוצעו [{', '.join(opts)}]. אף קלף לא התאים לאסטרטגיה – דילוג לשמירה על חפיסה ממוקדת."

            self.current_run_choices.append({
                "floor": floor,
                "type": "card_reward",
                "options": opts,
                "chosen": chosen,
                "details": f"Drafted: {chosen}" if "SKIP" not in chosen.upper() else "Skipped Card Reward",
                "thought": thought
            })
        elif stype == "rest_site":
            choice_idx = action_id - 101 if action_id >= 101 else 0
            choices = state.get("choices", [])
            opts = [c.get("text", f"Option {i}") for i, c in enumerate(choices)]
            chosen = choices[choice_idx].get("text", "Rest") if 0 <= choice_idx < len(choices) else "Rest"
            if "REST" in chosen.upper() or "HEAL" in chosen.upper():
                thought = f"מנוחה הכרחית: מד החיים נמוך ({curr_hp}/{max_hp} HP). בחרתי לנוח (+Heal) לקראת הקרבות הבאים."
            else:
                thought = f"שדרוג אסטרטגי: מד החיים יציב ({curr_hp}/{max_hp} HP). בחרתי בשדרוג קלף (Smith) להגדלת כוח הקלפים."

            self.current_run_choices.append({
                "floor": floor,
                "type": "rest_site",
                "options": opts,
                "chosen": chosen,
                "details": f"Rest Site Choice: {chosen}",
                "thought": thought
            })
        elif stype == "shop":
            choice_idx = action_id - 101 if action_id >= 101 else 0
            choices = state.get("choices", [])
            chosen = choices[choice_idx].get("text", "Leave") if 0 <= choice_idx < len(choices) else "Leave"
            if "LEAVE" in chosen.upper():
                thought = "יציאה מהחנות: חיסכון בזהב לקניות קריטיות יותר בהמשך המערכה."
            else:
                thought = f"רכישה בחנות: קניית '{chosen}' לשדרוג מיידי."

            self.current_run_choices.append({
                "floor": floor,
                "type": "shop",
                "chosen": chosen,
                "details": f"Shop Action: {chosen}",
                "thought": thought
            })
        elif stype == "event":
            choice_idx = action_id - 101 if action_id >= 101 else 0
            choices = state.get("choices", [])
            chosen = choices[choice_idx].get("text", f"Option {choice_idx}") if 0 <= choice_idx < len(choices) else f"Option {choice_idx}"
            thought = f"החלטת אירוע: בחרתי באפשרות '{chosen}' לפי מאזן סיכון מול תועלת."
            self.current_run_choices.append({
                "floor": floor,
                "type": "event",
                "chosen": chosen,
                "details": f"Event Selection: {chosen}",
                "thought": thought
            })

    def recover_instance(self, reason: str = "Timeout/Hang") -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Guardian Watchdog: Gracefully recovers an individual game instance when stalled,
        times out, or disconnects without affecting any other concurrent game instances.
        """
        print(f"[Guardian Watchdog] Env {self.agent_id} (Port {self.port}) stalled/disconnected. Reason: {reason}. Commencing auto-recovery...", flush=True)

        # 1. Log incident to data/crashes
        crashes_dir = os.path.join(os.path.dirname(__file__), "data", "crashes")
        os.makedirs(crashes_dir, exist_ok=True)
        incident_file = os.path.join(crashes_dir, f"incident_env_{self.agent_id}_{int(time.time())}.json")
        try:
            with open(incident_file, "w", encoding="utf-8") as f:
                json.dump({
                    "agent_id": self.agent_id,
                    "port": self.port,
                    "timestamp": datetime.now().isoformat(),
                    "reason": str(reason),
                    "last_known_state": self.last_raw_state,
                    "current_floor": self.current_floor
                }, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

        # 2. Kill the stuck game process
        if self.proc:
            try:
                self.proc.kill()
                self.proc.wait(timeout=2.0)
            except Exception:
                pass

        # 3. Clean up existing sockets
        try:
            if self.file_stream:
                self.file_stream.close()
            if self.sock:
                self.sock.close()
        except Exception:
            pass
        self.file_stream = None
        self.sock = None

        time.sleep(1.5)

        # 4. Relaunch SlayTheSpire2.exe on this port
        print(f"[Guardian Watchdog] Env {self.agent_id} relaunching game process on port {self.port}...", flush=True)
        self.start_game_process()

        # 5. Reconnect to the mod
        print(f"[Guardian Watchdog] Env {self.agent_id} reconnecting to mod...", flush=True)
        self.connect(timeout=90.0)

        # 6. Reset to get initial observation of fresh run
        obs, mask, raw_state = self.reset()
        print(f"[Guardian Watchdog] Env {self.agent_id} successfully recovered and back in action!", flush=True)
        return obs, mask, raw_state

    def reset(self) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Awaits next game state to start an episode."""
        if self.sock:
            self.sock.settimeout(300.0) # Generous timeout during episode startup
        raw_state = self.receive_observation()
        if self.sock:
            self.sock.settimeout(60.0)
        obs, action_mask = self.format_obs(raw_state)
        self.current_floor = raw_state.get("floor", 0)
        self.last_player_hp = raw_state.get("player", {}).get("currentHp", 80)
        self._init_run_tracking(raw_state)
        return obs, action_mask, raw_state

    def step(self, action_id: int) -> Tuple[np.ndarray, float, bool, bool, np.ndarray, Dict[str, Any]]:
        """Executes action with automatic Guardian Watchdog self-healing."""
        try:
            self._interpret_and_record_action(action_id, self.last_raw_state)
            self.send_action(action_id)
            raw_state = self.receive_observation()
            reward, done = self.calculate_reward(raw_state)
        except (socket.timeout, ConnectionResetError, BrokenPipeError, ConnectionError, OSError, json.JSONDecodeError) as e:
            obs, mask, raw_state = self.recover_instance(reason=str(e))
            # Return terminal signal so the vectorized environment resets this slot smoothly
            return obs, 0.0, True, False, mask, raw_state

        floor = raw_state.get("floor", self.current_floor)
        screen_type = raw_state.get("screenType", "unknown")
        curr_hp = raw_state.get("player", {}).get("currentHp", self.last_player_hp)

        # Track HP trajectory
        if not self.current_run_hp_history or self.current_run_hp_history[-1]["hp"] != curr_hp:
            self.current_run_hp_history.append({"floor": floor, "hp": curr_hp})

        # Track room and floor progression in path
        if not self.current_run_path or self.current_run_path[-1]["floor"] != floor or self.current_run_path[-1]["room"] != screen_type:
            self.current_run_path.append({
                "floor": floor,
                "room": screen_type,
                "hp": curr_hp
            })

        self.last_raw_state = raw_state

        if done:
            if "combatsWon" in raw_state and raw_state["combatsWon"] > self.combats_won:
                self.combats_won = raw_state["combatsWon"]
            terminal_info = dict(raw_state)
            terminal_info["total_damage_taken"] = self.total_damage_taken
            terminal_info["combats_won"] = self.combats_won
            terminal_info["is_victory"] = bool(raw_state.get("isVictory", False))
            terminal_info["run_trace"] = {
                "path": list(self.current_run_path),
                "choices": list(self.current_run_choices),
                "cards": list(self.current_run_cards),
                "actions": list(self.current_run_actions[-60:]),
                "hp_history": list(self.current_run_hp_history)
            }

            # Await the initial observation of the new episode
            if self.sock:
                self.sock.settimeout(120.0)
            try:
                next_raw_state = self.receive_observation()
            except (socket.timeout, ConnectionResetError, BrokenPipeError, ConnectionError, OSError) as e:
                obs, mask, next_raw_state = self.recover_instance(reason=f"Post-run restart: {e}")
                return obs, reward, True, False, mask, terminal_info

            if self.sock:
                self.sock.settimeout(60.0)

            obs, action_mask = self.format_obs(next_raw_state)
            self.current_floor = next_raw_state.get("floor", 1)
            self.last_player_hp = next_raw_state.get("player", {}).get("currentHp", 80)
            self.combats_won = 0
            self.total_damage_taken = 0
            self._init_run_tracking(next_raw_state)
            return obs, reward, True, False, action_mask, terminal_info

        obs, action_mask = self.format_obs(raw_state)
        return obs, reward, False, False, action_mask, raw_state

    def close(self):
        """Closes socket and terminates game process."""
        try:
            if self.file_stream:
                self.file_stream.close()
            if self.sock:
                self.sock.close()
        except:
            pass
        if self.proc:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2.0)
            except:
                self.proc.kill()


class STS2VecEnv:
    """
    Vectorized environment running up to N (e.g. 10) Slay the Spire 2 instances concurrently.
    Supports running a subset of instances with visible game windows for real-time viewing.
    """
    def __init__(self, num_envs: int = 10, base_port: int = 5100, ascension: int = 0, headless: bool = True, visible_envs: int = 0, launch_games: bool = True):
        self.num_envs = num_envs
        self.envs = []
        self._last_live_dump = 0.0
        for i in range(num_envs):
            is_headless = headless and not (i < visible_envs)
            self.envs.append(
                STS2Env(port=base_port + i, agent_id=i, ascension=ascension, headless=is_headless, launch_game=launch_games)
            )

    def _dump_live_state(self, info_list: List[Dict[str, Any]]):
        """Atomically saves real-time state of all running game instances for the live dashboard."""
        now = time.time()
        if now - self._last_live_dump < 0.4:
            return
        self._last_live_dump = now

        live_data = []
        for i, (info, env) in enumerate(zip(info_list, self.envs)):
            player = info.get("player", {})
            curr_hp = player.get("currentHp", env.last_player_hp)
            max_hp = max(1, player.get("maxHp", 80))
            block = player.get("block", 0)
            energy = player.get("energy", 0)
            max_energy = player.get("maxEnergy", 3)
            gold = player.get("gold", 0)
            floor = info.get("floor", env.current_floor)
            act = info.get("act", 1)
            screen_type = info.get("screenType", "combat")
            character = info.get("character", "Ironclad")
            relics = info.get("relics", [])
            enemies = info.get("enemies", [])

            last_act_text = env.current_run_actions[-1]["details"] if env.current_run_actions else "אימון פעיל..."
            last_thought = env.current_run_actions[-1].get("thought", "מתכנן מהלך הבא...") if env.current_run_actions else "מתכנן מהלך..."

            active_enemies = [
                {
                    "name": e.get("name", "Enemy"),
                    "hp": e.get("currentHp", 0),
                    "max_hp": max(1, e.get("maxHp", 1)),
                    "intent_dmg": e.get("intentDmg", 0),
                    "intends_to_attack": e.get("intendsToAttack", False)
                }
                for e in enemies if e.get("isAlive", True)
            ]

            live_data.append({
                "agent_id": env.agent_id,
                "port": env.port,
                "character": character,
                "floor": floor,
                "act": act,
                "screen_type": screen_type,
                "hp": curr_hp,
                "max_hp": max_hp,
                "block": block,
                "energy": energy,
                "max_energy": max_energy,
                "gold": gold,
                "relics_count": len(relics),
                "last_action": last_act_text,
                "thought": last_thought,
                "enemies": active_enemies,
                "combats_won": env.combats_won,
                "updated_at": now
            })

        try:
            tmp_path = LIVE_AGENTS_PATH + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(live_data, f, ensure_ascii=False)
            os.replace(tmp_path, LIVE_AGENTS_PATH)
        except Exception:
            pass

    @staticmethod
    def cleanup_orphaned_processes():
        """Terminates any existing orphaned SlayTheSpire2.exe processes to free TCP ports."""
        try:
            if sys.platform == "win32":
                subprocess.run(
                    ["powershell", "-Command", "Get-Process -Name *SlayTheSpire2* -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5
                )
        except Exception:
            pass

    def start_and_connect(self):
        """Starts all game instances and connects sockets in parallel."""
        ensure_mod_installed()
        if any(e.launch_game for e in self.envs):
            self.cleanup_orphaned_processes()
            time.sleep(1.0)

        print(f"[STS2VecEnv] Starting {self.num_envs} game instances...")
        for env in self.envs:
            env.start_game_process()
            time.sleep(1.0)

        print(f"[STS2VecEnv] Connecting sockets for {self.num_envs} environments in parallel...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, self.num_envs)) as executor:
            futures = [executor.submit(env.connect) for env in self.envs]
            for f in futures:
                f.result()
        print(f"[STS2VecEnv] All {self.num_envs} environments connected and ready!")

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        """Resets all environments in parallel and returns batched observations and action masks."""
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, self.num_envs)) as executor:
            futures = [executor.submit(env.reset) for env in self.envs]
            results = [f.result() for f in futures]

        obs_list = [r[0] for r in results]
        mask_list = [r[1] for r in results]
        info_list = [r[2] for r in results]
        self._dump_live_state(info_list)
        return np.array(obs_list, dtype=np.float32), np.array(mask_list, dtype=bool)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """
        Executes batched actions across all environments in parallel with watchdog protection.
        """
        def _step_single(item):
            i, env = item
            try:
                return env.step(actions[i])
            except Exception as e:
                print(f"[Guardian Watchdog] Exception in Env {i}: {e}. Triggering auto-recovery...", flush=True)
                obs, mask, raw_state = env.recover_instance(reason=f"Vector worker exception: {e}")
                return obs, 0.0, True, False, mask, raw_state

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, self.num_envs)) as executor:
            results = list(executor.map(_step_single, enumerate(self.envs)))

        obs_list = [r[0] for r in results]
        reward_list = [r[1] for r in results]
        done_list = [r[2] for r in results]
        mask_list = [r[4] for r in results]
        info_list = [r[5] for r in results]

        self._dump_live_state(info_list)

        return (
            np.array(obs_list, dtype=np.float32),
            np.array(reward_list, dtype=np.float32),
            np.array(done_list, dtype=bool),
            np.zeros(self.num_envs, dtype=bool),
            np.array(mask_list, dtype=bool),
            info_list
        )


    def close(self):
        """Closes all environments."""
        for env in self.envs:
            env.close()


class MockSTS2Env:
    """
    Zero-install lightweight Slay the Spire 2 combat simulator implementing the exact
    211-dim observation space and 111-dim legal action mask for demo & CI verification.
    """
    def __init__(self, agent_id: int = 0, ascension: int = 0, seed: Optional[int] = None):
        self.agent_id = agent_id
        self.ascension = ascension
        self.rng = np.random.default_rng(seed if seed is not None else 42 + agent_id)
        self.total_damage_taken = 0
        self.combats_won = 0
        self.reset()

    def _build_obs_and_mask(self) -> Tuple[np.ndarray, np.ndarray]:
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0] = self.hp / 80.0
        obs[1] = self.block / 30.0
        obs[2] = self.energy / 3.0
        obs[3] = self.floor / 50.0
        obs[4] = self.enemy_hp / 60.0
        obs[5] = self.enemy_intent_dmg / 25.0
        mask = np.zeros(TOTAL_ACTIONS, dtype=bool)
        if self.energy >= 1:
            mask[0] = True  # Strike -> Enemy 0
            mask[5] = True  # Defend -> Self/Enemy 0
        if self.energy >= 2:
            mask[10] = True  # Bash -> Enemy 0
        mask[100] = True  # End Turn is always legal
        return obs, mask

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        self.hp = 80
        self.block = 0
        self.energy = 3
        self.floor = 1
        self.enemy_hp = int(self.rng.integers(24, 42))
        self.enemy_intent_dmg = int(self.rng.integers(6, 13))
        self.total_damage_taken = 0
        self.combats_won = 0
        self.steps = 0
        return self._build_obs_and_mask()

    def step(self, action_id: int) -> Tuple[np.ndarray, float, bool, bool, np.ndarray, Dict[str, Any]]:
        self.steps += 1
        reward = 0.0
        if action_id == 0 and self.energy >= 1:
            self.energy -= 1
            self.enemy_hp = max(0, self.enemy_hp - 6)
            reward += 0.25
        elif action_id == 5 and self.energy >= 1:
            self.energy -= 1
            self.block += 5
            reward += 0.15
        elif action_id == 10 and self.energy >= 2:
            self.energy -= 2
            self.enemy_hp = max(0, self.enemy_hp - 12)
            reward += 0.45
        else:
            dmg = max(0, self.enemy_intent_dmg - self.block)
            self.hp = max(0, self.hp - dmg)
            self.total_damage_taken += dmg
            reward -= dmg * 0.08
            self.block = 0
            self.energy = 3
            self.enemy_intent_dmg = int(self.rng.integers(6, 15))

        done = False
        is_victory = False
        if self.enemy_hp <= 0:
            self.combats_won += 1
            self.floor += 1
            reward += 3.0
            if self.floor > 16:
                done = True
                is_victory = True
                reward += 15.0
            else:
                self.enemy_hp = int(self.rng.integers(26, 48) + self.floor * 2)
                self.energy = 3
                self.block = 0
        elif self.hp <= 0 or self.steps >= 160:
            done = True
            reward -= 5.0

        info = {
            "floor": self.floor,
            "act": 1 if self.floor <= 16 else 2,
            "screenType": "combat",
            "player": {"name": "Ironclad", "currentHp": self.hp, "maxHp": 80},
            "character": "Ironclad",
            "ascension": self.ascension,
            "combats_won": self.combats_won,
            "total_damage_taken": self.total_damage_taken,
            "is_victory": is_victory,
            "relics": [{"id": "BurningBlood"}],
            "combatStatus": {"combatWon": is_victory},
            "run_trace": {"path": [], "choices": [], "cards": [], "hp_history": [self.hp], "actions": []},
        }
        if done:
            obs, mask = self.reset()
        else:
            obs, mask = self._build_obs_and_mask()
        return obs, float(reward), done, False, mask, info


class MockSTS2VecEnv:
    """Vectorized zero-install wrapper around MockSTS2Env matching STS2VecEnv's API."""
    def __init__(self, num_envs: int = 4, ascension: int = 0):
        self.num_envs = num_envs
        self.envs = [MockSTS2Env(agent_id=i, ascension=ascension) for i in range(num_envs)]

    def start_and_connect(self):
        return None

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        res = [env.reset() for env in self.envs]
        return np.stack([r[0] for r in res]), np.stack([r[1] for r in res])

    def step(self, actions: np.ndarray):
        obs_list, rew_list, done_list, trunc_list, mask_list, info_list = [], [], [], [], [], []
        for env, act in zip(self.envs, actions):
            o, r, d, tr, m, info = env.step(int(act))
            obs_list.append(o)
            rew_list.append(r)
            done_list.append(d)
            trunc_list.append(tr)
            mask_list.append(m)
            info_list.append(info)
        return (
            np.stack(obs_list),
            np.array(rew_list, dtype=np.float32),
            np.array(done_list, dtype=bool),
            np.array(trunc_list, dtype=bool),
            np.stack(mask_list),
            info_list,
        )

    def close(self):
        return None
