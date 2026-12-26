# Slay the Spire 2 AI — Neural Network RL Agent (Maskable PPO + C# Mod)

![9 Parallel Slay the Spire 2 Instances Played Simultaneously by the PyTorch Neural Network](docs/multi-window-gameplay.png)
*Live capture: 9 simultaneous Slay the Spire 2 instances tiled in a 3×3 grid, all actively playing combat turns in real time via our C# (.NET 9) mod & PyTorch Maskable PPO agent.*

## Project Goal
The goal of this project is to **build and train a neural network from scratch that learns how to play *Slay the Spire 2*** on a specific pinned game build (Godot / .NET 9) — directly inside the real game engine across **4 to 14 parallel game windows**, with zero hand-coded combat heuristics.

---

## How the Agent Trains (In 4 Simple Steps)

1. **Read the Game (`RLAgentMod` in C#):** Our custom `.NET 9` mod hooks into *Slay the Spire 2* and extracts a 211-number snapshot of the current screen (HP, Energy, Block, Hand cards, Enemies & intents, Relics, Floor) plus a 111-bit **legal action mask** (which cards/potions/choices are actually playable right now).
2. **Choose a Move (`MaskableActorCritic` in PyTorch):** The neural network reads those 211 numbers, blocks every illegal move with `-1e9`, and picks the best legal move.
3. **Play & Score Reward:** The C# mod executes the chosen move in the real game and sends back the next state + reward (positive for dealing damage, winning combats, climbing floors, and winning the run; negative for losing HP or dying).
4. **Learn Across Parallel Games (PPO + Spire-ELO):** Every 128 steps across 4–14 concurrent game instances, **Maskable PPO** updates the network weights using Generalized Advantage Estimation (GAE). Progress is tracked live on our **Spire-ELO** ladder (`L0` Baseline → `L1` Act I Survival → `L2` Mid-Game → `L3` Synergies → `L4` High Ascension → `L5` Spire Summit).

### Supported Heroes
- **Currently Training:** **Ironclad** (Ascension 0 baseline, configurable via `--ascension 0..20`).
- **Planned Expansion:** Silent, Regent, Necrobinder, and Defect once Ironclad achieves consistent Act I–III mastery.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Godot["Slay the Spire 2 (N Headless/Visible Instances)"]
        Mod["RLAgentMod (C# .NET 9)<br/>RLController + GameStateExtractor"]
        TCP["Loopback TCP JSON Server<br/>127.0.0.1:5100+i"]
        Mod --> TCP
    end

    subgraph Python["Python RL Engine"]
        Env["STS2VecEnv / MockSTS2VecEnv<br/>211-dim Obs + 111-dim Legal Mask"]
        PPO["MaskableActorCritic + PPO<br/>PyTorch GAE + Clipped Surrogate"]
        Log["RunLogger<br/>SQLite + Atomic JSON + Spire-ELO"]
        Env <--> PPO
        PPO --> Log
    end

    subgraph UI["Live Observability"]
        Dash["dashboard_server.py (127.0.0.1:8050)<br/>dashboard.html + Chart.js"]
        Meta["research_agent.py<br/>Telemetry Diagnostics"]
    end

    TCP <-->|"Newline JSON (obs -> action_id 0..110)"| Env
    Log --> Dash
    Log --> Meta
```

---

## Live Telemetry Dashboard

![Slay the Spire 2 AI Live Telemetry Dashboard](docs/dashboard-preview.png)

> The dashboard tracks real-time Spire-ELO (`L0`–`L5`), parallel game instances (`HP`, `Energy`, `Block`, enemy intent, agent reasoning), Chart.js learning curves, and full per-run combat traces. It can also be deployed statically to Vercel (`vercel.json` routes `/` → `/dashboard.html`).

---

## Neural Network & Maskable PPO Architecture

The agent uses a **Maskable Actor-Critic (`MaskableActorCritic`)** network in PyTorch (`sts2_model.py`, **201,328 trainable parameters**) trained with Clipped Proximal Policy Optimization (PPO) and Generalized Advantage Estimation (GAE):

| Component | Layer Specification | Dimensions | Activation / Norm |
| :--- | :--- | :--- | :--- |
| **Input State** | Encoded game observation (HP, Block, Energy, Hand, Enemies, Relics, Floor) | `211` | Normalized floats |
| **Shared Encoder (Hidden Layer 1)** | `Linear(211, 256)` + `LayerNorm(256)` | `211 → 256` | `ReLU` |
| **Shared Encoder (Hidden Layer 2)** | `Linear(256, 256)` + `LayerNorm(256)` | `256 → 256` | `ReLU` |
| **Actor (Policy) Head** | `Linear(256, 128)` → `ReLU` → `Linear(128, 111)` | `256 → 128 → 111` | `-1e9` Legal Mask + `Categorical` |
| **Critic (Value) Head** | `Linear(256, 128)` → `ReLU` → `Linear(128, 1)` | `256 → 128 → 1` | Linear scalar `V(s)` |

### PPO Hyperparameters & Scaling Presets

| Hyperparameter | Default Value | Description |
| :--- | :--- | :--- |
| **Optimizer** | `Adam (lr=3e-4, eps=1e-5)` | Gradient norm clipped at `0.5` |
| **Rollout Steps (`T`)** | `128` (`160` on `max`) | Steps collected per environment per update |
| **Mini-Batch Size** | `64` (`128` on `max`) | Shuffled mini-batch size per SGD step |
| **PPO Update Epochs** | `4` | Optimization passes over each rollout buffer |
| **Discount (`γ`) / GAE (`λ`)** | `0.99` / `0.95` | Exact terminal episode masking (`1 - done[t]`) |
| **Clip Coef (`ε`)** | `0.20` | Applied to both Policy & Value losses |
| **Entropy / Value Coef** | `0.01` / `0.50` | Encourages exploration & stabilizes critic |
| **Parallel Presets** | `low` (4) · `medium` (8) · `high` (11) · `max` (14) | Concurrent headless Godot game instances |

---

## Engineering Highlights

- **Custom C# .NET 9 Game Mod (`RLAgentMod`):** Hooks directly into internal Godot/.NET game managers (`CombatManager`, `RunManager`, `CardCmd`, `PlayerCmd`) to extract structured combat/map state and execute actions over loopback TCP.
- **Strict Action Masking (111 Discrete Actions):**
  - `0–49`: Play Card `0..9` targeting Enemy `0..4`
  - `50–99`: Use Potion `0..9` targeting Enemy `0..4`
  - `100`: End Turn
  - `101–110`: Non-combat choices (Card Rewards, Rest Sites, Shops, Events)
  - Illegal actions receive `-1e9` logit masking before Softmax so the agent never wastes gradient steps on invalid moves.
- **Multi-Instance Headless Orchestration:** Runs 4–14 parallel game processes (`--headless --rendering-driver dummy --audio-driver Dummy`) with per-instance crash recovery (`Guardian Watchdog`) and a 24/7 `supervisor.py`.
- **Spire-ELO & Live Telemetry Dashboard:** Tracks Elo progression (`L0`–`L5`), learning curves, HP efficiency, and run traces in SQLite + atomic JSON snapshots.

---

## Quick Start

### 1. Zero-Install Demo Mode (No Game Required — 30 Seconds)
Verify the full Maskable PPO training loop and live dashboard using the built-in `MockSTS2VecEnv` simulator:

```bash
pip install -r requirements.txt
python run.py demo
```

Or run headless mock training directly:
```bash
python train.py --mock --num-envs 4 --rollout-steps 64 --total-timesteps 2048
```

### 2. Run Automated Tests
```bash
pytest -v
```

### 3. Full Live Training (Requires Slay the Spire 2 + .NET 9 SDK)
1. Copy `.env.example` to `.env` and set `STS2_GAME_DIR` to your game folder.
2. Build the C# mod:
   ```bash
   dotnet build RLAgentMod/RLAgentMod.csproj -p:STS2GameDir="C:\Path\To\SlayTheSpire2"
   ```
3. Launch training + dashboard:
   ```bash
   python run.py all --preset medium --watch 1
   ```

---

## Future Roadmap
1. **Multi-Window Visual Benchmark:** Capture & publish a 9-window parallel live gameplay showcase alongside a 100k+ step benchmark comparing **Random Legal Policy vs. Maskable PPO** (Mean Floor, Combats Won, HP Efficiency, Spire-ELO).
2. **Learned Map Pathing:** Replace the current AutoSlay map-node traversal with a dedicated policy head so the neural network chooses elite/campfire/shop routes strategically.
3. **Multi-Hero Support:** Extend observation encodings and curriculum training beyond **Ironclad** to the full *Slay the Spire 2* hero roster.
4. **Richer Deck, Shop & Event Embeddings:** Encode full draw/discard pile composition, card upgrade status, and shop/event costs/effects instead of basic slot indices.
5. **Ascension Climbing (A1 → A20):** Progressive curriculum learning unlocking higher Ascension levels automatically as Spire-ELO crosses stage thresholds.
