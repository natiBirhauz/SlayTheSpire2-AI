# Slay the Spire 2 AI — Maskable PPO + C# Game Mod + Live Telemetry

An end-to-end **Reinforcement Learning** and **live game-modding** system that trains a **Maskable Actor-Critic (PPO)** agent to play *Slay the Spire 2* (Godot / .NET 9) across parallel headless game instances, complete with a self-healing 24/7 supervisor and real-time web telemetry dashboard.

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

## Roadmap
- Learned map-node pathing policy (currently delegated to AutoSlay traversal).
- Richer card-text & shop/event cost embeddings in the observation vector.
- Large-scale benchmark comparing Random Legal Policy vs. Maskable PPO across 100k+ timesteps.
