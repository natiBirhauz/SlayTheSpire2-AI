import argparse
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from sts2_env import STS2VecEnv, MockSTS2VecEnv, OBS_DIM, TOTAL_ACTIONS
from sts2_model import MaskableActorCritic
from run_logger import RunLogger, get_elo_tier

def compute_gae(
    reward_buf: torch.Tensor,
    value_buf: torch.Tensor,
    done_buf: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes Generalized Advantage Estimation (GAE) with exact terminal masking (done_buf[t])."""
    rollout_steps = reward_buf.shape[0]
    advantages = torch.zeros_like(reward_buf)
    lastgaelam = torch.zeros_like(next_value)
    for t in reversed(range(rollout_steps)):
        nextnonterminal = 1.0 - done_buf[t]
        nextvalues = next_value if t == rollout_steps - 1 else value_buf[t + 1]
        delta = reward_buf[t] + gamma * nextvalues * nextnonterminal - value_buf[t]
        advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
    returns = advantages + value_buf
    return advantages, returns


def train(
    num_envs: int = 10,
    base_port: int = 5100,
    ascension: int = 0,
    total_timesteps: int = 100_000,
    rollout_steps: int = 128,
    batch_size: int = 64,
    update_epochs: int = 4,
    lr: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    ent_coef: float = 0.01,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    headless: bool = True,
    visible_envs: int = 0,
    launch_games: bool = True,
    checkpoint_dir: str = "checkpoints",
    use_mock: bool = False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Training] Using computation device: {device}")
    os.makedirs(checkpoint_dir, exist_ok=True)

    logger = RunLogger()
    print("[Training] RunLogger initialized.")

    # Initialize Vectorized Environment (real Godot game mod or zero-install Mock simulator)
    if use_mock:
        vec_env = MockSTS2VecEnv(num_envs=num_envs, ascension=ascension)
        print(f"[Training] Running in MOCK simulation mode with {num_envs} virtual environments.")
    else:
        vec_env = STS2VecEnv(
            num_envs=num_envs,
            base_port=base_port,
            ascension=ascension,
            headless=headless,
            visible_envs=visible_envs,
            launch_games=launch_games
        )
        print(f"[Training] Connecting to {num_envs} game instances...")
        vec_env.start_and_connect()

    # Initialize Model & Optimizer
    model = MaskableActorCritic(obs_dim=OBS_DIM, action_dim=TOTAL_ACTIONS).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    # Resume from existing checkpoint if available (skip in mock mode)
    global_step = 0
    start_update = 1
    ckpt_path = os.path.join(checkpoint_dir, "sts2_agent_latest.pt")
    if not use_mock and os.path.exists(ckpt_path):
        try:
            print(f"[Training] Found existing checkpoint at {ckpt_path}. Restoring model and optimizer weights...")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(ckpt["model_state"])
            if "optimizer_state" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            global_step = ckpt.get("global_step", 0)
            start_update = ckpt.get("update", 0) + 1
            tier_info = get_elo_tier(logger.current_elo)
            print(f"[Training] Resuming from Step {global_step} (Update {start_update}). Spire-ELO: {logger.current_elo:.1f} ({tier_info['badge']})")
        except Exception as e:
            print(f"[Training] Warning loading checkpoint ({e}). Starting fresh.")

    # Rollout Storage Buffers
    obs_buf = torch.zeros((rollout_steps, num_envs, OBS_DIM), dtype=torch.float32, device=device)
    mask_buf = torch.zeros((rollout_steps, num_envs, TOTAL_ACTIONS), dtype=torch.bool, device=device)
    action_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.long, device=device)
    logprob_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
    reward_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
    done_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
    value_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)

    # Start Environment
    print("[Training] Resetting environments to obtain initial observations...")
    curr_obs_np, curr_mask_np = vec_env.reset()
    curr_obs = torch.as_tensor(curr_obs_np, dtype=torch.float32, device=device)
    curr_mask = torch.as_tensor(curr_mask_np, dtype=torch.bool, device=device)

    def describe_action(action_id: int, info: dict = None) -> str:
        if action_id == 100:
            return "End Turn"
        elif action_id < 50:
            card_idx = action_id // 5
            target_idx = action_id % 5
            card_name = ""
            if info and "hand" in info and card_idx < len(info["hand"]):
                c = info["hand"][card_idx]
                card_name = f" [{c.get('name', '')} (Dmg:{c.get('damage', 0)} Blk:{c.get('block', 0)})]"
            return f"Play Card #{card_idx}{card_name} -> Target #{target_idx}"
        elif action_id < 100:
            pot_idx = (action_id - 50) // 5
            target_idx = (action_id - 50) % 5
            return f"Use Potion #{pot_idx} -> Target #{target_idx}"
        else:
            choice_idx = action_id - 101
            choice_text = ""
            if info and "choices" in info and choice_idx < len(info["choices"]):
                ch = info["choices"][choice_idx]
                choice_text = f" [{ch.get('text', '')}]"
            return f"Choice #{choice_idx}{choice_text}"

    start_time = time.time()
    session_steps = 0
    num_updates = max(1, total_timesteps // (rollout_steps * num_envs))
    final_update = start_update + num_updates - 1
    ep_returns = np.zeros(num_envs, dtype=np.float32)

    recent_returns = []
    recent_floors = []
    recent_wins = []

    print(f"[Training] Beginning Maskable PPO training for {total_timesteps} timesteps ({num_updates} PPO updates)...", flush=True)

    for update in range(start_update, final_update + 1):
        # 1. Collect Rollout
        for step in range(rollout_steps):
            global_step += num_envs
            session_steps += num_envs
            obs_buf[step] = curr_obs
            mask_buf[step] = curr_mask

            with torch.no_grad():
                action, logprob, _, value = model.get_action_and_value(curr_obs, curr_mask)
                value_buf[step] = value
            action_buf[step] = action
            logprob_buf[step] = logprob

            # Step Environment
            action_np = action.cpu().numpy()
            next_obs_np, reward_np, done_np, _, next_mask_np, infos = vec_env.step(action_np)

            # Live Step Feedback (Real-time card playing visibility)
            action_desc = describe_action(int(action_np[0]), infos[0] if infos else None)
            p_hp = infos[0].get("player", {}).get("currentHp", "?") if infos else "?"
            floor = infos[0].get("floor", "?") if infos else "?"
            stype = infos[0].get("screenType", "") if infos else ""
            print(f"[Step {global_step}] Env 0 ({stype}) -> {action_desc} | HP: {p_hp} | Floor: {floor} | Reward: {reward_np[0]:+.2f}", flush=True)


            reward_buf[step] = torch.as_tensor(reward_np, dtype=torch.float32, device=device)
            done_buf[step] = torch.as_tensor(done_np, dtype=torch.float32, device=device)
            ep_returns += reward_np

            curr_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
            curr_mask = torch.as_tensor(next_mask_np, dtype=torch.bool, device=device)


            # Record completed runs
            for env_i, (done, info) in enumerate(zip(done_np, infos)):
                if done:
                    floor = info.get("floor", 1)
                    player = info.get("player", {})
                    relics = [r.get("id") for r in info.get("relics", [])]
                    combat_stat = info.get("combatStatus", {})
                    # True Spire Victory only upon defeating the final boss (Act 3 / Floor 50+)
                    is_victory = bool(info.get("is_victory", False) or info.get("isVictory", False))
                    if not is_victory and floor >= 50 and combat_stat.get("combatWon", False):
                        is_victory = True

                    combats_won_count = int(info.get("combats_won", info.get("combatsWon", vec_env.envs[env_i].combats_won)))

                    recent_floors.append(floor)
                    recent_wins.append(1.0 if is_victory else 0.0)

                    char_name = str(info.get("character") or player.get("name") or "Ironclad")
                    run_ascension = info.get("ascension", ascension)
                    run_trace = info.get("run_trace", {})
                    run_total_reward = float(ep_returns[env_i])
                    ep_returns[env_i] = 0.0
                    logger.log_run(
                        agent_id=env_i,
                        character=char_name,
                        floor=floor,
                        act=info.get("act", 1),
                        hp_lost=info.get("total_damage_taken", vec_env.envs[env_i].total_damage_taken),
                        combats_won=combats_won_count,
                        victory=is_victory,
                        relics=relics,
                        total_reward=run_total_reward,
                        ascension=run_ascension,
                        path=run_trace.get("path", []),
                        choices=run_trace.get("choices", []),
                        cards=run_trace.get("cards", []),
                        hp_history=run_trace.get("hp_history", []),
                        actions=run_trace.get("actions", [])
                    )

        # 2. Compute GAE Advantages (fixed terminal masking using done_buf[t])
        with torch.no_grad():
            _, next_value = model.forward(curr_obs, curr_mask)
            advantages, returns = compute_gae(
                reward_buf, value_buf, done_buf, next_value, gamma=gamma, gae_lambda=gae_lambda
            )

        # Flatten batch
        b_obs = obs_buf.reshape(-1, OBS_DIM)
        b_masks = mask_buf.reshape(-1, TOTAL_ACTIONS)
        b_logprobs = logprob_buf.reshape(-1)
        b_actions = action_buf.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = value_buf.reshape(-1)

        # Normalize advantages
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        # 3. PPO Optimization Epochs
        batch_count = b_obs.shape[0]
        inds = np.arange(batch_count)

        pg_losses, v_losses, ent_losses = [], [], []

        for epoch in range(update_epochs):
            np.random.shuffle(inds)
            for start in range(0, batch_count, batch_size):
                end = start + batch_size
                m_inds = inds[start:end]

                _, newlogprob, entropy, newvalue = model.get_action_and_value(
                    b_obs[m_inds], b_masks[m_inds], b_actions[m_inds]
                )

                logratio = newlogprob - b_logprobs[m_inds]
                ratio = logratio.exp()

                # Policy Loss with PPO clipping
                mb_adv = b_advantages[m_inds]
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value Loss with clipping
                v_loss_unclipped = (newvalue - b_returns[m_inds]) ** 2
                v_clipped = b_values[m_inds] + torch.clamp(newvalue - b_values[m_inds], -clip_coef, clip_coef)
                v_loss_clipped = (v_clipped - b_returns[m_inds]) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                # Entropy Loss
                entropy_loss = entropy.mean()

                # Total Loss
                loss = pg_loss - ent_coef * entropy_loss + v_loss * vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                ent_losses.append(entropy_loss.item())

        # 4. Metrics & Logging
        avg_ret = float(reward_buf.sum(dim=0).mean().item())
        recent_returns.append(avg_ret)
        win_rate = float(np.mean(recent_wins[-50:])) if recent_wins else 0.0
        avg_floor = float(np.mean(recent_floors[-50:])) if recent_floors else 1.0

        p_loss_mean = float(np.mean(pg_losses))
        v_loss_mean = float(np.mean(v_losses))
        ent_mean = float(np.mean(ent_losses))

        hp_lost_avg = float(np.mean([e.total_damage_taken for e in vec_env.envs])) if vec_env.envs else 0.0
        logger.log_training_step(
            step=global_step,
            episode_return=avg_ret,
            win_rate=win_rate,
            avg_floor=avg_floor,
            hp_lost_avg=hp_lost_avg,
            policy_loss=p_loss_mean,
            value_loss=v_loss_mean,
            entropy=ent_mean
        )

        sps = int(session_steps / max(1e-3, time.time() - start_time))
        tier_info = get_elo_tier(logger.current_elo)
        print(f"[Update {update}/{final_update}] Step: {global_step} | Return: {avg_ret:.2f} | WinRate: {win_rate*100:.1f}% | AvgFloor: {avg_floor:.1f} | Spire-ELO: {logger.current_elo:.1f} ({tier_info['badge']}) | SPS: {sps}")

        # Checkpoint Model (skip overwriting real checkpoints in mock mode)
        if not use_mock and (update % 5 == 0 or update == final_update):
            ckpt_path = os.path.join(checkpoint_dir, "sts2_agent_latest.pt")
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "global_step": global_step,
                "update": update
            }, ckpt_path)
            print(f"[Checkpoint] Saved model checkpoint to {ckpt_path}")

    vec_env.close()
    print("[Training] Training completed successfully!")

PRESETS = {
    "low": {
        "num_envs": 4,
        "rollout_steps": 128,
        "batch_size": 64,
        "desc": "עומס נמוך - 4 משחקים ברקע (~20% CPU, מומלץ לעבודה כבדה/עריכה/גיימינג במקביל)"
    },
    "medium": {
        "num_envs": 8,
        "rollout_steps": 128,
        "batch_size": 64,
        "desc": "עומס בינוני - 8 משחקים ברקע (~45% CPU, מאוזן לחלוטין לעבודה יומיומית וגלישה חלקה)"
    },
    "high": {
        "num_envs": 11,
        "rollout_steps": 128,
        "batch_size": 64,
        "desc": "עומס גבוה - 11 משחקים ברקע (~70% CPU, אימון מואץ בזמן הפסקה מהמחשב)"
    },
    "max": {
        "num_envs": 14,
        "rollout_steps": 160,
        "batch_size": 128,
        "desc": "עומס מקסימלי - 14 משחקים ברקע (~85-90% CPU, מצב לילה / שינה למקסימום תפוקת צעדים בשנייה)"
    }
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Slay the Spire 2 RL Agent")
    parser.add_argument("--preset", choices=["low", "medium", "high", "max"], default=None,
                        help="Execution preset: 'low' (4 envs), 'medium' (8 envs), 'high' (11 envs), 'max' (14 envs overnight)")
    parser.add_argument("--num-envs", type=int, default=None, help="Number of concurrent game instances (overrides preset)")
    parser.add_argument("--base-port", type=int, default=5100, help="Base TCP port (default: 5100)")
    parser.add_argument("--ascension", type=int, default=0, help="Ascension difficulty level 0..20 (default: 0)")
    parser.add_argument("--total-timesteps", type=int, default=100_000, help="Total training timesteps (default: 100,000)")
    parser.add_argument("--rollout-steps", type=int, default=None, help="Rollout steps per environment before PPO update")
    parser.add_argument("--batch-size", type=int, default=None, help="PPO mini-batch size")
    parser.add_argument("--no-headless", action="store_true", help="Run all games with graphical windows instead of headless")
    parser.add_argument("--watch", action="store_true", help="Open 1 visible game window to watch the AI play in real time while others run headless")
    parser.add_argument("--visible-envs", type=int, default=0, help="Number of game windows to display visually (default: 0)")
    parser.add_argument("--no-launch", action="store_true", help="Do not launch game processes (wait for manual start)")
    parser.add_argument("--mock", action="store_true", help="Run with zero-install MockSTS2VecEnv simulator (no game required)")
    args = parser.parse_args()

    # Determine configuration from preset or defaults
    preset_name = args.preset or "medium"
    cfg = PRESETS[preset_name]

    num_envs = args.num_envs if args.num_envs is not None else cfg["num_envs"]
    rollout_steps = args.rollout_steps if args.rollout_steps is not None else cfg["rollout_steps"]
    batch_size = args.batch_size if args.batch_size is not None else cfg["batch_size"]

    print("=" * 65)
    print(f" [STS2 RL Trainer] Running with Profile: [{preset_name.upper()}]")
    print(f" -> {cfg['desc']}")
    print(f" -> Game Instances: {num_envs} | Rollout Steps: {rollout_steps} | Batch Size: {batch_size}")
    print("=" * 65)

    vis_envs = args.visible_envs
    if args.watch and vis_envs == 0:
        vis_envs = 1

    train(
        num_envs=num_envs,
        base_port=args.base_port,
        ascension=args.ascension,
        total_timesteps=args.total_timesteps,
        rollout_steps=rollout_steps,
        batch_size=batch_size,
        headless=not args.no_headless,
        visible_envs=vis_envs,
        launch_games=not args.no_launch,
        use_mock=args.mock,
    )
