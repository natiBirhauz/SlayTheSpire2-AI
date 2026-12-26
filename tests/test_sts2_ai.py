import os
import sys
import json
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sts2_model import MaskableActorCritic
from sts2_env import MockSTS2VecEnv, OBS_DIM, TOTAL_ACTIONS
from train import compute_gae
from run_logger import RunLogger


def test_action_masking_zeroes_illegal_probabilities():
    model = MaskableActorCritic(obs_dim=OBS_DIM, action_dim=TOTAL_ACTIONS)
    obs = torch.randn(4, OBS_DIM)
    mask = torch.zeros(4, TOTAL_ACTIONS, dtype=torch.bool)
    mask[:, 0] = True
    mask[:, 100] = True

    dist, values = model(obs, mask)
    probs = dist.probs
    illegal = ~mask
    assert torch.all(probs[illegal] < 1e-6), "Illegal actions must receive ~0 probability"
    assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-5)
    assert values.shape == (4,)


def test_gae_terminal_masking_does_not_leak_next_episode():
    # Step 0 terminates (done=1), Step 1 is start of next episode (done=0)
    rewards = torch.tensor([[1.0], [2.0]])
    values = torch.tensor([[0.5], [10.0]])  # huge V(s_0) of next episode must NOT leak into step 0
    dones = torch.tensor([[1.0], [0.0]])
    next_value = torch.tensor([0.0])

    adv, returns = compute_gae(rewards, values, dones, next_value, gamma=0.99, gae_lambda=0.95)
    # At t=0, done=1 => nextnonterminal=0 => delta = r[0] - V[0] = 1.0 - 0.5 = 0.5
    assert torch.isclose(adv[0, 0], torch.tensor(0.5), atol=1e-5), f"Got {adv[0, 0]}"
    assert torch.isclose(returns[0, 0], torch.tensor(1.0), atol=1e-5)


def test_mock_vec_env_rollout():
    vec = MockSTS2VecEnv(num_envs=3)
    obs, mask = vec.reset()
    assert obs.shape == (3, OBS_DIM)
    assert mask.shape == (3, TOTAL_ACTIONS)

    for _ in range(20):
        actions = np.array([int(np.flatnonzero(m)[0]) for m in mask])
        obs, rew, done, trunc, mask, infos = vec.step(actions)
        assert obs.shape == (3, OBS_DIM)
        assert rew.shape == (3,)
        assert len(infos) == 3


def test_run_logger_isolated_and_atomic(tmp_path):
    db_file = str(tmp_path / "test_runs.db")
    logger = RunLogger(db_path=db_file)
    logger.log_run(
        agent_id=0, character="Ironclad", floor=12, act=1,
        hp_lost=25, combats_won=5, victory=False, relics=["BurningBlood"],
        total_reward=14.5, ascension=0
    )
    logger.log_training_step(
        step=512, episode_return=10.2, win_rate=0.0, avg_floor=12.0,
        hp_lost_avg=25.0, policy_loss=0.05, value_loss=0.2, entropy=1.1
    )

    runs_json = tmp_path / "runs.json"
    metrics_json = tmp_path / "metrics.json"
    assert runs_json.exists() and metrics_json.exists()
    with open(runs_json, encoding="utf-8") as f:
        runs = json.load(f)
    assert len(runs) == 1 and runs[0]["floor"] == 12
