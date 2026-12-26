import os
import torch
import numpy as np
from sts2_model import MaskableActorCritic
from run_logger import RunLogger
from sts2_env import OBS_DIM, TOTAL_ACTIONS

GAME_EXE_PATH = r"C:\Users\nati4\Desktop\Slay.the.Spire.2.Build.24724944\SlayTheSpire2.exe"
MOD_DLL_PATH = r"C:\Users\nati4\Desktop\Slay.the.Spire.2.Build.24724944\mods\RLAgentMod\RLAgentMod.dll"
MOD_JSON_PATH = r"C:\Users\nati4\Desktop\Slay.the.Spire.2.Build.24724944\mods\RLAgentMod\RLAgentMod.json"

def test_environment_files():
    print("\n--- 1. Testing Files & Installation ---")
    assert os.path.exists(GAME_EXE_PATH), f"Game executable missing at {GAME_EXE_PATH}"
    print(f" [PASS] SlayTheSpire2.exe located at {GAME_EXE_PATH}")

    assert os.path.exists(MOD_DLL_PATH), f"RLAgentMod.dll missing at {MOD_DLL_PATH}"
    print(f" [PASS] RLAgentMod.dll located at {MOD_DLL_PATH}")

    assert os.path.exists(MOD_JSON_PATH), f"RLAgentMod.json missing at {MOD_JSON_PATH}"
    print(f" [PASS] RLAgentMod.json located at {MOD_JSON_PATH}")

def test_neural_network():
    print("\n--- 2. Testing Neural Network with Action Masking ---")
    batch_size = 10
    model = MaskableActorCritic(obs_dim=OBS_DIM, action_dim=TOTAL_ACTIONS)
    
    # Dummy observations
    obs = torch.randn(batch_size, OBS_DIM)
    
    # Dummy action mask: only actions 0, 5, 50, 100 are legal
    mask = torch.zeros(batch_size, TOTAL_ACTIONS, dtype=torch.bool)
    mask[:, 0] = True
    mask[:, 5] = True
    mask[:, 50] = True
    mask[:, 100] = True

    actions, log_probs, entropy, values = model.get_action_and_value(obs, mask)

    # Verify that sampled actions are ONLY within the legal set
    legal_actions_set = {0, 5, 50, 100}
    sampled_actions = actions.tolist()
    for a in sampled_actions:
        assert a in legal_actions_set, f"Action {a} was chosen but is NOT in legal set {legal_actions_set}!"

    print(f" [PASS] Action Masking verified! Sampled actions across batch: {sampled_actions}")
    print(f" [PASS] Values shape: {values.shape}, LogProbs shape: {log_probs.shape}")

    # Test backpropagation
    loss = -log_probs.mean() + values.mean()
    loss.backward()
    print(" [PASS] Backward pass and gradient calculation verified!")

def test_logger():
    print("\n--- 3. Testing Run Logger & Metrics Persistence ---")
    logger = RunLogger(db_path=os.path.join(os.path.dirname(__file__), "data", "test_verify.db"))

    # Log a sample completed run
    logger.log_run(
        agent_id=0,
        character="Ironclad",
        floor=16,
        act=1,
        hp_lost=42,
        combats_won=12,
        victory=False,
        relics=["BurningBlood", "Vajra", "PotionBelt"],
        total_reward=14.5
    )
    print(" [PASS] Run logged to SQLite and exported to JSON.")

    # Log sample training metrics
    logger.log_training_step(
        step=1280,
        episode_return=12.4,
        win_rate=0.75,
        avg_floor=14.2,
        hp_lost_avg=38.0,
        policy_loss=0.045,
        value_loss=0.12,
        entropy=2.8
    )
    print(" [PASS] Training metrics logged to SQLite and exported to JSON.")

if __name__ == "__main__":
    print("==================================================")
    print("  SLAY THE SPIRE 2 - RL SETUP VERIFICATION SUITE  ")
    print("==================================================")
    test_environment_files()
    test_neural_network()
    test_logger()
    print("\n[ALL TESTS PASSED] The RL system is fully configured and ready for training!")
