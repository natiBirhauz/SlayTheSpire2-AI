using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.AutoSlay;
using MegaCrit.Sts2.Core.AutoSlay.Handlers.Screens;
using MegaCrit.Sts2.Core.AutoSlay.Helpers;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Timeline;
using MegaCrit.Sts2.Core.Timeline.Epochs;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Audio;

using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.CharacterSelect;

using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.GameOverScreen;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Settings;

namespace RLAgentMod
{
    public class RLController
    {
        private readonly int _port;
        private readonly int _agentId;
        private readonly int _ascension;
        private readonly bool _mute;
        private readonly RLServer _server;
        private readonly CancellationTokenSource _cts = new();

        private Rng _random = new(1337);
        private IDisposable? _cardSelectorScope;
        private MapScreenHandler _mapHandler = new();
        private RewardsScreenHandler _rewardsHandler = new();

        private int _lastPlayerHp = 80;
        private int _lastEnemyHp = 0;
        private int _combatsWonInRun = 0;

        public RLController(int port, int agentId, int ascension = 0, bool mute = false)
        {
            _port = port;
            _agentId = agentId;
            _ascension = ascension;
            _mute = mute;
            _server = new RLServer(port);
        }

        public void MuteAudio()
        {
            try
            {
                // Mute Godot engine master bus
                Godot.AudioServer.SetBusMute(0, true);

                // Mute STS2 FMOD audio manager
                if (NAudioManager.Instance != null)
                {
                    NAudioManager.Instance.SetMasterVol(0f);
                    NAudioManager.Instance.SetBgmVol(0f);
                    NAudioManager.Instance.SetSfxVol(0f);
                    NAudioManager.Instance.SetAmbienceVol(0f);
                    Log.Info($"[RLAgentMod] Successfully muted all FMOD & Godot audio for agent {_agentId}.");
                }
            }
            catch (Exception ex)
            {
                Log.Warn($"[RLAgentMod] Failed to mute audio: {ex.Message}");
            }
        }


        private void ConfigureWindowLayout()
        {
            try
            {
                if (Godot.DisplayServer.GetName() != "headless")
                {
                    int winW = 640;
                    int winH = 360;
                    int cols = 3;
                    int col = _agentId % cols;
                    int row = _agentId / cols;
                    int x = col * winW;
                    int y = row * winH;

                    Godot.DisplayServer.WindowSetSize(new Godot.Vector2I(winW, winH), 0);
                    Godot.DisplayServer.WindowSetPosition(new Godot.Vector2I(x, y), 0);
                    Godot.DisplayServer.WindowSetTitle($"STS2 AI - Agent {_agentId} (Ascension: {_ascension})", 0);
                    Log.Info($"[RLAgentMod] Agent {_agentId} window positioned at ({x}, {y}) size ({winW}x{winH})");
                }
            }
            catch (Exception ex)
            {
                Log.Warn($"[RLAgentMod] Warning configuring window layout: {ex.Message}");
            }
        }

        public async Task StartAsync()
        {
            Log.Info($"[RLAgentMod] Starting RL Controller for agent {_agentId} on port {_port} (Ascension: {_ascension})...");
            _server.Start();

            // 1. Wait for game to initialize and main menu to load
            await WaitHelper.Until(() => NGame.Instance != null, _cts.Token, TimeSpan.FromSeconds(90L), "Game not initialized");

            Node root = ((SceneTree)Engine.GetMainLoop()).Root;
            await WaitHelper.ForNode<Control>(root, "/root/Game/RootSceneContainer/MainMenu", _cts.Token, TimeSpan.FromSeconds(90L));

            ConfigureWindowLayout();

            MuteAudio();


            try
            {
                if (SaveManager.Instance != null && SaveManager.Instance.PrefsSave != null)
                {
                    SaveManager.Instance.PrefsSave.FastMode = FastModeType.Fast;
                    SaveManager.Instance.SetFtuesEnabled(false);
                }
            }
            catch (Exception ex)
            {
                Log.Warn($"[RLAgentMod] Warning setting fast mode prefs: {ex.Message}");
            }

            try
            {
                _cardSelectorScope = CardSelectCmd.UseSelector(new AutoSlayCardSelector(_random));
            }
            catch (Exception ex)
            {
                Log.Warn($"[RLAgentMod] Warning setting card selector: {ex.Message}");
            }

            // 2. Wait for Python client to connect
            await _server.WaitForClientAsync(_cts.Token);

            // 3. Main RL lifecycle loop
            while (!_cts.Token.IsCancellationRequested)
            {
                try
                {
                    await RunEpisodeAsync(_cts.Token);
                }
                catch (Exception ex)
                {
                    Log.Warn($"[RLAgentMod] Episode ended or error: {ex.Message}");
                    await Task.Delay(1000, _cts.Token);
                }
            }
        }

        private async Task RunEpisodeAsync(CancellationToken ct)
        {
            MuteAudio();
            _combatsWonInRun = 0;

            Log.Info("[RLAgentMod] Starting new episode / run...");

            // Ensure we start a fresh run from the main menu
            await StartRunFromMainMenuAsync(ct);

            await WaitHelper.Until(() => RunManager.Instance.DebugOnlyGetState() != null, ct, TimeSpan.FromSeconds(30L), "Run state not ready");
            RunState runState = RunManager.Instance.DebugOnlyGetState();

            while (runState != null && runState.TotalFloor < 65 && !ct.IsCancellationRequested)
            {
                await WaitHelper.Until(() => runState.CurrentRoom != null && runState.CurrentRoom.RoomType != RoomType.Unassigned, ct, TimeSpan.FromSeconds(30L), "Room not assigned");
                RoomType roomType = runState.CurrentRoom.RoomType;
                Log.Info($"[RLAgentMod] Current room: {roomType} (Floor {runState.TotalFloor}, CombatsWon: {_combatsWonInRun})");

                if (roomType == RoomType.Monster || roomType == RoomType.Elite || roomType == RoomType.Boss)
                {
                    bool won = await HandleCombatRoomAsync(ct);
                    if (!won)
                    {
                        Log.Info($"[RLAgentMod] Player died in combat. Ending episode. (Final Floor: {runState.TotalFloor}, Combats Won: {_combatsWonInRun})");
                        await HandleGameOverAsync(ct);
                        return; // Episode over, cleanly returned to main menu!
                    }

                    _combatsWonInRun++;
                    Log.Info($"[RLAgentMod] Combat won! Total combats won this run: {_combatsWonInRun}");

                    // Check if run was completed (True Spire Victory after Act 3 / Final Boss)
                    if (runState.IsGameOver || (roomType == RoomType.Boss && runState.CurrentActIndex >= 2))
                    {
                        Log.Info($"[RLAgentMod] Run finished! Checking for game victory (Act {runState.CurrentActIndex + 1}, Floor {runState.TotalFloor})...");
                        await Task.Delay(1000, ct);
                        bool isTrueWin = runState.TotalFloor >= 50; // Floor 50+ is Act 3 / Heart completion
                        var endObs = GameStateExtractor.Extract("victory", _lastPlayerHp, _lastEnemyHp, combatsWon: _combatsWonInRun, isVictory: isTrueWin);
                        endObs.IsGameOver = true;
                        endObs.IsVictory = isTrueWin;
                        await _server.SendStateAsync(endObs);
                        await HandleGameOverAsync(ct);
                        return;
                    }

                    // Collect rewards and drain overlay screens
                    await WaitForRewardsScreenAsync(ct);
                    await DrainOverlayScreensAsync(ct);
                }
                else if (roomType == RoomType.RestSite)
                {
                    await HandleRestSiteRoomAsync(ct);
                    await DrainOverlayScreensAsync(ct);
                }
                else if (roomType == RoomType.Shop)
                {
                    await HandleShopRoomAsync(ct);
                    await DrainOverlayScreensAsync(ct);
                }
                else if (roomType == RoomType.Event)
                {
                    await HandleEventRoomAsync(ct);
                    await DrainOverlayScreensAsync(ct);
                }

                // Check for Act transitions after boss
                if (roomType == RoomType.Boss)
                {
                    await WaitHelper.Until(() => runState.CurrentRoom?.RoomType != RoomType.Boss, ct, TimeSpan.FromSeconds(15L));
                }

                // Map navigation to next room
                Log.Info("[RLAgentMod] Navigating map to next room...");
                await _mapHandler.HandleAsync(_random, ct);
                await Task.Delay(300, ct);
            }
        }

        private async Task<bool> HandleCombatRoomAsync(CancellationToken ct)
        {
            Log.Info("[RLAgentMod] Entering combat, waiting for combat manager...");
            await WaitHelper.Until(() => CombatManager.Instance.IsInProgress, ct, TimeSpan.FromSeconds(30L), "Combat did not start");

            Player player = LocalContext.GetMe(RunManager.Instance.DebugOnlyGetState());
            _lastPlayerHp = player.Creature.CurrentHp;
            _lastEnemyHp = GetTotalEnemyHp();

            int turns = 0;
            while (CombatManager.Instance.IsInProgress && turns < 100 && !ct.IsCancellationRequested)
            {
                turns++;
                Log.Info($"[RLAgentMod] Turn {turns}: waiting for playable turn...");
                await WaitHelper.Until(() => (player.PlayerCombatState?.Phase == PlayerTurnPhase.Play) || !CombatManager.Instance.IsInProgress, ct, TimeSpan.FromSeconds(30L));

                if (!CombatManager.Instance.IsInProgress) break;
                if (!player.Creature.IsAlive) break;

                // Send observation to Python
                var obs = GameStateExtractor.Extract("combat", _lastPlayerHp, _lastEnemyHp, combatsWon: _combatsWonInRun);
                _lastPlayerHp = player.Creature.CurrentHp;
                _lastEnemyHp = GetTotalEnemyHp();

                Log.Info($"[RLAgentMod] Sending state to Python (Turn {turns}, HP {player.Creature.CurrentHp}, Hand {obs.Hand.Count})...");
                bool sent = await _server.SendStateAsync(obs);
                if (!sent)
                {
                    Log.Warn("[RLAgentMod] Failed to send state, client might be disconnected");
                    break;
                }

                // Receive action from Python
                Log.Info("[RLAgentMod] Waiting for action from Python...");
                var action = await _server.ReceiveActionAsync(ct);
                if (action == null)
                {
                    Log.Warn("[RLAgentMod] Received null action from Python");
                    break;
                }

                Log.Info($"[RLAgentMod] Executing action {action.ActionId} ({action.ActionType})...");
                await ExecuteCombatActionAsync(action, player, ct);
                await Task.Delay(150, ct);
            }

            try
            {
                await WaitHelper.Until(() => !CombatManager.Instance.IsInProgress, ct, TimeSpan.FromSeconds(15L));
            }
            catch { }

            bool won = player.Creature.IsAlive;
            Log.Info($"[RLAgentMod] Combat finished. Won: {won}");
            if (!won)
            {
                var finalObs = GameStateExtractor.Extract("combat", _lastPlayerHp, _lastEnemyHp, combatWon: false, combatLost: true, combatsWon: _combatsWonInRun, isVictory: false);
                finalObs.IsGameOver = true;
                finalObs.IsVictory = false;
                await _server.SendStateAsync(finalObs);
            }

            return won;

        }

        private async Task ExecuteCombatActionAsync(ActionRequest action, Player player, CancellationToken ct)
        {
            var pCombat = player.PlayerCombatState;
            if (pCombat == null || pCombat.Phase != PlayerTurnPhase.Play) return;

            // 1. End Turn
            if (action.ActionId == 100 || action.ActionType == "end_turn")
            {
                Log.Info("[RLAgentMod] Ending turn...");
                PlayerCmd.EndTurn(player, canBackOut: false);
                return;
            }

            // 2. Play Card (0..49)
            if (action.ActionId < 50 || action.ActionType == "play_card")
            {
                int cardIdx = (action.ActionId < 50) ? (action.ActionId / 5) : action.CardIdx;
                int targetIdx = (action.ActionId < 50) ? (action.ActionId % 5) : action.TargetIdx;

                var cards = pCombat.Hand.Cards.ToList();
                if (cardIdx < 0 || cardIdx >= cards.Count) return;

                var card = cards[cardIdx];
                if (!card.CanPlay(out _, out _)) return;

                Creature? target = null;
                if (card.TargetType == TargetType.AnyEnemy)
                {
                    var combatState = CombatManager.Instance.DebugOnlyGetState();
                    var enemies = combatState?.HittableEnemies.ToList();
                    if (enemies != null && targetIdx >= 0 && targetIdx < enemies.Count)
                    {
                        target = enemies[targetIdx];
                    }
                }

                int energyToSpend = card.EnergyCost.GetAmountToSpend();
                if (energyToSpend > 0)
                {
                    await PlayerCmd.LoseEnergy(energyToSpend, player);
                }

                Log.Info($"[RLAgentMod] Playing card: {card.Id.Entry} on target: {target?.Name ?? "All/Self"} (Cost: {energyToSpend})");
                await CardCmd.AutoPlay(new BlockingPlayerChoiceContext(), card, target);
                return;
            }

            // 3. Use Potion (50..99)
            if (action.ActionId < 100 || action.ActionType == "use_potion")
            {
                int slotIdx = (action.ActionId >= 50 && action.ActionId < 100) ? ((action.ActionId - 50) / 5) : action.PotionIdx;
                int targetIdx = (action.ActionId >= 50 && action.ActionId < 100) ? ((action.ActionId - 50) % 5) : action.TargetIdx;

                var slots = player.PotionSlots.ToList();
                if (slotIdx < 0 || slotIdx >= slots.Count) return;

                var potion = slots[slotIdx];
                if (potion == null || !potion.PassesCustomUsabilityCheck) return;

                Creature? target = null;
                if (potion.TargetType == TargetType.AnyEnemy)
                {
                    var combatState = CombatManager.Instance.DebugOnlyGetState();
                    var enemies = combatState?.HittableEnemies.ToList();
                    if (enemies != null && targetIdx >= 0 && targetIdx < enemies.Count)
                    {
                        target = enemies[targetIdx];
                    }
                }
                else if (potion.TargetType == TargetType.Self || potion.TargetType == TargetType.AnyPlayer)
                {
                    target = player.Creature;
                }

                Log.Info($"[RLAgentMod] Using potion: {potion.Id.Entry} on target: {target?.Name ?? "Self"}");
                potion.EnqueueManualUse(target);
                await Task.Delay(200, ct);
            }
        }

        private async Task HandleRestSiteRoomAsync(CancellationToken ct)
        {
            Node root = ((SceneTree)Engine.GetMainLoop()).Root;
            NRestSiteRoom room = await WaitHelper.ForNode<NRestSiteRoom>(root, "/root/Game/RootSceneContainer/Run/RoomContainer/RestSiteRoom", ct, TimeSpan.FromSeconds(15L));

            var buttons = UiHelper.FindAll<NRestSiteButton>(room).Where(b => b.Option.IsEnabled).ToList();
            if (buttons.Count == 0) return;

            var choices = new List<ChoiceInfo>();
            for (int i = 0; i < buttons.Count; i++)
            {
                string optName = buttons[i].Option.GetType().Name.Replace("Option", "");
                choices.Add(new ChoiceInfo
                {
                    Index = i,
                    Text = optName,
                    CardId = optName.ToUpperInvariant(),
                    CardType = optName,
                    IsEnabled = true
                });
            }

            var obs = GameStateExtractor.Extract("rest_site", _lastPlayerHp, _lastEnemyHp, choices: choices, combatsWon: _combatsWonInRun);
            await _server.SendStateAsync(obs);

            var action = await _server.ReceiveActionAsync(ct);
            int choiceIdx = action != null ? (action.ActionId >= 101 ? action.ActionId - 101 : action.OptionIdx) : 0;
            if (choiceIdx < 0 || choiceIdx >= buttons.Count) choiceIdx = 0;

            Log.Info($"[RLAgentMod] Selected rest site option: {buttons[choiceIdx].Option.GetType().Name}");
            await UiHelper.Click(buttons[choiceIdx]);
            await Task.Delay(500, ct);

            // If Smith was selected, drain deck upgrade screen
            await DrainOverlayScreensAsync(ct);

            if (room.ProceedButton != null && room.ProceedButton.IsEnabled)
            {
                await UiHelper.Click(room.ProceedButton);
            }
        }

        private async Task HandleShopRoomAsync(CancellationToken ct)
        {
            Node root = ((SceneTree)Engine.GetMainLoop()).Root;
            NMerchantRoom room = await WaitHelper.ForNode<NMerchantRoom>(root, "/root/Game/RootSceneContainer/Run/RoomContainer/MerchantRoom", ct, TimeSpan.FromSeconds(15L));

            room.OpenInventory();
            await Task.Delay(500, ct);

            // Send shop state
            var slots = room.Inventory.GetAllSlots().Where(s => s.Entry.IsStocked && s.Entry.EnoughGold).ToList();
            var choices = new List<ChoiceInfo>();
            for (int i = 0; i < Math.Min(slots.Count, 9); i++)
            {
                choices.Add(new ChoiceInfo { Index = i, Text = slots[i].GetType().Name, IsEnabled = true });
            }
            choices.Add(new ChoiceInfo { Index = choices.Count, Text = "Leave Shop", IsEnabled = true });

            var obs = GameStateExtractor.Extract("shop", _lastPlayerHp, _lastEnemyHp, choices: choices, combatsWon: _combatsWonInRun);
            await _server.SendStateAsync(obs);

            var action = await _server.ReceiveActionAsync(ct);
            int choiceIdx = action != null ? (action.ActionId >= 101 ? action.ActionId - 101 : action.OptionIdx) : choices.Count - 1;

            if (choiceIdx >= 0 && choiceIdx < slots.Count)
            {
                Log.Info($"[RLAgentMod] Purchasing shop item: {slots[choiceIdx].GetType().Name}");
                await slots[choiceIdx].Entry.OnTryPurchaseWrapper(room.Inventory.Inventory);
                await Task.Delay(300, ct);
            }

            var backBtn = UiHelper.FindFirst<NBackButton>(room);
            if (backBtn != null) await UiHelper.Click(backBtn);
            await Task.Delay(300, ct);

            if (room.ProceedButton != null && room.ProceedButton.IsEnabled)
            {
                await UiHelper.Click(room.ProceedButton);
            }
        }

        private async Task HandleEventRoomAsync(CancellationToken ct)
        {
            Node root = ((SceneTree)Engine.GetMainLoop()).Root;
            Node eventRoom = await WaitHelper.ForNode<Node>(root, "/root/Game/RootSceneContainer/Run/RoomContainer/EventRoom", ct, TimeSpan.FromSeconds(15L));

            await WaitHelper.Until(() => UiHelper.FindAll<NEventOptionButton>(eventRoom).Any(b => !b.Option.IsLocked), ct, TimeSpan.FromSeconds(10L));
            var buttons = UiHelper.FindAll<NEventOptionButton>(eventRoom).Where(b => !b.Option.IsLocked).ToList();

            if (buttons.Count > 0)
            {
                var choices = new List<ChoiceInfo>();
                for (int i = 0; i < buttons.Count; i++)
                {
                    choices.Add(new ChoiceInfo { Index = i, Text = $"Option {i}", IsEnabled = true });
                }

                var obs = GameStateExtractor.Extract("event", _lastPlayerHp, _lastEnemyHp, choices: choices, combatsWon: _combatsWonInRun);
                await _server.SendStateAsync(obs);

                var action = await _server.ReceiveActionAsync(ct);
                int choiceIdx = action != null ? (action.ActionId >= 101 ? action.ActionId - 101 : action.OptionIdx) : 0;
                if (choiceIdx < 0 || choiceIdx >= buttons.Count) choiceIdx = 0;

                Log.Info($"[RLAgentMod] Selected event option index: {choiceIdx}");
                await UiHelper.Click(buttons[choiceIdx]);
                await Task.Delay(500, ct);
            }
        }

        private async Task StartRunFromMainMenuAsync(CancellationToken ct)
        {
            Node root = ((SceneTree)Engine.GetMainLoop()).Root;
            Control mainMenu = await WaitHelper.ForNode<Control>(root, "/root/Game/RootSceneContainer/MainMenu", ct, TimeSpan.FromSeconds(30L));

            NButton abandonBtn = mainMenu.GetNodeOrNull<NButton>("MainMenuTextButtons/AbandonRunButton");
            if (abandonBtn != null && abandonBtn.Visible)
            {
                await UiHelper.Click(abandonBtn);
                await WaitHelper.Until(() => NModalContainer.Instance?.OpenModal != null, ct, TimeSpan.FromSeconds(5L));
                Node modal = (Node)NModalContainer.Instance.OpenModal;
                NButton yesBtn = modal.GetNode<NButton>("VerticalPopup/YesButton");
                await UiHelper.Click(yesBtn);
                await WaitHelper.Until(() => NModalContainer.Instance.OpenModal == null, ct, TimeSpan.FromSeconds(5L));
            }

            NButton singleBtn = mainMenu.GetNode<NButton>("MainMenuTextButtons/SingleplayerButton");
            await UiHelper.Click(singleBtn);

            Control charSelect = mainMenu.GetNodeOrNull<Control>("Submenus/CharacterSelectScreen");
            NButton standardBtn = mainMenu.GetNodeOrNull<NButton>("Submenus/SingleplayerSubmenu/StandardButton");

            await WaitHelper.Until(() => (charSelect?.Visible ?? false) || (standardBtn?.Visible ?? false), ct, TimeSpan.FromSeconds(10L));

            if (standardBtn?.Visible ?? false)
            {
                await UiHelper.Click(standardBtn);
                await WaitHelper.Until(() => mainMenu.GetNodeOrNull<Control>("Submenus/CharacterSelectScreen")?.Visible ?? false, ct, TimeSpan.FromSeconds(10L));
                charSelect = mainMenu.GetNode<Control>("Submenus/CharacterSelectScreen");
            }

            // Configure Ascension in save stats (enforces 0 or target level)
            try
            {
                var charStats = SaveManager.Instance.Progress.GetOrCreateCharacterStats(ModelDb.GetId<Ironclad>());
                if (_ascension > 0)
                {
                    SaveManager.Instance.MarkFtueAsComplete("ascension_singleplayer_ftue");
                    var ironcladEpochId = EpochModel.GetId<Ironclad4Epoch>();
                    SaveManager.Instance.ObtainEpochOverride(ironcladEpochId, EpochState.Revealed);
                    charStats.MaxAscension = Math.Max(charStats.MaxAscension, Math.Min(_ascension, 20));
                    charStats.PreferredAscension = Math.Min(_ascension, 20);
                }
                else
                {
                    charStats.PreferredAscension = 0;
                }
                SaveManager.Instance.SaveProgressFile();
                Log.Info($"[RLAgentMod] Save profile PreferredAscension set to: {charStats.PreferredAscension}");
            }
            catch (Exception ex)
            {
                Log.Warn($"[RLAgentMod] Warning configuring ascension in save: {ex.Message}");
            }

            var buttons = UiHelper.FindAll<NCharacterSelectButton>(charSelect.GetNode("CharSelectButtons/ButtonContainer"));
            foreach (var b in buttons) b.UnlockIfPossible();

            var unlocked = buttons.Where(b => !b.IsLocked).ToList();
            if (unlocked.Count > 0)
            {
                unlocked[0].Select(); // Default to Ironclad
                await Task.Delay(100, ct);

                try
                {
                    var ascensionPanel = charSelect.GetNodeOrNull<NAscensionPanel>("%AscensionPanel") ?? UiHelper.FindFirst<NAscensionPanel>(charSelect);
                    if (ascensionPanel != null)
                    {
                        if (_ascension > 0)
                        {
                            ascensionPanel.SetMaxAscension(Math.Max(_ascension, 1));
                        }
                        ascensionPanel.SetAscensionLevel(Math.Max(0, Math.Min(_ascension, 20)));
                        Log.Info($"[RLAgentMod] UI AscensionPanel configured to: {_ascension}");
                    }
                }
                catch (Exception ex)
                {
                    Log.Warn($"[RLAgentMod] Warning configuring ascension panel: {ex.Message}");
                }

                var confirmBtn = await WaitHelper.ForNode<NButton>(mainMenu, "Submenus/CharacterSelectScreen/ConfirmButton", ct);
                await UiHelper.Click(confirmBtn);
            }

        }

        private async Task HandleGameOverAsync(CancellationToken ct)
        {
            try
            {
                Log.Info("[RLAgentMod] Waiting for Game Over screen to appear...");
                await WaitHelper.Until(() => (NOverlayStack.Instance?.Peek() is NGameOverScreen) || (UiHelper.FindFirst<NGameOverScreen>(((SceneTree)Engine.GetMainLoop()).Root) != null), ct, TimeSpan.FromSeconds(20L), "Game over screen did not appear");

                Log.Info("[RLAgentMod] Handling Game Over screen via GameOverScreenHandler...");
                var gameOverHandler = new GameOverScreenHandler();
                await gameOverHandler.HandleAsync(_random, ct);

                Log.Info("[RLAgentMod] Waiting for Main Menu after Game Over...");
                Node root = ((SceneTree)Engine.GetMainLoop()).Root;
                await WaitHelper.Until(() => root.GetNodeOrNull<Control>("/root/Game/RootSceneContainer/MainMenu")?.IsVisibleInTree() ?? false, ct, TimeSpan.FromSeconds(30L), "Main menu did not appear after game over");
                Log.Info("[RLAgentMod] Main Menu is now active and ready for the next episode.");
            }
            catch (Exception ex)
            {
                Log.Warn($"[RLAgentMod] Warning handling game over: {ex.Message}");
                try
                {
                    Node root = ((SceneTree)Engine.GetMainLoop()).Root;
                    var contBtn = UiHelper.FindFirst<NGameOverContinueButton>(root);
                    if (contBtn != null && contBtn.IsEnabled) await UiHelper.Click(contBtn);

                    var menuBtn = UiHelper.FindFirst<NReturnToMainMenuButton>(root);
                    if (menuBtn != null && menuBtn.IsEnabled) await UiHelper.Click(menuBtn);

                    await WaitHelper.Until(() => root.GetNodeOrNull<Control>("/root/Game/RootSceneContainer/MainMenu")?.IsVisibleInTree() ?? false, ct, TimeSpan.FromSeconds(15L));
                    Log.Info("[RLAgentMod] Main Menu reached via fallback.");
                }
                catch (Exception fbEx)
                {
                    Log.Warn($"[RLAgentMod] Game over fallback warning: {fbEx.Message}");
                }
            }
        }

        private async Task WaitForRewardsScreenAsync(CancellationToken ct)
        {
            try
            {
                Log.Info("[RLAgentMod] Waiting for rewards screen or map...");
                await WaitHelper.Until(() => (NOverlayStack.Instance?.Peek() is NRewardsScreen) || (NMapScreen.Instance?.IsOpen ?? false), ct, TimeSpan.FromSeconds(10L));
            }
            catch (Exception ex)
            {
                Log.Warn($"[RLAgentMod] Rewards screen wait warning: {ex.Message}");
            }
        }

        private async Task HandleCardRewardScreenAsync(NCardRewardSelectionScreen screen, CancellationToken ct)
        {
            Log.Info("[RLAgentMod] Handling NCardRewardSelectionScreen...");
            await Task.Delay(400, ct);

            var cardHolders = UiHelper.FindAll<NGridCardHolder>(screen);
            var altButtons = UiHelper.FindAll<NCardRewardAlternativeButton>(screen).Where(b => b.IsEnabled).ToList();

            var choices = new List<ChoiceInfo>();
            for (int i = 0; i < cardHolders.Count; i++)
            {
                var holder = cardHolders[i];
                var card = holder.CardModel;
                int dmg = GameStateExtractor.GetCardDamage(card);
                int blk = GameStateExtractor.GetCardBlock(card);

                choices.Add(new ChoiceInfo
                {
                    Index = i,
                    Text = card != null ? $"{card.Title} ({card.Type}, Cost: {card.EnergyCost?.Canonical ?? 1}, Dmg: {dmg}, Blk: {blk})" : $"Card {i}",
                    IsEnabled = true,
                    CardId = card?.Id.Entry ?? $"card_{i}",
                    Cost = card?.EnergyCost?.Canonical ?? 1,
                    Damage = dmg,
                    Block = blk,
                    CardType = card?.Type.ToString() ?? "Unknown"
                });
            }

            // Skip / Alternative option (e.g. Skip card)
            int skipIndex = choices.Count;
            choices.Add(new ChoiceInfo
            {
                Index = skipIndex,
                Text = altButtons.Count > 0 ? (altButtons[0].TooltipText ?? "Skip") : "Skip",
                IsEnabled = true,
                CardId = "SKIP",
                Cost = 0,
                Damage = 0,
                Block = 0,
                CardType = "Special"
            });

            var obs = GameStateExtractor.Extract("card_reward", _lastPlayerHp, _lastEnemyHp, choices: choices, combatsWon: _combatsWonInRun);
            await _server.SendStateAsync(obs);

            var action = await _server.ReceiveActionAsync(ct);
            int choiceIdx = action != null ? (action.ActionId >= 101 ? action.ActionId - 101 : action.OptionIdx) : 0;
            if (choiceIdx < 0 || choiceIdx >= choices.Count) choiceIdx = 0;

            if (choiceIdx < cardHolders.Count)
            {
                Log.Info($"[RLAgentMod] Selected card reward #{choiceIdx}: {cardHolders[choiceIdx].CardModel?.Title ?? "Card"}");
                cardHolders[choiceIdx].EmitSignal(NCardHolder.SignalName.Pressed, cardHolders[choiceIdx]);
            }
            else
            {
                Log.Info("[RLAgentMod] Skipping card reward (selected Skip)...");
                if (altButtons.Count > 0)
                {
                    await UiHelper.Click(altButtons[0]);
                }
                else
                {
                    try
                    {
                        screen.Call(new StringName("OnAlternateRewardSelected"), 0);
                    }
                    catch (Exception ex)
                    {
                        Log.Warn($"[RLAgentMod] Fallback call OnAlternateRewardSelected: {ex.Message}");
                    }
                }
            }

            await WaitHelper.Until(() => !GodotObject.IsInstanceValid(screen) || !screen.IsVisibleInTree(), ct, TimeSpan.FromSeconds(10L), "Card reward screen did not close");
            Log.Info("[RLAgentMod] Card reward screen closed cleanly.");
        }

        private async Task DrainOverlayScreensAsync(CancellationToken ct)
        {
            try
            {
                int maxTries = 15;
                while (NOverlayStack.Instance != null && NOverlayStack.Instance.ScreenCount > 0 && maxTries-- > 0 && !ct.IsCancellationRequested)
                {
                    var top = NOverlayStack.Instance.Peek();
                    if (top == null) break;

                    if (top is NMapScreen)
                    {
                        break;
                    }
                    else if (top is NCardRewardSelectionScreen cardRewardScreen)
                    {
                        await HandleCardRewardScreenAsync(cardRewardScreen, ct);
                    }
                    else if (top is NRewardsScreen)
                    {
                        await _rewardsHandler.HandleAsync(_random, ct);
                    }
                    else if (top is NDeckUpgradeSelectScreen)
                    {
                        var upgradeHandler = new DeckUpgradeScreenHandler();
                        await upgradeHandler.HandleAsync(_random, ct);
                    }
                    else if (top is NDeckCardSelectScreen)
                    {
                        var deckCardHandler = new DeckCardSelectScreenHandler();
                        await deckCardHandler.HandleAsync(_random, ct);
                    }
                    else if (top is NSimpleCardSelectScreen)
                    {
                        var simpleCardHandler = new SimpleCardSelectScreenHandler();
                        await simpleCardHandler.HandleAsync(_random, ct);
                    }
                    else if (top is NGameOverScreen)
                    {
                        var gameOverHandler = new GameOverScreenHandler();
                        await gameOverHandler.HandleAsync(_random, ct);
                        break;
                    }
                    else
                    {
                        Log.Info($"[RLAgentMod] Processing overlay screen: {top.GetType().Name}...");
                        await Task.Delay(300, ct);
                    }

                    await Task.Delay(200, ct);
                }
            }
            catch (Exception ex)
            {
                Log.Warn($"[RLAgentMod] DrainOverlayScreens warning: {ex.Message}");
            }
        }


        private int GetTotalEnemyHp()
        {
            var combatState = CombatManager.Instance.DebugOnlyGetState();
            if (combatState == null) return 0;
            return combatState.HittableEnemies.Sum(e => e.CurrentHp);
        }
    }
}
