using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace RLAgentMod
{
    public class CardInfo
    {
        public int Index { get; set; }
        public string Id { get; set; } = "";
        public string Name { get; set; } = "";
        public int Cost { get; set; }
        public int Damage { get; set; }
        public int Block { get; set; }
        public string Type { get; set; } = "";
        public string TargetType { get; set; } = "";
        public bool CanPlay { get; set; }
        public bool IsUpgraded { get; set; }
    }

    public class PotionInfo
    {
        public int Slot { get; set; }
        public string Id { get; set; } = "";
        public string Name { get; set; } = "";
        public bool CanUse { get; set; }
        public string TargetType { get; set; } = "";
    }

    public class RelicInfo
    {
        public string Id { get; set; } = "";
        public string Name { get; set; } = "";
        public int Amount { get; set; }
    }

    public class PowerInfo
    {
        public string Id { get; set; } = "";
        public int Amount { get; set; }
    }

    public class EnemyInfo
    {
        public int Index { get; set; }
        public string Id { get; set; } = "";
        public string Name { get; set; } = "";
        public int CurrentHp { get; set; }
        public int MaxHp { get; set; }
        public int Block { get; set; }
        public bool IsAlive { get; set; }
        public bool IsHittable { get; set; }
        public bool IntendsToAttack { get; set; }
        public int IntentDmg { get; set; }
        public int IntentHits { get; set; }
        public string IntentType { get; set; } = "";
        public int TotalIncomingDmg { get; set; }
        public List<PowerInfo> Powers { get; set; } = new();
    }

    public class PlayerInfo
    {
        public int CurrentHp { get; set; }
        public int MaxHp { get; set; }
        public int Block { get; set; }
        public int Energy { get; set; }
        public int MaxEnergy { get; set; }
        public int Gold { get; set; }
        public List<PowerInfo> Powers { get; set; } = new();
    }

    public class ChoiceInfo
    {
        public int Index { get; set; }
        public string Text { get; set; } = "";
        public bool IsEnabled { get; set; }
        public string CardId { get; set; } = "";
        public int Cost { get; set; }
        public int Damage { get; set; }
        public int Block { get; set; }
        public string CardType { get; set; } = "";
    }

    public class CombatStatus
    {
        public bool IsInCombat { get; set; }
        public int TurnNumber { get; set; }
        public int HpDelta { get; set; }
        public int EnemyHpDelta { get; set; }
        public bool CombatWon { get; set; }
        public bool CombatLost { get; set; }
    }

    public class ObservationState
    {
        public string ScreenType { get; set; } = "unknown";
        public int Floor { get; set; }
        public int Act { get; set; }
        public string Character { get; set; } = "";
        public PlayerInfo Player { get; set; } = new();
        public List<RelicInfo> Relics { get; set; } = new();
        public List<PotionInfo> Potions { get; set; } = new();
        public List<CardInfo> Hand { get; set; } = new();
        public List<EnemyInfo> Enemies { get; set; } = new();
        public List<ChoiceInfo> Choices { get; set; } = new();
        public bool[] LegalActions { get; set; } = new bool[111];
        public CombatStatus CombatStatus { get; set; } = new();
        public bool IsGameOver { get; set; }
        public bool IsVictory { get; set; }
        public int CombatsWon { get; set; }
        public int Ascension { get; set; }
    }

    public static class GameStateExtractor
    {
        public const int MaxCards = 10;
        public const int MaxEnemies = 5;
        public const int MaxPotions = 10;
        public const int TotalActions = 111;

        public static int GetCardDamage(CardModel? card)
        {
            if (card?.DynamicVars == null) return 0;
            try
            {
                if (card.DynamicVars.TryGetValue("CalculatedDamage", out var cd) && cd is MegaCrit.Sts2.Core.Localization.DynamicVars.CalculatedDamageVar cdv)
                {
                    return cdv.IntValue;
                }
                if (card.DynamicVars.TryGetValue("Damage", out var d) && d is MegaCrit.Sts2.Core.Localization.DynamicVars.DamageVar dv)
                {
                    return dv.IntValue;
                }
            }
            catch { }
            return 0;
        }

        public static int GetCardBlock(CardModel? card)
        {
            if (card?.DynamicVars == null) return 0;
            try
            {
                if (card.DynamicVars.TryGetValue("CalculatedBlock", out var cb) && cb is MegaCrit.Sts2.Core.Localization.DynamicVars.CalculatedBlockVar cbv)
                {
                    return cbv.IntValue;
                }
                if (card.DynamicVars.TryGetValue("Block", out var b) && b is MegaCrit.Sts2.Core.Localization.DynamicVars.BlockVar bv)
                {
                    return bv.IntValue;
                }
            }
            catch { }
            return 0;
        }

        public static ObservationState Extract(
            string screenType, 
            int lastPlayerHp, 
            int lastTotalEnemyHp, 
            bool combatWon = false, 
            bool combatLost = false,
            List<ChoiceInfo>? choices = null,
            int combatsWon = 0,
            bool isVictory = false)
        {
            var obs = new ObservationState
            {
                ScreenType = screenType,
                LegalActions = new bool[TotalActions],
                Choices = choices ?? new List<ChoiceInfo>(),
                CombatsWon = combatsWon,
                IsVictory = isVictory
            };

            RunState? runState = RunManager.Instance.DebugOnlyGetState();
            if (runState == null)
            {
                return obs;
            }

            obs.Floor = runState.TotalFloor;
            obs.Act = runState.CurrentActIndex + 1;
            obs.Ascension = runState.AscensionLevel;

            Player? player = null;
            try
            {
                player = LocalContext.GetMe(runState);
            }
            catch { }

            if (player == null)
            {
                return obs;
            }

            obs.Character = player.Character?.Id.Entry ?? "Unknown";
            obs.Player.CurrentHp = player.Creature.CurrentHp;
            obs.Player.MaxHp = player.Creature.MaxHp;
            obs.Player.Block = player.Creature.Block;
            obs.Player.Gold = player.Gold;

            // Player Powers
            foreach (var power in player.Creature.Powers)
            {
                obs.Player.Powers.Add(new PowerInfo
                {
                    Id = power.Id.Entry,
                    Amount = (int)power.Amount
                });
            }

            // Player Relics
            foreach (var relic in player.Relics)
            {
                obs.Relics.Add(new RelicInfo
                {
                    Id = relic.Id.Entry,
                    Name = relic.Title?.GetFormattedText() ?? relic.Id.Entry,
                    Amount = relic.StackCount
                });
            }

            // Player Potions (up to MaxPotions)
            var potionSlots = player.PotionSlots.ToList();
            for (int i = 0; i < Math.Min(potionSlots.Count, MaxPotions); i++)
            {
                var p = potionSlots[i];
                if (p != null)
                {
                    bool canUseInCombat = (p.Usage == MegaCrit.Sts2.Core.Entities.Potions.PotionUsage.CombatOnly || 
                                           p.Usage == MegaCrit.Sts2.Core.Entities.Potions.PotionUsage.AnyTime);
                    obs.Potions.Add(new PotionInfo
                    {
                        Slot = i,
                        Id = p.Id.Entry,
                        Name = p.Title?.GetFormattedText() ?? p.Id.Entry,
                        CanUse = player.CanUseOrRemovePotions && canUseInCombat && p.PassesCustomUsabilityCheck,
                        TargetType = p.TargetType.ToString()
                    });
                }
            }

            bool inCombat = (screenType == "combat") && CombatManager.Instance.IsInProgress;
            obs.CombatStatus.IsInCombat = inCombat;
            obs.CombatStatus.CombatWon = combatWon;
            obs.CombatStatus.CombatLost = combatLost;

            // Combat specific extraction
            if (inCombat)
            {
                var combatState = CombatManager.Instance.DebugOnlyGetState();
                var pCombat = player.PlayerCombatState;

                if (pCombat != null)
                {
                    obs.Player.Energy = pCombat.Energy;
                    obs.Player.MaxEnergy = pCombat.MaxEnergy;
                    obs.CombatStatus.TurnNumber = pCombat.TurnNumber;

                    // Hand cards (up to 10)
                    var handCards = pCombat.Hand.Cards.ToList();
                    for (int i = 0; i < Math.Min(handCards.Count, MaxCards); i++)
                    {
                        var c = handCards[i];
                        bool canPlay = c.CanPlay(out _, out _);
                        int dmg = GetCardDamage(c);
                        int blk = GetCardBlock(c);

                        obs.Hand.Add(new CardInfo
                        {
                            Index = i,
                            Id = c.Id.Entry,
                            Name = c.Title ?? c.Id.Entry,
                            Cost = c.EnergyCost?.Canonical ?? 1,
                            Damage = dmg,
                            Block = blk,
                            Type = c.Type.ToString(),
                            TargetType = c.TargetType.ToString(),
                            CanPlay = canPlay,
                            IsUpgraded = c.IsUpgraded
                        });
                    }
                }

                // Enemies (up to 5)
                List<Creature> enemies = combatState?.HittableEnemies.ToList() ?? new List<Creature>();
                int currentTotalEnemyHp = 0;

                for (int j = 0; j < Math.Min(enemies.Count, MaxEnemies); j++)
                {
                    var e = enemies[j];
                    currentTotalEnemyHp += e.CurrentHp;

                    bool intendsAttack = false;
                    int intentDmg = 0;
                    int intentHits = 1;
                    string intentType = "Unknown";

                    try
                    {
                        if (e.Monster?.NextMove?.Intents != null)
                        {
                            var targets = new[] { player.Creature };
                            foreach (var intent in e.Monster.NextMove.Intents)
                            {
                                intentType = intent.IntentType.ToString();
                                if (intent is AttackIntent attackIntent)
                                {
                                    intendsAttack = true;
                                    intentDmg = attackIntent.GetSingleDamage(targets, e);
                                    intentHits = Math.Max(1, attackIntent.Repeats);
                                }
                            }
                        }
                        else if (e.Monster != null)
                        {
                            intendsAttack = e.Monster.IntendsToAttack;
                        }
                    }
                    catch
                    {
                        if (e.Monster != null) intendsAttack = e.Monster.IntendsToAttack;
                    }

                    var enemyInfo = new EnemyInfo
                    {
                        Index = j,
                        Id = e.ModelId.Entry,
                        Name = e.Name,
                        CurrentHp = e.CurrentHp,
                        MaxHp = e.MaxHp,
                        Block = e.Block,
                        IsAlive = e.IsAlive,
                        IsHittable = e.IsHittable,
                        IntendsToAttack = intendsAttack,
                        IntentDmg = intentDmg,
                        IntentHits = intentHits,
                        IntentType = intentType,
                        TotalIncomingDmg = intendsAttack ? (intentDmg * intentHits) : 0
                    };

                    foreach (var pow in e.Powers)
                    {
                        enemyInfo.Powers.Add(new PowerInfo
                        {
                            Id = pow.Id.Entry,
                            Amount = (int)pow.Amount
                        });
                    }

                    obs.Enemies.Add(enemyInfo);
                }

                // Delta calculations
                obs.CombatStatus.HpDelta = player.Creature.CurrentHp - lastPlayerHp;
                obs.CombatStatus.EnemyHpDelta = lastTotalEnemyHp - currentTotalEnemyHp;

                // Compute Legal Actions for Combat
                bool isPlayPhase = (pCombat?.Phase == PlayerTurnPhase.Play);
                if (isPlayPhase)
                {
                    // 1. Cards: Actions 0..49 (10 cards x 5 targets)
                    for (int cIdx = 0; cIdx < obs.Hand.Count; cIdx++)
                    {
                        var c = obs.Hand[cIdx];
                        if (!c.CanPlay) continue;

                        for (int tIdx = 0; tIdx < MaxEnemies; tIdx++)
                        {
                            int actionId = cIdx * MaxEnemies + tIdx;
                            if (c.TargetType == "AnyEnemy")
                            {
                                if (tIdx < obs.Enemies.Count && obs.Enemies[tIdx].IsAlive && obs.Enemies[tIdx].IsHittable)
                                {
                                    obs.LegalActions[actionId] = true;
                                }
                            }
                            else
                            {
                                // Single-target or None/AllEnemies only valid on target 0
                                if (tIdx == 0)
                                {
                                    obs.LegalActions[actionId] = true;
                                }
                            }
                        }
                    }

                    // 2. Potions: Actions 50..99 (10 potions x 5 targets)
                    for (int pIdx = 0; pIdx < obs.Potions.Count; pIdx++)
                    {
                        var p = obs.Potions[pIdx];
                        if (!p.CanUse) continue;

                        for (int tIdx = 0; tIdx < MaxEnemies; tIdx++)
                        {
                            int actionId = 50 + p.Slot * MaxEnemies + tIdx;
                            if (actionId >= 100) continue;

                            if (p.TargetType == "AnyEnemy")
                            {
                                if (tIdx < obs.Enemies.Count && obs.Enemies[tIdx].IsAlive && obs.Enemies[tIdx].IsHittable)
                                {
                                    obs.LegalActions[actionId] = true;
                                }
                            }
                            else
                            {
                                if (tIdx == 0)
                                {
                                    obs.LegalActions[actionId] = true;
                                }
                            }
                        }
                    }

                    // 3. End Turn: Action 100
                    obs.LegalActions[100] = true;
                }
            }
            else
            {
                // Non-combat room choices (101..110)
                if (choices != null)
                {
                    for (int i = 0; i < Math.Min(choices.Count, 10); i++)
                    {
                        if (choices[i].IsEnabled)
                        {
                            obs.LegalActions[101 + i] = true;
                        }
                    }
                }
            }

            return obs;
        }
    }
}
