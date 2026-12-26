using System;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Modding;

namespace RLAgentMod
{
    [ModInitializer(nameof(Initialize))]
    public static class RLModEntry
    {
        private static RLController? _controller;

        public static void Initialize()
        {
            try
            {
                string logFile = System.IO.Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "rl_mod_log.txt");
                Log.LogCallback += (level, msg, frames) =>
                {
                    try { System.IO.File.AppendAllText(logFile, $"[{DateTime.Now:HH:mm:ss.fff}] [{level}] {msg}\n"); } catch { }
                };
            }
            catch { }

            Log.Info("[RLAgentMod] Mod Initializing...");

            int port = 5100;
            if (CommandLineHelper.TryGetValue("rl-port", out string? portStr) && int.TryParse(portStr, out int parsedPort))
            {
                port = parsedPort;
            }

            int agentId = 0;
            if (CommandLineHelper.TryGetValue("rl-agent-id", out string? idStr) && int.TryParse(idStr, out int parsedId))
            {
                agentId = parsedId;
            }

            int ascension = 0;
            if (CommandLineHelper.TryGetValue("rl-ascension", out string? ascStr) && int.TryParse(ascStr, out int parsedAsc))
            {
                ascension = parsedAsc;
            }

            bool mute = true; // Always mute all instances for RL training

            Log.Info($"[RLAgentMod] Launching RL Controller (Agent ID: {agentId}, Port: {port}, Ascension: {ascension}, Muted: {mute})...");
            _controller = new RLController(port, agentId, ascension, mute);
            TaskHelper.RunSafely(_controller.StartAsync());

        }
    }
}
