import argparse
import subprocess
import sys
import os
import webbrowser
import time

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

def main():
    parser = argparse.ArgumentParser(description="Slay the Spire 2 AI Master Controller")
    parser.add_argument("mode", choices=["train", "dashboard", "all", "verify", "demo"], default="all", nargs="?",
                        help="Mode: 'train', 'dashboard', 'all', 'verify', or 'demo' (zero-install live simulation)")
    parser.add_argument("--preset", choices=["low", "medium", "high", "max"], default="medium",
                        help="Performance preset: 'low' (4 envs, silent background), 'medium' (8 envs, balanced daily), 'high' (11 envs), 'max' (14 envs overnight)")
    parser.add_argument("--num-envs", type=int, default=None, help="Number of concurrent game instances (overrides preset)")
    parser.add_argument("--ascension", type=int, default=0, help="Ascension difficulty level 0..20 (default: 0)")
    parser.add_argument("--watch", nargs="?", const=1, type=int, default=0,
                        help="Number of visible game windows to watch in real time (default: 1 when specified, e.g. --watch 1).")
    parser.add_argument("--no-headless", action="store_true", help="Show all game windows graphically")
    args = parser.parse_args()

    if args.mode == "verify":
        subprocess.run([sys.executable, "verify_setup.py"])
        return

    dash_proc = None
    research_proc = None
    sub_env = {**os.environ, "PYTHONIOENCODING": "utf-8"}

    if args.mode == "demo":
        print("[Launcher] Starting Zero-Install Demo Mode (Dashboard + Mock Maskable PPO Simulator)...")
        dash_proc = subprocess.Popen([sys.executable, "dashboard_server.py"], env=sub_env)
        time.sleep(1.0)
        webbrowser.open("http://127.0.0.1:8050/dashboard.html")
        try:
            subprocess.run(
                [sys.executable, "train.py", "--mock", "--num-envs", "4", "--rollout-steps", "64", "--total-timesteps", "2048"],
                env=sub_env,
            )
            print("[Launcher] Demo rollout complete! Dashboard stays open (Ctrl+C to exit).")
            dash_proc.wait()
        except KeyboardInterrupt:
            print("\n[Launcher] Demo stopped by user.")
        finally:
            dash_proc.terminate()
        return

    if args.mode in ["dashboard", "all"]:
        print("[Launcher] Launching live web dashboard at http://localhost:8050/dashboard.html ...")
        dash_proc = subprocess.Popen([sys.executable, "dashboard_server.py"], env=sub_env)
        
        try:
            research_proc = subprocess.Popen([sys.executable, "research_agent.py", "--interval", "15"], env=sub_env)
            print("[Launcher] Research & Optimization Meta-Agent active (evaluating model every 15s).")
        except Exception as e:
            print(f"[Launcher] Warning starting research agent: {e}")

        time.sleep(1.5)
        webbrowser.open("http://localhost:8050/dashboard.html")

    if args.mode in ["train", "all"]:
        print(f"[Launcher] Starting RL training with Preset: [{args.preset.upper()}] (Ascension: {args.ascension})...")
        train_cmd = [sys.executable, "train.py", "--preset", args.preset, "--ascension", str(args.ascension)]
        if args.num_envs is not None:
            train_cmd.extend(["--num-envs", str(args.num_envs)])
        if args.no_headless:
            train_cmd.append("--no-headless")
        elif args.watch > 0:
            train_cmd.extend(["--visible-envs", str(args.watch)])

        try:
            subprocess.run(train_cmd, env=sub_env)
        except KeyboardInterrupt:
            print("\n[Launcher] Training stopped by user.")
        finally:
            if dash_proc:
                dash_proc.terminate()
            if research_proc:
                research_proc.terminate()

if __name__ == "__main__":
    main()
