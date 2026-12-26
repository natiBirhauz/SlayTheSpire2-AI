import argparse
import subprocess
import sys
import time
import os
import signal
from datetime import datetime

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

def cleanup_orphaned_games():
    """Kills any lingering SlayTheSpire2 processes to prevent port contention."""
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

def main():
    parser = argparse.ArgumentParser(description="STS2 AI Guardian Supervisor (Perpetual Self-Healing Watchdog)")
    parser.add_argument("--preset", choices=["low", "medium", "high", "max"], default="medium",
                        help="Execution preset: low, medium, high, max (overnight)")
    parser.add_argument("--ascension", type=int, default=0, help="Ascension difficulty level 0..20")
    parser.add_argument("--watch", nargs="?", const=1, type=int, default=0, help="Number of visible windows")
    parser.add_argument("--no-headless", action="store_true", help="Run all windows graphically")
    args = parser.parse_args()

    os.makedirs("data/crashes", exist_ok=True)
    log_path = "data/crashes/supervisor_log.txt"

    sub_env = {**os.environ, "PYTHONIOENCODING": "utf-8"}

    print("=" * 65)
    print(" [GUARDIAN SUPERVISOR] Slay the Spire 2 AI Autonomous Watchdog")
    print(f" -> Mode: 24/7 Perpetual Training | Preset: [{args.preset.upper()}]")
    print(" -> Auto-Recovery: Enabled (Zero-Downtime Checkpoint Resuming)")
    print(" -> Crash Incident Logger: Enabled (data/crashes/)")
    print("=" * 65)

    # 1. Clean existing lingering processes
    cleanup_orphaned_games()

    # 2. Launch Dashboard Server
    dash_proc = None
    try:
        dash_proc = subprocess.Popen([sys.executable, "dashboard_server.py"], env=sub_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("[Guardian] Dashboard server active at http://localhost:8050/dashboard.html")
    except Exception as e:
        print(f"[Guardian] Warning starting dashboard: {e}")

    # 3. Launch Research & Optimization Meta-Agent
    research_proc = None
    try:
        research_proc = subprocess.Popen([sys.executable, "research_agent.py", "--interval", "15"], env=sub_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("[Guardian] Research & Optimization Meta-Agent active (evaluating model every 15s).")
    except Exception as e:
        print(f"[Guardian] Warning starting research agent: {e}")

    # Build train command
    cmd = [sys.executable, "train.py", "--preset", args.preset, "--ascension", str(args.ascension)]
    if args.no_headless:
        cmd.append("--no-headless")
    elif args.watch > 0:
        cmd.extend(["--visible-envs", str(args.watch)])

    crash_count = 0

    try:
        while True:
            print(f"\n[Guardian] Launching training process at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}...")
            start_t = time.time()
            proc = subprocess.Popen(cmd, env=sub_env)

            # Wait for process to complete
            return_code = proc.wait()

            runtime_sec = int(time.time() - start_t)
            # If user explicitly stopped via Ctrl+C or exited cleanly with 0
            if return_code == 0:
                print("\n[Guardian] Training process completed cleanly (Exit code 0). Exiting.")
                break

            # Unexpected crash or error
            crash_count += 1
            incident_msg = f"[{datetime.now().isoformat()}] Training process crashed (Exit code: {return_code}, Runtime: {runtime_sec}s, Crash #{crash_count})"
            print(f"\n[Guardian Watchdog Alert] {incident_msg}")
            
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(incident_msg + "\n")

            print("[Guardian] Cleaning up orphaned game processes...")
            cleanup_orphaned_games()
            print("[Guardian] Waiting 5 seconds before autonomous resumption from latest checkpoint...")
            time.sleep(5)

    except KeyboardInterrupt:
        print("\n[Guardian] Supervisor interrupted by user. Performing graceful shutdown...")
    finally:
        if 'proc' in locals() and proc.poll() is None:
            proc.terminate()
        if dash_proc and dash_proc.poll() is None:
            dash_proc.terminate()
        if research_proc and research_proc.poll() is None:
            research_proc.terminate()
        cleanup_orphaned_games()
        print("[Guardian] Shutdown complete. All processes cleaned up.")

if __name__ == "__main__":
    main()
