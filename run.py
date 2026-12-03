"""Start the whole web app.

    python run.py          build the website and serve it with the API on one address
    python run.py --dev    reload on code changes: API on port 8000, website on port 5173
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"


def npm(*arguments):
    program = shutil.which("npm")
    if program is None:
        raise SystemExit("npm was not found. Install Node.js, then run this again.")
    return [program, *arguments]


def stop(process):
    if process.poll() is not None:
        return
    if os.name == "nt":  # npm starts child processes that terminate() would leave behind.
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
    else:
        process.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev", action="store_true", help="reload on code changes")
    parser.add_argument("--port", type=int, default=8000, help="port of the app (not used with --dev)")
    options = parser.parse_args()

    if not (FRONTEND / "node_modules").is_dir():
        subprocess.run(npm("ci"), cwd=FRONTEND, check=True)
    server = [sys.executable, "-m", "uvicorn", "src.app.main:app", "--host", "127.0.0.1"]

    if not options.dev:
        subprocess.run(npm("run", "build"), cwd=FRONTEND, check=True)
        print(f"\nNeuroVision: http://127.0.0.1:{options.port}/   (Ctrl+C to stop)\n")
        subprocess.run([*server, "--port", str(options.port)], cwd=ROOT)
        return

    processes = []
    try:
        processes.append(subprocess.Popen([*server, "--port", "8000", "--reload", "--reload-dir", "src"], cwd=ROOT))
        processes.append(subprocess.Popen(npm("run", "dev", "--", "--host", "127.0.0.1", "--strictPort"), cwd=FRONTEND))
        print("\nNeuroVision (development): http://127.0.0.1:5173/   (Ctrl+C to stop)\n")
        processes[-1].wait()
    finally:
        for process in processes:
            stop(process)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
