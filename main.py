"""Camera Steering System - entry point.

    python main.py                # normal start (webcam + MediaPipe)
    python main.py --simulated    # no webcam: scripted hand landmarks
    python main.py --check        # verify the environment and exit
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Camera Steering System")
    parser.add_argument("--simulated", action="store_true",
                        help="run without a webcam using simulated hand landmarks")
    parser.add_argument("--check", action="store_true",
                        help="check dependencies and the hand model, then exit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from utils.logging_setup import configure_logging
    configure_logging()
    log = logging.getLogger("main")

    if args.check:
        from tools.check_environment import run_checks
        return run_checks()

    from ui.app import App
    try:
        app = App(force_simulated=args.simulated)
    except Exception:
        log.exception("Could not start the application")
        print("Startup failed - see the log in user_data/logs/app.log", file=sys.stderr)
        return 1
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
