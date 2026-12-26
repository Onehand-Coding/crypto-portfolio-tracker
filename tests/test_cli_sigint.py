"""Ctrl+C at an interactive CLI prompt must exit cleanly, not leave input threads."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_cli_menu_handles_ctrl_c_at_prompt():
    script = """
import builtins
import os
import signal
import threading
import time

from crypto_portfolio_tracker import __main__ as cli


class FakeTracker:
    offline_mode = False


def fake_input(prompt=""):
    time.sleep(30)


async def fake_amain():
    await cli.run_main_menu(FakeTracker())


def send_sigint():
    time.sleep(0.4)
    os.kill(os.getpid(), signal.SIGINT)


builtins.input = fake_input
cli.amain = fake_amain
threading.Thread(target=send_sigint, daemon=True).start()
cli.main()
print("CLEAN_EXIT", flush=True)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )

    assert result.returncode == 0
    assert "Exiting due to user interruption." in result.stdout
    assert "CLEAN_EXIT" in result.stdout
    assert "Exception ignored" not in result.stdout + result.stderr
