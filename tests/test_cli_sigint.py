"""Ctrl+C at an interactive CLI prompt must exit cleanly, not leave input threads."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRELUDE = """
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
"""


def _run_cli_script(body: str):
    script = PRELUDE + body + '\nprint("CLEAN_EXIT", flush=True)\n'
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


def test_cli_main_handles_ctrl_c_at_prompt():
    _run_cli_script("cli.main()")


def test_cpt_launcher_handles_ctrl_c_at_prompt():
    _run_cli_script(
        """
import sys
from crypto_portfolio_tracker import launcher

sys.argv = ["cpt", "cli"]
launcher.main()
"""
    )
