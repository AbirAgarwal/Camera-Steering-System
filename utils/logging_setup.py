"""Logging configuration: console plus a rotating file in the user data folder."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from utils.paths import logs_dir

_configured = False


def configure_logging(level: int = logging.INFO) -> None:
    global _configured
    if _configured:
        return
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(level)

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)

    try:
        file_handler = RotatingFileHandler(
            logs_dir() / "app.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
    except OSError as exc:  # read-only folder etc.: console logging still works
        root.warning("File logging disabled: %s", exc)

    _configured = True
