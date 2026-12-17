import json
import logging
from pathlib import Path
from typing import Any


def get_logger(
    name: str = "mlops_pipeline",
    level: int = logging.INFO,
    log_file: str | Path | None = None,
    **kwargs: Any,
) -> logging.Logger:
    """Membuat dan mengembalikan instance logger ke console dan (opsional) file log."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        if log_file is not None:
            file_path = Path(log_file)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(file_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def log_event(logger: logging.Logger, event: str, **payload: Any) -> None:
    """Mencatat event terstruktur ke logger."""
    if payload:
        details = json.dumps(payload, default=str, ensure_ascii=False)
        logger.info("%s | %s", event, details)
    else:
        logger.info("%s", event)