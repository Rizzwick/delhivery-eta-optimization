import logging
import time
from contextlib import contextmanager


def get_logger(name: str = "delhivery") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s",
                                          datefmt="%H:%M:%S"))
        logger.addHandler(h)
    return logger


@contextmanager
def timed(label: str, logger: logging.Logger | None = None):
    log = logger or get_logger()
    start = time.time()
    log.info(f"START {label}")
    try:
        yield
    finally:
        log.info(f"DONE  {label} ({time.time() - start:.1f}s)")
