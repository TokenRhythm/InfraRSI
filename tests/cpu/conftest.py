"""CPU tests: no warm-up of this machine's real GPUs before the toy jobs' runs (ProjectRunner._warm; the warm-up's own
tests turn it on)."""
import os

os.environ.setdefault('INFRARSI_NO_WARMUP', '1')
