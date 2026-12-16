"""diestudy: computer-assisted die studies for hand-struck coinages."""
import os

__version__ = "0.4.1"


def default_jobs():
    """All but one of the cores this process may use; a container or taskset can allow fewer than the machine has."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS and Windows
        n = os.cpu_count() or 2
    return max(1, n - 1)
