import resource
from typing import Callable, Optional


def memory_limit_preexec_fn(max_memory_mb: Optional[int]) -> Optional[Callable[[], None]]:
    if not max_memory_mb or max_memory_mb <= 0:
        return None

    max_bytes = max_memory_mb * 1024 * 1024

    def _set_limit() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (max_bytes, max_bytes))

    return _set_limit
