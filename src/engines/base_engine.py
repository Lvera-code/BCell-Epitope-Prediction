"""Common abstract interface for the pipeline's computational engines.
"""

from abc import ABC, abstractmethod
from typing import Generic, List, Sequence, TypeVar

TIn = TypeVar("TIn")
TOut = TypeVar("TOut")


class BaseEngine(ABC, Generic[TIn, TOut]):
    """The minimum contract any inference engine of the pipeline must meet.

    Each phase of the pipeline (antigenicity, epitopes) implements this
    interface to allow engines to be composed and substituted transparently
    (the Strategy pattern), without coupling the orchestrator (``main.py``) to
    a concrete implementation.
    """

    @abstractmethod
    def run(self, items: Sequence[TIn]) -> List[TOut]:
        """Run inference over a batch of input data.

        Args:
            items: A homogeneous sequence of input items for this engine.

        Returns:
            A list of results, in the same logical order as ``items`` unless
            the engine documents otherwise explicitly.
        """
        raise NotImplementedError
