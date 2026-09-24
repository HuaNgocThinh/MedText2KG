"""Small provider-neutral contract for dataset adapters."""

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Protocol

from medtext2kg.datasets.models import DatasetSample


class DatasetRowError(ValueError):
    """A source row could not be converted into a canonical sample."""

    def __init__(self, row_number: int, message: str, *, field: str | None = None) -> None:
        self.row_number = row_number
        self.field = field
        location = f"row {row_number}"
        if field is not None:
            location += f", field {field!r}"
        super().__init__(f"Invalid dataset {location}: {message}")


DatasetErrorHandler = Callable[[DatasetRowError], None]


class DatasetAdapter(Protocol):
    """Convert a source file into canonical samples without external services."""

    name: str

    def load(
        self,
        path: Path,
        *,
        limit: int | None = None,
        on_error: DatasetErrorHandler | None = None,
    ) -> Iterable[DatasetSample]: ...
