"""Static registry for supported Release 2 dataset adapters."""

from collections.abc import Callable, Mapping
from types import MappingProxyType

from medtext2kg.datasets.adapters.base import DatasetAdapter
from medtext2kg.datasets.adapters.disease_diagnosis import DiseaseDiagnosisAdapter


class DatasetAdapterNotFoundError(LookupError):
    """No adapter is registered under the requested name."""


class DatasetAdapterRegistry:
    def __init__(self) -> None:
        self._factories: Mapping[str, Callable[[], DatasetAdapter]] = MappingProxyType(
            {"disease_diagnosis": DiseaseDiagnosisAdapter}
        )

    def get(self, name: str) -> DatasetAdapter:
        try:
            factory = self._factories[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._factories))
            raise DatasetAdapterNotFoundError(
                f"Unknown dataset adapter {name!r}; available adapters: {available}"
            ) from exc
        return factory()

    @property
    def available(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))


registry = DatasetAdapterRegistry()
