"""Hardware capability regression tests without requiring a CUDA runtime."""

from types import SimpleNamespace

import pytest

from medtext2kg.hardware import cuda_has_native_bf16


class ModernCuda:
    def __init__(
        self,
        *,
        available: bool,
        reported_bf16: bool,
        native_bf16: bool,
        capability: tuple[int, int],
    ) -> None:
        self.available = available
        self.reported_bf16 = reported_bf16
        self.native_bf16 = native_bf16
        self.capability = capability
        self.including_emulation_values: list[bool] = []

    def is_available(self) -> bool:
        return self.available

    def is_bf16_supported(self, including_emulation: bool = True) -> bool:
        self.including_emulation_values.append(including_emulation)
        return self.reported_bf16 if including_emulation else self.native_bf16

    def get_device_capability(self, _device_index: int) -> tuple[int, int]:
        return self.capability


class LegacyCuda:
    def __init__(self, capability: tuple[int, int], reported_bf16: bool) -> None:
        self.capability = capability
        self.reported_bf16 = reported_bf16

    def is_available(self) -> bool:
        return True

    def is_bf16_supported(self) -> bool:
        return self.reported_bf16

    def get_device_capability(self, device_index: int) -> tuple[int, int]:
        assert device_index == 0
        return self.capability


def test_cuda_native_bf16_is_false_without_cuda():
    cuda = ModernCuda(
        available=False,
        reported_bf16=False,
        native_bf16=False,
        capability=(0, 0),
    )

    assert not cuda_has_native_bf16(SimpleNamespace(cuda=cuda))
    assert cuda.including_emulation_values == []


def test_cuda_native_bf16_rejects_t4_emulation():
    cuda = ModernCuda(
        available=True,
        reported_bf16=True,
        native_bf16=False,
        capability=(7, 5),
    )

    assert not cuda_has_native_bf16(SimpleNamespace(cuda=cuda))
    assert cuda.including_emulation_values == [False]


def test_cuda_native_bf16_accepts_native_gpu():
    cuda = ModernCuda(
        available=True,
        reported_bf16=True,
        native_bf16=True,
        capability=(8, 0),
    )

    assert cuda_has_native_bf16(SimpleNamespace(cuda=cuda))
    assert cuda.including_emulation_values == [False]


@pytest.mark.parametrize(
    ("capability", "reported_bf16", "expected"),
    [((7, 5), True, False), ((8, 0), True, True), ((8, 0), False, False)],
)
def test_cuda_native_bf16_legacy_api_uses_compute_capability(capability, reported_bf16, expected):
    torch_module = SimpleNamespace(cuda=LegacyCuda(capability, reported_bf16))

    assert cuda_has_native_bf16(torch_module) is expected
