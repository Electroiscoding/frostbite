"""F083: Optional Phase-4 Frost-Byte 1.58-bit Ternary Mamba-2 auto-upgrade gate."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from frostbite_evolve.engine import frost_byte_mamba2_auto_upgrade_gate


def test_frost_byte_gate():
    ok, reason = frost_byte_mamba2_auto_upgrade_gate(5000, 20000, [0.9, 0.9, 0.9], [0.8, 0.8, 0.8], 1_000_000, 20.0, True)
    assert not ok and "LOCKED" in reason

    ok2, reason2 = frost_byte_mamba2_auto_upgrade_gate(12000, 60000, [0.83, 0.83, 0.83], [0.80, 0.80, 0.80], 1_000_000, 20.0, True)
    assert not ok2 and "F1 gain" in reason2

    ok3, reason3 = frost_byte_mamba2_auto_upgrade_gate(12000, 60000, [0.86, 0.85, 0.87], [0.80, 0.80, 0.80], 1_500_000, 22.0, True)
    assert ok3 and "PROMOTE" in reason3
