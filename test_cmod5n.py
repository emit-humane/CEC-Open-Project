"""
Unit tests for CMOD5.N GMF implementation (cmod5n.py)
======================================================
Run with:
    pytest tests/test_cmod5n.py -v
"""

import sys
import os
import math
import pytest
import numpy as np

# Allow running from any working directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cmod5n import (
    cmod5n_forward,
    cmod5n_inverse,
    retrieve_wind_speed_grid,
    compute_phi,
    wind_speed_dir_to_uv,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def sigma0_to_db(sigma0_lin: float) -> float:
    return 10.0 * math.log10(sigma0_lin)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Forward model – sanity checks
# ─────────────────────────────────────────────────────────────────────────────

class TestCMOD5NForward:
    """CMOD5.N forward: σ⁰ = f(v, φ, θ)"""

    def test_output_positive(self):
        """σ⁰ (linear) must be positive for any valid input."""
        sigma0 = cmod5n_forward(v=10.0, phi_deg=0.0, inc_deg=40.0)
        assert sigma0 > 0, f"Expected positive σ⁰, got {sigma0}"

    def test_upwind_greater_than_crosswind(self):
        """
        Upwind (φ=0°) backscatter > crosswind (φ=90°) at moderate wind speed.
        This is a fundamental property of the CMOD family.
        """
        inc = 40.0
        v = 10.0
        sigma_up   = cmod5n_forward(v, phi_deg=0.0,  inc_deg=inc)
        sigma_cross = cmod5n_forward(v, phi_deg=90.0, inc_deg=inc)
        assert sigma_up > sigma_cross, (
            f"Expected σ⁰_upwind ({sigma_up:.5f}) > σ⁰_crosswind ({sigma_cross:.5f})"
        )

    def test_upwind_greater_than_downwind(self):
        """Upwind (φ=0°) > downwind (φ=180°) — the fore/aft asymmetry."""
        inc = 40.0
        v = 10.0
        sigma_up   = cmod5n_forward(v, phi_deg=0.0,   inc_deg=inc)
        sigma_down = cmod5n_forward(v, phi_deg=180.0,  inc_deg=inc)
        assert sigma_up > sigma_down, (
            f"Expected σ⁰_upwind ({sigma_up:.5f}) > σ⁰_downwind ({sigma_down:.5f})"
        )

    def test_sigma0_increases_with_wind_speed(self):
        """Higher wind → higher σ⁰ (monotone in valid range)."""
        inc = 40.0
        phi = 0.0
        speeds = [5.0, 10.0, 15.0, 20.0]
        sigmas = [cmod5n_forward(v, phi, inc) for v in speeds]
        for i in range(len(sigmas) - 1):
            assert sigmas[i] < sigmas[i + 1], (
                f"σ⁰ not monotone: v={speeds[i]} → {sigmas[i]:.5f}, "
                f"v={speeds[i+1]} → {sigmas[i+1]:.5f}"
            )

    @pytest.mark.parametrize("inc_deg", [20, 30, 40, 45])
    def test_known_dB_range(self, inc_deg):
        """σ⁰ at v=10 m/s should fall between -20 dB and -10 dB (typical C-band)."""
        sigma0 = cmod5n_forward(v=10.0, phi_deg=0.0, inc_deg=inc_deg)
        db = sigma0_to_db(sigma0)
        assert -20 < db < -10, (
            f"σ⁰={db:.2f} dB at θ={inc_deg}° is outside expected range [-20, -10]"
        )

    def test_published_values_10ms(self):
        """
        Cross-check against Hersbach (2010) Table 2 approximate values at
        v=10 m/s, θ=40°:
            φ=  0°  → σ⁰ ≈ -14.5 dB  (upwind)
            φ=180°  → σ⁰ ≈ -15.8 dB  (downwind)
            φ= 90°  → σ⁰ ≈ -16.9 dB  (crosswind)
        Tolerance: ±1.5 dB to account for model discretisation.
        """
        v, inc = 10.0, 40.0
        expected = {0.0: -14.5, 180.0: -15.8, 90.0: -16.9}
        for phi, ref_db in expected.items():
            sigma0 = cmod5n_forward(v, phi, inc)
            db = sigma0_to_db(sigma0)
            assert abs(db - ref_db) < 1.5, (
                f"φ={phi}°: got {db:.2f} dB, expected ≈{ref_db} dB "
                f"(Hersbach 2010)"
            )


# ─────────────────────────────────────────────────────────────────────────────
# 2. Inverse model – retrieval accuracy
# ─────────────────────────────────────────────────────────────────────────────

class TestCMOD5NInverse:
    """CMOD5.N inverse: v = f⁻¹(σ⁰, φ, θ)"""

    @pytest.mark.parametrize("v_true", [3.0, 5.0, 8.0, 10.0, 12.0, 15.0])
    def test_roundtrip_accuracy(self, v_true):
        """
        Forward → inverse should recover wind speed within ±0.2 m/s
        for a range of true speeds.
        """
        phi_deg = 30.0
        inc_deg = 38.0
        sigma0 = cmod5n_forward(v_true, phi_deg, inc_deg)
        v_retrieved = cmod5n_inverse(sigma0, phi_deg, inc_deg)
        assert abs(v_retrieved - v_true) < 0.2, (
            f"Roundtrip error: true={v_true} m/s, retrieved={v_retrieved:.4f} m/s"
        )

    @pytest.mark.parametrize("phi_deg", [0, 45, 90, 135, 180])
    def test_roundtrip_various_phi(self, phi_deg):
        """Roundtrip accuracy across all relative wind directions."""
        v_true  = 10.0
        inc_deg = 40.0
        sigma0 = cmod5n_forward(v_true, phi_deg, inc_deg)
        v_ret  = cmod5n_inverse(sigma0, phi_deg, inc_deg)
        assert abs(v_ret - v_true) < 0.2, (
            f"φ={phi_deg}°: true={v_true}, retrieved={v_ret:.4f}"
        )

    def test_zero_or_very_low_sigma0_clipped(self):
        """Very low σ⁰ should not raise an exception — returns low speed or raises ValueError."""
        # Should either return a small value or raise ValueError
        try:
            v = cmod5n_inverse(sigma0=1e-9, phi_deg=0.0, inc_deg=40.0)
            assert v >= 0
        except (ValueError, RuntimeError):
            pass  # Acceptable — below valid range

    def test_retrieval_at_boundary_incidence(self):
        """CMOD5.N is defined for θ in [17°, 50°] — check near boundaries."""
        for inc in [18.0, 48.0]:
            sigma0 = cmod5n_forward(v=10.0, phi_deg=0.0, inc_deg=inc)
            v = cmod5n_inverse(sigma0, phi_deg=0.0, inc_deg=inc)
            assert abs(v - 10.0) < 0.5, (
                f"θ={inc}°: retrieved={v:.3f} m/s, expected ≈10.0"
            )


# ─────────────────────────────────────────────────────────────────────────────
# 3. Grid retrieval
# ─────────────────────────────────────────────────────────────────────────────

class TestRetrieveWindSpeedGrid:

    def test_output_shape_matches_input(self):
        """Output grid shape must match input sigma0 grid shape."""
        rows, cols = 20, 30
        rng = np.random.default_rng(42)
        # Generate physically plausible sigma0 values (forward model at 5-12 m/s)
        sigma0_grid  = rng.uniform(0.02, 0.25, (rows, cols))
        phi_grid     = rng.uniform(0, 360, (rows, cols))
        inc_grid     = np.full((rows, cols), 38.0)
        result = retrieve_wind_speed_grid(sigma0_grid, phi_grid, inc_grid)
        assert result.shape == (rows, cols), (
            f"Expected shape ({rows},{cols}), got {result.shape}"
        )

    def test_output_non_negative(self):
        """Wind speeds must be ≥ 0."""
        rows, cols = 10, 10
        sigma0_grid = np.full((rows, cols), cmod5n_forward(8.0, 0.0, 38.0))
        phi_grid    = np.zeros((rows, cols))
        inc_grid    = np.full((rows, cols), 38.0)
        result = retrieve_wind_speed_grid(sigma0_grid, phi_grid, inc_grid)
        assert (result >= 0).all(), "Some retrieved wind speeds are negative"

    def test_uniform_sigma0_gives_uniform_speed(self):
        """A uniform σ⁰ grid with uniform φ/θ should give uniform wind speed."""
        v_true  = 9.5
        phi_deg = 45.0
        inc_deg = 40.0
        sigma0 = cmod5n_forward(v_true, phi_deg, inc_deg)

        rows, cols = 5, 5
        sigma0_grid = np.full((rows, cols), sigma0)
        phi_grid    = np.full((rows, cols), phi_deg)
        inc_grid    = np.full((rows, cols), inc_deg)

        result = retrieve_wind_speed_grid(sigma0_grid, phi_grid, inc_grid)
        assert np.allclose(result, v_true, atol=0.3), (
            f"Expected uniform ≈{v_true}, got range [{result.min():.2f}, {result.max():.2f}]"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 4. compute_phi
# ─────────────────────────────────────────────────────────────────────────────

class TestComputePhi:
    """
    φ is the angle between the wind-blowing-toward direction and the SAR look
    direction. Sentinel-1 is right-looking: look_dir = heading + 90°.

    With sensor_heading=0° (flying north), look_dir = 90° (radar looks east).
    """

    def test_upwind_case(self):
        """
        Upwind (φ=0°): wind blows INTO the radar look direction.
        Sensor heading=0° → look_dir=90° (east).
        Wind from west (met=270°) blows east → φ=0°.
        """
        phi = compute_phi(wind_dir_met_deg=270.0, sensor_heading_deg=0.0)
        assert abs(phi % 360) < 1.0, f"Expected φ≈0°, got {phi}°"

    def test_crosswind_case(self):
        """
        Crosswind (φ=90°): wind blows at 90° to look direction.
        Sensor heading=0° → look_dir=90° (east).
        Wind from north (met=0°) blows south → φ=90°.
        """
        phi = compute_phi(wind_dir_met_deg=0.0, sensor_heading_deg=0.0)
        assert abs(phi - 90.0) < 1.0, f"Expected φ=90°, got {phi}°"

    def test_downwind_case(self):
        """
        Downwind (φ=180°): wind blows AWAY from the radar.
        Sensor heading=0° → look_dir=90° (east).
        Wind from east (met=90°) blows west → φ=180°.
        """
        phi = compute_phi(wind_dir_met_deg=90.0, sensor_heading_deg=0.0)
        assert abs(phi - 180.0) < 1.0, f"Expected φ=180°, got {phi}°"

    def test_output_in_0_360(self):
        """φ must be in [0, 360)."""
        for wd in range(0, 360, 30):
            for sh in range(0, 360, 45):
                phi = compute_phi(float(wd), float(sh))
                assert 0 <= phi < 360, f"φ={phi} out of [0, 360) for wd={wd}, sh={sh}"


# ─────────────────────────────────────────────────────────────────────────────
# 5. wind_speed_dir_to_uv
# ─────────────────────────────────────────────────────────────────────────────

class TestWindSpeedDirToUV:

    def test_northerly_wind(self):
        """Wind from north (dir=0°) → u=0, v<0 (blowing southward)."""
        u, v = wind_speed_dir_to_uv(speed=10.0, direction_deg=0.0)
        assert abs(u) < 0.01, f"Expected u≈0, got {u}"
        assert v < 0,         f"Expected v<0, got {v}"
        assert abs(abs(v) - 10.0) < 0.01

    def test_easterly_wind(self):
        """Wind from east (dir=90°) → u<0, v=0 (blowing westward)."""
        u, v = wind_speed_dir_to_uv(speed=10.0, direction_deg=90.0)
        assert u < 0,         f"Expected u<0, got {u}"
        assert abs(v) < 0.01, f"Expected v≈0, got {v}"

    def test_southerly_wind(self):
        """Wind from south (dir=180°) → u=0, v>0 (blowing northward)."""
        u, v = wind_speed_dir_to_uv(speed=10.0, direction_deg=180.0)
        assert abs(u) < 0.01, f"Expected u≈0, got {u}"
        assert v > 0,         f"Expected v>0, got {v}"

    def test_speed_preserved(self):
        """Vector magnitude must equal input speed."""
        speed = 7.5
        for direction in [0, 45, 90, 135, 180, 225, 270, 315]:
            u, v = wind_speed_dir_to_uv(speed, float(direction))
            magnitude = math.sqrt(u**2 + v**2)
            assert abs(magnitude - speed) < 0.01, (
                f"Speed not preserved at dir={direction}°: "
                f"|({u:.3f},{v:.3f})| = {magnitude:.4f} ≠ {speed}"
            )

    def test_zero_speed(self):
        """Zero speed → zero components."""
        u, v = wind_speed_dir_to_uv(0.0, 45.0)
        assert u == 0.0 and v == 0.0
