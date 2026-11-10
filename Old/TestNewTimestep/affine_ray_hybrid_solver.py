"""
Rechecked hybrid solver for the original affine-ray equations.

Physical equations
------------------
For each photon family, along the affine ray s,

    d f_sigma / d s = Gamma(x_sigma(s), t(s)) * (S + f_sigma),

where

    Gamma(x,t) = GEnh0_adim * n(x,t) * sqrt(x),
    S = 1 + 2*f0,
    dt/ds = 1,
    |dx_naive/ds| = 1.

The grazing trajectory is represented by one unfolded affine-path coordinate
q.  q=0 is the outer incoming boundary, q=L is the turning point x=1, and
q=2L is the outer outgoing point, with L=x_max-1 and

    x(q) = 1 + abs(q-L).

Defining

    z = log((S+f)/S),
    a = log(n),

the original ray equation becomes, along a photon ray,

    d z / d s = Gamma.

The code stores z on the fixed unfolded path grid and advances it with a
well-balanced upwind method-of-lines discretization.  This is only numerical
bookkeeping for the same affine rays; no new physical photon equation is
introduced.  The well-balanced source makes the frozen-density backward
integral an exact discrete steady state, eliminating the h-dependent
stationary error in the previous repeated-interpolation implementation.

The density equation is

    d n/dt = -kappa*n*Q,
    kappa = (Rt/clight)*G_a,
    Q = S + f_out/(2*pi*x^2)
          + (4*pi-1/x^2)/(2*pi)*f_in.

In logarithmic density, da/dt=-kappa*Q, so positivity is automatic.

Time integration
----------------
The fully dynamic phase uses the embedded Bogacki-Shampine RK3(2) pair with
adaptive dt=ds on a fixed uniform radial grid.  The timestep is limited by a
CFL cap and by optional physical-change caps.  If the requested error cannot
be met at dynamic_dt_min, UnresolvedDynamicsError is raised; inaccurate steps
are never force-accepted.

The late phase is entered only after the dynamic photon fields agree directly
with frozen-density backward affine integrals for a sustained interval and
the density changes slowly over the complete ray-memory time.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
from numba import njit, prange


_TWO_PI = 2.0 * math.pi
_FOUR_PI = 4.0 * math.pi
_MAX_LOG_PHOTON = 680.0
_TIME_EPS_FACTOR = 100.0


class UnresolvedDynamicsError(RuntimeError):
    """The requested dynamic accuracy requires dt below its configured floor."""

    def __init__(self, message: str, diagnostics: Dict[str, Any]):
        super().__init__(message)
        self.diagnostics = diagnostics


class ComputationalBudgetExceededError(RuntimeError):
    """The dynamic phase exceeded a user-supplied accepted-step budget."""

    def __init__(self, message: str, diagnostics: Dict[str, Any]):
        super().__init__(message)
        self.diagnostics = diagnostics


@njit
def na0_cusp_norm(r, gammaSP0, Rsp, rmin=1.0):
    """Current cusp profile retained from the user's implementation.

    Rsp is retained for call compatibility; the present formula does not use
    it explicitly.
    """
    return np.where(r >= rmin, r ** (-gammaSP0), 0.0)


@njit(inline="always")
def _weights_at_x(x: float) -> Tuple[float, float]:
    inv_x2 = 1.0 / (x * x)
    return inv_x2 / _TWO_PI, (_FOUR_PI - inv_x2) / _TWO_PI


@njit(inline="always")
def _safe_density_from_log(a: float) -> float:
    if a == -math.inf or a < -745.0:
        return 0.0
    return math.exp(a)


@njit(inline="always")
def _safe_photon_from_log(z: float, stimulation: float) -> Tuple[float, int]:
    if not math.isfinite(z) or z > _MAX_LOG_PHOTON:
        return math.inf, 1
    return stimulation * math.expm1(z), 0


@njit
def _physical_from_log_state(
    a: np.ndarray,
    z_path: np.ndarray,
    stimulation: float,
    n_out: np.ndarray,
    f_out: np.ndarray,
    f_in: np.ndarray,
) -> int:
    """Map log-density and unfolded log-photon amplitude to physical arrays."""
    Nx = len(a)
    center = Nx - 1
    status = 0

    for i in range(Nx):
        n_out[i] = _safe_density_from_log(a[i])

        z_in = z_path[center - i]
        z_out = z_path[center + i]

        if z_out < 0.0 and z_out >= -1.0e-10:
            z_out = 0.0
        if z_in < 0.0 and z_in >= -1.0e-10:
            z_in = 0.0
        f_out_i, bad_out = _safe_photon_from_log(z_out, stimulation)
        f_in_i, bad_in = _safe_photon_from_log(z_in, stimulation)
        f_out[i] = f_out_i
        f_in[i] = f_in_i
        if bad_out != 0 or bad_in != 0:
            status = 1

    # The prescribed outer incoming boundary is exact.
    f_in[Nx - 1] = 0.0
    return status


@njit
def _build_gamma_path(
    a: np.ndarray,
    x_p: np.ndarray,
    GEnh0_adim: float,
    gamma_path: np.ndarray,
) -> Tuple[float, int]:
    """Build Gamma on incoming+outgoing copies of the radial grid."""
    Nx = len(x_p)
    center = Nx - 1
    max_gamma = 0.0
    max_index = 0

    for i in range(Nx):
        n_i = _safe_density_from_log(a[i])
        gamma_i = GEnh0_adim * n_i * math.sqrt(x_p[i])
        gamma_path[center - i] = gamma_i
        gamma_path[center + i] = gamma_i
        if gamma_i > max_gamma:
            max_gamma = gamma_i
            max_index = i

    return max_gamma, max_index


@njit
def _affine_log_rhs(
    a: np.ndarray,
    z_path: np.ndarray,
    x_p: np.ndarray,
    dx: float,
    Rt: float,
    clight: float,
    G_a: float,
    f0: float,
    GEnh0_adim: float,
    spatial_order: int,
    gamma_path: np.ndarray,
    da: np.ndarray,
    dz: np.ndarray,
) -> Tuple[int, float, int, float, int]:
    """Semidiscrete RHS derived from the affine-ray equations.

    spatial_order=1 uses first-order upwind.  spatial_order=2 uses a
    second-order backward difference in the path interior.  In both cases the
    source is discretized consistently so the trapezoidal backward integral
    is an exact frozen-density discrete steady state.
    """
    Nx = len(a)
    Nq = len(z_path)
    center = Nx - 1
    stimulation = 1.0 + 2.0 * f0
    density_prefactor = (Rt / clight) * G_a

    max_gamma, gamma_index = _build_gamma_path(
        a, x_p, GEnh0_adim, gamma_path
    )

    # Photon path boundary: zero incoming abundance at x=x_max, hence z=0.
    dz[0] = 0.0

    if Nq > 1:
        increment_j = 0.5 * dx * (gamma_path[0] + gamma_path[1])
        dz[1] = -((z_path[1] - z_path[0]) / dx) + increment_j / dx

    if spatial_order == 1:
        for j in range(2, Nq):
            increment_j = 0.5 * dx * (
                gamma_path[j - 1] + gamma_path[j]
            )
            dz[j] = -((z_path[j] - z_path[j - 1]) / dx) + increment_j / dx
    else:
        # Second-order well-balanced backward difference.
        for j in range(2, Nq):
            increment_j = 0.5 * dx * (
                gamma_path[j - 1] + gamma_path[j]
            )
            increment_prev = 0.5 * dx * (
                gamma_path[j - 2] + gamma_path[j - 1]
            )
            derivative = (
                3.0 * z_path[j]
                - 4.0 * z_path[j - 1]
                + z_path[j - 2]
            ) / (2.0 * dx)
            source = (3.0 * increment_j - increment_prev) / (2.0 * dx)
            dz[j] = -derivative + source

    max_decay = 0.0
    decay_index = 0

    for i in range(Nx):
        z_in = z_path[center - i]
        z_out = z_path[center + i]

        if (
            not math.isfinite(z_in)
            or not math.isfinite(z_out)
            or z_in > _MAX_LOG_PHOTON
            or z_out > _MAX_LOG_PHOTON
            or z_in < -1.0e-10
            or z_out < -1.0e-10
        ):
            return 1, max_gamma, gamma_index, math.inf, i

        if z_in < 0.0:
            z_in = 0.0
        if z_out < 0.0:
            z_out = 0.0
        f_in = stimulation * math.expm1(z_in)
        f_out = stimulation * math.expm1(z_out)
        w_out, w_in = _weights_at_x(x_p[i])
        Q = stimulation + w_out * f_out + w_in * f_in
        decay = density_prefactor * Q

        if not math.isfinite(decay) or decay < 0.0:
            return 2, max_gamma, gamma_index, decay, i

        da[i] = -decay
        if decay > max_decay:
            max_decay = decay
            decay_index = i

    return 0, max_gamma, gamma_index, max_decay, decay_index


@njit
def _combine_stage(
    base: np.ndarray,
    increment: np.ndarray,
    factor: float,
    out: np.ndarray,
) -> None:
    for i in range(len(base)):
        out[i] = base[i] + factor * increment[i]


@njit
def _bs23_trial(
    a: np.ndarray,
    z: np.ndarray,
    x_p: np.ndarray,
    dx: float,
    h: float,
    Rt: float,
    clight: float,
    G_a: float,
    f0: float,
    GEnh0_adim: float,
    spatial_order: int,
    gamma_path: np.ndarray,
    k1a: np.ndarray,
    k2a: np.ndarray,
    k3a: np.ndarray,
    k4a: np.ndarray,
    k1z: np.ndarray,
    k2z: np.ndarray,
    k3z: np.ndarray,
    k4z: np.ndarray,
    a_stage: np.ndarray,
    z_stage: np.ndarray,
    a_high: np.ndarray,
    z_high: np.ndarray,
    a_low: np.ndarray,
    z_low: np.ndarray,
) -> Tuple[int, float, int, float, int]:
    """One Bogacki-Shampine RK3(2) embedded trial."""
    status, max_g, ig, max_d, idc = _affine_log_rhs(
        a, z, x_p, dx, Rt, clight, G_a, f0, GEnh0_adim,
        spatial_order, gamma_path, k1a, k1z,
    )
    if status != 0:
        return status, max_g, ig, max_d, idc

    _combine_stage(a, k1a, 0.5 * h, a_stage)
    _combine_stage(z, k1z, 0.5 * h, z_stage)
    z_stage[0] = 0.0
    status, max_g2, ig2, max_d2, idc2 = _affine_log_rhs(
        a_stage, z_stage, x_p, dx, Rt, clight, G_a, f0,
        GEnh0_adim, spatial_order, gamma_path, k2a, k2z,
    )
    if status != 0:
        return status, max_g2, ig2, max_d2, idc2

    _combine_stage(a, k2a, 0.75 * h, a_stage)
    _combine_stage(z, k2z, 0.75 * h, z_stage)
    z_stage[0] = 0.0
    status, max_g3, ig3, max_d3, idc3 = _affine_log_rhs(
        a_stage, z_stage, x_p, dx, Rt, clight, G_a, f0,
        GEnh0_adim, spatial_order, gamma_path, k3a, k3z,
    )
    if status != 0:
        return status, max_g3, ig3, max_d3, idc3

    for i in range(len(a)):
        a_high[i] = a[i] + h * (
            (2.0 / 9.0) * k1a[i]
            + (1.0 / 3.0) * k2a[i]
            + (4.0 / 9.0) * k3a[i]
        )
    for j in range(len(z)):
        z_high[j] = z[j] + h * (
            (2.0 / 9.0) * k1z[j]
            + (1.0 / 3.0) * k2z[j]
            + (4.0 / 9.0) * k3z[j]
        )
    z_high[0] = 0.0

    status, max_g4, ig4, max_d4, idc4 = _affine_log_rhs(
        a_high, z_high, x_p, dx, Rt, clight, G_a, f0,
        GEnh0_adim, spatial_order, gamma_path, k4a, k4z,
    )
    if status != 0:
        return status, max_g4, ig4, max_d4, idc4

    for i in range(len(a)):
        a_low[i] = a[i] + h * (
            (7.0 / 24.0) * k1a[i]
            + 0.25 * k2a[i]
            + (1.0 / 3.0) * k3a[i]
            + 0.125 * k4a[i]
        )
    for j in range(len(z)):
        z_low[j] = z[j] + h * (
            (7.0 / 24.0) * k1z[j]
            + 0.25 * k2z[j]
            + (1.0 / 3.0) * k3z[j]
            + 0.125 * k4z[j]
        )
    z_low[0] = 0.0

    max_gamma = max(max_g, max_g2, max_g3, max_g4)
    if max_gamma == max_g:
        gamma_index = ig
    elif max_gamma == max_g2:
        gamma_index = ig2
    elif max_gamma == max_g3:
        gamma_index = ig3
    else:
        gamma_index = ig4

    max_decay = max(max_d, max_d2, max_d3, max_d4)
    if max_decay == max_d:
        decay_index = idc
    elif max_decay == max_d2:
        decay_index = idc2
    elif max_decay == max_d3:
        decay_index = idc3
    else:
        decay_index = idc4

    return 0, max_gamma, gamma_index, max_decay, decay_index


@njit
def _dynamic_error_metrics(
    a_high: np.ndarray,
    z_high: np.ndarray,
    a_low: np.ndarray,
    z_low: np.ndarray,
    x_p: np.ndarray,
    stimulation: float,
    rtol_n: float,
    atol_n: float,
    rtol_fg: float,
    atol_fg: float,
    active_density_fraction: float,
) -> Tuple[float, float, float, float, float, float]:
    Nx = len(a_high)
    center = Nx - 1

    n_max = 0.0
    for i in range(Nx):
        nh = _safe_density_from_log(a_high[i])
        nl = _safe_density_from_log(a_low[i])
        if max(nh, nl) > n_max:
            n_max = max(nh, nl)
    active_floor = active_density_fraction * n_max

    sum_n = 0.0
    sum_out = 0.0
    sum_in = 0.0
    max_n = 0.0
    max_out = 0.0
    max_in = 0.0
    count_n = 0

    for i in range(Nx):
        nh = _safe_density_from_log(a_high[i])
        nl = _safe_density_from_log(a_low[i])
        if max(nh, nl) >= active_floor:
            scale_n = atol_n + rtol_n * max(abs(nh), abs(nl))
            err_n = abs(nh - nl) / scale_n
            sum_n += err_n * err_n
            count_n += 1
            if err_n > max_n:
                max_n = err_n

        zh_out = z_high[center + i]
        zl_out = z_low[center + i]
        zh_in = z_high[center - i]
        zl_in = z_low[center - i]

        if (
            zh_out > _MAX_LOG_PHOTON or zl_out > _MAX_LOG_PHOTON
            or zh_in > _MAX_LOG_PHOTON or zl_in > _MAX_LOG_PHOTON
        ):
            return math.inf, math.inf, math.inf, math.inf, math.inf, math.inf

        fh_out = stimulation * math.expm1(zh_out)
        fl_out = stimulation * math.expm1(zl_out)
        fh_in = stimulation * math.expm1(zh_in)
        fl_in = stimulation * math.expm1(zl_in)

        scale_out = atol_fg + rtol_fg * max(abs(fh_out), abs(fl_out))
        scale_in = atol_fg + rtol_fg * max(abs(fh_in), abs(fl_in))
        err_out = abs(fh_out - fl_out) / scale_out
        err_in = abs(fh_in - fl_in) / scale_in
        sum_out += err_out * err_out
        sum_in += err_in * err_in
        if err_out > max_out:
            max_out = err_out
        if err_in > max_in:
            max_in = err_in

    rms_n = 0.0 if count_n == 0 else math.sqrt(sum_n / count_n)
    return (
        rms_n,
        max_n,
        math.sqrt(sum_out / Nx),
        max_out,
        math.sqrt(sum_in / Nx),
        max_in,
    )


@njit
def _quasistatic_log_path(
    a: np.ndarray,
    x_p: np.ndarray,
    GEnh0_adim: float,
    z_qs: np.ndarray,
    gamma_path: np.ndarray,
) -> int:
    """Backward affine integral on a frozen density, stored as log amplitude."""
    dx = x_p[1] - x_p[0]
    max_gamma, _ = _build_gamma_path(a, x_p, GEnh0_adim, gamma_path)
    if not math.isfinite(max_gamma):
        return 1

    z_qs[0] = 0.0
    for j in range(1, len(z_qs)):
        z_qs[j] = z_qs[j - 1] + 0.5 * dx * (
            gamma_path[j - 1] + gamma_path[j]
        )
        if not math.isfinite(z_qs[j]) or z_qs[j] > _MAX_LOG_PHOTON:
            return 1
    return 0


def solve_quasistatic_affine_rays(
    n_val: np.ndarray,
    x_p: np.ndarray,
    GEnh0_adim: float,
    f0: float,
    f_out: np.ndarray,
    f_in: np.ndarray,
) -> int:
    """Compute frozen-density photon abundances by backward affine integration."""
    n_val = np.asarray(n_val, dtype=np.float64)
    x_p = np.asarray(x_p, dtype=np.float64)
    Nx = len(x_p)
    a = np.full(Nx, -math.inf, dtype=np.float64)
    positive = n_val > 0.0
    a[positive] = np.log(n_val[positive])
    z = np.empty(2 * Nx - 1, dtype=np.float64)
    gamma = np.empty_like(z)
    status = _quasistatic_log_path(a, x_p, GEnh0_adim, z, gamma)
    if status != 0:
        return status
    stimulation = 1.0 + 2.0 * f0
    center = Nx - 1
    for i in range(Nx):
        f_in[i] = stimulation * math.expm1(z[center - i])
        f_out[i] = stimulation * math.expm1(z[center + i])
    f_in[-1] = 0.0
    return 0


@njit
def _photon_qs_error_metrics(
    z_dynamic: np.ndarray,
    z_qs: np.ndarray,
    Nx: int,
    stimulation: float,
    rtol: float,
    atol: float,
) -> Tuple[float, float, float, float]:
    center = Nx - 1
    sum_out = 0.0
    sum_in = 0.0
    max_out = 0.0
    max_in = 0.0

    for i in range(Nx):
        fd_out = stimulation * math.expm1(z_dynamic[center + i])
        fq_out = stimulation * math.expm1(z_qs[center + i])
        fd_in = stimulation * math.expm1(z_dynamic[center - i])
        fq_in = stimulation * math.expm1(z_qs[center - i])

        e_out = abs(fd_out - fq_out) / (
            atol + rtol * max(abs(fd_out), abs(fq_out))
        )
        e_in = abs(fd_in - fq_in) / (
            atol + rtol * max(abs(fd_in), abs(fq_in))
        )
        sum_out += e_out * e_out
        sum_in += e_in * e_in
        if e_out > max_out:
            max_out = e_out
        if e_in > max_in:
            max_in = e_in

    return math.sqrt(sum_out / Nx), max_out, math.sqrt(sum_in / Nx), max_in


@njit
def _density_rates_from_log_photons(
    z_path: np.ndarray,
    x_p: np.ndarray,
    Rt: float,
    clight: float,
    G_a: float,
    f0: float,
    rates: np.ndarray,
) -> Tuple[float, int]:
    Nx = len(x_p)
    center = Nx - 1
    stimulation = 1.0 + 2.0 * f0
    prefactor = (Rt / clight) * G_a
    max_rate = 0.0
    max_index = 0

    for i in range(Nx):
        f_in = stimulation * math.expm1(z_path[center - i])
        f_out = stimulation * math.expm1(z_path[center + i])
        w_out, w_in = _weights_at_x(x_p[i])
        rate = prefactor * (stimulation + w_out * f_out + w_in * f_in)
        rates[i] = rate
        if rate > max_rate:
            max_rate = rate
            max_index = i
    return max_rate, max_index


@njit
def _slow_parameter(
    a: np.ndarray,
    rates: np.ndarray,
    memory_time: float,
    active_density_fraction: float,
) -> float:
    n_max = 0.0
    for i in range(len(a)):
        n_i = _safe_density_from_log(a[i])
        if n_i > n_max:
            n_max = n_i
    if n_max <= 0.0:
        return 0.0

    floor = active_density_fraction * n_max
    max_rate = 0.0
    for i in range(len(a)):
        n_i = _safe_density_from_log(a[i])
        if n_i >= floor and rates[i] > max_rate:
            max_rate = rates[i]
    return memory_time * max_rate


@njit
def _density_macro_error(
    a_high: np.ndarray,
    a_low: np.ndarray,
    rtol: float,
    atol: float,
    active_density_fraction: float,
) -> Tuple[float, float]:
    n_max = 0.0
    for i in range(len(a_high)):
        nh = _safe_density_from_log(a_high[i])
        nl = _safe_density_from_log(a_low[i])
        if max(nh, nl) > n_max:
            n_max = max(nh, nl)
    floor = active_density_fraction * n_max

    sum_sq = 0.0
    max_err = 0.0
    count = 0
    for i in range(len(a_high)):
        nh = _safe_density_from_log(a_high[i])
        nl = _safe_density_from_log(a_low[i])
        if max(nh, nl) < floor:
            continue
        err = abs(nh - nl) / (atol + rtol * max(abs(nh), abs(nl)))
        sum_sq += err * err
        count += 1
        if err > max_err:
            max_err = err
    if count == 0:
        return 0.0, 0.0
    return math.sqrt(sum_sq / count), max_err


def _validate_inputs(
    n_initial: np.ndarray,
    x_p: np.ndarray,
    output_times: np.ndarray,
    Rt: float,
    clight: float,
    G_a: float,
    f0: float,
    GEnh0_adim: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    n_initial = np.asarray(n_initial, dtype=np.float64)
    x_p = np.asarray(x_p, dtype=np.float64)
    output_times = np.asarray(output_times, dtype=np.float64)

    if n_initial.ndim != 1 or x_p.ndim != 1:
        raise ValueError("n_initial and x_p must be one-dimensional.")
    if len(x_p) < 2 or len(n_initial) != len(x_p):
        raise ValueError("n_initial and x_p must have the same length >= 2.")
    if np.any(~np.isfinite(x_p)) or np.any(np.diff(x_p) <= 0.0):
        raise ValueError("x_p must be finite and strictly increasing.")
    if not np.isclose(x_p[0], 1.0, atol=1.0e-12, rtol=0.0):
        raise ValueError("The grazing fold requires x_p[0] = 1.")
    dx = x_p[1] - x_p[0]
    if not np.allclose(np.diff(x_p), dx, rtol=1.0e-11, atol=1.0e-14):
        raise ValueError("The fully dynamic path discretization requires uniform x_p.")
    if np.any(~np.isfinite(n_initial)) or np.any(n_initial < 0.0):
        raise ValueError("n_initial must be finite and non-negative.")
    if output_times.ndim != 1 or len(output_times) < 1:
        raise ValueError("output_times must be a nonempty one-dimensional array.")
    if np.any(~np.isfinite(output_times)) or np.any(np.diff(output_times) <= 0.0):
        raise ValueError("output_times must be finite and strictly increasing.")
    if abs(output_times[0]) > 1.0e-14 * max(1.0, abs(output_times[-1])):
        raise ValueError("output_times[0] must be zero.")
    if clight <= 0.0 or GEnh0_adim < 0.0 or (Rt / clight) * G_a < 0.0:
        raise ValueError("Physical rates must be non-negative and clight positive.")
    if 1.0 + 2.0 * f0 <= 0.0:
        raise ValueError("1 + 2*f0 must be positive.")

    return n_initial, x_p, output_times, dx


def _initial_log_state(
    n_initial: np.ndarray,
    x_p: np.ndarray,
    GEnh0_adim: float,
    f0: float,
    initial_photons: str,
) -> Tuple[np.ndarray, np.ndarray]:
    Nx = len(x_p)
    a = np.full(Nx, -math.inf, dtype=np.float64)
    positive = n_initial > 0.0
    a[positive] = np.log(n_initial[positive])
    z = np.zeros(2 * Nx - 1, dtype=np.float64)

    mode = str(initial_photons).strip().lower()
    if mode == "zero":
        return a, z
    if mode in ("quasistatic", "qs", "frozen"):
        gamma = np.empty_like(z)
        status = _quasistatic_log_path(a, x_p, GEnh0_adim, z, gamma)
        if status != 0:
            raise RuntimeError("Initial frozen-density affine integral overflowed.")
        return a, z
    raise ValueError("initial_photons must be 'zero' or 'quasistatic'.")


def _store_outputs_crossed(
    output_times: np.ndarray,
    next_output: int,
    t_old: float,
    t_new: float,
    a_old: np.ndarray,
    z_old: np.ndarray,
    a_new: np.ndarray,
    z_new: np.ndarray,
    stimulation: float,
    n_history: np.ndarray,
    f_out_history: np.ndarray,
    f_in_history: np.ndarray,
) -> int:
    Nx = len(a_old)
    center = Nx - 1
    dt = t_new - t_old
    eps = _TIME_EPS_FACTOR * np.finfo(np.float64).eps * max(1.0, abs(t_new))

    while next_output < len(output_times) and output_times[next_output] <= t_new + eps:
        w = (output_times[next_output] - t_old) / dt
        w = min(1.0, max(0.0, w))
        z_snap = (1.0 - w) * z_old + w * z_new

        for i in range(Nx):
            a0 = float(a_old[i])
            a1 = float(a_new[i])
            if w <= 0.0:
                a_value = a0
            elif w >= 1.0:
                a_value = a1
            elif a0 == -math.inf or a1 == -math.inf:
                # An exactly empty cell remains empty under multiplicative
                # depletion.  Avoid 0*(-inf), which would create NaN.
                a_value = -math.inf
            else:
                a_value = (1.0 - w) * a0 + w * a1

            n_history[i, next_output] = _safe_density_from_log(a_value)
            f_in_history[i, next_output] = stimulation * math.expm1(
                float(z_snap[center - i])
            )
            f_out_history[i, next_output] = stimulation * math.expm1(
                float(z_snap[center + i])
            )
        f_in_history[Nx - 1, next_output] = 0.0
        next_output += 1

    return next_output


def _save_live_diagnostics(path: Optional[str], payload: Dict[str, Any]) -> None:
    if path is None:
        return
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    np.savez(path, **payload)


def _raise_unresolved(
    reason: str,
    t: float,
    h: float,
    dt_min: float,
    dx: float,
    error_control: float,
    metrics: Tuple[float, float, float, float, float, float],
    max_gamma: float,
    gamma_index: int,
    max_decay: float,
    decay_index: int,
    x_p: np.ndarray,
    accepted: int,
    rejected: int,
) -> None:
    estimated = h * error_control ** (-1.0 / 3.0) if (
        np.isfinite(error_control) and error_control > 0.0
    ) else 0.5 * h
    diagnostics = {
        "reason": reason,
        "time": float(t),
        "attempted_dt": float(h),
        "dynamic_dt_min": float(dt_min),
        "dx": float(dx),
        "dt_over_dx": float(h / dx),
        "estimated_required_dt": float(estimated),
        "error_control": float(error_control),
        "error_n_rms": float(metrics[0]),
        "error_n_max": float(metrics[1]),
        "error_out_rms": float(metrics[2]),
        "error_out_max": float(metrics[3]),
        "error_in_rms": float(metrics[4]),
        "error_in_max": float(metrics[5]),
        "max_gamma": float(max_gamma),
        "gamma_timescale": float(np.inf if max_gamma <= 0.0 else 1.0 / max_gamma),
        "x_at_max_gamma": float(x_p[gamma_index]),
        "max_density_decay_rate": float(max_decay),
        "density_timescale": float(np.inf if max_decay <= 0.0 else 1.0 / max_decay),
        "x_at_max_density_rate": float(x_p[decay_index]),
        "accepted_steps": int(accepted),
        "rejected_steps": int(rejected),
    }
    message = (
        "The fully dynamic affine-ray evolution cannot meet the requested "
        "accuracy at or above dynamic_dt_min. No inaccurate step was accepted.\n"
        f"Reason: {reason}\n"
        f"t={t:.6e}, dt={h:.6e}, dx={dx:.6e}, error={error_control:.3e}, "
        f"estimated required dt={estimated:.3e}.\n"
        f"max Gamma={max_gamma:.3e} at x={x_p[gamma_index]:.6e}; "
        f"max density rate={max_decay:.3e} at x={x_p[decay_index]:.6e}."
    )
    raise UnresolvedDynamicsError(message, diagnostics)


def evolve_coupled_affine_hybrid(
    n_initial: np.ndarray,
    x_p: np.ndarray,
    output_times: np.ndarray,
    Rt: float,
    clight: float,
    G_a: float,
    f0: float,
    GEnh0_adim: float,
    *,
    initial_photons: str = "zero",
    dynamic_spatial_order: int = 1,
    dynamic_cfl: Optional[float] = None,
    dynamic_dt_initial: Optional[float] = None,
    dynamic_dt_min: Optional[float] = None,
    dynamic_dt_max: Optional[float] = None,
    dynamic_rtol_n: float = 1.0e-5,
    dynamic_atol_n: Optional[float] = None,
    dynamic_rtol_fg: float = 1.0e-5,
    dynamic_atol_fg: Optional[float] = None,
    dynamic_rms_limit: float = 1.0,
    dynamic_max_limit: float = 10.0,
    dynamic_safety: float = 0.9,
    dynamic_min_factor: float = 0.2,
    dynamic_max_factor: float = 2.5,
    dynamic_max_photon_increment: float = 0.25,
    dynamic_max_log_density_change: float = 0.25,
    active_density_fraction: float = 1.0e-12,
    max_consecutive_rejections: int = 50,
    max_dynamic_steps: Optional[int] = None,
    dynamic_diagnostic_stride: int = 100,
    progress_every_dynamic: int = 1000,
    qs_check_interval: Optional[float] = None,
    switch_rtol: float = 1.0e-3,
    switch_atol_fg: float = 1.0e-10,
    switch_rms_limit: float = 1.0,
    switch_max_limit: float = 10.0,
    switch_slow_threshold: float = 1.0e-2,
    switch_hold_memory_times: float = 1.0,
    minimum_switch_time: Optional[float] = None,
    print_qs_checks: bool = False,
    live_diagnostics_path: Optional[str] = None,
    macro_dt_initial: Optional[float] = None,
    macro_dt_min: float = 1.0e-14,
    macro_dt_max: float = np.inf,
    macro_rtol: float = 1.0e-5,
    macro_atol: Optional[float] = None,
    macro_rms_limit: float = 1.0,
    macro_max_limit: float = 10.0,
    max_log_density_change: float = 0.1,
    macro_safety: float = 0.9,
    macro_min_factor: float = 0.2,
    macro_max_factor: float = 3.0,
    allow_return_to_dynamic: bool = True,
    qs_exit_factor: float = 5.0,
    progress_every_macro: int = 100,
    announce_phase_changes: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Solve the coupled system with adaptive dynamic affine rays and a verified late phase."""
    n_initial, x_p, output_times, dx = _validate_inputs(
        n_initial, x_p, output_times, Rt, clight, G_a, f0, GEnh0_adim
    )

    if dynamic_spatial_order not in (1, 2):
        raise ValueError("dynamic_spatial_order must be 1 or 2.")
    if dynamic_cfl is None:
        cfl = 0.9 if dynamic_spatial_order == 1 else 0.45
    else:
        cfl = float(dynamic_cfl)
    cfl_limit = 1.0 if dynamic_spatial_order == 1 else 0.5
    if cfl <= 0.0 or cfl > cfl_limit:
        raise ValueError(
            f"dynamic_cfl must lie in (0,{cfl_limit}] for spatial order "
            f"{dynamic_spatial_order}."
        )

    dt_ceiling = cfl * dx
    if dynamic_dt_max is not None:
        dt_ceiling = min(dt_ceiling, float(dynamic_dt_max))
    dt_floor = max(1.0e-14, 1.0e-12 * dx) if dynamic_dt_min is None else float(dynamic_dt_min)
    if dt_floor <= 0.0 or dt_floor > dt_ceiling:
        raise ValueError("dynamic_dt_min must be positive and <= the CFL timestep ceiling.")
    dynamic_dt = dt_ceiling if dynamic_dt_initial is None else float(dynamic_dt_initial)
    dynamic_dt = min(dt_ceiling, max(dt_floor, dynamic_dt))

    if dynamic_rtol_n <= 0.0 or dynamic_rtol_fg <= 0.0:
        raise ValueError("Dynamic relative tolerances must be positive.")
    if dynamic_atol_n is None:
        atol_n = 1.0e-12 * max(1.0, float(np.max(n_initial)))
    else:
        atol_n = float(dynamic_atol_n)
    stimulation = 1.0 + 2.0 * f0
    if dynamic_atol_fg is None:
        atol_fg = 1.0e-12 * max(1.0, stimulation)
    else:
        atol_fg = float(dynamic_atol_fg)
    if macro_atol is None:
        macro_atol_effective = 1.0e-12 * max(1.0, float(np.max(n_initial)))
    else:
        macro_atol_effective = float(macro_atol)

    Nx = len(x_p)
    Nq = 2 * Nx - 1
    Nout = len(output_times)
    memory_time = 2.0 * (x_p[-1] - x_p[0])
    min_switch = memory_time if minimum_switch_time is None else float(minimum_switch_time)
    if qs_check_interval is None:
        qs_interval = max(dx, 0.05 * memory_time)
    else:
        qs_interval = float(qs_check_interval)
    if qs_interval <= 0.0:
        raise ValueError("qs_check_interval must be positive.")

    a_current, z_current = _initial_log_state(
        n_initial, x_p, GEnh0_adim, f0, initial_photons
    )

    # RK work arrays.
    gamma_path = np.empty(Nq)
    k1a = np.empty(Nx); k2a = np.empty(Nx); k3a = np.empty(Nx); k4a = np.empty(Nx)
    k1z = np.empty(Nq); k2z = np.empty(Nq); k3z = np.empty(Nq); k4z = np.empty(Nq)
    a_stage = np.empty(Nx); z_stage = np.empty(Nq)
    a_high = np.empty(Nx); z_high = np.empty(Nq)
    a_low = np.empty(Nx); z_low = np.empty(Nq)

    z_qs = np.empty(Nq)
    gamma_qs = np.empty(Nq)
    rates_current = np.empty(Nx)
    rates_predictor = np.empty(Nx)
    a_euler = np.empty(Nx)
    a_heun = np.empty(Nx)
    z_predictor = np.empty(Nq)

    n_history = np.empty((Nx, Nout))
    f_out_history = np.empty((Nx, Nout))
    f_in_history = np.empty((Nx, Nout))
    n_tmp = np.empty(Nx); fo_tmp = np.empty(Nx); fi_tmp = np.empty(Nx)
    status = _physical_from_log_state(
        a_current, z_current, stimulation, n_tmp, fo_tmp, fi_tmp
    )
    if status != 0:
        raise RuntimeError("Initial photon state is outside the representable range.")
    n_history[:, 0] = n_tmp
    f_out_history[:, 0] = fo_tmp
    f_in_history[:, 0] = fi_tmp

    t = 0.0
    next_output = 1
    phase = "dynamic"
    accepted = 0
    rejected = 0
    consecutive_rejections = 0
    min_dt_used = np.inf
    max_dt_used = 0.0
    max_gamma_seen = 0.0
    max_decay_seen = 0.0

    sample_times = []
    sample_dt = []
    sample_error = []
    sample_n_rms = []
    sample_out_rms = []
    sample_in_rms = []

    check_times = []
    check_rms_out = []
    check_max_out = []
    check_rms_in = []
    check_max_in = []
    check_slow = []
    switch_times = []
    switch_metrics = []
    hold_time = 0.0
    previous_check_passed = False
    last_check_time = min_switch
    next_qs_check_time = min_switch

    macro_dt = dx if macro_dt_initial is None else float(macro_dt_initial)
    macro_dt = min(max(macro_dt, macro_dt_min), macro_dt_max)
    macro_accepted = 0
    macro_rejected = 0
    return_count = 0
    macro_dt_history = []
    macro_error_rms_history = []
    macro_error_max_history = []

    while next_output < Nout:
        if phase == "dynamic":
            if max_dynamic_steps is not None and accepted >= max_dynamic_steps:
                raise ComputationalBudgetExceededError(
                    "The fully dynamic phase exceeded max_dynamic_steps.",
                    {
                        "time": t,
                        "accepted_steps": accepted,
                        "rejected_steps": rejected,
                        "current_dt": dynamic_dt,
                        "dx": dx,
                    },
                )

            # Current physical rate caps.
            status_rhs, max_gamma, gamma_i, max_decay, decay_i = _affine_log_rhs(
                a_current, z_current, x_p, dx, Rt, clight, G_a, f0,
                GEnh0_adim, dynamic_spatial_order, gamma_path, k1a, k1z,
            )
            if status_rhs != 0:
                _raise_unresolved(
                    "non-finite current affine state", t, dynamic_dt, dt_floor,
                    dx, np.inf, (np.inf,) * 6, max_gamma, gamma_i,
                    max_decay, decay_i, x_p, accepted, rejected,
                )
            max_gamma_seen = max(max_gamma_seen, max_gamma)
            max_decay_seen = max(max_decay_seen, max_decay)

            #rate_cap = np.inf
            #if max_gamma > 0.0 and dynamic_max_photon_increment > 0.0:
            #    rate_cap = min(rate_cap, dynamic_max_photon_increment / max_gamma)
            #if max_decay > 0.0 and dynamic_max_log_density_change > 0.0:
            #    rate_cap = min(rate_cap, dynamic_max_log_density_change / max_decay)

            #h = min(dynamic_dt, dt_ceiling, rate_cap)
            #if not np.isfinite(h):
            #    h = min(dynamic_dt, dt_ceiling)
            #h = max(dt_floor, h)

            rate_cap = np.inf
            
            if max_gamma > 0.0 and dynamic_max_photon_increment > 0.0:
                rate_cap = min(rate_cap, dynamic_max_photon_increment / max_gamma) 
            if max_decay > 0.0 and dynamic_max_log_density_change > 0.0:
                rate_cap = min(rate_cap, dynamic_max_log_density_change / max_decay)
            
            h = min(dynamic_dt, dt_ceiling, rate_cap)
            if not np.isfinite(h):
                h = min(dynamic_dt, dt_ceiling)
            
            # Do not violate the physical timestep caps just to respect dt_floor.
            # If the physics requires a timestep below dynamic_dt_min, abort this run.
            if h < dt_floor * (1.0 - 1.0e-12):
                _raise_unresolved("physical timestep cap below dynamic_dt_min", t, h, dt_floor, dx, np.inf, (np.inf,) * 6,
                    max_gamma, gamma_i, max_decay, decay_i, x_p, accepted, rejected)



            status_trial, trial_gamma, trial_gi, trial_decay, trial_di = _bs23_trial(
                a_current, z_current, x_p, dx, h, Rt, clight, G_a, f0,
                GEnh0_adim, dynamic_spatial_order, gamma_path,
                k1a, k2a, k3a, k4a, k1z, k2z, k3z, k4z,
                a_stage, z_stage, a_high, z_high, a_low, z_low,
            )
            max_gamma_seen = max(max_gamma_seen, trial_gamma)
            max_decay_seen = max(max_decay_seen, trial_decay)

            if status_trial == 0:
                metrics = _dynamic_error_metrics(
                    a_high, z_high, a_low, z_low, x_p, stimulation,
                    dynamic_rtol_n, atol_n, dynamic_rtol_fg, atol_fg,
                    active_density_fraction,
                )
                error_control = max(
                    metrics[0] / dynamic_rms_limit,
                    metrics[1] / dynamic_max_limit,
                    metrics[2] / dynamic_rms_limit,
                    metrics[3] / dynamic_max_limit,
                    metrics[4] / dynamic_rms_limit,
                    metrics[5] / dynamic_max_limit,
                )
            else:
                metrics = (np.inf,) * 6
                error_control = np.inf

            if np.isfinite(error_control) and error_control <= 1.0:
                t_new = t + h
                next_output = _store_outputs_crossed(
                    output_times, next_output, t, t_new,
                    a_current, z_current, a_high, z_high,
                    stimulation, n_history, f_out_history, f_in_history,
                )
                a_current, a_high = a_high, a_current
                z_current, z_high = z_high, z_current
                t = t_new
                accepted += 1
                consecutive_rejections = 0
                min_dt_used = min(min_dt_used, h)
                max_dt_used = max(max_dt_used, h)

                if dynamic_diagnostic_stride > 0 and (
                    accepted == 1 or accepted % dynamic_diagnostic_stride == 0
                ):
                    sample_times.append(t)
                    sample_dt.append(h)
                    sample_error.append(error_control)
                    sample_n_rms.append(metrics[0])
                    sample_out_rms.append(metrics[2])
                    sample_in_rms.append(metrics[4])

                if error_control <= 1.0e-16:
                    factor = dynamic_max_factor
                else:
                    factor = dynamic_safety * error_control ** (-1.0 / 3.0)
                    factor = min(dynamic_max_factor, max(dynamic_min_factor, factor))
                dynamic_dt = min(dt_ceiling, max(dt_floor, h * factor))

                # Physical-time-based switch checks.
                if t + 1.0e-14 >= next_qs_check_time:
                    status_qs = _quasistatic_log_path(
                        a_current, x_p, GEnh0_adim, z_qs, gamma_qs
                    )
                    if status_qs != 0:
                        _raise_unresolved(
                            "frozen-density backward affine integral overflow",
                            t, h, dt_floor, dx, np.inf, (np.inf,) * 6,
                            trial_gamma, trial_gi, trial_decay, trial_di,
                            x_p, accepted, rejected,
                        )

                    rms_out, max_out, rms_in, max_in = _photon_qs_error_metrics(
                        z_current, z_qs, Nx, stimulation, switch_rtol,
                        switch_atol_fg,
                    )
                    _density_rates_from_log_photons(
                        z_current, x_p, Rt, clight, G_a, f0, rates_current
                    )
                    slow = _slow_parameter(
                        a_current, rates_current, memory_time,
                        active_density_fraction,
                    )
                    check_times.append(t)
                    check_rms_out.append(rms_out)
                    check_max_out.append(max_out)
                    check_rms_in.append(rms_in)
                    check_max_in.append(max_in)
                    check_slow.append(slow)

                    pass_rms_out = rms_out <= switch_rms_limit
                    pass_rms_in = rms_in <= switch_rms_limit
                    pass_max_out = max_out <= switch_max_limit
                    pass_max_in = max_in <= switch_max_limit
                    pass_slow = slow <= switch_slow_threshold
                    pass_check = (
                        pass_rms_out and pass_rms_in and pass_max_out
                        and pass_max_in and pass_slow
                    )

                    if print_qs_checks:
                        print(
                            f"QS check at t={t:.6e}\n"
                            f"  RMS out: {rms_out:.3e} "
                            f"[{'PASS' if pass_rms_out else 'FAIL'}]\n"
                            f"  RMS in : {rms_in:.3e} "
                            f"[{'PASS' if pass_rms_in else 'FAIL'}]\n"
                            f"  MAX out: {max_out:.3e} "
                            f"[{'PASS' if pass_max_out else 'FAIL'}]\n"
                            f"  MAX in : {max_in:.3e} "
                            f"[{'PASS' if pass_max_in else 'FAIL'}]\n"
                            f"  Slow   : {slow:.3e} "
                            f"[{'PASS' if pass_slow else 'FAIL'}]\n"
                            f"  Overall: {'PASS' if pass_check else 'FAIL'}"
                        )

                    check_interval = max(0.0, t - last_check_time)
                    last_check_time = t
                    if pass_check:
                        if previous_check_passed:
                            hold_time += check_interval
                        else:
                            hold_time = 0.0
                    else:
                        hold_time = 0.0
                    previous_check_passed = pass_check
                    required_hold = switch_hold_memory_times * memory_time

                    _save_live_diagnostics(
                        live_diagnostics_path,
                        {
                            "time": np.asarray([t]),
                            "dynamic_dt": np.asarray([h]),
                            "dynamic_accepted": np.asarray([accepted]),
                            "dynamic_rejected": np.asarray([rejected]),
                            "check_times": np.asarray(check_times),
                            "check_rms_out": np.asarray(check_rms_out),
                            "check_max_out": np.asarray(check_max_out),
                            "check_rms_in": np.asarray(check_rms_in),
                            "check_max_in": np.asarray(check_max_in),
                            "check_slow": np.asarray(check_slow),
                            "hold_time": np.asarray([hold_time]),
                            "required_hold": np.asarray([required_hold]),
                        },
                    )

                    if pass_check and hold_time >= required_hold:
                        phase = "quasistatic"
                        switch_times.append(t)
                        switch_metrics.append(
                            {
                                "rms_out": rms_out,
                                "max_out": max_out,
                                "rms_in": rms_in,
                                "max_in": max_in,
                                "slow": slow,
                                "dynamic_dt": h,
                            }
                        )
                        z_current[:] = z_qs
                        _density_rates_from_log_photons(
                            z_current, x_p, Rt, clight, G_a, f0,
                            rates_current,
                        )
                        if announce_phase_changes:
                            print(
                                "Switching to frozen-density affine-ray phase at "
                                f"t={t:.6e}; rms_out={rms_out:.3e}, "
                                f"rms_in={rms_in:.3e}, slow={slow:.3e}."
                            )

                    while next_qs_check_time <= t + 1.0e-14:
                        next_qs_check_time += qs_interval

                if progress_every_dynamic and accepted % progress_every_dynamic == 0:
                    print(
                        f"Adaptive dynamic step {accepted:8d} | "
                        f"t={t:.6e} | dt={h:.3e} | error={error_control:.3e} | "
                        f"err_n={metrics[0]:.3e} | err_out={metrics[2]:.3e} | "
                        f"err_in={metrics[4]:.3e} | rejected={rejected} | "
                        f"phase={phase}"
                    )
            else:
                rejected += 1
                consecutive_rejections += 1
                if h <= dt_floor * (1.0 + 1.0e-12):
                    reason = (
                        "RK stage overflow/non-finite state at timestep floor"
                        if status_trial != 0
                        else "embedded dynamic error above tolerance at timestep floor"
                    )
                    _raise_unresolved(
                        reason, t, h, dt_floor, dx, error_control, metrics,
                        trial_gamma, trial_gi, trial_decay, trial_di,
                        x_p, accepted, rejected,
                    )
                if consecutive_rejections >= max_consecutive_rejections:
                    _raise_unresolved(
                        "too many consecutive rejected dynamic steps", t, h,
                        dt_floor, dx, error_control, metrics, trial_gamma,
                        trial_gi, trial_decay, trial_di, x_p, accepted, rejected,
                    )
                if np.isfinite(error_control) and error_control > 0.0:
                    factor = dynamic_safety * error_control ** (-1.0 / 3.0)
                    factor = min(1.0, max(dynamic_min_factor, factor))
                else:
                    factor = 0.5
                dynamic_dt = max(dt_floor, h * factor)
            continue

        # --------------------------------------------------------------
        # Verified frozen-density affine-ray phase.
        # --------------------------------------------------------------
        target = output_times[next_output]
        remaining = target - t
        if remaining <= 0.0:
            status = _physical_from_log_state(
                a_current, z_current, stimulation, n_tmp, fo_tmp, fi_tmp
            )
            if status != 0:
                raise RuntimeError("Late-phase photon state overflowed.")
            n_history[:, next_output] = n_tmp
            f_out_history[:, next_output] = fo_tmp
            f_in_history[:, next_output] = fi_tmp
            next_output += 1
            continue

        max_rate, _ = _density_rates_from_log_photons(
            z_current, x_p, Rt, clight, G_a, f0, rates_current
        )
        physical_cap = np.inf if max_rate <= 0.0 else max_log_density_change / max_rate
        h = min(macro_dt, macro_dt_max, physical_cap, remaining)
        if h < macro_dt_min and remaining > macro_dt_min:
            raise RuntimeError(
                f"Late frozen-density phase reached macro_dt_min at t={t:.6e}."
            )

        # Exponential Euler in n is linear Euler in a=log n.
        for i in range(Nx):
            a_euler[i] = a_current[i] - h * rates_current[i]
        status_qs = _quasistatic_log_path(
            a_euler, x_p, GEnh0_adim, z_predictor, gamma_qs
        )
        if status_qs != 0:
            raise RuntimeError("Late predictor backward affine integral overflowed.")
        _density_rates_from_log_photons(
            z_predictor, x_p, Rt, clight, G_a, f0, rates_predictor
        )
        for i in range(Nx):
            a_heun[i] = a_current[i] - 0.5 * h * (
                rates_current[i] + rates_predictor[i]
            )

        err_rms, err_max = _density_macro_error(
            a_heun, a_euler, macro_rtol, macro_atol_effective,
            active_density_fraction,
        )
        error_control = max(err_rms / macro_rms_limit, err_max / macro_max_limit)

        if np.isfinite(error_control) and error_control <= 1.0:
            a_current[:] = a_heun
            t += h
            macro_accepted += 1
            status_qs = _quasistatic_log_path(
                a_current, x_p, GEnh0_adim, z_current, gamma_qs
            )
            if status_qs != 0:
                raise RuntimeError("Accepted late backward affine integral overflowed.")
            _density_rates_from_log_photons(
                z_current, x_p, Rt, clight, G_a, f0, rates_current
            )
            macro_dt_history.append(h)
            macro_error_rms_history.append(err_rms)
            macro_error_max_history.append(err_max)

            if error_control <= 1.0e-16:
                factor = macro_max_factor
            else:
                factor = macro_safety * error_control ** (-0.5)
                factor = min(macro_max_factor, max(macro_min_factor, factor))
            macro_dt = min(macro_dt_max, max(macro_dt_min, h * factor))

            slow = _slow_parameter(
                a_current, rates_current, memory_time, active_density_fraction
            )
            if allow_return_to_dynamic and slow > qs_exit_factor * switch_slow_threshold:
                phase = "dynamic"
                return_count += 1
                hold_time = 0.0
                previous_check_passed = False
                last_check_time = t
                next_qs_check_time = max(t, min_switch)
                if announce_phase_changes:
                    print(
                        "Returning to fully dynamic affine rays at "
                        f"t={t:.6e}; slow={slow:.3e}."
                    )

            if progress_every_macro and macro_accepted % progress_every_macro == 0:
                print(
                    f"Affine macro step {macro_accepted:8d} | t={t:.6e} | "
                    f"dt={h:.3e} | err_rms={err_rms:.3e} | "
                    f"err_max={err_max:.3e} | rejected={macro_rejected}"
                )

            eps = _TIME_EPS_FACTOR * np.finfo(np.float64).eps * max(1.0, abs(target))
            if abs(t - target) <= eps:
                t = target
                status = _physical_from_log_state(
                    a_current, z_current, stimulation, n_tmp, fo_tmp, fi_tmp
                )
                if status != 0:
                    raise RuntimeError("Late output photon state overflowed.")
                n_history[:, next_output] = n_tmp
                f_out_history[:, next_output] = fo_tmp
                f_in_history[:, next_output] = fi_tmp
                next_output += 1
        else:
            macro_rejected += 1
            if h <= macro_dt_min * (1.0 + 1.0e-12):
                raise RuntimeError(
                    "Late density integration cannot meet its tolerance at macro_dt_min."
                )
            factor = macro_safety * error_control ** (-0.5)
            factor = min(1.0, max(macro_min_factor, factor))
            macro_dt = max(macro_dt_min, h * factor)

    diagnostics: Dict[str, Any] = {
        "dynamic_steps": accepted,
        "dynamic_accepted": accepted,
        "dynamic_rejected": rejected,
        "dynamic_dt_min_used": float(min_dt_used),
        "dynamic_dt_max_used": float(max_dt_used),
        "dynamic_dt_floor": float(dt_floor),
        "dynamic_dt_ceiling": float(dt_ceiling),
        "dynamic_spatial_order": int(dynamic_spatial_order),
        "dynamic_cfl": float(cfl),
        "max_gamma_seen": float(max_gamma_seen),
        "max_density_decay_rate_seen": float(max_decay_seen),
        "dynamic_sample_times": np.asarray(sample_times),
        "dynamic_sample_dt": np.asarray(sample_dt),
        "dynamic_sample_error": np.asarray(sample_error),
        "dynamic_sample_error_n_rms": np.asarray(sample_n_rms),
        "dynamic_sample_error_out_rms": np.asarray(sample_out_rms),
        "dynamic_sample_error_in_rms": np.asarray(sample_in_rms),
        "check_times": np.asarray(check_times),
        "check_rms_out": np.asarray(check_rms_out),
        "check_max_out": np.asarray(check_max_out),
        "check_rms_in": np.asarray(check_rms_in),
        "check_max_in": np.asarray(check_max_in),
        "check_slow": np.asarray(check_slow),
        "switch_times": np.asarray(switch_times),
        "switch_metrics": switch_metrics,
        "macro_accepted": macro_accepted,
        "macro_rejected": macro_rejected,
        "macro_dt": np.asarray(macro_dt_history),
        "macro_error_rms": np.asarray(macro_error_rms_history),
        "macro_error_max": np.asarray(macro_error_max_history),
        "return_to_dynamic_count": return_count,
        "photon_memory_time": memory_time,
        "final_phase": phase,
        "internal_final_time": t,
        "dx": dx,
    }
    return n_history, f_out_history, f_in_history, diagnostics


def evolve_full_affine_dynamic(
    n_initial: np.ndarray,
    x_p: np.ndarray,
    output_times: np.ndarray,
    Rt: float,
    clight: float,
    G_a: float,
    f0: float,
    GEnh0_adim: float,
    **kwargs: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Fully dynamic reference: hybrid driver with switching disabled."""
    final_time = float(np.asarray(output_times)[-1])
    kwargs = dict(kwargs)
    kwargs["minimum_switch_time"] = final_time + 1.0
    kwargs["switch_hold_memory_times"] = 1.0
    kwargs["allow_return_to_dynamic"] = False
    kwargs.setdefault("progress_every_macro", 0)
    return evolve_coupled_affine_hybrid(
        n_initial, x_p, output_times, Rt, clight, G_a, f0,
        GEnh0_adim, **kwargs
    )


def _analytic_powerlaw_optical_depth(
    x_left: float,
    x_right: float,
    gamma_power: float,
    gain: float,
) -> float:
    exponent = 1.5 - gamma_power
    if abs(exponent) < 1.0e-14:
        return gain * math.log(x_right / x_left)
    return gain * (x_right ** exponent - x_left ** exponent) / exponent


def run_consistency_checks(verbose: bool = True) -> Dict[str, Any]:
    """Run checks that specifically cover the previously broken adaptive case."""
    results: Dict[str, Any] = {}

    # 1. Frozen-density backward integral: second-order radial convergence.
    gamma_power = 1.7
    gain = 0.2
    f0 = 0.1
    S = 1.0 + 2.0 * f0
    qs_errors = []
    for dx in (0.1, 0.05, 0.025):
        x = np.arange(1.0, 3.0 + 0.5 * dx, dx)
        n = x ** (-gamma_power)
        fo = np.empty_like(x)
        fi = np.empty_like(x)
        status = solve_quasistatic_affine_rays(n, x, gain, f0, fo, fi)
        if status != 0:
            qs_errors.append(np.inf)
            continue
        theta_in = np.array([
            _analytic_powerlaw_optical_depth(xx, x[-1], gamma_power, gain)
            for xx in x
        ])
        theta_turn = _analytic_powerlaw_optical_depth(1.0, x[-1], gamma_power, gain)
        theta_out = np.array([
            theta_turn + _analytic_powerlaw_optical_depth(1.0, xx, gamma_power, gain)
            for xx in x
        ])
        fi_exact = S * np.expm1(theta_in)
        fo_exact = S * np.expm1(theta_out)
        qs_errors.append(float(max(np.max(abs(fi-fi_exact)), np.max(abs(fo-fo_exact)))))
    results["qs_powerlaw_errors"] = np.asarray(qs_errors)
    results["qs_powerlaw_error_ratio"] = qs_errors[0] / qs_errors[1]

    # 2. Density-only analytic limit.
    dx = 0.05
    x = np.arange(1.0, 2.0 + 0.5 * dx, dx)
    n0 = 0.7 + 0.2 * np.exp(-(x - 1.0))
    t_final = 0.5
    Rt = 1.0; clight = 2.0; G_a = 0.3; f0d = 0.2
    nh, fo, fi, _ = evolve_full_affine_dynamic(
        n0, x, np.array([0.0, t_final]), Rt, clight, G_a, f0d, 0.0,
        dynamic_spatial_order=1, dynamic_rtol_n=1.0e-8,
        dynamic_rtol_fg=1.0e-8, progress_every_dynamic=0,
    )
    exact = n0 * np.exp(-(Rt/clight)*G_a*(1+2*f0d)*t_final)
    results["density_only_max_abs_error"] = float(np.max(abs(nh[:, -1]-exact)))
    results["density_only_photon_max_abs"] = float(max(np.max(abs(fo)), np.max(abs(fi))))

    # 3. The frozen backward integral is an exact dynamic steady state.
    dx = 0.05
    x = np.arange(1.0, 3.0 + 0.5 * dx, dx)
    n0 = x ** (-1.5)
    out = np.array([0.0, 1.0])
    nh, fo_dyn, fi_dyn, _ = evolve_full_affine_dynamic(
        n0, x, out, 1.0, 1.0, 0.0, 0.07, 0.15,
        initial_photons="quasistatic", dynamic_spatial_order=2,
        dynamic_rtol_n=1.0e-8, dynamic_rtol_fg=1.0e-8,
        progress_every_dynamic=0,
    )
    fo_qs = np.empty_like(x); fi_qs = np.empty_like(x)
    solve_quasistatic_affine_rays(n0, x, 0.15, 0.07, fo_qs, fi_qs)
    results["stationary_dynamic_vs_qs_max_abs"] = float(max(
        np.max(abs(fo_dyn[:, -1]-fo_qs)), np.max(abs(fi_dyn[:, -1]-fi_qs)),
        np.max(abs(nh[:, -1]-n0)),
    ))

    # 4. Zero-photon initial state relaxes to the same QS solution.
    memory = 2.0 * (x[-1]-x[0])
    _, fo_relax, fi_relax, _ = evolve_full_affine_dynamic(
        n0, x, np.array([0.0, 2.2*memory]), 1.0, 1.0, 0.0, 0.07, 0.15,
        initial_photons="zero", dynamic_spatial_order=2,
        dynamic_rtol_n=1.0e-7, dynamic_rtol_fg=1.0e-7,
        progress_every_dynamic=0,
    )
    results["relaxed_dynamic_vs_qs_max_abs"] = float(max(
        np.max(abs(fo_relax[:, -1]-fo_qs)), np.max(abs(fi_relax[:, -1]-fi_qs)),
    ))

    # 5. Strong backreaction automatically reduces dt and remains physical.
    x = np.arange(1.0, 2.0 + 0.025, 0.05)
    n0 = 1.0 + 0.5*np.exp(-4.0*(x-1.0))
    ns, fos, fis, ds = evolve_full_affine_dynamic(
        n0, x, np.array([0.0, 0.25]), 1.0, 1.0, 8.0, 0.1, 3.0,
        dynamic_spatial_order=1, dynamic_rtol_n=2.0e-4,
        dynamic_rtol_fg=2.0e-4, progress_every_dynamic=0,
    )
    results["strong_finite"] = bool(np.all(np.isfinite(ns)) and np.all(np.isfinite(fos)) and np.all(np.isfinite(fis)))
    results["strong_nonnegative_density"] = bool(np.all(ns >= 0.0))
    results["strong_min_dt"] = float(ds["dynamic_dt_min_used"])
    results["strong_dt_ceiling"] = float(ds["dynamic_dt_ceiling"])

    # 6. The timestep-floor failure is reported, not hidden.
    floor_detected = False
    try:
        evolve_full_affine_dynamic(
            n0, x, np.array([0.0, 0.05]), 1.0, 1.0, 20.0, 0.1, 8.0,
            dynamic_spatial_order=1, dynamic_dt_min=0.04,
            dynamic_dt_max=0.04, dynamic_cfl=0.9,
            dynamic_rtol_n=1.0e-10, dynamic_rtol_fg=1.0e-10,
            progress_every_dynamic=0,
        )
    except UnresolvedDynamicsError:
        floor_detected = True
    results["unresolved_floor_detected"] = floor_detected

    # 7. Immediate verified switch when initialized in the frozen solution.
    x = np.arange(1.0, 2.0 + 0.025, 0.05)
    n0 = 0.3 + 0.05*np.exp(-(x-1.0))
    _, _, _, dh = evolve_coupled_affine_hybrid(
        n0, x, np.array([0.0, 0.5, 2.0]), 1.0, 1.0, 1.0e-5, 0.05, 0.1,
        initial_photons="quasistatic", dynamic_spatial_order=1,
        minimum_switch_time=0.0, switch_hold_memory_times=0.0,
        qs_check_interval=0.01, switch_slow_threshold=1.0,
        dynamic_rtol_n=1.0e-5, dynamic_rtol_fg=1.0e-5,
        macro_rtol=1.0e-7, progress_every_dynamic=0,
        progress_every_macro=0, announce_phase_changes=False,
    )
    results["immediate_switch_count"] = int(len(dh["switch_times"]))

    passed = bool(
        results["qs_powerlaw_error_ratio"] > 3.5
        and results["density_only_max_abs_error"] < 2.0e-8
        and results["density_only_photon_max_abs"] < 1.0e-12
        and results["stationary_dynamic_vs_qs_max_abs"] < 2.0e-9
        and results["relaxed_dynamic_vs_qs_max_abs"] < 2.0e-7
        and results["strong_finite"]
        and results["strong_nonnegative_density"]
        and results["strong_min_dt"] < results["strong_dt_ceiling"]
        and results["unresolved_floor_detected"]
        and results["immediate_switch_count"] >= 1
    )
    results["passed"] = passed

    if verbose:
        print("Rechecked affine-ray consistency checks")
        print("---------------------------------------")
        print("QS power-law errors:", results["qs_powerlaw_errors"])
        print("QS refinement ratio:", results["qs_powerlaw_error_ratio"])
        print("Density-only error:", results["density_only_max_abs_error"])
        print("Stationary dynamic-vs-QS error:", results["stationary_dynamic_vs_qs_max_abs"])
        print("Relaxed dynamic-vs-QS error:", results["relaxed_dynamic_vs_qs_max_abs"])
        print("Strong-case min dt / ceiling:", results["strong_min_dt"], results["strong_dt_ceiling"])
        print("Unresolved floor detected:", results["unresolved_floor_detected"])
        print("Immediate switch count:", results["immediate_switch_count"])
        print("PASSED" if passed else "FAILED")

    return results
