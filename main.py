#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
na_full_nearaxis_omnigenity_opt.py

Full near-axis generalized omnigenity optimization demo
======================================================

* Axis is given in cylindrical coordinates by R(φ), Z(φ) Fourier series.
* First-order near-axis B-field strength on a surface of radius ρ is
  modeled as

      B(φ, α) = B0 * [ 1 + δ(φ, α) ],

  where δ(φ, α) is constructed from first-order near-axis coefficients
  that are Fourier series in φ, multiplying cos α and sin α. These
  first-order coefficients are the optimization variables.

* A surrogate bounce action

      J(α, λ) ≈ ∮ sqrt(1 - λ B(φ, α)) ds

  is computed along the axis, where ds is the differential arc length
  along the geometric axis, computed from R(φ), Z(φ).

* Omnigenity error is defined as the λ-averaged variance of J(α, λ)
  over α. We minimize this error plus regularization via gradient-based
  optimization in JAX.

Target classes:
  - QI : quasi-isodynamic-like (B independent of α in optimum)
  - OT : generalized omnigenous with helical α structure
  - QS : quasisymmetric-like single helicity structure

Outputs (for each mode_type):
  - loss_history_<mode>.png
  - loss_components_<mode>.png
  - B_field_<mode>.png
  - B_slices_<mode>.png
  - J_alpha_lambda_<mode>.png
  - J_heatmap_<mode>.png
"""

import argparse
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# Axis representation
# ---------------------------------------------------------------------------

@dataclass
class AxisFourier:
    """
    Cylindrical Fourier representation of the magnetic axis:

      R(φ) = R0 + Σ_m [Rmc[m] cos(m Nfp φ) + Rms[m] sin(m Nfp φ)]
      Z(φ) =      Σ_m [Zmc[m] cos(m Nfp φ) + Zms[m] sin(m Nfp φ)]

    where m = 1..Mmax.
    """
    Nfp: int
    R0: float
    Rmc: jnp.ndarray  # (M_R,)
    Rms: jnp.ndarray  # (M_R,)
    Zmc: jnp.ndarray  # (M_Z,)
    Zms: jnp.ndarray  # (M_Z,)


def make_example_axis() -> AxisFourier:
    """
    Example axis, vaguely QA-like / QI-like. You can replace these
    coefficients by those from your VMEC / near-axis data.
    """
    Nfp = 4
    R0 = 1.3

    # A couple of small harmonics
    Rmc = jnp.array([0.15, 0.05])   # m=1,2
    Rms = jnp.array([0.00, 0.02])
    Zmc = jnp.array([0.10, 0.03])
    Zms = jnp.array([0.00, -0.02])

    return AxisFourier(Nfp=Nfp, R0=R0, Rmc=Rmc, Rms=Rms, Zmc=Zmc, Zms=Zms)


def axis_geometry(axis: AxisFourier, phi_grid: jnp.ndarray):
    """
    Evaluate R(φ), Z(φ), and arc-length metric ds/dφ along the axis.

    Returns
    -------
    R, Z, ds_dphi : jnp.ndarray, shape (Nphi,)
    """
    Nfp = axis.Nfp
    phi = phi_grid[None, :]  # (1, Nphi)

    # m indices
    mR = jnp.arange(1, axis.Rmc.shape[0] + 1).reshape(-1, 1)  # (M_R,1)
    mZ = jnp.arange(1, axis.Zmc.shape[0] + 1).reshape(-1, 1)  # (M_Z,1)

    angle_R = mR * Nfp * phi
    angle_Z = mZ * Nfp * phi

    R = (axis.R0
         + jnp.sum(axis.Rmc.reshape(-1, 1) * jnp.cos(angle_R)
                   + axis.Rms.reshape(-1, 1) * jnp.sin(angle_R),
                   axis=0))
    Z = jnp.sum(axis.Zmc.reshape(-1, 1) * jnp.cos(angle_Z)
                + axis.Zms.reshape(-1, 1) * jnp.sin(angle_Z),
                axis=0)

    # Derivatives
    dR_dphi = jnp.sum(
        mR * Nfp * (-axis.Rmc.reshape(-1, 1) * jnp.sin(angle_R)
                    + axis.Rms.reshape(-1, 1) * jnp.cos(angle_R)),
        axis=0,
    )
    dZ_dphi = jnp.sum(
        mZ * Nfp * (-axis.Zmc.reshape(-1, 1) * jnp.sin(angle_Z)
                    + axis.Zms.reshape(-1, 1) * jnp.cos(angle_Z)),
        axis=0,
    )

    # Arc-length metric in 3D: |dr/dφ|^2 = dR^2 + R^2 + dZ^2.
    ds_dphi = jnp.sqrt(dR_dphi**2 + R**2 + dZ_dphi**2 + 1.0e-16)

    return R, Z, ds_dphi


# ---------------------------------------------------------------------------
# First-order near-axis B-field parameterization
# ---------------------------------------------------------------------------

@jax.tree_util.register_pytree_node_class
@dataclass
class NearAxisParams:
    """
    First-order near-axis parameters to be optimized.

    We model the leading α-dependence at fixed minor radius ρ as

      δ(φ, α) =
          A1(φ) cos α + B1(φ) sin α,

    where A1(φ) and B1(φ) are Fourier in φ:

      A1(φ) = Σ_m [A1c[m] cos(m Nfp φ) + A1s[m] sin(m Nfp φ)]
      B1(φ) = Σ_m [B1c[m] cos(m Nfp φ) + B1s[m] sin(m Nfp φ)].

    The optimized parameters are:
      log_B0  : log B0 (scalar)
      A1c, A1s, B1c, B1s : arrays of length M (n_tor_modes).
    """
    log_B0: jnp.ndarray
    A1c: jnp.ndarray
    A1s: jnp.ndarray
    B1c: jnp.ndarray
    B1s: jnp.ndarray

    def tree_flatten(self):
        children = (self.log_B0, self.A1c, self.A1s, self.B1c, self.B1s)
        aux_data = None
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        log_B0, A1c, A1s, B1c, B1s = children
        return cls(log_B0=log_B0, A1c=A1c, A1s=A1s, B1c=B1c, B1s=B1s)


def init_nearaxis_params(key, n_tor_modes: int) -> NearAxisParams:
    key_B0, key_A, key_B = jax.random.split(key, 3)
    log_B0 = jnp.log(1.0)
    scale = 0.15
    A1c = scale * jax.random.normal(key_A, (n_tor_modes,))
    A1s = scale * jax.random.normal(key_A, (n_tor_modes,))
    B1c = scale * jax.random.normal(key_B, (n_tor_modes,))
    B1s = scale * jax.random.normal(key_B, (n_tor_modes,))
    return NearAxisParams(log_B0, A1c, A1s, B1c, B1s)


# ---------------------------------------------------------------------------
# Grids and B(φ, α)
# ---------------------------------------------------------------------------

def make_grids(Nphi=128, Nalpha=64, Nlambda=8):
    phi_grid = jnp.linspace(0.0, 2.0 * jnp.pi, Nphi, endpoint=False)
    alpha_grid = jnp.linspace(0.0, 2.0 * jnp.pi, Nalpha, endpoint=False)
    # Pitch-angle sampling in safe range (no extreme λ)
    lambda_grid = jnp.linspace(0.2, 0.9, Nlambda)
    return phi_grid, alpha_grid, lambda_grid


def build_B_phi_alpha(params: NearAxisParams,
                      phi_grid: jnp.ndarray,
                      alpha_grid: jnp.ndarray,
                      Nfp: int,
                      rho: float = 0.1) -> jnp.ndarray:
    """
    Construct B(φ, α) with axis periodic Nfp and surface radius ρ.

      B = B0 * [1 + 0.3 * tanh(ρ * δ(φ, α))],

    where δ carries the near-axis α structure.
    """
    B0 = jnp.exp(params.log_B0)

    phi = phi_grid[None, :]  # (1, Nphi)
    alpha = alpha_grid[:, None]  # (Nalpha,1)
    # We'll broadcast later to (Nalpha, Nphi).

    # Tor. harmonics index m = 1..M
    M = params.A1c.shape[0]
    m = jnp.arange(1, M + 1).reshape(-1, 1)  # (M,1)
    angle = m * Nfp * phi                    # (M, Nphi)

    cos_m = jnp.cos(angle)
    sin_m = jnp.sin(angle)

    # A1(φ)
    A1_phi = (jnp.sum(params.A1c.reshape(-1, 1) * cos_m
                      + params.A1s.reshape(-1, 1) * sin_m,
                      axis=0))  # (Nphi,)
    # B1(φ)
    B1_phi = (jnp.sum(params.B1c.reshape(-1, 1) * cos_m
                      + params.B1s.reshape(-1, 1) * sin_m,
                      axis=0))  # (Nphi,)

    # Broadcast to (Nalpha, Nphi)
    A1 = A1_phi[None, :] * jnp.cos(alpha)
    B1 = B1_phi[None, :] * jnp.sin(alpha)

    delta = A1 + B1

    # Softly limit relative variation to keep B positive and smooth
    frac = 0.3 * jnp.tanh(rho * delta)
    B = B0 * (1.0 + frac)
    return B  # (Nalpha, Nphi)


# ---------------------------------------------------------------------------
# Bounce action and omnigenity error
# ---------------------------------------------------------------------------

def bounce_action_J(B: jnp.ndarray,
                    lambda_grid: jnp.ndarray,
                    ds_weights: jnp.ndarray) -> jnp.ndarray:
    """
    Compute J(α, λ) ~ ∮ sqrt(1 - λ B) ds on a discrete grid.

    Parameters
    ----------
    B : (Nalpha, Nphi) array
    lambda_grid : (Nlambda,)
    ds_weights : (Nphi,) arc-length quadrature weights along axis (ds = ds_dphi dφ)

    Returns
    -------
    J : (Nlambda, Nalpha)
    """
    Nalpha, Nphi = B.shape

    ds = ds_weights[None, :]  # (1, Nphi), broadcast over α

    def J_for_lambda(lam):
        # B has shape (Nalpha, Nphi)
        arg = 1.0 - lam * B          # (Nalpha, Nphi)
        mask = arg > 0.0

        eps = 1.0e-6
        arg_safe = jnp.where(mask, jnp.clip(arg, eps, jnp.inf), 1.0)
        sqrt_core = jnp.sqrt(arg_safe)
        sqrt_term = jnp.where(mask, sqrt_core, 0.0)

        # integrate over φ with ds weights
        return jnp.sum(sqrt_term * ds, axis=-1)  # (Nalpha,)

    J = jax.vmap(J_for_lambda)(lambda_grid)  # (Nlambda, Nalpha)
    return J


def omnigenity_error(J: jnp.ndarray) -> jnp.ndarray:
    """
    E_omni = mean_λ var_α J(α, λ)
    """
    J_mean_alpha = jnp.mean(J, axis=-1, keepdims=True)  # (Nlambda,1)
    var_alpha = jnp.mean((J - J_mean_alpha) ** 2, axis=-1)
    return jnp.mean(var_alpha)


# ---------------------------------------------------------------------------
# Loss construction
# ---------------------------------------------------------------------------

def make_loss_fn(phi_grid: jnp.ndarray,
                 alpha_grid: jnp.ndarray,
                 lambda_grid: jnp.ndarray,
                 ds_weights: jnp.ndarray,
                 axis: AxisFourier,
                 mode_type: str,
                 n_tor_modes: int):
    mode_type = mode_type.upper()

    # Regularization hyper-parameters (tunable)
    if mode_type == "OT":
        amp_reg = 1.0e-3
        amp_target = 0.25
        amp_target_weight = 1.0e-2
        smooth_reg = 1.0e-3
    elif mode_type == "QS":
        amp_reg = 1.0e-3
        amp_target = 0.20
        amp_target_weight = 5.0e-3
        smooth_reg = 5.0e-4
    elif mode_type == "QI":
        amp_reg = 5.0e-4
        amp_target = 0.15
        amp_target_weight = 3.0e-3
        smooth_reg = 5.0e-4
    else:
        raise ValueError(f"Unknown mode_type {mode_type}")

    # Spectral weights for smoothness (m^2)
    m = jnp.arange(1, n_tor_modes + 1)
    smooth_weights = (m ** 2).astype(jnp.float64)

    def loss_components(params: NearAxisParams):
        B = build_B_phi_alpha(params, phi_grid, alpha_grid,
                              axis.Nfp, rho=0.12)  # (Nalpha, Nphi)
        J = bounce_action_J(B, lambda_grid, ds_weights)
        E_omni = omnigenity_error(J)

        # Amplitude norm over all first-order Fourier coefficients
        coeffs = jnp.concatenate(
            [params.A1c, params.A1s, params.B1c, params.B1s]
        )
        amp_sq = jnp.mean(coeffs ** 2)
        amp_norm = jnp.sqrt(amp_sq + 1.0e-16)
        amp_penalty = amp_reg * amp_sq

        if amp_target_weight > 0.0:
            amp_target_penalty = amp_target_weight * (amp_norm - amp_target) ** 2
        else:
            amp_target_penalty = 0.0

        # Smoothness in φ (penalize high-m harmonics)
        smooth_A = jnp.sum(smooth_weights * (params.A1c ** 2 + params.A1s ** 2))
        smooth_B = jnp.sum(smooth_weights * (params.B1c ** 2 + params.B1s ** 2))
        smooth_penalty = smooth_reg * (smooth_A + smooth_B) / float(n_tor_modes)

        total_loss = E_omni + amp_penalty + amp_target_penalty + smooth_penalty
        return total_loss, E_omni, amp_norm, amp_penalty, amp_target_penalty, smooth_penalty

    @jax.jit
    def loss_fn(params: NearAxisParams) -> jnp.ndarray:
        total, *_ = loss_components(params)
        return total

    return loss_fn, loss_components


# ---------------------------------------------------------------------------
# Optimization driver
# ---------------------------------------------------------------------------

def run_optimization(mode_type: str,
                     Nphi: int = 128,
                     Nalpha: int = 64,
                     Nlambda: int = 8,
                     n_tor_modes: int = 2,
                     n_steps: int = 400,
                     lr: float = 5.0e-2,
                     seed: int = 1):
    key = jax.random.PRNGKey(seed)

    axis = make_example_axis()
    phi_grid, alpha_grid, lambda_grid = make_grids(Nphi, Nalpha, Nlambda)

    # Axis geometry and quadrature weights
    R_axis, Z_axis, ds_dphi = axis_geometry(axis, phi_grid)
    dphi = float(2.0 * np.pi / Nphi)
    ds_weights = ds_dphi * dphi  # (Nphi,)

    print(f"[INFO] Axis: Nfp={axis.Nfp}, R0≈{float(axis.R0):.3f}")
    print(f"[INFO] R range: [{float(R_axis.min()):.3f}, {float(R_axis.max()):.3f}]")
    print(f"[INFO] Z range: [{float(Z_axis.min()):.3f}, {float(Z_axis.max()):.3f}]")
    print(f"[INFO] Total axis length ≈ {float(ds_weights.sum()):.3f}")

    # Initialize first-order params
    params_init = init_nearaxis_params(key, n_tor_modes)

    # Loss and gradients
    loss_fn, loss_components = make_loss_fn(
        phi_grid, alpha_grid, lambda_grid, ds_weights, axis,
        mode_type=mode_type, n_tor_modes=n_tor_modes
    )
    loss_and_grad = jax.jit(jax.value_and_grad(loss_fn))

    optimizer = optax.adam(lr)
    opt_state = optimizer.init(params_init)

    params = params_init

    loss_hist = []
    E_omni_hist = []
    amp_norm_hist = []
    smooth_hist = []

    debug_interval = 25

    for step in range(n_steps):
        total_loss, grads = loss_and_grad(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

        total, E_omni, amp_norm, amp_penalty, amp_target_penalty, smooth_penalty = loss_components(params)

        loss_scalar = float(total_loss)
        loss_hist.append(loss_scalar)
        E_omni_hist.append(float(E_omni))
        amp_norm_hist.append(float(amp_norm))
        smooth_hist.append(float(smooth_penalty))

        if step % debug_interval == 0 or step == n_steps - 1:
            B = build_B_phi_alpha(params, phi_grid, alpha_grid, axis.Nfp)
            B_min = float(jnp.min(B))
            B_max = float(jnp.max(B))
            B_mean = float(jnp.mean(B))
            print(
                f"[STEP {step:4d}] "
                f"loss={loss_scalar:.6e}, "
                f"E_omni={float(E_omni):.6e}, "
                f"||A||={float(amp_norm):.3e}, "
                f"smooth={float(smooth_penalty):.3e}, "
                f"B[min,max,mean]=[{B_min:.3e}, {B_max:.3e}, {B_mean:.3e}]"
            )

        if not np.isfinite(loss_scalar):
            print(f"[WARN] Non-finite loss at step {step}, stopping.")
            break

    histories = {
        "loss": np.array(loss_hist),
        "E_omni": np.array(E_omni_hist),
        "amp_norm": np.array(amp_norm_hist),
        "smooth": np.array(smooth_hist),
    }
    grids = {
        "phi": phi_grid,
        "alpha": alpha_grid,
        "lambda": lambda_grid,
        "ds_weights": ds_weights,
        "axis": axis,
        "R_axis": R_axis,
        "Z_axis": Z_axis,
    }
    return params_init, params, histories, grids


# ---------------------------------------------------------------------------
# Plotting utilities
# ---------------------------------------------------------------------------

def plot_loss(history, mode, fname):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(history, lw=1.5)
    ax.set_xlabel("Optimization step")
    ax.set_ylabel(r"Loss $\mathcal{J}$")
    ax.set_yscale("log")
    ax.grid(True, ls=":", alpha=0.6)
    ax.set_title(f"Omnigenity optimization ({mode})")
    fig.tight_layout()
    fig.savefig(fname, dpi=300)
    plt.close(fig)


def plot_loss_components(histories, mode, fname):
    steps = np.arange(len(histories["loss"]))

    fig, axes = plt.subplots(2, 1, figsize=(6, 6), sharex=True)

    axes[0].plot(steps, histories["loss"], label="Total loss", lw=1.5)
    axes[0].plot(steps, histories["E_omni"], label=r"$E_{\rm omni}$", lw=1.5)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Loss components")
    axes[0].grid(True, ls=":", alpha=0.6)
    axes[0].legend(fontsize=8)

    axes[1].plot(steps, histories["amp_norm"], label=r"$\|A\|$", lw=1.5)
    axes[1].plot(steps, histories["smooth"], label="smooth penalty", lw=1.5)
    axes[1].set_xlabel("Optimization step")
    axes[1].set_ylabel("Amplitude / smoothness")
    axes[1].grid(True, ls=":", alpha=0.6)
    axes[1].legend(fontsize=8)

    fig.suptitle(f"Loss diagnostics ({mode})", y=1.02)
    fig.tight_layout()
    fig.savefig(fname, dpi=300)
    plt.close(fig)


def plot_B_field(params_init, params_opt, grids, mode, fname):
    axis = grids["axis"]
    phi_grid = grids["phi"]
    alpha_grid = grids["alpha"]

    B_init = np.array(build_B_phi_alpha(params_init, phi_grid, alpha_grid, axis.Nfp))
    B_opt = np.array(build_B_phi_alpha(params_opt, phi_grid, alpha_grid, axis.Nfp))

    Phi, Alpha = np.meshgrid(np.array(phi_grid), np.array(alpha_grid), indexing="xy")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True, constrained_layout=True)

    # vmin = min(B_init.min(), B_opt.min())
    # vmax = max(B_init.max(), B_opt.max())

    im0 = axes[0].pcolormesh(Phi, Alpha, B_init, shading="auto")#, vmin=vmin, vmax=vmax)
    axes[0].set_title(r"$B(\phi,\alpha)$ (initial)")
    axes[0].set_xlabel(r"$\phi$")
    axes[0].set_ylabel(r"$\alpha$")
    cbar1 = fig.colorbar(im0)
    cbar1.set_label(r"$B$ (arb. units)")

    im1 = axes[1].pcolormesh(Phi, Alpha, B_opt, shading="auto")#, vmin=vmin, vmax=vmax)
    axes[1].set_title(r"$B(\phi,\alpha)$ (optimized)")
    axes[1].set_xlabel(r"$\phi$")

    # cbar = fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.9)
    cbar2 = fig.colorbar(im1)
    cbar2.set_label(r"$B$ (arb. units)")

    fig.suptitle(f"Near-axis B-field structure ({mode})", y=1.02)
    fig.savefig(fname, dpi=300)
    plt.close(fig)


def plot_B_slices(params_init, params_opt, grids, mode, fname):
    axis = grids["axis"]
    phi_grid = grids["phi"]
    alpha_grid = grids["alpha"]

    B_init = np.array(build_B_phi_alpha(params_init, phi_grid, alpha_grid, axis.Nfp))
    B_opt = np.array(build_B_phi_alpha(params_opt, phi_grid, alpha_grid, axis.Nfp))

    Nalpha = len(alpha_grid)
    idxs = np.linspace(0, Nalpha - 1, num=min(4, Nalpha), dtype=int)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

    for idx in idxs:
        axes[0].plot(phi_grid, B_init[idx, :], lw=1.2,
                     label=fr"$\alpha={float(alpha_grid[idx]):.2f}$")
        axes[1].plot(phi_grid, B_opt[idx, :], lw=1.2,
                     label=fr"$\alpha={float(alpha_grid[idx]):.2f}$")

    axes[0].set_title(r"$B(\phi)$ slices (initial)")
    axes[1].set_title(r"$B(\phi)$ slices (optimized)")
    for ax in axes:
        ax.set_xlabel(r"$\phi$")
        ax.grid(True, ls=":", alpha=0.6)
    axes[0].set_ylabel(r"$B$ (arb. units)")
    axes[1].legend(fontsize=8)

    fig.suptitle(f"B-field slices ({mode})", y=1.02)
    fig.tight_layout()
    fig.savefig(fname, dpi=300)
    plt.close(fig)


def plot_J_vs_alpha(params_init, params_opt, grids, mode, fname):
    axis = grids["axis"]
    phi_grid = grids["phi"]
    alpha_grid = grids["alpha"]
    lambda_grid = grids["lambda"]
    ds_weights = grids["ds_weights"]

    B_init = build_B_phi_alpha(params_init, phi_grid, alpha_grid, axis.Nfp)
    B_opt = build_B_phi_alpha(params_opt, phi_grid, alpha_grid, axis.Nfp)

    J_init = np.array(bounce_action_J(B_init, lambda_grid, ds_weights))
    J_opt = np.array(bounce_action_J(B_opt, lambda_grid, ds_weights))

    alpha_np = np.array(alpha_grid)
    Nlambda = len(lambda_grid)
    idxs = np.linspace(0, Nlambda - 1, num=min(3, Nlambda), dtype=int)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

    for idx in idxs:
        lam_val = float(lambda_grid[idx])
        axes[0].plot(alpha_np, J_init[idx, :], lw=1.3,
                     label=fr"$\lambda={lam_val:.2f}$")
        axes[1].plot(alpha_np, J_opt[idx, :], lw=1.3,
                     label=fr"$\lambda={lam_val:.2f}$")

    axes[0].set_title(r"$J(\alpha,\lambda)$ (initial)")
    axes[1].set_title(r"$J(\alpha,\lambda)$ (optimized)")
    for ax in axes:
        ax.set_xlabel(r"$\alpha$")
        ax.grid(True, ls=":", alpha=0.6)
    axes[0].set_ylabel(r"$J(\alpha,\lambda)$ (arb. units)")
    axes[1].legend(fontsize=8)

    fig.suptitle(f"Bounce-action omnigenity diagnostics ({mode})", y=1.02)
    fig.tight_layout()
    fig.savefig(fname, dpi=300)
    plt.close(fig)


def plot_J_heatmap(params_init, params_opt, grids, mode, fname):
    axis = grids["axis"]
    phi_grid = grids["phi"]
    alpha_grid = grids["alpha"]
    lambda_grid = grids["lambda"]
    ds_weights = grids["ds_weights"]

    B_init = build_B_phi_alpha(params_init, phi_grid, alpha_grid, axis.Nfp)
    B_opt = build_B_phi_alpha(params_opt, phi_grid, alpha_grid, axis.Nfp)

    J_init = np.array(bounce_action_J(B_init, lambda_grid, ds_weights))
    J_opt = np.array(bounce_action_J(B_opt, lambda_grid, ds_weights))

    Lambda, Alpha = np.meshgrid(np.array(alpha_grid),
                                np.array(lambda_grid), indexing="xy")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, sharex=True)

    im0 = axes[0].pcolormesh(Alpha, Lambda, J_init, shading="auto")
    axes[0].set_title(r"$J(\alpha,\lambda)$ (initial)")
    axes[0].set_xlabel(r"$\alpha$")
    axes[0].set_ylabel(r"$\lambda$")

    im1 = axes[1].pcolormesh(Alpha, Lambda, J_opt, shading="auto")
    axes[1].set_title(r"$J(\alpha,\lambda)$ (optimized)")
    axes[1].set_xlabel(r"$\alpha$")

    cbar = fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.9)
    cbar.set_label(r"$J$ (arb. units)")

    fig.suptitle(f"Bounce action heatmap ({mode})", y=1.02)
    fig.tight_layout()
    fig.savefig(fname, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Full near-axis omnigenity optimization demo (JAX)."
    )
    parser.add_argument("--mode", type=str, default="QS",
                        choices=["QI", "OT", "QS"],
                        help="Target field class: QI, OT, QS.")
    parser.add_argument("--Nphi", type=int, default=128,
                        help="Number of grid points in axis angle φ.")
    parser.add_argument("--Nalpha", type=int, default=64,
                        help="Number of grid points in field-line label α.")
    parser.add_argument("--Nlambda", type=int, default=8,
                        help="Number of λ samples.")
    parser.add_argument("--mmax", type=int, default=2,
                        help="Number of toroidal harmonics in first-order coefficients.")
    parser.add_argument("--steps", type=int, default=400,
                        help="Number of optimization steps.")
    parser.add_argument("--lr", type=float, default=5.0e-2,
                        help="Learning rate.")
    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed.")
    args = parser.parse_args()

    mode = args.mode.upper()

    params_init, params_opt, histories, grids = run_optimization(
        mode_type=mode,
        Nphi=args.Nphi,
        Nalpha=args.Nalpha,
        Nlambda=args.Nlambda,
        n_tor_modes=args.mmax,
        n_steps=args.steps,
        lr=args.lr,
        seed=args.seed,
    )

    # Figures
    plot_loss(histories["loss"], mode, f"loss_history_{mode}.png")
    plot_loss_components(histories, mode, f"loss_components_{mode}.png")
    plot_B_field(params_init, params_opt, grids, mode, f"B_field_{mode}.png")
    plot_B_slices(params_init, params_opt, grids, mode, f"B_slices_{mode}.png")
    plot_J_vs_alpha(params_init, params_opt, grids, mode, f"J_alpha_lambda_{mode}.png")
    plot_J_heatmap(params_init, params_opt, grids, mode, f"J_heatmap_{mode}.png")

    print("[INFO] Optimization complete.")
    print(f"[INFO] Final loss: {histories['loss'][-1]:.6e}")
    print(f"[INFO] Figures written for mode {mode}.")


if __name__ == "__main__":
    main()
