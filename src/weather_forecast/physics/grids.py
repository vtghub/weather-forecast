"""Grid geometry for the toy 2D periodic domain."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GridSpec:
    """A doubly-periodic rectangular grid. Fields are arrays of shape (..., ny, nx)."""

    nx: int = 32
    ny: int = 32
    dx: float = 1.0  # grid spacing, nondimensional (same in x and y)

    def __post_init__(self):
        if self.nx < 4 or self.ny < 4:
            raise ValueError("grid must be at least 4x4")
        if self.dx <= 0:
            raise ValueError("dx must be positive")

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    def coords(self) -> tuple[np.ndarray, np.ndarray]:
        """Cell-center coordinates (y, x)."""
        y = np.arange(self.ny) * self.dx
        x = np.arange(self.nx) * self.dx
        return y, x

    def smooth_wind(self, u0: float = 0.4, v0: float = 0.15, variation: float = 0.3,
                    seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """A smooth, divergence-light, time-constant wind field (u, v).

        Base flow (u0, v0) plus a large-scale sinusoidal perturbation; with a
        seed, the perturbation phase is randomized.
        """
        y, x = self.coords()
        ky = 2 * np.pi / (self.ny * self.dx)
        kx = 2 * np.pi / (self.nx * self.dx)
        rng = np.random.default_rng(seed)
        py, px = (rng.uniform(0, 2 * np.pi, size=2) if seed is not None else (0.0, 0.0))
        yy, xx = np.meshgrid(y, x, indexing="ij")
        u = u0 * (1 + variation * np.sin(ky * yy + py))
        v = v0 * (1 + variation * np.sin(kx * xx + px))
        return u, v
