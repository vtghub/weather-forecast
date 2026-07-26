"""Numpy finite-difference physics for the toy advection–diffusion system."""

from weather_forecast.physics.advection import (
    advect,
    laplacian,
    pde_residual,
    step_advection_diffusion,
)
from weather_forecast.physics.grids import GridSpec

__all__ = [
    "GridSpec",
    "advect",
    "laplacian",
    "pde_residual",
    "step_advection_diffusion",
]
