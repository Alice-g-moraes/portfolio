"""Reproducible synthetic datasets based on the assignment ranges."""
import numpy as np
import pandas as pd
from .thermodynamics import second_derivative, classify_stability

GROUPS = {
    "Grupo 1": {"omega": (6000.0, 9000.0), "temperature": (300.0, 600.0), "x_b": (0.02, 0.50)},
    "Grupo 2": {"omega": (9000.0, 12000.0), "temperature": (600.0, 900.0), "x_b": (0.50, 0.98)},
}

def generate_dataset(samples_per_group: int = 500, random_state: int = 42) -> pd.DataFrame:
    """Generate 1,000 records by default: 500 for each assignment group."""
    if samples_per_group < 1:
        raise ValueError("samples_per_group must be at least 1.")
    rng = np.random.default_rng(random_state)
    frames = []
    for group, limits in GROUPS.items():
        omega = rng.uniform(*limits["omega"], samples_per_group)
        temperature = rng.uniform(*limits["temperature"], samples_per_group)
        x_b = rng.uniform(*limits["x_b"], samples_per_group)
        curvature = np.array([
            second_derivative(o, t, x) for o, t, x in zip(omega, temperature, x_b)
        ])
        frames.append(pd.DataFrame({
            "grupo": group,
            "Omega (J/mol)": omega,
            "T (K)": temperature,
            "xB": x_b,
            "D (J/mol)": curvature,
            "estabilidade": [classify_stability(value) for value in curvature],
        }))
    return pd.concat(frames, ignore_index=True)
