"""Thermodynamic calculations for a regular binary solution."""
R = 8.314  # J mol-1 K-1

def second_derivative(omega: float, temperature: float, x_b: float) -> float:
    """Return d²Gm/dxB² in J/mol for 0 < xB < 1."""
    if omega <= 0:
        raise ValueError("Omega must be positive.")
    if temperature <= 0:
        raise ValueError("Temperature must be positive.")
    if not 0 < x_b < 1:
        raise ValueError("xB must be strictly between 0 and 1.")
    return float(-2 * omega + R * temperature * (1 / x_b + 1 / (1 - x_b)))

def spinodal_temperature(omega: float, x_b: float) -> float:
    """Return the spinodal temperature in kelvin."""
    if omega <= 0:
        raise ValueError("Omega must be positive.")
    if not 0 < x_b < 1:
        raise ValueError("xB must be strictly between 0 and 1.")
    return float(2 * omega * x_b * (1 - x_b) / R)

def classify_stability(curvature: float) -> str:
    """Classify local stability from the curvature sign."""
    if curvature > 0:
        return "Estável"
    if curvature < 0:
        return "Instável"
    return "Limite espinodal"
