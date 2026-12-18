import pytest
from src.thermodynamics import second_derivative, spinodal_temperature, classify_stability

def test_second_derivative_at_equimolar_composition():
    assert second_derivative(8000, 500, 0.5) == pytest.approx(-2 * 8000 + 4 * 8.314 * 500)

def test_spinodal_temperature():
    assert spinodal_temperature(8000, 0.5) == pytest.approx(8000 / 8.314 / 2)

def test_stability_labels():
    assert classify_stability(1.0) == "Estável"
    assert classify_stability(-1.0) == "Instável"
    assert classify_stability(0.0) == "Limite espinodal"

@pytest.mark.parametrize("omega, temperature, x_b", [
    (0, 300, 0.5), (8000, 0, 0.5), (8000, 300, 0), (8000, 300, 1)
])
def test_invalid_inputs_raise(omega, temperature, x_b):
    with pytest.raises(ValueError):
        second_derivative(omega, temperature, x_b)
