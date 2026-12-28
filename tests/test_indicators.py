import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from optimizers import igd_plus, hypervolume

def test_indicators():
    assert igd_plus(np.array([[0.,0.]]), np.array([[1.,1.]])) == 0
    assert np.isclose(igd_plus(np.array([[2.,2.]]), np.array([[1.,1.]])), np.sqrt(2))
    assert np.isclose(hypervolume(np.array([[1.,1.]]), np.array([2.,2.])), 1.)

if __name__ == "__main__":
    test_indicators()
    print("Indicator checks passed")
