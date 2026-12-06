from src.benchmarks import sphere, rastrigin, ackley, rosenbrock, griewank, schwefel
import numpy as np
import pytest


def test_sphere():
    x = np.array([0.0, 0.0])
    result = sphere(x)
    assert result == 0.0


def test_rastrigin():
    x = np.array([0.0, 0.0])
    result = rastrigin(x)
    assert result == 0.0


def test_ackley():
    x = np.array([0.0, 0.0])
    result = ackley(x)
    assert result == pytest.approx(0.0, abs=1e-6)


def test_rosenbrock():
    x = np.array([1.0, 1.0])
    result = rosenbrock(x)
    assert result == 0.0


def test_griewank():
    x = np.array([0.0, 0.0])
    result = griewank(x)
    assert result == 0.0


def test_schwefel():
    x = np.array([420.9687, 420.9687])
    result = schwefel(x)
    assert result == pytest.approx(0.0, abs=1e-4)


def test_sphere_empty():
    with pytest.raises(ValueError):
        sphere(np.array([]))


def test_rastrigin_empty():
    with pytest.raises(ValueError):
        rastrigin(np.array([]))


def test_ackley_empty():
    with pytest.raises(ValueError):
        ackley(np.array([]))


def test_rosenbrock_empty():
    with pytest.raises(ValueError):
        rosenbrock(np.array([]))


def test_griewank_empty():
    with pytest.raises(ValueError):
        griewank(np.array([]))


def test_schwefel_empty():
    with pytest.raises(ValueError):
        schwefel(np.array([]))


def test_sphere_wrong_dimensions():
    with pytest.raises(ValueError):
        sphere(np.array([[1, 2], [3, 4]]))


def test_rastrigin_wrong_dimensions():
    with pytest.raises(ValueError):
        rastrigin(np.array([[1, 2], [3, 4]]))


def test_ackley_wrong_dimensions():
    with pytest.raises(ValueError):
        ackley(np.array([[1, 2], [3, 4]]))


def test_rosenbrock_wrong_dimensions():
    with pytest.raises(ValueError):
        rosenbrock(np.array([[1, 2], [3, 4]]))


def test_griewank_wrong_dimensions():
    with pytest.raises(ValueError):
        griewank(np.array([[1, 2], [3, 4]]))


def test_schwefel_wrong_dimensions():
    with pytest.raises(ValueError):
        schwefel(np.array([[1, 2], [3, 4]]))


def test_sphere_invalid_type():
    with pytest.raises(ValueError):
        sphere(np.array(["hello", "world"]))


def test_rastrigin_invalid_type():
    with pytest.raises(ValueError):
        rastrigin(np.array(["hello", "world"]))


def test_ackley_invalid_type():
    with pytest.raises(ValueError):
        ackley(np.array(["hello", "world"]))


def test_rosenbrock_invalid_type():
    with pytest.raises(ValueError):
        rosenbrock(np.array(["hello", "world"]))


def test_griewank_invalid_type():
    with pytest.raises(ValueError):
        griewank(np.array(["hello", "world"]))


def test_schwefel_invalid_type():
    with pytest.raises(ValueError):
        schwefel(np.array(["hello", "world"]))