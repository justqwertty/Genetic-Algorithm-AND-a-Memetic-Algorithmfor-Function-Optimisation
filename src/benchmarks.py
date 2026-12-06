"""
Benchmark optimization functions for testing and evaluating Genetic Algorithms (GA)
and Memetic Algorithms (MA).

Contains six standard continuous optimization benchmark functions:
Sphere, Rastrigin, Ackley, Rosenbrock, Griewank, and Schwefel.
"""

import numpy as np


def sphere(x):
    """
    Compute the Sphere benchmark function.

    Input:
        x: One-dimensional NumPy array.

    Output:
        Sum of squared values (numeric scalar matching the input array dtype).

    Bounds:
        -5.12 to 5.12

    Global Minimum:
        Point: All zeros
        Value: 0
    """
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("invalid input")
    if not np.issubdtype(x.dtype, np.number):
        raise ValueError("invalid input")
    return np.sum(x ** 2)


def rastrigin(x):
    """
    Compute the Rastrigin benchmark function, used to test optimization algorithms
    on highly multimodal landscapes with many local minima.

    Input:
        x: One-dimensional NumPy array.

    Output:
        Evaluated Rastrigin function value (numeric scalar).

    Bounds:
        -5.12 to 5.12

    Global Minimum:
        Point: All zeros
        Value: 0
    """
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("invalid input")
    if not np.issubdtype(x.dtype, np.number):
        raise ValueError("invalid input")
    return 10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))


def ackley(x):
    """
    Compute the Ackley benchmark function, used to test optimization algorithms
    on landscapes with a nearly flat outer region and a deep central minimum.

    Input:
        x: One-dimensional NumPy array.

    Output:
        Evaluated Ackley function value (numeric scalar).

    Bounds:
        -32.768 to 32.768

    Global Minimum:
        Point: All zeros
        Value: 0
    """
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("invalid input")
    if not np.issubdtype(x.dtype, np.number):
        raise ValueError("invalid input")
    n = len(x)
    return (-20 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / n))
            - np.exp(np.sum(np.cos(2 * np.pi * x)) / n) + 20 + np.e)


def rosenbrock(x):
    """
    Compute the Rosenbrock benchmark function, used to test optimization algorithms
    in finding a global minimum inside a narrow, curved parabolic valley.

    Input:
        x: One-dimensional NumPy array of length at least 2.

    Output:
        Evaluated Rosenbrock function value (numeric scalar).

    Bounds:
        -5 to 10

    Global Minimum:
        Point: All ones
        Value: 0
    """
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("invalid input")
    if not np.issubdtype(x.dtype, np.number):
        raise ValueError("invalid input")
    return np.sum(100 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)


def griewank(x):
    """
    Compute the Griewank benchmark function, used to test optimization algorithms
    on landscapes with widespread, regularly distributed local minima.

    Input:
        x: One-dimensional NumPy array.

    Output:
        Evaluated Griewank function value (numeric scalar).

    Bounds:
        -600 to 600

    Global Minimum:
        Point: All zeros
        Value: 0
    """
    if x.ndim != 1 or len(x) < 1:
        raise ValueError("invalid input")
    if not np.issubdtype(x.dtype, np.number):
        raise ValueError("invalid input")
    return np.sum(x**2 / 4000) - np.prod(np.cos(x / np.sqrt(np.arange(1, len(x) + 1)))) + 1


def schwefel(x):
    """
    Compute the Schwefel benchmark function, used to test optimization algorithms
    where the global minimum is geometrically distant from the next best local minima.

    Input:
        x: One-dimensional NumPy array.

    Output:
        Evaluated Schwefel function value (numeric scalar).

    Bounds:
        -500 to 500

    Global Minimum:
        Point: All 420.9687
        Value: 0
    """
    if x.ndim != 1 or len(x) < 1:
        raise ValueError("invalid input")
    if not np.issubdtype(x.dtype, np.number):
        raise ValueError("invalid input")
    return 418.9829 * len(x) - np.sum(x * np.sin(np.sqrt(np.abs(x))))


FUNCTIONS = {
    "sphere": (sphere, (-5.12, 5.12)),
    "rastrigin": (rastrigin, (-5.12, 5.12)),
    "ackley": (ackley, (-32.768, 32.768)),
    "rosenbrock": (rosenbrock, (-5, 10)),
    "griewank": (griewank, (-600, 600)),
    "schwefel": (schwefel, (-500, 500)),
}