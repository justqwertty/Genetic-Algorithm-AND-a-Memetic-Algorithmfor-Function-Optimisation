"""
Benchmark optimization functions for testing and evaluating Genetic Algorithms (GA)
and Memetic Algorithms (MA).

Contains all 47 functions of the SFU optimization test library
(https://www.sfu.ca/~ssurjano/optimization.html). The first six
(Sphere, Rastrigin, Ackley, Rosenbrock, Griewank, Schwefel) were written first;
the BENCHMARKS registry at the end lists all 47 with their bounds and optima.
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


# =====================================================================
# All 47 functions of the SFU "Optimization Test Problems" library
# https://www.sfu.ca/~ssurjano/optimization.html
#
# The six functions above are part of the 47. The 41 below complete the set.
# Each function takes a 1-D NumPy array and returns one number (lower = better).
# BENCHMARKS (at the end of the file) stores, for every function: its SFU
# category, search bounds, fixed dimension (if any), and known optimum.
# =====================================================================


def _check(x, dim=None, min_dim=1, multiple_of=None):
    """Shared input check: 1-D numeric array of an allowed length."""
    x = np.asarray(x)
    if x.ndim != 1 or len(x) < min_dim or not np.issubdtype(x.dtype, np.number):
        raise ValueError("invalid input")
    if dim is not None and len(x) != dim:
        raise ValueError(f"this function needs exactly {dim} dimension(s), got {len(x)}")
    if multiple_of is not None and len(x) % multiple_of != 0:
        raise ValueError(f"dimension must be a multiple of {multiple_of}, got {len(x)}")
    return x.astype(float)


# ---------------- Many Local Minima ----------------

def bukin6(x):
    """Bukin N.6 (2-D). Min 0 at (-10, 1)."""
    x1, x2 = _check(x, dim=2)
    return 100 * np.sqrt(abs(x2 - 0.01 * x1**2)) + 0.01 * abs(x1 + 10)


def cross_in_tray(x):
    """Cross-in-Tray (2-D). Min -2.06261 at (+-1.3491, +-1.3491)."""
    x1, x2 = _check(x, dim=2)
    inner = abs(np.sin(x1) * np.sin(x2) * np.exp(abs(100 - np.sqrt(x1**2 + x2**2) / np.pi)))
    return -0.0001 * (inner + 1) ** 0.1


def drop_wave(x):
    """Drop-Wave (2-D). Min -1 at (0, 0)."""
    x1, x2 = _check(x, dim=2)
    r2 = x1**2 + x2**2
    return -(1 + np.cos(12 * np.sqrt(r2))) / (0.5 * r2 + 2)


def eggholder(x):
    """Eggholder (2-D). Min -959.6407 at (512, 404.2319)."""
    x1, x2 = _check(x, dim=2)
    return (-(x2 + 47) * np.sin(np.sqrt(abs(x2 + x1 / 2 + 47)))
            - x1 * np.sin(np.sqrt(abs(x1 - (x2 + 47)))))


def gramacy_lee(x):
    """Gramacy & Lee 2012 (1-D). Min about -0.869011 at x = 0.548563."""
    (x1,) = _check(x, dim=1)
    return np.sin(10 * np.pi * x1) / (2 * x1) + (x1 - 1) ** 4


def holder_table(x):
    """Holder Table (2-D). Min -19.2085 at (+-8.05502, +-9.66459)."""
    x1, x2 = _check(x, dim=2)
    return -abs(np.sin(x1) * np.cos(x2) * np.exp(abs(1 - np.sqrt(x1**2 + x2**2) / np.pi)))


LANGERMANN_C = np.array([1, 2, 5, 2, 3])
LANGERMANN_A = np.array([[3, 5], [5, 2], [2, 1], [1, 4], [7, 9]])


def langermann(x):
    """Langermann (2-D, m = 5, SFU's c and A). Min about -4.155809."""
    x = _check(x, dim=2)
    s = np.sum((x - LANGERMANN_A) ** 2, axis=1)
    return np.sum(LANGERMANN_C * np.exp(-s / np.pi) * np.cos(np.pi * s))


def levy(x):
    """Levy (any d). Min 0 at (1, ..., 1)."""
    x = _check(x)
    w = 1 + (x - 1) / 4
    middle = np.sum((w[:-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:-1] + 1) ** 2))
    return (np.sin(np.pi * w[0]) ** 2 + middle
            + (w[-1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[-1]) ** 2))


def levy13(x):
    """Levy N.13 (2-D). Min 0 at (1, 1)."""
    x1, x2 = _check(x, dim=2)
    return (np.sin(3 * np.pi * x1) ** 2
            + (x1 - 1) ** 2 * (1 + np.sin(3 * np.pi * x2) ** 2)
            + (x2 - 1) ** 2 * (1 + np.sin(2 * np.pi * x2) ** 2))


def schaffer2(x):
    """Schaffer N.2 (2-D). Min 0 at (0, 0)."""
    x1, x2 = _check(x, dim=2)
    return 0.5 + (np.sin(x1**2 - x2**2) ** 2 - 0.5) / (1 + 0.001 * (x1**2 + x2**2)) ** 2


def schaffer4(x):
    """Schaffer N.4 (2-D). Min about 0.292579 at (0, +-1.25313)."""
    x1, x2 = _check(x, dim=2)
    return 0.5 + (np.cos(np.sin(abs(x1**2 - x2**2))) ** 2 - 0.5) / (1 + 0.001 * (x1**2 + x2**2)) ** 2


def shubert(x):
    """Shubert (2-D). Min -186.7309 (18 global minima)."""
    x1, x2 = _check(x, dim=2)
    i = np.arange(1, 6)
    return np.sum(i * np.cos((i + 1) * x1 + i)) * np.sum(i * np.cos((i + 1) * x2 + i))


# ---------------- Bowl-Shaped ----------------

def bohachevsky(x):
    """Bohachevsky function 1 (2-D). Min 0 at (0, 0)."""
    x1, x2 = _check(x, dim=2)
    return x1**2 + 2 * x2**2 - 0.3 * np.cos(3 * np.pi * x1) - 0.4 * np.cos(4 * np.pi * x2) + 0.7


PERM0_BETA = 10  # SFU's recommended value


def perm0db(x, beta=PERM0_BETA):
    """Perm 0, d, beta (any d). Min 0 at x_i = 1/i."""
    x = _check(x)
    d = len(x)
    j = np.arange(1, d + 1)
    return sum(np.sum((j + beta) * (x**i - 1.0 / j**i)) ** 2 for i in range(1, d + 1))


def rotated_hyper_ellipsoid(x):
    """Rotated Hyper-Ellipsoid (any d). Min 0 at the origin."""
    x = _check(x)
    return np.sum(np.cumsum(x**2))


def sum_diff_powers(x):
    """Sum of Different Powers (any d). Min 0 at the origin."""
    x = _check(x)
    return np.sum(np.abs(x) ** np.arange(2, len(x) + 2))


def sum_squares(x):
    """Sum Squares (any d). Min 0 at the origin."""
    x = _check(x)
    return np.sum(np.arange(1, len(x) + 1) * x**2)


def trid(x):
    """Trid (any d >= 2). Min -d(d+4)(d-1)/6 at x_i = i(d+1-i)."""
    x = _check(x, min_dim=2)
    return np.sum((x - 1) ** 2) - np.sum(x[1:] * x[:-1])


# ---------------- Plate-Shaped ----------------

def booth(x):
    """Booth (2-D). Min 0 at (1, 3)."""
    x1, x2 = _check(x, dim=2)
    return (x1 + 2 * x2 - 7) ** 2 + (2 * x1 + x2 - 5) ** 2


def matyas(x):
    """Matyas (2-D). Min 0 at (0, 0)."""
    x1, x2 = _check(x, dim=2)
    return 0.26 * (x1**2 + x2**2) - 0.48 * x1 * x2


def mccormick(x):
    """McCormick (2-D). Min -1.9133 at (-0.54719, -1.54719)."""
    x1, x2 = _check(x, dim=2)
    return np.sin(x1 + x2) + (x1 - x2) ** 2 - 1.5 * x1 + 2.5 * x2 + 1


POWER_SUM_B = np.array([8, 18, 44, 114])  # SFU's recommended values (d = 4)


def power_sum(x):
    """Power Sum (4-D, b = (8, 18, 44, 114)). Min 0 at (1, 2, 2, 3)."""
    x = _check(x, dim=4)
    i = np.arange(1, 5)
    return np.sum((np.sum(x[None, :] ** i[:, None], axis=1) - POWER_SUM_B) ** 2)


def zakharov(x):
    """Zakharov (any d). Min 0 at the origin."""
    x = _check(x)
    s = np.sum(0.5 * np.arange(1, len(x) + 1) * x)
    return np.sum(x**2) + s**2 + s**4


# ---------------- Valley-Shaped ----------------

def three_hump_camel(x):
    """Three-Hump Camel (2-D). Min 0 at (0, 0)."""
    x1, x2 = _check(x, dim=2)
    return 2 * x1**2 - 1.05 * x1**4 + x1**6 / 6 + x1 * x2 + x2**2


def six_hump_camel(x):
    """Six-Hump Camel (2-D). Min -1.0316 at (0.0898, -0.7126) and (-0.0898, 0.7126)."""
    x1, x2 = _check(x, dim=2)
    return (4 - 2.1 * x1**2 + x1**4 / 3) * x1**2 + x1 * x2 + (-4 + 4 * x2**2) * x2**2


def dixon_price(x):
    """Dixon-Price (any d). Min 0 at x_i = 2^(-(2^i - 2) / 2^i)."""
    x = _check(x)
    i = np.arange(2, len(x) + 1)
    return (x[0] - 1) ** 2 + np.sum(i * (2 * x[1:] ** 2 - x[:-1]) ** 2)


# ---------------- Steep Ridges / Drops ----------------

_DEJONG_V = np.array([-32, -16, 0, 16, 32])
DEJONG5_A1, DEJONG5_A2 = np.tile(_DEJONG_V, 5), np.repeat(_DEJONG_V, 5)


def dejong5(x):
    """De Jong N.5 (2-D). Min about 0.998004 near (-32, -32)."""
    x1, x2 = _check(x, dim=2)
    i = np.arange(1, 26)
    return 1 / (0.002 + np.sum(1 / (i + (x1 - DEJONG5_A1) ** 6 + (x2 - DEJONG5_A2) ** 6)))


def easom(x):
    """Easom (2-D). Min -1 at (pi, pi)."""
    x1, x2 = _check(x, dim=2)
    return -np.cos(x1) * np.cos(x2) * np.exp(-(x1 - np.pi) ** 2 - (x2 - np.pi) ** 2)


MICHALEWICZ_M = 10  # SFU's recommended value


def michalewicz(x, m=MICHALEWICZ_M):
    """Michalewicz (any d). Min -1.8013 (d=2), -4.687658 (d=5), -9.66015 (d=10)."""
    x = _check(x)
    i = np.arange(1, len(x) + 1)
    return -np.sum(np.sin(x) * np.sin(i * x**2 / np.pi) ** (2 * m))


# ---------------- Other ----------------

def beale(x):
    """Beale (2-D). Min 0 at (3, 0.5)."""
    x1, x2 = _check(x, dim=2)
    return ((1.5 - x1 + x1 * x2) ** 2 + (2.25 - x1 + x1 * x2**2) ** 2
            + (2.625 - x1 + x1 * x2**3) ** 2)


def branin(x):
    """Branin (2-D). Min 0.397887 at (-pi, 12.275), (pi, 2.275), (9.42478, 2.475)."""
    x1, x2 = _check(x, dim=2)
    a, b, c = 1, 5.1 / (4 * np.pi**2), 5 / np.pi
    r, s, t = 6, 10, 1 / (8 * np.pi)
    return a * (x2 - b * x1**2 + c * x1 - r) ** 2 + s * (1 - t) * np.cos(x1) + s


def colville(x):
    """Colville (4-D). Min 0 at (1, 1, 1, 1)."""
    x1, x2, x3, x4 = _check(x, dim=4)
    return (100 * (x1**2 - x2) ** 2 + (x1 - 1) ** 2 + (x3 - 1) ** 2 + 90 * (x3**2 - x4) ** 2
            + 10.1 * ((x2 - 1) ** 2 + (x4 - 1) ** 2) + 19.8 * (x2 - 1) * (x4 - 1))


def forrester(x):
    """Forrester et al. 2008 (1-D). Min about -6.02074 at x = 0.757249."""
    (x1,) = _check(x, dim=1)
    return (6 * x1 - 2) ** 2 * np.sin(12 * x1 - 4)


def goldstein_price(x):
    """Goldstein-Price (2-D). Min 3 at (0, -1)."""
    x1, x2 = _check(x, dim=2)
    a = 1 + (x1 + x2 + 1) ** 2 * (19 - 14 * x1 + 3 * x1**2 - 14 * x2 + 6 * x1 * x2 + 3 * x2**2)
    b = 30 + (2 * x1 - 3 * x2) ** 2 * (18 - 32 * x1 + 12 * x1**2 + 48 * x2 - 36 * x1 * x2 + 27 * x2**2)
    return a * b


HARTMANN_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])
HARTMANN3_A = np.array([[3, 10, 30], [0.1, 10, 35], [3, 10, 30], [0.1, 10, 35]])
HARTMANN3_P = 1e-4 * np.array([[3689, 1170, 2673], [4699, 4387, 7470],
                               [1091, 8732, 5547], [381, 5743, 8828]])
HARTMANN6_A = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14],
                        [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]])
HARTMANN6_P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886],
                               [2329, 4135, 8307, 3736, 1004, 9991],
                               [2348, 1451, 3522, 2883, 3047, 6650],
                               [4047, 8828, 8732, 5743, 1091, 381]])


def _hartmann_sum(x, A, P):
    return np.sum(HARTMANN_ALPHA * np.exp(-np.sum(A * (x - P) ** 2, axis=1)))


def hartmann3(x):
    """Hartmann 3-D. Min -3.86278 at (0.114614, 0.555649, 0.852547)."""
    return -_hartmann_sum(_check(x, dim=3), HARTMANN3_A, HARTMANN3_P)


def hartmann4(x):
    """Hartmann 4-D (SFU's rescaled form). Min about -3.134494."""
    x = _check(x, dim=4)
    return (1.1 - _hartmann_sum(x, HARTMANN6_A[:, :4], HARTMANN6_P[:, :4])) / 0.839


def hartmann6(x):
    """Hartmann 6-D. Min -3.32237 at (0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573)."""
    return -_hartmann_sum(_check(x, dim=6), HARTMANN6_A, HARTMANN6_P)


PERMDB_BETA = 0.5  # SFU's recommended value


def permdb(x, beta=PERMDB_BETA):
    """Perm d, beta (any d). Min 0 at x_i = i."""
    x = _check(x)
    d = len(x)
    j = np.arange(1, d + 1)
    return sum(np.sum((j**i + beta) * ((x / j) ** i - 1)) ** 2 for i in range(1, d + 1))


def powell(x):
    """Powell (d a multiple of 4). Min 0 at the origin."""
    x = _check(x, min_dim=4, multiple_of=4)
    a, b, c, e = x[0::4], x[1::4], x[2::4], x[3::4]
    return np.sum((a + 10 * b) ** 2 + 5 * (c - e) ** 2 + (b - 2 * c) ** 4 + 10 * (a - e) ** 4)


SHEKEL_BETA = 0.1 * np.array([1, 2, 2, 4, 4, 6, 3, 7, 5, 5])
SHEKEL_C = np.array([[4, 1, 8, 6, 3, 2, 5, 8, 6, 7],
                     [4, 1, 8, 6, 7, 9, 3, 1, 2, 3.6],
                     [4, 1, 8, 6, 3, 2, 5, 8, 6, 7],
                     [4, 1, 8, 6, 7, 9, 3, 1, 2, 3.6]])


def shekel(x):
    """Shekel (4-D, m = 10). Min -10.5364 at (4, 4, 4, 4)."""
    x = _check(x, dim=4)
    return -np.sum(1 / (np.sum((x[:, None] - SHEKEL_C) ** 2, axis=0) + SHEKEL_BETA))


def styblinski_tang(x):
    """Styblinski-Tang (any d). Min -39.16599 * d at x_i = -2.903534."""
    x = _check(x)
    return 0.5 * np.sum(x**4 - 16 * x**2 + 5 * x)


# =====================================================================
# Registry of all 47 functions
#
#   category : SFU category
#   func     : the function
#   bounds   : (low, high) for every coordinate, OR per-coordinate lists,
#              OR a function of d (for bounds that grow with d)
#   dim      : fixed dimension, or None if the function works for any d
#   f_opt    : known global minimum value (number, function of d, or None if unknown)
#   x_opt    : one global minimiser (list, function of d, or None if unknown)
#   source   : where f_opt comes from ("SFU", or "computed" = found by us
#              numerically with a dense grid + local search, because SFU does not list it)
#   exp_dims : dimensions to use in experiments (None = default 10, 30, 50)
# =====================================================================

MICHALEWICZ_OPT = {2: -1.8013034, 5: -4.687658, 10: -9.66015}

BENCHMARKS = {
    # ---- Many Local Minima (16) ----
    "ackley": dict(category="Many Local Minima", func=ackley, bounds=(-32.768, 32.768),
                   dim=None, f_opt=0.0, x_opt=lambda d: [0.0] * d, source="SFU"),
    "bukin6": dict(category="Many Local Minima", func=bukin6, bounds=([-15, -3], [-5, 3]),
                   dim=2, f_opt=0.0, x_opt=[-10.0, 1.0], source="SFU"),
    "cross_in_tray": dict(category="Many Local Minima", func=cross_in_tray, bounds=(-10, 10),
                          dim=2, f_opt=-2.06261, x_opt=[1.3491, 1.3491], source="SFU"),
    "drop_wave": dict(category="Many Local Minima", func=drop_wave, bounds=(-5.12, 5.12),
                      dim=2, f_opt=-1.0, x_opt=[0.0, 0.0], source="SFU"),
    "eggholder": dict(category="Many Local Minima", func=eggholder, bounds=(-512, 512),
                      dim=2, f_opt=-959.6407, x_opt=[512.0, 404.2319], source="SFU"),
    "gramacy_lee": dict(category="Many Local Minima", func=gramacy_lee, bounds=(0.5, 2.5),
                        dim=1, f_opt=-0.869011135, x_opt=[0.54856344], source="computed"),
    "griewank": dict(category="Many Local Minima", func=griewank, bounds=(-600, 600),
                     dim=None, f_opt=0.0, x_opt=lambda d: [0.0] * d, source="SFU"),
    "holder_table": dict(category="Many Local Minima", func=holder_table, bounds=(-10, 10),
                         dim=2, f_opt=-19.2085, x_opt=[8.05502, 9.66459], source="SFU"),
    "langermann": dict(category="Many Local Minima", func=langermann, bounds=(0, 10),
                       dim=2, f_opt=-4.155809292, x_opt=[2.79340221, 1.5972325], source="computed"),
    "levy": dict(category="Many Local Minima", func=levy, bounds=(-10, 10),
                 dim=None, f_opt=0.0, x_opt=lambda d: [1.0] * d, source="SFU"),
    "levy13": dict(category="Many Local Minima", func=levy13, bounds=(-10, 10),
                   dim=2, f_opt=0.0, x_opt=[1.0, 1.0], source="SFU"),
    "rastrigin": dict(category="Many Local Minima", func=rastrigin, bounds=(-5.12, 5.12),
                      dim=None, f_opt=0.0, x_opt=lambda d: [0.0] * d, source="SFU"),
    "schaffer2": dict(category="Many Local Minima", func=schaffer2, bounds=(-100, 100),
                      dim=2, f_opt=0.0, x_opt=[0.0, 0.0], source="SFU"),
    "schaffer4": dict(category="Many Local Minima", func=schaffer4, bounds=(-100, 100),
                      dim=2, f_opt=0.292578632, x_opt=[0.0, 1.25313183], source="computed"),
    "schwefel": dict(category="Many Local Minima", func=schwefel, bounds=(-500, 500),
                     dim=None, f_opt=0.0, x_opt=lambda d: [420.968746] * d, source="SFU"),
    "shubert": dict(category="Many Local Minima", func=shubert, bounds=(-10, 10),
                    dim=2, f_opt=-186.7309, x_opt=[-7.0835, 4.8580], source="SFU"),

    # ---- Bowl-Shaped (7) ----
    "bohachevsky": dict(category="Bowl-Shaped", func=bohachevsky, bounds=(-100, 100),
                        dim=2, f_opt=0.0, x_opt=[0.0, 0.0], source="SFU"),
    "perm0db": dict(category="Bowl-Shaped", func=perm0db, bounds=lambda d: (-d, d),
                    dim=None, f_opt=0.0, x_opt=lambda d: [1.0 / i for i in range(1, d + 1)],
                    source="SFU"),
    "rotated_hyper_ellipsoid": dict(category="Bowl-Shaped", func=rotated_hyper_ellipsoid,
                                    bounds=(-65.536, 65.536), dim=None, f_opt=0.0,
                                    x_opt=lambda d: [0.0] * d, source="SFU"),
    "sphere": dict(category="Bowl-Shaped", func=sphere, bounds=(-5.12, 5.12),
                   dim=None, f_opt=0.0, x_opt=lambda d: [0.0] * d, source="SFU"),
    "sum_diff_powers": dict(category="Bowl-Shaped", func=sum_diff_powers, bounds=(-1, 1),
                            dim=None, f_opt=0.0, x_opt=lambda d: [0.0] * d, source="SFU"),
    "sum_squares": dict(category="Bowl-Shaped", func=sum_squares, bounds=(-10, 10),
                        dim=None, f_opt=0.0, x_opt=lambda d: [0.0] * d, source="SFU"),
    "trid": dict(category="Bowl-Shaped", func=trid, bounds=lambda d: (-d**2, d**2),
                 dim=None, f_opt=lambda d: -d * (d + 4) * (d - 1) / 6,
                 x_opt=lambda d: [i * (d + 1 - i) for i in range(1, d + 1)], source="SFU"),

    # ---- Plate-Shaped (5) ----
    "booth": dict(category="Plate-Shaped", func=booth, bounds=(-10, 10),
                  dim=2, f_opt=0.0, x_opt=[1.0, 3.0], source="SFU"),
    "matyas": dict(category="Plate-Shaped", func=matyas, bounds=(-10, 10),
                   dim=2, f_opt=0.0, x_opt=[0.0, 0.0], source="SFU"),
    "mccormick": dict(category="Plate-Shaped", func=mccormick, bounds=([-1.5, -3], [4, 4]),
                      dim=2, f_opt=-1.9133, x_opt=[-0.54719, -1.54719], source="SFU"),
    "power_sum": dict(category="Plate-Shaped", func=power_sum, bounds=(0, 4),
                      dim=4, f_opt=0.0, x_opt=[1.0, 2.0, 2.0, 3.0], source="SFU"),
    "zakharov": dict(category="Plate-Shaped", func=zakharov, bounds=(-5, 10),
                     dim=None, f_opt=0.0, x_opt=lambda d: [0.0] * d, source="SFU"),

    # ---- Valley-Shaped (4) ----
    "three_hump_camel": dict(category="Valley-Shaped", func=three_hump_camel, bounds=(-5, 5),
                             dim=2, f_opt=0.0, x_opt=[0.0, 0.0], source="SFU"),
    "six_hump_camel": dict(category="Valley-Shaped", func=six_hump_camel,
                           bounds=([-3, -2], [3, 2]), dim=2, f_opt=-1.0316,
                           x_opt=[0.0898, -0.7126], source="SFU"),
    "dixon_price": dict(category="Valley-Shaped", func=dixon_price, bounds=(-10, 10),
                        dim=None, f_opt=0.0,
                        x_opt=lambda d: [2.0 ** (-(2**i - 2) / 2**i) for i in range(1, d + 1)],
                        source="SFU"),
    "rosenbrock": dict(category="Valley-Shaped", func=rosenbrock, bounds=(-5, 10),
                       dim=None, f_opt=0.0, x_opt=lambda d: [1.0] * d, source="SFU"),

    # ---- Steep Ridges / Drops (3) ----
    "dejong5": dict(category="Steep Ridges/Drops", func=dejong5, bounds=(-65.536, 65.536),
                    dim=2, f_opt=0.998003838, x_opt=[-31.97833569, -31.9783351], source="computed"),
    "easom": dict(category="Steep Ridges/Drops", func=easom, bounds=(-100, 100),
                  dim=2, f_opt=-1.0, x_opt=[np.pi, np.pi], source="SFU"),
    "michalewicz": dict(category="Steep Ridges/Drops", func=michalewicz, bounds=(0, np.pi),
                        dim=None, f_opt=lambda d: MICHALEWICZ_OPT.get(d),
                        x_opt=lambda d: [2.202906, 1.570796] if d == 2 else None, source="SFU"),

    # ---- Other (12) ----
    "beale": dict(category="Other", func=beale, bounds=(-4.5, 4.5),
                  dim=2, f_opt=0.0, x_opt=[3.0, 0.5], source="SFU"),
    "branin": dict(category="Other", func=branin, bounds=([-5, 0], [10, 15]),
                   dim=2, f_opt=0.397887, x_opt=[np.pi, 2.275], source="SFU"),
    "colville": dict(category="Other", func=colville, bounds=(-10, 10),
                     dim=4, f_opt=0.0, x_opt=[1.0, 1.0, 1.0, 1.0], source="SFU"),
    "forrester": dict(category="Other", func=forrester, bounds=(0, 1),
                      dim=1, f_opt=-6.020740056, x_opt=[0.75724876], source="computed"),
    "goldstein_price": dict(category="Other", func=goldstein_price, bounds=(-2, 2),
                            dim=2, f_opt=3.0, x_opt=[0.0, -1.0], source="SFU"),
    "hartmann3": dict(category="Other", func=hartmann3, bounds=(0, 1),
                      dim=3, f_opt=-3.86278, x_opt=[0.114614, 0.555649, 0.852547], source="SFU"),
    "hartmann4": dict(category="Other", func=hartmann4, bounds=(0, 1),
                      dim=4, f_opt=-3.134494141,
                      x_opt=[0.18739527, 0.19415153, 0.55791778, 0.26477963], source="computed"),
    "hartmann6": dict(category="Other", func=hartmann6, bounds=(0, 1),
                      dim=6, f_opt=-3.32237,
                      x_opt=[0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573],
                      source="SFU"),
    "permdb": dict(category="Other", func=permdb, bounds=lambda d: (-d, d),
                   dim=None, f_opt=0.0, x_opt=lambda d: [float(i) for i in range(1, d + 1)],
                   source="SFU"),
    "powell": dict(category="Other", func=powell, bounds=(-4, 5),
                   dim=None, f_opt=0.0, x_opt=lambda d: [0.0] * d, source="SFU",
                   exp_dims=[12, 32, 52]),  # Powell needs d to be a multiple of 4
    "shekel": dict(category="Other", func=shekel, bounds=(0, 10),
                   dim=4, f_opt=-10.5364, x_opt=[4.0, 4.0, 4.0, 4.0], source="SFU"),
    "styblinski_tang": dict(category="Other", func=styblinski_tang, bounds=(-5, 5),
                            dim=None, f_opt=lambda d: -39.16616570377142 * d,
                            x_opt=lambda d: [-2.903534] * d, source="SFU"),
}

CATEGORIES = ["Many Local Minima", "Bowl-Shaped", "Plate-Shaped",
              "Valley-Shaped", "Steep Ridges/Drops", "Other"]


# ---------------- helpers for using the registry ----------------

def _at_d(value, d):
    return value(d) if callable(value) else value


def get_bounds(name, d):
    """Return (low, high) as arrays of length d."""
    low, high = _at_d(BENCHMARKS[name]["bounds"], d)
    return (np.broadcast_to(np.asarray(low, float), (d,)).copy(),
            np.broadcast_to(np.asarray(high, float), (d,)).copy())


def get_f_opt(name, d):
    """Known global minimum value at dimension d, or None if unknown."""
    return _at_d(BENCHMARKS[name]["f_opt"], d)


def get_x_opt(name, d):
    """One known global minimiser at dimension d, or None if unknown."""
    x = _at_d(BENCHMARKS[name]["x_opt"], d)
    return None if x is None else np.asarray(x, float)


def experiment_dims(name, default=(10, 30, 50)):
    """Dimensions to run in experiments: the fixed one, or the scalable defaults."""
    b = BENCHMARKS[name]
    if b["dim"] is not None:
        return [b["dim"]]
    return list(b.get("exp_dims") or default)
