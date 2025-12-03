# ============================================
# Math4AI - Programming Assignment 2
# Systems of Linear Equations & Model Fitting
# ============================================

# --- Imports ---
import numpy as np

# --- Example System ---
A = [
    [2, 1, 3],
    [4, 4, 7],
    [2, 5, 9]
]

b = [1, 1, 3]


# =====================================================
# PART 2.1: Gaussian Elimination from Scratch
# =====================================================

def gaussian_elimination(A, b):
    """
    Solve Ax = b using Gaussian elimination with partial pivoting.
    Returns:
        - list: solution vector x if unique solution exists
        - str: 'No solution' if inconsistent
        - str: 'Infinite solutions' if system has free variables
    """
    # TODO: Convert A and b into augmented matrix form
    n = len(A)

    # 1️⃣ Augmented matrix [A|b]
    aug = []
    for i in range(n):
        row = []
        for j in range(len(A[i])):
            row.append(A[i][j])
        row.append(b[i])
        aug.append(row)

    # TODO: Implement forward elimination (with pivoting)
    for i in range(n):
        # Pivot sıfır olsa, aşağıdakı sətirlərlə dəyiş
        if aug[i][i] == 0:
            for j in range(i + 1, n):
                if aug[j][i] != 0:
                    temp = aug[i]
                    aug[i] = aug[j]
                    aug[j] = temp
                    break
        if aug[i][i] == 0:
            continue
        # TODO: Detect and handle division by zero via row swaps
        for j in range(i + 1, n):
            ratio = aug[j][i] / aug[i][i]
            for k in range(i, n + 1):
                aug[j][k] = aug[j][k] - ratio * aug[i][k]

    # TODO: Detect 'No solution' and 'Infinite solutions' cases
    for i in range(n):
        zero_count = 0
        for j in range(n):
            if aug[i][j] == 0:
                zero_count += 1
        if zero_count == n and aug[i][n] != 0:
            return "No solution"
        if zero_count == n and aug[i][n] == 0:
            return "Infinite solutions"
    # TODO: Implement back substitution for unique solution case
    x = [0] * n
    for i in range(n - 1, -1, -1):
        s = 0
        for j in range(i + 1, n):
            s += aug[i][j] * x[j]
        if aug[i][i] == 0:
            return "Infinite solutions"
        x[i] = (aug[i][n] - s) / aug[i][i]

    return x


# --- Solve using your function ---
solution_scratch = gaussian_elimination(A, b)
print("Solution (from scratch):", solution_scratch)

# =====================================================
# PART 2.2: NumPy Verification
# =====================================================

# Convert to NumPy arrays
np_A = np.array(A, dtype=float)
np_b = np.array(b, dtype=float)

try:
    np_solution = np.linalg.solve(np_A, np_b)
    print("Solution (NumPy):", np_solution)
except np.linalg.LinAlgError as e:
    print("NumPy could not solve the system:", e)

# =====================================================
# Verification
# =====================================================
# TODO: Compare scratch implementation result with NumPy result if unique
if isinstance(solution_scratch, list) or isinstance(solution_scratch, np.ndarray):
    # TODO: Check closeness between the two solutions
    if not isinstance(solution_scratch, str):
        if np.allclose(solution_scratch, np_solution, atol=1e-6):
            print("✅ Verification successful: Both solutions match closely.")
        else:
            print("⚠️ Verification mismatch between scratch and NumPy solutions.")
