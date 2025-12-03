# Math4AI: Linear Algebra - Programming Assignment 4
# Starter Code Template

import numpy as np
from scipy.linalg import null_space  # For verification


# --- Helper Functions for Pretty Printing ---
def print_matrix(name, m):
    """Prints a matrix with its name."""
    if m is None:
        print(f"{name}:\nNone")
    else:
        np.set_printoptions(precision=4, suppress=True)
        print(f"{name}:\n{m}")
    print("-" * 40)


def print_vectors(name, vecs):
    """Prints a list of vectors."""
    print(f"{name}:")
    if not vecs:
        print("[]")
    else:
        for i, v in enumerate(vecs):
            # Reshape to ensure it's a column vector for printing
            print(f"  Vector {i + 1}:\n{v.reshape(-1, 1)}")
    print("-" * 40)


# --- Problem Setup ---
# The matrix A and vector b for this assignment
A = np.array([
    [1., 2., 3., 5.],
    [2., 4., 8., 12.],
    [3., 6., 7., 13.]
])

b = np.array([4., 10., 10.])

print_matrix("Original Matrix A", A)
print_matrix("Original Vector b", b.reshape(-1, 1))


# ====================================================================
# This assignment relies heavily on converting a matrix to its
# Reduced Row Echelon Form (RREF). It's highly recommended to
# create a robust helper function for this first.
# ====================================================================


def to_rref(M):
    """
    Converts a matrix M to its Reduced Row Echelon Form (RREF).

    Args:
        M (np.ndarray): The input matrix.

    Returns:
        np.ndarray: The RREF of M.
    """
    M = M.tolist()
    rows, cols = len(M), len(M[0])
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        pivot = max(range(r, rows), key=lambda i: abs(M[i][c]))
        if M[pivot][c] == 0:
            continue
        M[r], M[pivot] = M[pivot], M[r]
        pivot_val = M[r][c]
        M[r] = [val / pivot_val for val in M[r]]
        for i in range(rows):
            if i != r:
                factor = M[i][c]
                M[i] = [M[i][j] - factor * M[r][j] for j in range(cols)]
        r += 1
    return np.array(M)



    # Suggested Steps:
    # 1. Make a copy of the matrix to avoid modifying the original.
    # 2. Initialize pivot row and pivot column indices.
    # 3. Loop through the matrix to perform forward elimination:
    #    a. If the current pivot element is zero, swap with a row below it
    #       that has a non-zero element in the same column.
    #    b. Normalize the pivot row so the pivot element is 1.
    #    c. Eliminate other non-zero entries in the pivot column by
    #       subtracting multiples of the pivot row.
    # 4. After the forward pass, perform backward elimination to create
    #    zeros above the pivots.

    # Placeholder: Return the original matrix until implemented
    print("RREF function is not implemented. Returning original matrix.")
    return M.copy()


# ====================================================================
# Part 4.1: Finding the Nullspace Basis
# ====================================================================

def find_nullspace_basis(A):
    """
    Finds the basis for the nullspace of matrix A.

    Args:
        A (np.ndarray): The input matrix.

    Returns:
        list: A list of numpy arrays, where each array is a basis vector for the nullspace.
    """
    m, n = A.shape

    # 1. Compute the RREF of A
    rref_A = to_rref(A)
    print_matrix("RREF of A", rref_A)

    basis_vectors = []

    # --- YOUR CODE HERE ---
    # Use the RREF of A to find the basis for the nullspace.
    pivot_cols = []
    for i in range(m):
        for j in range(n):
            if rref_A[i][j] == 1:
                pivot_cols.append(j)
                break

    free_cols = [j for j in range(n) if j not in pivot_cols]

    for free_col in free_cols:
        vec = [0.0] * n
        vec[free_col] = 1.0

        for i in range(m):
            pivot_col = None
            for j in range(n):
                if rref_A[i][j] == 1:
                    pivot_col = j
                    break
            if pivot_col is not None:
                vec[pivot_col] = -rref_A[i][free_col]

        basis_vectors.append(np.array(vec))

    # Suggested Steps:
    # 1. Identify the pivot columns and free columns. A pivot column contains
    #    the first non-zero entry (a '1') of a row. Other columns are free.
    # 2. For each free column, create a "special solution":
    #    a. Create a vector of zeros of size n (number of columns in A).
    #    b. Set the component corresponding to the current free variable to 1.
    #    c. Set components for other free variables to 0.
    #    d. Solve for the pivot variables using the equations from the RREF.
    #       The value of a pivot variable will be the negative of the entry
    #       in the RREF in that pivot row and the current free column.
    # 3. Append each "special solution" vector to the basis_vectors list.

    # Placeholder


    return basis_vectors


# --- Calling the function for Part 4.1 ---
print("--- Part 4.1: Finding the Nullspace Basis ---")
nullspace_basis = find_nullspace_basis(A.copy())
print_vectors("Nullspace Basis (from scratch)", nullspace_basis)

# ====================================================================
# Part 4.2: Verification of the Nullspace
# ====================================================================
print("--- Part 4.2: Verification of the Nullspace ---")

if not nullspace_basis:
    print("Nullspace basis is empty or not implemented.")
else:
    for i, v in enumerate(nullspace_basis):
        # For each basis vector v, A @ v should be the zero vector
        result = A @ v
        print(f"Verifying basis vector {i + 1}: A @ v_{i + 1}")
        print_matrix(f"Result (should be zero vector)", result.reshape(-1, 1))
        # Check if it's close to zero to handle floating point errors
        print(f"Is close to zero? {np.allclose(result, 0)}\n")

# --- Verification using SciPy ---
print("--- Verifying with SciPy ---")
# scipy.linalg.null_space returns an orthonormal basis for the null space
# The basis might look different but spans the same space.
scipy_ns = null_space(A)
print_matrix("Nullspace basis from SciPy (orthonormal)", scipy_ns)


# ====================================================================
# Part 4.3: Finding a Particular Solution
# ====================================================================

def find_particular_solution(A, b):
    """
    Finds one particular solution to the system Ax = b.

    Args:
        A (np.ndarray): The coefficient matrix.
        b (np.ndarray): The target vector.

    Returns:
        np.ndarray: The particular solution vector x_p, or None if no solution exists.
    """
    m, n = A.shape

    # 1. Create the augmented matrix [A | b]
    augmented_matrix = np.hstack((A, b.reshape(-1, 1)))
    print_matrix("Augmented Matrix [A|b]", augmented_matrix)

    # 2. Compute the RREF of the augmented matrix
    rref_augmented = to_rref(augmented_matrix)
    print_matrix("RREF of Augmented Matrix", rref_augmented)

    particular_solution = None

    # --- YOUR CODE HERE ---
    # 1. Check for inconsistency
    for row in rref_augmented:
        if np.all(np.isclose(row[:-1], 0)) and not np.isclose(row[-1], 0):
            return None

    # 2. Identify pivot and free columns
    pivot_cols = []
    for i, row in enumerate(rref_augmented):
        for j in range(n):
            if np.isclose(row[j], 1):
                pivot_cols.append(j)
                break
    free_cols = [j for j in range(n) if j not in pivot_cols]

    # 3. Set free variables to 0
    x_p = np.zeros(n)
    for i, row in enumerate(rref_augmented):
        pivot_col = pivot_cols[i] if i < len(pivot_cols) else None
        if pivot_col is not None:
            x_p[pivot_col] = row[-1]

    return x_p


# --- Calling the function for Part 4.3 ---
print("--- Part 4.3: Finding a Particular Solution ---")
x_p = find_particular_solution(A.copy(), b.copy())
print_matrix("Particular Solution x_p (from scratch)", x_p.reshape(-1, 1) if x_p is not None else None)

# ====================================================================
# Part 4.4: Constructing and Verifying the Complete Solution
# ====================================================================
print("--- Part 4.4: Constructing and Verifying the Complete Solution ---")

if x_p is None or not nullspace_basis:
    print("Cannot construct complete solution: particular solution or nullspace is missing.")
else:
    # 1. Get the components
    print("Particular solution x_p and nullspace basis are available.")

    # 2. Create a vector x_n from the nullspace
    # Example: x_n = 2*s1 - 3*s2
    # Let's use scalars c1=2, c2=-3 if there are at least two basis vectors
    scalars = [2, -3, 1, -1.5]  # Add more if needed
    x_n = np.zeros(A.shape[1])

    print("\nConstructing x_n from nullspace basis:")
    for i, v in enumerate(nullspace_basis):
        if i < len(scalars):
            print(f"Adding {scalars[i]} * v_{i + 1}")
            x_n += scalars[i] * v

    print_matrix("Constructed Nullspace Vector x_n", x_n.reshape(-1, 1))

    # 3. Construct the complete solution x_new = x_p + x_n
    x_new = x_p + x_n
    print_matrix("Complete Solution x_new = x_p + x_n", x_new.reshape(-1, 1))

    # 4. The ultimate test: A @ x_new should equal b
    print("--- The Ultimate Test ---")
    final_result = A @ x_new
    print_matrix("A @ x_new", final_result.reshape(-1, 1))
    print_matrix("Original b (for comparison)", b.reshape(-1, 1))

    is_correct = np.allclose(final_result, b)
    print(f"Verification Check (A @ x_new == b): {is_correct}")