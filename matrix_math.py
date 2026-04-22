import copy

def get_completed_rows(matrix):
    """Returns a list of fully completed rows (no None values)."""
    return [list(row) for row in matrix if None not in row]

def get_safe_matrix(matrix):
    safe_mat = []
    for row in matrix:
        safe_mat.append([0 if val is None else val for val in row])
    return safe_mat

def get_rank(matrix_rows):
    if not matrix_rows:
        return 0
    m = [list(row) for row in matrix_rows]
    rows = len(m)
    cols = len(m[0])
    rank = 0
    for c in range(cols):
        pivot_row = -1
        for r in range(rank, rows):
            if abs(m[r][c]) > 1e-9:
                pivot_row = r
                break
        if pivot_row != -1:
            m[rank], m[pivot_row] = m[pivot_row], m[rank]
            pivot_val = m[rank][c]
            for j in range(c, cols):
                m[rank][j] /= pivot_val
            for r in range(rows):
                if r != rank:
                    factor = m[r][c]
                    for j in range(c, cols):
                        m[r][j] -= factor * m[rank][j]
            rank += 1
            if rank == rows:
                break
    return rank

def safe_rank(matrix):
    return get_rank(get_safe_matrix(matrix))

def check_rank_deficiency(matrix):
    completed_rows = get_completed_rows(matrix)
    if not completed_rows:
        return False
    expected_rank = len(completed_rows)
    actual_rank = get_rank(completed_rows)
    return actual_rank < expected_rank

def count_zero_rows(matrix):
    safe_mat = get_safe_matrix(matrix)
    count = 0
    for row in safe_mat:
        if all(abs(val) < 1e-9 for val in row):
            count += 1
    return count

def determinant(matrix):
    n = len(matrix)
    if n == 1:
        return matrix[0][0]
    if n == 2:
        return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    det = 0
    for c in range(n):
        sub_matrix = [row[:c] + row[c+1:] for row in matrix[1:]]
        sign = (-1) ** c
        det += sign * matrix[0][c] * determinant(sub_matrix)
    return det

def safe_determinant(matrix):
    return determinant(get_safe_matrix(matrix))

def is_singular(matrix):
    d = safe_determinant(matrix)
    return abs(d) < 1e-6
