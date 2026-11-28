import numpy as np
import math

def create_DCT_matrix():
    # Υπολογιζει τον πινακα Α
    A = np.zeros((4, 4), dtype=np.float64)

    for k in range(4):
        if k == 0:
            alpha = 1 / 2
        else:
            alpha = 1 / math.sqrt(2)

        for n in range(4):
            A[k, n] = alpha * math.cos(
                ((2 * n + 1) * k * math.pi) / 8
            )

    return A