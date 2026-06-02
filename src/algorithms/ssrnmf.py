import numpy as np
import cupy as cp
from cupyx.scipy import cusparse


def init_ssrnmf(X, P):
    pass



# X - hcube LxN - N number of pixels (W*H), L - Bands 
# P - number of endmembers
def SSRNMF(X: np.ndarray, P: int):
    # 1 
    W, H = init_ssrnmf(X, P)
    # W - L x P
    # H - P x N

    # 2. Standard NMF 
    W_lp = W * (X @ H.T) / (W @ H @ H.T)
    H_lp = H * (W.T @ X) / (W.T @ W @ H)

    W = W_lp
    H = H_lp

    # 3. Residues
    rn = np.linalg.norm(X - W @ H, axis=0) # n pixel
    rl = np.linalg.norm(X - W @ H, axis=1) # l band

    # 4. Median
    ca = np.median(rn)
    cb = np.median(rl)

    # 5. Index of pixel 
    idx_pixel_1 = rn <= ca
    idx_pixel_2 = rn > ca

    # 6. Index of band 
    idx_band_1 = rl <= cb
    idx_band_2 = rl > cb

    # 7. Create Xr
    X11 = X[np.ix_(idx_band_1, idx_pixel_1)]
    X12 = X[np.ix_(idx_band_1, idx_pixel_2)]
    X21 = X[np.ix_(idx_band_2, idx_pixel_1)]
    X22 = X[np.ix_(idx_band_2, idx_pixel_2)]

    # Xr = np.block([
    #     [X11, X12], 
    #     [X21, X22]
    #     ])
    # 8
    W1, _, _, _ = NFINDR(X11.T, P, None, 1000, False)
    W1 = W1.T
    W2, _, _, _ = NFINDR(X21.T, P, None, 1000, False)
    W2 = W2.T

    H1 = FCLS(X11.T, W1.T).T
    H2 = FCLS(X12.T, W1.T).T


    # CPU -> GPU
    X = cp.asarray(X)

    X11 = cp.asarray(X11)
    X12 = cp.asarray(X12)
    X21 = cp.asarray(X21)
    X22 = cp.asarray(X22)

    W = cp.asarray(W)
    H = cp.asarray(H)

    W1 = cp.asarray(W1)
    W2 = cp.asarray(W2)
    H1 = cp.asarray(H1)
    H2 = cp.asarray(H2)

    idx_pixel_1 = cp.asarray(idx_pixel_1)
    idx_pixel_2 = cp.asarray(idx_pixel_2)

    idx_band_1 = cp.asarray(idx_band_1)
    idx_band_2 = cp.asarray(idx_band_2)

    max_iter = 8000
    tol = 1e-6
    prev = None
    eps = 1e-12

    i = 0
    relative_diff = -1
    while i < max_iter:
        i += 1

        # 10.
        x_da = cp.vstack((X12, X22))
        wh_da = cp.vstack((W1@H2, W2@H2))
        n = cp.linalg.norm(x_da - wh_da, axis=0) + eps
        Da = cusparse.diags(1 / n)

        # 11.
        x_db = cp.hstack((X21, X22))
        wh_db = cp.hstack((W2@H1, W2@H2))
        n = cp.linalg.norm(x_db - wh_db, axis=1) + eps
        Db = cusparse.diags(1 / n)

        # 12
        num_W1 = 2 * X11 @ H1.T + X12 @ H2.T + ca * X12 @ Da @ H2.T
        denom_W1 = 2 * W1 @ H1 @ H1.T + W1 @ H2 @ H2.T + ca * W1 @ H2 @ Da @ H2.T + eps
        W1 = W1 * (num_W1 / denom_W1)

        # 13
        vstack_H = cp.vstack((H1.T, H2.T))
        hstack_H = cp.hstack((H1, H2))

        num_W2 = X21 @ H1.T + ca * X22 * Da @ H2.T + cb * Db @ x_db @ vstack_H
        denom_W2 = W2 @ H1 @ H1.T + ca * W2 @ H2 * Da @ H2.T + cb * Db @ W2 @ hstack_H @ vstack_H + eps
        W2 = W2 * (num_W2 / denom_W2)

        # 14
        num_H1 = 2 * W1.T @ X11 + W2.T @ X21 + cb * W2.T @ Db @ X21
        denom_H1 = 2 * W1.T @ W1 @ H1 + W2.T @ W2 @ H1 + cb * W2.T @ Db @ W2 @ H1 + eps
        H1 = H1 * (num_H1 / denom_H1)

        # 15
        hstack_W = cp.hstack((W1.T, W2.T))
        vstack_W = cp.vstack((W1, W2))

        num_H2 = ca * hstack_W @ x_da * Da + W1.T @ X12 + cb * W2.T @ Db @ X22
        denom_H2 = ca * hstack_W @ vstack_W @ H2 * Da + W1.T @ W1 @ H2 + cb * W2.T @ Db @ W2 @ H2 + eps
        H2 = H2 * (num_H2 / denom_H2)

        # Convergence condition
        if (i % 500 == 499) or (i % 500 == 0):
            W[idx_band_1, :] = W1
            W[idx_band_2, :] = W2

            H[:, idx_pixel_1] = H1
            H[:, idx_pixel_2] = H2

            err = cp.linalg.norm(X - W @ H, 'fro')

            if prev is None:
                prev = err
            else:
                relative_diff = abs(prev - err) / prev
                prev = None 
                if relative_diff < tol:
                    print(f"{i}: difference {relative_diff} < tol; err:{err}")
                    break
    else:
        print(f"{i}: reached iter_max, relative_diff: {relative_diff}, err:{err}") # type: ignore

    W = cp.asnumpy(W)
    H = cp.asnumpy(H)
    return W, H

