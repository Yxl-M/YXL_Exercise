def prop_to_numpy(pm, n: int | None = None) -> np.ndarray:
    """尽量稳健地把 graph-tool property map / 标量转成 numpy 数组。"""
    if hasattr(pm, "a"):
        arr = np.asarray(pm.a)
    elif hasattr(pm, "fa"):
        arr = np.asarray(pm.fa)
    else:
        try:
            arr = np.asarray(list(pm))
        except TypeError:
            arr = np.asarray(pm)

    # graph-tool 2.98 里，当 theta 退化成单一类别时，
    # get_theta() 有时会返回标量/0维数组；这里广播成长度 n 的常数向量
    if arr.ndim == 0:
        if n is None:
            return arr.reshape(1)
        return np.full(n, float(arr), dtype=np.float64)

    if n is not None and arr.shape[0] != n:
        if arr.size == 1:
            return np.full(n, float(arr.reshape(-1)[0]), dtype=np.float64)
        raise ValueError(f"property map 长度不符: got {arr.shape[0]}, expect {n}")

    return arr


def state_to_sparse_W_and_theta(state, n: int) -> tuple[sparse.csr_matrix, np.ndarray]:
    """从拟合好的 state 导出 W 与 theta。"""
    g = state.get_graph()
    w = state.get_x()
    theta_pm = state.get_theta()
    theta = np.asarray(prop_to_numpy(theta_pm, n=n), dtype=np.float64).reshape(n)

    rows = []
    cols = []
    vals = []
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        x = float(w[e])
        rows.extend((u, v))
        cols.extend((v, u))
        vals.extend((x, x))

    W = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    return W, theta