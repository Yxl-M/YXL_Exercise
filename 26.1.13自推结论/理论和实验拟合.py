import numpy as np
import networkx as nx
import matplotlib

# macOS 如果默认后端有问题（比如不弹窗/报错），就用 TkAgg
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


# ============================================================
# 1) 生成 WS 小世界网络，并返回权重矩阵 W
# ============================================================
def build_ws_weight_matrix(N=128, k=6, beta_ws=0.1, seed=7):
    """
    生成 Watts–Strogatz (WS) 小世界网络（无向图），边权=1。

    参数
    ----
    N : 节点数
    k : 每个节点初始连接的最近邻数（必须为偶数）
    beta_ws : 重连概率 p
    seed : 随机种子（保证可复现）

    返回
    ----
    W : (N, N) numpy array
        对称的权重矩阵（邻接矩阵），W_ij = 1 表示有边，否则 0
    """
    # 生成无向 WS 图
    G = nx.watts_strogatz_graph(n=N, k=k, p=beta_ws, seed=seed)

    # 转成 numpy 邻接矩阵（0/1），无向图 -> 矩阵对称
    W = nx.to_numpy_array(G, dtype=float)

    # 明确去掉自环（对角线置 0）
    np.fill_diagonal(W, 0.0)
    return W


# ============================================================
# 2) 模型定义：转移矩阵 P(phi) + ODE 右端项
# ============================================================
def transition_matrix(W, phi, kappa):
    """
    根据场 phi 和偏置强度 kappa 构造行随机转移矩阵 P(phi)。

    模型：
        P_ij(phi) = w_ij * exp(kappa * phi_j) / sum_l [ w_il * exp(kappa * phi_l) ]

    重要：这里是 phi_j（目标节点 j 的场） -> “目的地吸引”偏置

    返回
    ----
    P : (N, N) numpy array
        行随机矩阵：对每行 i，sum_j P_ij = 1（若该行度>0）
    """
    # 每个节点的偏置因子 exp(kappa * phi_j)
    ew = np.exp(kappa * phi)          # shape (N,)

    # num_ij = w_ij * exp(kappa * phi_j)
    # ew[None, :] 代表把 ew 作为“列因子”乘到 W 的每一列
    num = W * ew[None, :]             # shape (N, N)

    # denom_i = sum_j num_ij
    denom = num.sum(axis=1)           # shape (N,)

    # 构造 P，并对每行归一化
    P = np.zeros_like(W)
    mask = denom > 0                  # 正常连通图里都应为 True
    P[mask, :] = num[mask, :] / denom[mask, None]
    return P


def rhs(W, p, phi, alpha, beta, gamma, kappa):
    """
    系统的右端项（ODE）：

    (1) 概率分布 p 的演化：
        dp/dt = P(phi)^T p - p
        这里的稳态条件等价于：P(phi)^T p = p

    (2) 场 phi 的演化：
        dphi/dt = alpha * W phi - beta * phi + gamma * p
        - alpha W phi：网络耦合/扩散项
        - beta phi：阻尼项
        - gamma p：由随机游走分布驱动的源项

    返回
    ----
    dp : shape (N,)
    dphi : shape (N,)
    """
    P = transition_matrix(W, phi, kappa)
    dp = P.T @ p - p
    dphi = alpha * (W @ phi) - beta * phi + gamma * p
    return dp, dphi


def rk4_step(W, p, phi, dt, alpha, beta, gamma, kappa):
    """
    用经典四阶 Runge–Kutta (RK4) 做一步积分：
        x_{n+1} = x_n + dt/6*(k1 + 2k2 + 2k3 + k4)

    这里 x = (p, phi) 是拼在一起的系统状态。
    """

    # k1
    k1p, k1f = rhs(W, p, phi, alpha, beta, gamma, kappa)

    # k2：在半步点计算
    k2p, k2f = rhs(W, p + 0.5*dt*k1p, phi + 0.5*dt*k1f, alpha, beta, gamma, kappa)

    # k3
    k3p, k3f = rhs(W, p + 0.5*dt*k2p, phi + 0.5*dt*k2f, alpha, beta, gamma, kappa)

    # k4：在整步点计算
    k4p, k4f = rhs(W, p + dt*k3p, phi + dt*k3f, alpha, beta, gamma, kappa)

    # RK4 合成
    p_new = p + (dt/6.0)*(k1p + 2*k2p + 2*k3p + k4p)
    phi_new = phi + (dt/6.0)*(k1f + 2*k2f + 2*k3f + k4f)

    # -------- 数值卫生处理：保持 p 是概率向量 --------
    # 离散误差可能导致极小负值，截断到 0
    p_new = np.maximum(p_new, 0.0)

    # 重新归一化，保证 sum(p)=1
    s = p_new.sum()
    if s > 0:
        p_new = p_new / s

    return p_new, phi_new


def integrate_to_steady(W, alpha, beta, gamma, kappa,
                        dt=0.01, max_steps=400000,
                        tol=1e-13, check_every=5,
                        min_steps=0,
                        verbose=False):
    """
    从初值积分到稳态。

    稳态条件：dp/dt = 0 且 dphi/dt = 0
    用残差判据：
        res = ||dp/dt||_1 + ||dphi/dt||_2

    参数
    ----
    dt : 步长
    max_steps : 最大步数，防止死循环
    tol : 残差阈值，res < tol 判定收敛
    check_every : 每隔多少步计算一次残差（省计算）
    min_steps : 最少跑多少步后才允许停止（避免早停）
    verbose : 是否打印迭代过程

    返回
    ----
    p, phi : 收敛到的稳态
    steps : 实际迭代步数
    res : 最后一次检查的残差
    """
    N = W.shape[0]

    # 初值：均匀分布 + 零场
    p = np.ones(N) / N
    phi = np.zeros(N)

    res = np.inf

    for step in range(1, max_steps + 1):
        # 积分一步
        p, phi = rk4_step(W, p, phi, dt, alpha, beta, gamma, kappa)

        # 每隔 check_every 步计算一次残差
        if step % check_every == 0:
            dp_rhs, dphi_rhs = rhs(W, p, phi, alpha, beta, gamma, kappa)

            # 混合范数残差：p 用 L1，phi 用 L2（你原来这样定义的）
            res = np.linalg.norm(dp_rhs, 1) + np.linalg.norm(dphi_rhs, 2)

            if verbose:
                print(f"[kappa={kappa:.2e}] step={step}  res={res:.3e}")

            # 满足最少步数 + 残差阈值 -> 停止
            if step >= min_steps and res < tol:
                break

    return p, phi, step, res


# ============================================================
# 3) 弱 kappa 理论：计算 phi0, delta_p, phi1
# ============================================================
def weak_kappa_theory(W, alpha, beta, gamma):
    """
    在 kappa -> 0 的弱偏置展开下，计算理论的一阶近似：

    1) kappa=0 时：
       P0_ij = w_ij / sum_l w_il
       pi 为 P0 的稳态：无向图下 pi_i ∝ s_i（度/强度）

    2) phi0 由稳态场方程给出：
       (beta I - alpha W) phi0 = gamma pi

    3) 计算 DeltaP0（来自对 P(phi) 的一阶展开结构）：
       DeltaP0 = P0*Phi0 - barPhi0*P0
       Phi0 = diag(phi0)
       barPhi0 = diag(P0 phi0)

    4) delta_p 解线性方程：
       (I - P0^T) delta_p = DeltaP0^T pi
       但 I - P0^T 奇异 -> 需要加规范（sum(delta_p)=0）
       用增广系统同时解 delta_p 和拉格朗日乘子 lambda：

       [ I-P0^T   pi ] [delta_p] = [DeltaP0^T pi]
       [  1^T      0 ] [ lambda ]   [     0     ]

    5) phi1：
       (beta I - alpha W) phi1 = gamma delta_p

    返回
    ----
    P0, pi, phi0, DeltaP0, delta_p, phi1
    """
    N = W.shape[0]

    # 每个节点的强度/度（这里权重为 1，所以就是度）
    s = W.sum(axis=1)

    # ---- P0：行归一化的随机游走转移矩阵 ----
    P0 = np.zeros_like(W)
    mask = s > 0
    P0[mask, :] = W[mask, :] / s[mask, None]

    # ---- 无向连通图下，P0 的稳态分布 pi_i ∝ s_i ----
    pi = s / s.sum()

    # ---- 线性系统： (beta I - alpha W) phi0 = gamma pi ----
    A = beta*np.eye(N) - alpha*W
    phi0 = np.linalg.solve(A, gamma*pi)

    # ---- 计算 DeltaP0 ----
    Phi0 = np.diag(phi0)          # diag(phi0)
    bar_phi0 = P0 @ phi0          # bar_phi0_i = sum_j P0_ij * phi0_j
    barPhi0 = np.diag(bar_phi0)   # diag(bar_phi0)

    DeltaP0 = P0 @ Phi0 - barPhi0 @ P0

    # ---- 解 (I - P0^T) delta_p = DeltaP0^T pi（奇异 -> 增广）----
    L = np.eye(N) - P0.T
    b = DeltaP0.T @ pi

    # 增广矩阵：把左零空间方向用 pi 补上，同时强制 1^T delta_p=0
    A_aug = np.block([
        [L, pi.reshape(-1, 1)],
        [np.ones((1, N)), np.zeros((1, 1))]
    ])
    rhs_aug = np.concatenate([b, np.array([0.0])])

    sol = np.linalg.solve(A_aug, rhs_aug)
    delta_p = sol[:N]
    lam = sol[N]

    # ---- sanity check（应接近 0）----
    print("check: sum(delta_p) =", delta_p.sum())
    print("check: residual norm =", np.linalg.norm(L @ delta_p - b))
    print(np.linalg.norm(L @ delta_p + lam * pi - b))

    # ---- 线性系统： (beta I - alpha W) phi1 = gamma delta_p ----
    phi1 = np.linalg.solve(A, gamma*delta_p)

    return P0, pi, phi0, DeltaP0, delta_p, phi1


# ============================================================
# 4) 数值验证：比较 phi_inf(num) 与 phi0 + kappa*phi1
# ============================================================
def run_validation():
    # ---------- 生成 WS 网络 ----------
    N, k, beta_ws, seed = 128, 6, 0.10, 7
    W = build_ws_weight_matrix(N=N, k=k, beta_ws=beta_ws, seed=seed)

    # ---------- 模型参数 ----------
    alpha = 0.05
    beta = 0.45   # 你这里把 beta 降低：阻尼更弱 -> phi 幅度更大 -> 偏置效应更强
    gamma = 1.00

    # ---------- 理论计算（kappa->0 展开） ----------
    P0, pi, phi0, DeltaP0, delta_p_th, phi1_th = weak_kappa_theory(W, alpha, beta, gamma)

    # 测试的 kappa（从很小到相对大）
    kappas = np.array([1e-4, 1e-3, 1e-2, 1e-1, 0.2])

    err_phi_abs = []     # 绝对误差 ||phi_num - phi_th||
    err_phi_scaled = []  # 缩放误差 / kappa^2（用于看是否趋于常数）

    # ---------- 先验证 kappa=0 时：数值稳态应等于理论 phi0/pi ----------
    p0_num, phi0_num, steps0, res0 = integrate_to_steady(
        W, alpha, beta, gamma, kappa=0.0,
        dt=0.01, max_steps=400000, tol=1e-13,
        check_every=5, min_steps=2000
    )
    print("kappa=0 check:",
          "||phi0_num - phi0_th||2 =",
          np.linalg.norm(phi0_num - phi0, 2),
          "||p0_num - pi||1 =",
          np.linalg.norm(p0_num - pi, 1))

    # ---------- 对每个 kappa 做数值积分，并比较一阶理论 ----------
    for kappa in kappas:
        p_inf, phi_inf, steps, res = integrate_to_steady(
            W, alpha, beta, gamma, kappa,
            dt=0.01, max_steps=200000, tol=1e-13, check_every=5
        )

        # 一阶理论：phi_th = phi0 + kappa*phi1
        phi_th = phi0 + kappa * phi1_th

        # 误差：二范数
        e = np.linalg.norm(phi_inf - phi_th, 2)

        err_phi_abs.append(e)
        err_phi_scaled.append(e / (kappa**2 + 1e-300))

        print(f"kappa={kappa:.1e} steps={steps:6d} res={res:.3e}  "
              f"||phi_num-phi_th||2={e:.3e}  scaled={e / (kappa**2 + 1e-300):.3e}")

    err_phi_abs = np.array(err_phi_abs)
    err_phi_scaled = np.array(err_phi_scaled)

    # ---------- 图1：loglog 画误差，理论预期 slope ≈ 2 ----------
    plt.figure()
    plt.loglog(kappas, err_phi_abs, marker='o')
    plt.xlabel(r'$\kappa$')
    plt.ylabel(r'$\|\phi_\infty^{num}- (\phi_0+\kappa \phi_1)\|_2$')
    plt.title('Validation of phi_infty (expect slope ~ 2)')
    plt.grid(True, which='both')
    plt.tight_layout()
    plt.savefig('1Validation_of_phi_infty.pdf', bbox_inches='tight')

    # ---------- 图2：画缩放误差 e/kappa^2（若二阶主导，应趋近常数） ----------
    plt.figure()
    plt.semilogx(kappas, err_phi_scaled, marker='o')
    plt.xlabel(r'$\kappa$')
    plt.ylabel(r'$\|\phi_\infty^{num}- (\phi_0+\kappa \phi_1)\|_2 / \kappa^2$')
    plt.title('Scaled error (should approach a constant)')
    plt.grid(True, which='both')
    plt.tight_layout()
    plt.savefig('2Scaled_error.pdf', format='pdf', bbox_inches='tight')

    # ---------- 用 log-log 线性拟合估计斜率 ----------
    slope_phi = np.polyfit(np.log(kappas), np.log(err_phi_abs + 1e-300), 1)[0]
    print(f"Estimated slope for phi error ~ {slope_phi:.2f} (expected ~ 2)")

    plt.show()


if __name__ == "__main__":
    run_validation()



# import numpy as np
# import networkx as nx
# import matplotlib
# from matplotlib.ticker import LogLocator, LogFormatterMathtext
#
# # 如果你的 macOS 报错，请取消下面这行的注释
# matplotlib.use('TkAgg')
# import matplotlib.pyplot as plt
#
# # ----------------------------
# # 1) Build a small WS network
# # ----------------------------
# def build_ws_weight_matrix(N=128, k=6, beta_ws=0.1, seed=7):
#     """
#     WS small-world (undirected), unit weights.
#     Return symmetric weight matrix W (NxN).
#     """
#     G = nx.watts_strogatz_graph(n=N, k=k, p=beta_ws, seed=seed)
#     W = nx.to_numpy_array(G, dtype=float)  # adjacency (0/1), symmetric
#     np.fill_diagonal(W, 0.0)
#     return W
#
# # ----------------------------
# # 2) Model: P(phi), ODEs
# # ----------------------------
# def transition_matrix(W, phi, kappa):
#     """
#     P_ij(phi) = w_ij exp(kappa * phi_j) / sum_l w_il exp(kappa * phi_l)
#     Row-stochastic: sum_j P_ij = 1 for nodes with degree>0.
#     """
#     N = W.shape[0]
#     # exp(kappa*phi_j) factor multiplies each column j
#     ew = np.exp(kappa * phi)  # (N,)
#     num = W * ew[None, :]     # multiply columns
#     denom = num.sum(axis=1)   # (N,)
#
#     P = np.zeros_like(W)
#     # avoid division by zero (shouldn't happen in WS if connected)
#     mask = denom > 0
#     P[mask, :] = num[mask, :] / denom[mask, None]
#     return P
#
# def rhs(W, p, phi, alpha, beta, gamma, kappa):
#     """
#     dp/dt = P(phi)^T p - p
#     dphi/dt = alpha W phi - beta phi + gamma p
#     """
#     P = transition_matrix(W, phi, kappa)
#     dp = P.T @ p - p
#     dphi = alpha * (W @ phi) - beta * phi + gamma * p
#     return dp, dphi
#
# def rk4_step(W, p, phi, dt, alpha, beta, gamma, kappa):
#     k1p, k1f = rhs(W, p, phi, alpha, beta, gamma, kappa)
#
#     k2p, k2f = rhs(W, p + 0.5*dt*k1p, phi + 0.5*dt*k1f, alpha, beta, gamma, kappa)
#     k3p, k3f = rhs(W, p + 0.5*dt*k2p, phi + 0.5*dt*k2f, alpha, beta, gamma, kappa)
#     k4p, k4f = rhs(W, p + dt*k3p,   phi + dt*k3f,   alpha, beta, gamma, kappa)
#
#     p_new = p + (dt/6.0)*(k1p + 2*k2p + 2*k3p + k4p)
#     phi_new = phi + (dt/6.0)*(k1f + 2*k2f + 2*k3f + k4f)
#
#     # numerical hygiene: keep p as a probability vector
#     p_new = np.maximum(p_new, 0.0)
#     s = p_new.sum()
#     if s > 0:
#         p_new = p_new / s
#     return p_new, phi_new
#
# def integrate_to_steady(W, alpha, beta, gamma, kappa,
#                         dt=0.01, max_steps=400000,
#                         tol=1e-13, check_every=5,
#                         min_steps=0,
#                         verbose=False):
#     """
#     Integrate ODEs until steady state using RHS residual criterion.
#
#     Steady state condition: dp/dt = 0 and dphi/dt = 0.
#     We monitor residual:
#         res = ||dp/dt||_1 + ||dphi/dt||_2
#
#     Parameters
#     ----------
#     tol : float
#         threshold for residual res
#     check_every : int
#         compute residual every this many steps (saves time)
#     min_steps : int
#         force at least this many steps before allowing early stop
#         (useful to avoid stopping too early due to transient cancellation)
#     verbose : bool
#         print residual along the way
#
#     Returns
#     -------
#     p, phi, steps, res
#     """
#     N = W.shape[0]
#     p = np.ones(N) / N
#     phi = np.zeros(N)
#
#     res = np.inf
#
#     for step in range(1, max_steps + 1):
#         p, phi = rk4_step(W, p, phi, dt, alpha, beta, gamma, kappa)
#
#         if step % check_every == 0:
#             dp_rhs, dphi_rhs = rhs(W, p, phi, alpha, beta, gamma, kappa)
#             res = np.linalg.norm(dp_rhs, 1) + np.linalg.norm(dphi_rhs, 2)
#
#             if verbose:
#                 print(f"[kappa={kappa:.2e}] step={step}  res={res:.3e}")
#
#             if step >= min_steps and res < tol:
#                 break
#
#     return p, phi, step, res
#
#
# # ----------------------------
# # 3) Weak-kappa theory (your derivation)
# # ----------------------------
# def weak_kappa_theory(W, alpha, beta, gamma):
#     """
#     Compute:
#       P0, pi
#       phi0 = (beta I - alpha W)^{-1} gamma pi
#       DeltaP0 = P0 Phi0 - barPhi0 P0  with barPhi0 = diag(P0 phi0)
#       delta_p = (I - P0^T)^+ DeltaP0^T pi
#       phi1 = (beta I - alpha W)^{-1} gamma delta_p
#     """
#     N = W.shape[0]
#     s = W.sum(axis=1)  # strength/degree (since weights=1)
#     # P0: row-stochastic
#     P0 = np.zeros_like(W)
#     mask = s > 0
#     P0[mask, :] = W[mask, :] / s[mask, None]
#
#     # for undirected connected graph, stationary pi_i ∝ s_i
#     pi = s / s.sum()
#
#     # solve (beta I - alpha W) phi0 = gamma pi
#     A = beta*np.eye(N) - alpha*W
#     phi0 = np.linalg.solve(A, gamma*pi)
#
#     Phi0 = np.diag(phi0)
#     bar_phi0 = P0 @ phi0
#     barPhi0 = np.diag(bar_phi0)
#
#     DeltaP0 = P0 @ Phi0 - barPhi0 @ P0
#
#     # pseudoinverse for singular (I - P0^T)
#     # L = np.eye(N) - P0.T
#     # L_pinv = np.linalg.pinv(L)
#     #
#     # delta_p = L_pinv @ (DeltaP0.T @ pi)
#     #
#     # # enforce sum(delta_p)=0 (probability normalization gauge)
#     # delta_p = delta_p - delta_p.mean()
#
#     L = np.eye(N) - P0.T
#     b = DeltaP0.T @ pi
#
#     # --- Augmented system enforcing 1^T delta_p = 0 ---
#     A_aug = np.block([
#         [L, pi.reshape(-1, 1)],
#         [np.ones((1, N)), np.zeros((1, 1))]
#     ])
#     rhs_aug = np.concatenate([b, np.array([0.0])])
#
#     sol = np.linalg.solve(A_aug, rhs_aug)
#     delta_p = sol[:N]  # last entry is lambda, not used
#     # (optional sanity check)
#     print("check: sum(delta_p) =", delta_p.sum())
#     print("check: residual norm =", np.linalg.norm((np.eye(N) - P0.T) @ delta_p - b))
#     lam = sol[N]
#     print(np.linalg.norm(L @ delta_p + lam * pi - b))
#
#     phi1 = np.linalg.solve(A, gamma*delta_p)
#
#     return P0, pi, phi0, DeltaP0, delta_p, phi1
#
# # ----------------------------
# # 4) Run experiment
# # ----------------------------
# def run_validation():
#     # WS network
#     N, k, beta_ws, seed = 128, 6, 0.10, 7
#     W = build_ws_weight_matrix(N=N, k=k, beta_ws=beta_ws, seed=seed)
#
#     # model parameters (choose stable & invertible)
#     alpha = 0.05
#     beta = 0.45
#     gamma = 1.00
#     # alpha = 0.05
#     # beta = 1.00
#     # gamma = 1.00
#
#     # theory
#     P0, pi, phi0, DeltaP0, delta_p_th, phi1_th = weak_kappa_theory(W, alpha, beta, gamma)
#
#     # test multiple small kappas
#     # kappas = np.array([1e-3, 2e-3, 5e-3, 1e-2, 2e-2])
#     kappas = np.array([1e-4, 1e-3, 1e-2, 1e-1, 0.2])
#
#     err_phi_abs = []
#     err_phi_scaled = []
#
#     p0_num, phi0_num, steps0, res0 = integrate_to_steady(
#         W, alpha, beta, gamma, kappa=0.0,
#         dt=0.01, max_steps=400000, tol=1e-13, check_every=5, min_steps=2000
#     )
#     print("kappa=0 check:",
#           "||phi0_num - phi0_th||2 =",
#           np.linalg.norm(phi0_num - phi0, 2),
#           "||p0_num - pi||1 =",
#           np.linalg.norm(p0_num - pi, 1))
#
#     for kappa in kappas:
#         p_inf, phi_inf, steps, res = integrate_to_steady(
#             W, alpha, beta, gamma, kappa,
#             dt=0.01, max_steps=200000, tol=1e-13, check_every=5
#         )
#
#         # theory phi_infty up to O(kappa)
#         phi_th = phi0 + kappa * phi1_th
#
#         # absolute error
#         e = np.linalg.norm(phi_inf - phi_th, 2)
#         err_phi_abs.append(e)
#         err_phi_scaled.append(e / (kappa ** 2 + 1e-300))
#
#         print(f"kappa={kappa:.1e} steps={steps:6d} res={res:.3e}  "
#               f"||phi_num-phi_th||2={e:.3e}  scaled={e / (kappa ** 2 + 1e-300):.3e}")
#
#     err_phi_abs = np.array(err_phi_abs)
#     err_phi_scaled = np.array(err_phi_scaled)
#
#     # Expect err_phi_abs ~ O(kappa^2)
#     plt.figure()
#     plt.loglog(kappas, err_phi_abs, marker='o')
#     plt.xlabel(r'$\kappa$')
#     plt.ylabel(r'$\|\phi_\infty^{num}- (\phi_0+\kappa \phi_1)\|_2$')
#     plt.title('Validation of phi_infty (expect slope ~ 2)')
#     plt.grid(True, which='both')
#     plt.tight_layout()
#     plt.savefig('Validation_of_phi_infty.pdf', bbox_inches='tight')
#
#
#     plt.figure()
#     plt.semilogx(kappas, err_phi_scaled, marker='o')
#     plt.xlabel(r'$\kappa$')
#     plt.ylabel(r'$\|\phi_\infty^{num}- (\phi_0+\kappa \phi_1)\|_2 / \kappa^2$')
#     plt.title('Scaled error (should approach a constant)')
#     plt.grid(True, which='both')
#     # 关键修改 1: 调整当前图的布局
#     plt.tight_layout()
#     # 关键修改 2: 保存为PDF
#     plt.savefig('Scaled error (should approach a constant).pdf', format='pdf', bbox_inches='tight')
#
#     slope_phi = np.polyfit(np.log(kappas), np.log(err_phi_abs + 1e-300), 1)[0]
#     print(f"Estimated slope for phi error ~ {slope_phi:.2f} (expected ~ 2)")
#
#     plt.show()
#
#
# if __name__ == "__main__":
#     run_validation()
