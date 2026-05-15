import numpy as np
import networkx as nx
import matplotlib
import os
import sys  # 需要先导入 sys 模块
from tqdm import tqdm


# macOS 如果默认后端有问题（比如不弹窗/报错），就用 TkAgg
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


# ============================================================
# 1) 生成 WS 小世界网络，并返回权重矩阵 W
# ============================================================


def build_ws_weight_matrix_from_real_data(base_dir, realization_id=1, N=256):
    """
    从真实 WS 网络数据（WS_r*.edges）读取权重矩阵 W（无向、权重=1、无自环）
    节点编号假设为 0..N-1
    """
    edge_file = f"WS_r{realization_id}.edges"
    edge_path = os.path.join(base_dir, edge_file)
    if not os.path.exists(edge_path):
        raise FileNotFoundError(f"找不到文件: {edge_path}")

    edges = []
    max_id = -1
    with open(edge_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            u, v = map(int, line.split())
            edges.append((u, v))
            max_id = max(max_id, u, v)

    # 如果你传的 N 太小，这里直接报错（防止悄悄截断）
    if max_id >= N:
        raise ValueError(f"文件里最大节点编号={max_id} >= N={N}，请把 N 设大一些或检查数据")

    G = nx.Graph()
    G.add_nodes_from(range(N))
    G.add_edges_from(edges)

    W = nx.to_numpy_array(G, nodelist=range(N), dtype=float)
    np.fill_diagonal(W, 0.0)
    return W, G, edge_path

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
                        dt=0.05, max_steps=400000,
                        tol=1e-11, check_every=100,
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
    verbose : 用来表示程序是否更多发声，这里表示是否打印迭代过程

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
def weak_kappa_theory(W, alpha, beta, gamma, verbose = False):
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
    if verbose:
        print("check: sum(delta_p) =", delta_p.sum())
        print("check: residual norm =", np.linalg.norm(L @ delta_p - b))
        print(np.linalg.norm(L @ delta_p + lam * pi - b))

    # ---- 线性系统： (beta I - alpha W) phi1 = gamma delta_p ----
    phi1 = np.linalg.solve(A, gamma*delta_p)

    return P0, pi, phi0, DeltaP0, delta_p, phi1


# ============================================================
# 4) 数值验证：比较 phi_inf(num) 与 phi0 + kappa*phi1
# ============================================================
def validate_one_graph(W, alpha, beta, gamma, kappas,
                       dt=0.05, tol=1e-11, check_every=100,
                       max_steps0=400000, max_steps=200000,
                       min_steps0=2000):
    """
    对单个网络 W：
    - 先算理论 phi0, phi1
    - 再对每个 kappa 积分得到 phi_inf
    - 返回误差数组 err[k]
    """
    # theory
    P0, pi, phi0, _, _, phi1_th = weak_kappa_theory(W, alpha, beta, gamma, verbose=False)
    # kappa=0 sanity check（可选：你也可以不返回，只用来监控是否正常）
    p0_num, phi0_num, steps0, res0 = integrate_to_steady(
        W, alpha, beta, gamma, kappa=0.0,
        dt=dt, max_steps=max_steps0, tol=tol,
        check_every=check_every, min_steps=min_steps0
    )
    err0_phi = np.linalg.norm(phi0_num - phi0, 2)
    err0_p   = np.linalg.norm(p0_num - pi, 1)

    # for each kappa
    errs = []
    ress = []
    steps_list = []

    for kappa in tqdm(kappas, desc="  kappas", leave=False):
        p_inf, phi_inf, steps, res = integrate_to_steady(
            W, alpha, beta, gamma, kappa,
            dt=dt, max_steps=max_steps, tol=tol, check_every=check_every
        )
        phi_th = phi0 + kappa * phi1_th
        e = np.linalg.norm(phi_inf - phi_th, 2)
        errs.append(e)
        ress.append(res)
        steps_list.append(steps)

    return np.array(errs), err0_phi, err0_p, np.array(steps_list), np.array(ress)


# run_validation_ensemble() 做 100 个网络的平均
def run_validation_ensemble():
    WS_BASE_DIR = "/Users/yuanxianglai/PycharmProjects/Exercise/WS/WS_N256"

    # 参数：和你现在一致
    alpha = 0.05
    beta = 0.7
    gamma = 1.00

    # kappas：你现在用的这组挺合理
    kappas = np.array([1e-3, 3e-3, 1e-2, 3e-2, 1e-1])

    # 数值积分参数：和你现在一致（后面想加速再调）
    dt = 0.02
    tol = 1e-11
    check_every=100

    # 用来存 100 张图的误差：shape (100, len(kappas))
    all_errs = []
    all_err0_phi = []
    all_err0_p = []

    # （可选）统计网络结构量
    all_deg_std = []
    all_M = []

    # for r in range(1, 101):
    for r in tqdm(range(1, 101), desc="WS ensemble", unit="graph"):

        W, G, edge_path = build_ws_weight_matrix_from_real_data(WS_BASE_DIR, realization_id=r, N=256)

        # 记录一些网络统计（可选）
        all_M.append(G.number_of_edges())
        degs = np.array([d for _, d in G.degree()])
        all_deg_std.append(degs.std())

        # 对单张网络做验证
        errs, err0_phi, err0_p, steps_list, ress = validate_one_graph(
            W, alpha, beta, gamma, kappas,
            dt=dt, tol=tol, check_every=check_every
        )

        all_errs.append(errs)
        all_err0_phi.append(err0_phi)
        all_err0_p.append(err0_p)

        # 简洁进度输出（避免刷屏）
        if r % 10 == 0 or r == 1:
            print(f"[{r:3d}/100] {os.path.basename(edge_path)}  "
                  f"k0_err_phi={err0_phi:.2e}  k0_err_p={err0_p:.2e}  "
                  f"mean_err={errs.mean():.2e}")

    all_errs = np.array(all_errs)  # (100, K)
    mean_err = all_errs.mean(axis=0)
    std_err  = all_errs.std(axis=0)

    # scaled：先对每张图 scaled 再平均（更稳）
    all_scaled = all_errs / (kappas[None, :]**2 + 1e-300)
    mean_scaled = all_scaled.mean(axis=0)
    std_scaled  = all_scaled.std(axis=0)

    # slope：用“平均误差曲线”拟合
    slope_mean = np.polyfit(np.log(kappas), np.log(mean_err + 1e-300), 1)[0]
    print("\n=== Ensemble summary ===")
    print("avg M =", np.mean(all_M), " (should be 1536)")
    print("avg degree std =", np.mean(all_deg_std))
    print("mean(kappa=0) ||phi0_num-phi0||2 =", np.mean(all_err0_phi))
    print("mean(kappa=0) ||p0_num-pi||1     =", np.mean(all_err0_p))
    print(f"Estimated slope from mean error curve = {slope_mean:.2f} (expected ~2)")

    # ---------- 图1：平均误差（loglog）+ 误差带 ----------
    plt.figure()
    plt.loglog(kappas, mean_err, marker='o', label='mean error')
    # 误差带（±1 std），loglog 下用 fill_between 也可以
    plt.fill_between(kappas, np.maximum(mean_err - std_err, 1e-300), mean_err + std_err, alpha=0.2, label='±1 std')

    plt.xlabel(r'$\kappa$')
    plt.ylabel(r'$\mathbb{E}[\|\phi_\infty^{num}- (\phi_0+\kappa \phi_1)\|_2]$')
    plt.title(f'Ensemble validation (N=256, r=1..100), slope~{slope_mean:.2f}')
    plt.grid(True, which='both')
    plt.legend()
    plt.tight_layout()
    plt.savefig('100Ensemble_Validation_phi_infty.pdf', bbox_inches='tight')

    # ---------- 图2：平均 scaled error ----------
    plt.figure()
    plt.semilogx(kappas, mean_scaled, marker='o', label='mean scaled')
    plt.fill_between(kappas, np.maximum(mean_scaled - std_scaled, 1e-300), mean_scaled + std_scaled, alpha=0.2, label='±1 std')

    plt.xlabel(r'$\kappa$')
    plt.ylabel(r'$\mathbb{E}[\|\phi_\infty^{num}- (\phi_0+\kappa \phi_1)\|_2 / \kappa^2]$')
    plt.title('Ensemble scaled error (should approach constant)')
    plt.grid(True, which='both')
    plt.legend()
    plt.tight_layout()
    plt.savefig('100Ensemble_Scaled_error.pdf', bbox_inches='tight')

    plt.show()

# 做 单个网络时用
def run_validation():

    # ====== 真实网络路径（你提供的） ======
    WS_BASE_DIR = "/Users/yuanxianglai/PycharmProjects/Exercise/WS/WS_N256"

    # ====== 读取第 1 个 realization ======
    W, G, edge_path = build_ws_weight_matrix_from_real_data(
        WS_BASE_DIR, realization_id=1, N=256
    )

    # --- 可选：先打印网络基本统计，确认读对了 ---
    N = W.shape[0]
    M = G.number_of_edges()
    degs = np.array([d for _, d in G.degree()])
    print("\n[Network check]", os.path.basename(edge_path))
    print("N =", N, "M =", M, "avg_degree =", 2 * M / N)
    print("min_deg =", degs.min(), "max_deg =", degs.max(), "std_deg =", degs.std())
    print("connected =", nx.is_connected(G))

    # ---------- 模型参数 ----------
    alpha = 0.05
    beta = 0.7   # 你这里把 beta 降低：阻尼更弱 -> phi 幅度更大 -> 偏置效应更强
    gamma = 1.00

    rhoW = np.linalg.eigvalsh(W).max()  # W 对称，用 eigvalsh 很稳
    print("rho(W) =", rhoW, " alpha*rho(W) =", alpha * rhoW, " beta =", beta)
    if alpha * rhoW - beta >0:
        print("(αW−βI) pu radicus <0 ")
        raise ValueError("(αW−βI) pu radicus <0: 数值必须为非负数")
    else:
        print('(αW−βI) pu radicus is ok')

    # ---------- 理论计算（kappa->0 展开） ----------
    P0, pi, phi0, DeltaP0, delta_p_th, phi1_th = weak_kappa_theory(W, alpha, beta, gamma)

    # 测试的 kappa（从很小到相对大）
    kappas = np.array([1e-3, 3e-3, 1e-2, 3e-2, 1e-1])

    err_phi_abs = []     # 绝对误差 ||phi_num - phi_th||
    err_phi_scaled = []  # 缩放误差 / kappa^2（用于看是否趋于常数）

    # ---------- 先验证 kappa=0 时：数值稳态应等于理论 phi0/pi ----------
    p0_num, phi0_num, steps0, res0 = integrate_to_steady(
        W, alpha, beta, gamma, kappa=0.0,
        dt=0.05, max_steps=400000, tol=1e-11,
        check_every=100, min_steps=2000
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
            dt=0.05, max_steps=200000, tol=1e-11, check_every=100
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
    plt.savefig('Validation_of_phi_infty.pdf', bbox_inches='tight')

    # ---------- 图2：画缩放误差 e/kappa^2（若二阶主导，应趋近常数） ----------
    plt.figure()
    plt.semilogx(kappas, err_phi_scaled, marker='o')
    plt.xlabel(r'$\kappa$')
    plt.ylabel(r'$\|\phi_\infty^{num}- (\phi_0+\kappa \phi_1)\|_2 / \kappa^2$')
    plt.title('Scaled error (should approach a constant)')
    plt.grid(True, which='both')
    plt.tight_layout()
    plt.savefig('Scaled_error.pdf', format='pdf', bbox_inches='tight')

    # ---------- 用 log-log 线性拟合估计斜率 ----------
    slope_phi = np.polyfit(np.log(kappas), np.log(err_phi_abs + 1e-300), 1)[0]
    print(f"Estimated slope for phi error ~ {slope_phi:.2f} (expected ~ 2)")

    plt.show()


if __name__ == "__main__":
    # run_validation()
    run_validation_ensemble()



