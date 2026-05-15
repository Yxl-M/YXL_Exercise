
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
# 1) 生成 BA 网络，并返回权重矩阵 W
# ============================================================

def build_weight_matrix_from_edges_folder(base_dir, prefix, realization_id=1, N=256):
    """
    从真实网络数据读取权重矩阵 W（无向、权重=1、无自环）
    文件命名：{prefix}_r{realization_id}.edges
    例如：WS_r1.edges, SF2_r1.edges
    """
    edge_file = f"{prefix}_r{realization_id}.edges"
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

    if max_id >= N:
        raise ValueError(f"文件里最大节点编号={max_id} >= N={N}，请检查 N 或数据")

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

    #防溢出
    x = kappa * phi
    x = x - np.max(x)  # 防 overflow，P 完全不变（数学上严格等价）
    ew = np.exp(x)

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


# run_validation_ensemble() 做 100 个网络的平均，alpha=0.05, beta=0.7, gamma=1.0
def run_validation_ensemble(base_dir, prefix,alpha=0.05, beta=0.7, gamma=1.0,
                            kappas=np.array([1e-3, 3e-3, 1e-2, 3e-2, 1e-1]),
                            dt=0.02, tol=1e-11, check_every=100,
                            N=256):
    # base_dir, prefix, alpha = 0.05, beta = 0.7, gamma = 1.0,
    # kappas = np.array([1e-3, 3e-3, 1e-2, 3e-2, 1e-1]),
    # dt = 0.02, tol = 1e-11, check_every = 100,
    # N = 256
    print(f'alpha, beta, gamma',alpha, beta, gamma)
    all_errs = []
    all_err0_phi = []
    all_err0_p = []
    all_deg_std = []
    all_M = []

    for r in tqdm(range(1, 101), desc=f"{prefix} ensemble", unit="graph"):
        W, G, edge_path = build_weight_matrix_from_edges_folder(base_dir, prefix, realization_id=r, N=N)

        # 记录结构量（可选）
        all_M.append(G.number_of_edges())
        degs = np.array([d for _, d in G.degree()])
        all_deg_std.append(degs.std())

        # 可选：只在第一张图检查一下 (beta I - alpha W) 是否接近奇异
        if r == 1:
            rhoW = np.linalg.eigvalsh(W).max()
            print(f"[{prefix}] rho(W)={rhoW:.6g}, alpha*rho(W)={alpha*rhoW:.6g}, beta={beta}")
            if beta <= alpha * rhoW:
                raise ValueError(f"[{prefix}] beta <= alpha*lambda_max(W): (beta I - alpha W) 可能奇异/不稳定，请调大 beta 或调小 alpha")

        errs, err0_phi, err0_p, steps_list, ress = validate_one_graph(
            W, alpha, beta, gamma, kappas,
            dt=dt, tol=tol, check_every=check_every
        )

        all_errs.append(errs)
        all_err0_phi.append(err0_phi)
        all_err0_p.append(err0_p)

    all_errs = np.array(all_errs)  # (100, K)
    mean_err = all_errs.mean(axis=0)
    std_err  = all_errs.std(axis=0)

    all_scaled = all_errs / (kappas[None, :]**2 + 1e-300)
    mean_scaled = all_scaled.mean(axis=0)
    std_scaled  = all_scaled.std(axis=0)

    slope_mean = np.polyfit(np.log(kappas), np.log(mean_err + 1e-300), 1)[0]

    print(f"\n=== {prefix} Ensemble summary ===")
    print("avg M =", np.mean(all_M))
    print("avg degree std =", np.mean(all_deg_std))
    print("mean(kappa=0) ||phi0_num-phi0||2 =", np.mean(all_err0_phi))
    print("mean(kappa=0) ||p0_num-pi||1     =", np.mean(all_err0_p))
    print(f"Estimated slope from mean error curve = {slope_mean:.2f} (expected ~2)")

    out1 = f"{prefix}_100Ensemble_Validation_phi_infty.pdf"
    out2 = f"{prefix}_100Ensemble_Scaled_error.pdf"

    plt.figure()
    plt.loglog(kappas, mean_err, marker='o', label='mean error')
    plt.fill_between(kappas, np.maximum(mean_err - std_err, 1e-300), mean_err + std_err, alpha=0.2, label='±1 std')
    plt.xlabel(r'$\kappa$')
    plt.ylabel(r'$\mathbb{E}[\|\phi_\infty^{num}- (\phi_0+\kappa \phi_1)\|_2]$')
    plt.title(f'{prefix} ensemble (N={N}, r=1..100), slope~{slope_mean:.2f}')
    plt.grid(True, which='both')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out1, bbox_inches='tight')

    plt.figure()
    plt.semilogx(kappas, mean_scaled, marker='o', label='mean scaled')
    plt.fill_between(kappas, np.maximum(mean_scaled - std_scaled, 1e-300), mean_scaled + std_scaled, alpha=0.2, label='±1 std')
    plt.xlabel(r'$\kappa$')
    plt.ylabel(r'$\mathbb{E}[\|\phi_\infty^{num}- (\phi_0+\kappa \phi_1)\|_2 / \kappa^2]$')
    plt.title(f'{prefix} ensemble scaled error')
    plt.grid(True, which='both')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out2, bbox_inches='tight')

    # ====== 保存数据（csv）======
    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)

    # 保存一份“画图用汇总表”（CSV）
    csv_path = os.path.join(out_dir, f"{prefix}_ensemble_summary.csv")
    header = "kappa,mean_err,std_err,mean_scaled,std_scaled"
    summary = np.column_stack([kappas, mean_err, std_err, mean_scaled, std_scaled])
    np.savetxt(csv_path, summary, delimiter=",", header=header, comments="")
    print(f"[Saved] {csv_path}")

    plt.show()


#理论值和实际值对比图 理论 = 红色实线，数值 = 绿色散点
def compare_curves_at_kappa(base_dir, prefix, r=1,
                            alpha=0.05, beta=1.2, gamma=1.0,
                            kappa=1e-2,
                            dt=0.05, tol=1e-11, check_every=100,
                            max_steps=250000, min_steps=2000,
                            save_pdf=True):
    """
    按节点编号画曲线：
      - 理论：红色实线
      - 数值：绿色散点（不连线）
    并输出CSV：node,p_num,p_th,dp,phi_num,phi_th,dphi
    """
    # 读网络
    W, G, edge_path = build_weight_matrix_from_edges_folder(base_dir, prefix, realization_id=r, N=256)
    N = W.shape[0]
    x = np.arange(N)

    print("\n[Compare curves @kappa]")
    print("file =", os.path.basename(edge_path))
    print(f"alpha={alpha}, beta={beta}, gamma={gamma}, kappa={kappa}")

    # 理论（一阶弱 kappa）
    P0, pi, phi0, DeltaP0, delta_p, phi1 = weak_kappa_theory(W, alpha, beta, gamma, verbose=False)
    p_th   = pi   + kappa * delta_p
    phi_th = phi0 + kappa * phi1

    # 数值稳态
    p_inf, phi_inf, steps, res = integrate_to_steady(
        W, alpha, beta, gamma, kappa,
        dt=dt, max_steps=max_steps, tol=tol,
        check_every=check_every, min_steps=min_steps,
        verbose=False
    )
    print(f"[Sim] steps={steps}, last_res={res:.3e}")

    # 差值
    dp   = p_inf  - p_th
    dphi = phi_inf - phi_th

    print(f"[Check] sum(p_inf)={p_inf.sum():.16f}, sum(p_th)={p_th.sum():.16f}")
    print(f"[Diff] max|dp|   = {np.max(np.abs(dp)):.3e}")
    print(f"[Diff] max|dphi| = {np.max(np.abs(dphi)):.3e}")

    # ========= 输出 CSV =========
    #保存 CSV
    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)
    kappa_str = str(kappa).replace(".", "p")
    csv_path = os.path.join(out_dir, f"{prefix}_r{r}_kappa{kappa_str}_p_phi_theory_vs_num.csv")

    # node,p_num,p_th,dp,phi_num,phi_th,dphi
    data = np.column_stack([x, p_inf, p_th, dp, phi_inf, phi_th, dphi])
    header = "node,p_num,p_th,dp,phi_num,phi_th,dphi"
    np.savetxt(csv_path, data, delimiter=",", header=header, comments="")
    print("[Saved]", csv_path)

    # ========= 从 CSV 输出p的求和结果，验证是否为1（严格基于 csv 文件） =========
    loaded = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    # 列：node,p_num,p_th,dp,phi_num,phi_th,dphi
    p_num_csv = loaded[:, 1]
    p_th_csv = loaded[:, 2]
    phi_num_csv = loaded[:, 4]
    phi_th_csv = loaded[:, 5]

    print("\n[CSV sums check]")
    print(f"sum(p_th from CSV)   = {p_th_csv.sum():.16f}")
    print(f"sum(p_num from CSV)  = {p_num_csv.sum():.16f}")
    print(f"sum(phi_th from CSV) = {phi_th_csv.sum():.16e}")
    print(f"sum(phi_num from CSV)= {phi_num_csv.sum():.16e}")



    # ========= 画图：p_inf（理论红线 + 数值绿点） =========
    plt.figure(figsize=(10, 4))
    plt.plot(x, p_th, color="red", linewidth=2.0, label=r"$p_\infty^{th}$")
    plt.plot(x, p_inf, linestyle="None", marker="o", markersize=2.0,
             color="green", alpha=0.8, label=r"$p_\infty^{num}$")
    plt.xlabel("node index")
    plt.ylabel(r"$p_\infty$")
    plt.title(f"{prefix} r={r}  p_inf (kappa={kappa})")
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()
    if save_pdf:
        pdf1 = os.path.join(out_dir, f"{prefix}_r{r}_kappa{kappa_str}_p_inf_redline_greenpoints.pdf")
        plt.savefig(pdf1, bbox_inches="tight")
        print("[Saved]", pdf1)

    # ========= 画图：phi_inf（理论红线 + 数值绿点） =========
    plt.figure(figsize=(10, 4))
    plt.plot(x, phi_th, color="red", linewidth=2.0, label=r"$\phi_\infty^{th}$")
    plt.plot(x, phi_inf, linestyle="None", marker="o", markersize=3.0,
             color="green", alpha=0.8, label=r"$\phi_\infty^{num}$")
    plt.xlabel("node index")
    plt.ylabel(r"$\phi_\infty$")
    plt.title(f"{prefix} r={r}  phi_inf (kappa={kappa})")
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()
    if save_pdf:
        pdf2 = os.path.join(out_dir, f"{prefix}_r{r}_kappa{kappa_str}_phi_inf_redline_greenpoints.pdf")
        plt.savefig(pdf2, bbox_inches="tight")
        print("[Saved]", pdf2)

    #dp 和dphi差值图
    # ========= 画图：dp = p_inf - p_th =========
    plt.figure(figsize=(10, 4))
    plt.plot(x, dp, linewidth=1.5, label=r"$\Delta p = p_\infty^{num}-p_\infty^{th}$")
    plt.xlabel("node index")
    plt.ylabel(r"$\Delta p$")
    plt.title(f"{prefix} r={r}  dp (kappa={kappa})")
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()
    if save_pdf:
        pdf3 = os.path.join(out_dir, f"{prefix}_r{r}_kappa{kappa_str}_dp_num_minus_th.pdf")
        plt.savefig(pdf3, bbox_inches="tight")
        print("[Saved]", pdf3)

    # ========= 画图：dphi = phi_inf - phi_th =========
    plt.figure(figsize=(10, 4))
    plt.plot(x, dphi, linewidth=1.5, label=r"$\Delta \phi = \phi_\infty^{num}-\phi_\infty^{th}$")
    plt.xlabel("node index")
    plt.ylabel(r"$\Delta \phi$")
    plt.title(f"{prefix} r={r}  dphi (kappa={kappa})")
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()
    if save_pdf:
        pdf4 = os.path.join(out_dir, f"{prefix}_r{r}_kappa{kappa_str}_dphi_num_minus_th.pdf")
        plt.savefig(pdf4, bbox_inches="tight")
        print("[Saved]", pdf4)


    plt.show()

    return p_inf, phi_inf, p_th, phi_th, dp, dphi



if __name__ == "__main__":
    SF2_DIR = "/Users/yuanxianglai/PycharmProjects/Exercise/toy_models/SF2_N256"

    # 你当前这套参数
    alpha = 0.02
    # beta  = 0.7
    beta = 1.2
    gamma = 1.0
    r=50

    # # 跑 SF2
    # run_validation_ensemble(SF2_DIR, prefix="SF2", alpha=alpha, beta=beta, gamma=gamma)

    compare_curves_at_kappa(
        SF2_DIR, prefix="SF2", r=r,
        alpha=alpha, beta=beta, gamma=gamma,
        kappa=1e-2,
        dt=0.05, tol=1e-11, check_every=100,
        max_steps=250000, min_steps=2000,
        save_pdf=True
    )














# import numpy as np
# import networkx as nx
# import matplotlib
# import os
# import sys  # 需要先导入 sys 模块
# from tqdm import tqdm
# SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
#
#
#
# # macOS 如果默认后端有问题（比如不弹窗/报错），就用 TkAgg
# matplotlib.use('TkAgg')
# import matplotlib.pyplot as plt
#
#
# # ============================================================
# # 1) 生成 BA 网络，并返回权重矩阵 W
# # ============================================================
#
# def build_weight_matrix_from_edges_folder(base_dir, prefix, realization_id=1, N=256):
#     """
#     从真实网络数据读取权重矩阵 W（无向、权重=1、无自环）
#     文件命名：{prefix}_r{realization_id}.edges
#     例如：WS_r1.edges, SF2_r1.edges
#     """
#     edge_file = f"{prefix}_r{realization_id}.edges"
#     edge_path = os.path.join(base_dir, edge_file)
#     if not os.path.exists(edge_path):
#         raise FileNotFoundError(f"找不到文件: {edge_path}")
#
#     edges = []
#     max_id = -1
#     with open(edge_path, "r") as f:
#         for line in f:
#             line = line.strip()
#             if not line:
#                 continue
#             u, v = map(int, line.split())
#             edges.append((u, v))
#             max_id = max(max_id, u, v)
#
#     if max_id >= N:
#         raise ValueError(f"文件里最大节点编号={max_id} >= N={N}，请检查 N 或数据")
#
#     G = nx.Graph()
#     G.add_nodes_from(range(N))
#     G.add_edges_from(edges)
#
#     W = nx.to_numpy_array(G, nodelist=range(N), dtype=float)
#     np.fill_diagonal(W, 0.0)
#     return W, G, edge_path
#
#
# # ============================================================
# # 2) 模型定义：转移矩阵 P(phi) + ODE 右端项
# # ============================================================
# def transition_matrix(W, phi, kappa):
#     """
#     根据场 phi 和偏置强度 kappa 构造行随机转移矩阵 P(phi)。
#
#     模型：
#         P_ij(phi) = w_ij * exp(kappa * phi_j) / sum_l [ w_il * exp(kappa * phi_l) ]
#
#     重要：这里是 phi_j（目标节点 j 的场） -> “目的地吸引”偏置
#
#     返回
#     ----
#     P : (N, N) numpy array
#         行随机矩阵：对每行 i，sum_j P_ij = 1（若该行度>0）
#     """
#
#     #防溢出
#     x = kappa * phi
#     x = x - np.max(x)  # 防 overflow，P 完全不变（数学上严格等价）
#     ew = np.exp(x)
#
#     # num_ij = w_ij * exp(kappa * phi_j)
#     # ew[None, :] 代表把 ew 作为“列因子”乘到 W 的每一列
#     num = W * ew[None, :]             # shape (N, N)
#
#     # denom_i = sum_j num_ij
#     denom = num.sum(axis=1)           # shape (N,)
#
#     # 构造 P，并对每行归一化
#     P = np.zeros_like(W)
#     mask = denom > 0                  # 正常连通图里都应为 True
#     P[mask, :] = num[mask, :] / denom[mask, None]
#     return P
#
#
# def rhs(W, p, phi, alpha, beta, gamma, kappa):
#     """
#     系统的右端项（ODE）：
#
#     (1) 概率分布 p 的演化：
#         dp/dt = P(phi)^T p - p
#         这里的稳态条件等价于：P(phi)^T p = p
#
#     (2) 场 phi 的演化：
#         dphi/dt = alpha * W phi - beta * phi + gamma * p
#         - alpha W phi：网络耦合/扩散项
#         - beta phi：阻尼项
#         - gamma p：由随机游走分布驱动的源项
#
#     返回
#     ----
#     dp : shape (N,)
#     dphi : shape (N,)
#     """
#     P = transition_matrix(W, phi, kappa)
#     dp = P.T @ p - p
#     dphi = alpha * (W @ phi) - beta * phi + gamma * p
#     return dp, dphi
#
#
# def rk4_step(W, p, phi, dt, alpha, beta, gamma, kappa):
#     """
#     用经典四阶 Runge–Kutta (RK4) 做一步积分：
#         x_{n+1} = x_n + dt/6*(k1 + 2k2 + 2k3 + k4)
#
#     这里 x = (p, phi) 是拼在一起的系统状态。
#     """
#
#     # k1
#     k1p, k1f = rhs(W, p, phi, alpha, beta, gamma, kappa)
#
#     # k2：在半步点计算
#     k2p, k2f = rhs(W, p + 0.5*dt*k1p, phi + 0.5*dt*k1f, alpha, beta, gamma, kappa)
#
#     # k3
#     k3p, k3f = rhs(W, p + 0.5*dt*k2p, phi + 0.5*dt*k2f, alpha, beta, gamma, kappa)
#
#     # k4：在整步点计算
#     k4p, k4f = rhs(W, p + dt*k3p, phi + dt*k3f, alpha, beta, gamma, kappa)
#
#     # RK4 合成
#     p_new = p + (dt/6.0)*(k1p + 2*k2p + 2*k3p + k4p)
#     phi_new = phi + (dt/6.0)*(k1f + 2*k2f + 2*k3f + k4f)
#
#     # -------- 数值卫生处理：保持 p 是概率向量 --------
#     # 离散误差可能导致极小负值，截断到 0
#     p_new = np.maximum(p_new, 0.0)
#
#     # 重新归一化，保证 sum(p)=1
#     s = p_new.sum()
#     if s > 0:
#         p_new = p_new / s
#
#     return p_new, phi_new
#
#
# def integrate_to_steady(W, alpha, beta, gamma, kappa,
#                         dt=0.05, max_steps=400000,
#                         tol=1e-11, check_every=100,
#                         min_steps=0,
#                         verbose=False):
#     """
#     从初值积分到稳态。
#
#     稳态条件：dp/dt = 0 且 dphi/dt = 0
#     用残差判据：
#         res = ||dp/dt||_1 + ||dphi/dt||_2
#
#     参数
#     ----
#     dt : 步长
#     max_steps : 最大步数，防止死循环
#     tol : 残差阈值，res < tol 判定收敛
#     check_every : 每隔多少步计算一次残差（省计算）
#     min_steps : 最少跑多少步后才允许停止（避免早停）
#     verbose : 用来表示程序是否更多发声，这里表示是否打印迭代过程
#
#     返回
#     ----
#     p, phi : 收敛到的稳态
#     steps : 实际迭代步数
#     res : 最后一次检查的残差
#     """
#     N = W.shape[0]
#
#     # 初值：均匀分布 + 零场
#     p = np.ones(N) / N
#     phi = np.zeros(N)
#
#     res = np.inf
#
#     for step in range(1, max_steps + 1):
#         # 积分一步
#         p, phi = rk4_step(W, p, phi, dt, alpha, beta, gamma, kappa)
#
#         # 每隔 check_every 步计算一次残差
#         if step % check_every == 0:
#             dp_rhs, dphi_rhs = rhs(W, p, phi, alpha, beta, gamma, kappa)
#
#             # 混合范数残差：p 用 L1，phi 用 L2（你原来这样定义的）
#             res = np.linalg.norm(dp_rhs, 1) + np.linalg.norm(dphi_rhs, 2)
#
#             if verbose:
#                 print(f"[kappa={kappa:.2e}] step={step}  res={res:.3e}")
#
#             # 满足最少步数 + 残差阈值 -> 停止
#             if step >= min_steps and res < tol:
#                 break
#
#     return p, phi, step, res
#
#
# # ============================================================
# # 3) 弱 kappa 理论：计算 phi0, delta_p, phi1
# # ============================================================
# def weak_kappa_theory(W, alpha, beta, gamma, verbose = False):
#     """
#     在 kappa -> 0 的弱偏置展开下，计算理论的一阶近似：
#
#     1) kappa=0 时：
#        P0_ij = w_ij / sum_l w_il
#        pi 为 P0 的稳态：无向图下 pi_i ∝ s_i（度/强度）
#
#     2) phi0 由稳态场方程给出：
#        (beta I - alpha W) phi0 = gamma pi
#
#     3) 计算 DeltaP0（来自对 P(phi) 的一阶展开结构）：
#        DeltaP0 = P0*Phi0 - barPhi0*P0
#        Phi0 = diag(phi0)
#        barPhi0 = diag(P0 phi0)
#
#     4) delta_p 解线性方程：
#        (I - P0^T) delta_p = DeltaP0^T pi
#        但 I - P0^T 奇异 -> 需要加规范（sum(delta_p)=0）
#        用增广系统同时解 delta_p 和拉格朗日乘子 lambda：
#
#        [ I-P0^T   pi ] [delta_p] = [DeltaP0^T pi]
#        [  1^T      0 ] [ lambda ]   [     0     ]
#
#     5) phi1：
#        (beta I - alpha W) phi1 = gamma delta_p
#
#     返回
#     ----
#     P0, pi, phi0, DeltaP0, delta_p, phi1
#     """
#     N = W.shape[0]
#
#     # 每个节点的强度/度（这里权重为 1，所以就是度）
#     s = W.sum(axis=1)
#
#     # ---- P0：行归一化的随机游走转移矩阵 ----
#     P0 = np.zeros_like(W)
#     mask = s > 0
#     P0[mask, :] = W[mask, :] / s[mask, None]
#
#     # ---- 无向连通图下，P0 的稳态分布 pi_i ∝ s_i ----
#     pi = s / s.sum()
#
#     # ---- 线性系统： (beta I - alpha W) phi0 = gamma pi ----
#     A = beta*np.eye(N) - alpha*W
#     phi0 = np.linalg.solve(A, gamma*pi)
#
#     # ---- 计算 DeltaP0 ----
#     Phi0 = np.diag(phi0)          # diag(phi0)
#     bar_phi0 = P0 @ phi0          # bar_phi0_i = sum_j P0_ij * phi0_j
#     barPhi0 = np.diag(bar_phi0)   # diag(bar_phi0)
#
#     DeltaP0 = P0 @ Phi0 - barPhi0 @ P0
#
#     # ---- 解 (I - P0^T) delta_p = DeltaP0^T pi（奇异 -> 增广）----
#     L = np.eye(N) - P0.T
#     b = DeltaP0.T @ pi
#
#     # 增广矩阵：把左零空间方向用 pi 补上，同时强制 1^T delta_p=0
#     A_aug = np.block([
#         [L, pi.reshape(-1, 1)],
#         [np.ones((1, N)), np.zeros((1, 1))]
#     ])
#     rhs_aug = np.concatenate([b, np.array([0.0])])
#
#     sol = np.linalg.solve(A_aug, rhs_aug)
#     delta_p = sol[:N]
#     lam = sol[N]
#
#     # ---- sanity check（应接近 0）----
#     if verbose:
#         print("check: sum(delta_p) =", delta_p.sum())
#         print("check: residual norm =", np.linalg.norm(L @ delta_p - b))
#         print(np.linalg.norm(L @ delta_p + lam * pi - b))
#
#     # ---- 线性系统： (beta I - alpha W) phi1 = gamma delta_p ----
#     phi1 = np.linalg.solve(A, gamma*delta_p)
#
#     return P0, pi, phi0, DeltaP0, delta_p, phi1
#
#
# # ============================================================
# # 4) 数值验证：比较 phi_inf(num) 与 phi0 + kappa*phi1
# # ============================================================
# def validate_one_graph(W, alpha, beta, gamma, kappas,
#                        dt=0.05, tol=1e-11, check_every=100,
#                        max_steps0=400000, max_steps=200000,
#                        min_steps0=2000):
#     """
#     对单个网络 W：
#     - 先算理论 phi0, phi1
#     - 再对每个 kappa 积分得到 phi_inf
#     - 返回误差数组 err[k]
#     """
#     # theory
#     P0, pi, phi0, _, _, phi1_th = weak_kappa_theory(W, alpha, beta, gamma, verbose=False)
#     # kappa=0 sanity check（可选：你也可以不返回，只用来监控是否正常）
#     p0_num, phi0_num, steps0, res0 = integrate_to_steady(
#         W, alpha, beta, gamma, kappa=0.0,
#         dt=dt, max_steps=max_steps0, tol=tol,
#         check_every=check_every, min_steps=min_steps0
#     )
#     err0_phi = np.linalg.norm(phi0_num - phi0, 2)
#     err0_p   = np.linalg.norm(p0_num - pi, 1)
#
#     # for each kappa
#     errs = []
#     ress = []
#     steps_list = []
#
#     for kappa in tqdm(kappas, desc="  kappas", leave=False):
#         p_inf, phi_inf, steps, res = integrate_to_steady(
#             W, alpha, beta, gamma, kappa,
#             dt=dt, max_steps=max_steps, tol=tol, check_every=check_every
#         )
#         phi_th = phi0 + kappa * phi1_th
#         e = np.linalg.norm(phi_inf - phi_th, 2)
#         errs.append(e)
#         ress.append(res)
#         steps_list.append(steps)
#
#     return np.array(errs), err0_phi, err0_p, np.array(steps_list), np.array(ress)
#
#
# # run_validation_ensemble() 做 100 个网络的平均
# def run_validation_ensemble(base_dir, prefix, alpha=0.05, beta=0.7, gamma=1.0,
#                             kappas=np.array([1e-3, 3e-3, 1e-2, 3e-2, 1e-1]),
#                             dt=0.02, tol=1e-11, check_every=100,
#                             N=256, tag=""):
#     all_errs = []
#     all_err0_phi = []
#     all_err0_p = []
#     all_deg_std = []
#     all_M = []
#
#     for r in tqdm(range(1, 2), desc=f"{prefix} ensemble", unit="graph"): ###先跑一个试试水
#         W, G, edge_path = build_weight_matrix_from_edges_folder(base_dir, prefix, realization_id=r, N=N)
#
#         # 记录结构量（可选）
#         all_M.append(G.number_of_edges())
#         degs = np.array([d for _, d in G.degree()])
#         all_deg_std.append(degs.std())
#
#         # 可选：只在第一张图检查一下 (beta I - alpha W) 是否接近奇异
#         if r == 1:
#             rhoW = np.linalg.eigvalsh(W).max()
#             print(f"[{prefix}] rho(W)={rhoW:.6g}, alpha*rho(W)={alpha*rhoW:.6g}, beta={beta}")
#             if beta <= alpha * rhoW:
#                 raise ValueError(f"[{prefix}] beta <= alpha*lambda_max(W): (beta I - alpha W) 可能奇异/不稳定，请调大 beta 或调小 alpha")
#
#         errs, err0_phi, err0_p, steps_list, ress = validate_one_graph(
#             W, alpha, beta, gamma, kappas,
#             dt=dt, tol=tol, check_every=check_every
#         )
#
#         all_errs.append(errs)
#         all_err0_phi.append(err0_phi)
#         all_err0_p.append(err0_p)
#
#     all_errs = np.array(all_errs)  # (100, K)
#     mean_err = all_errs.mean(axis=0)
#     std_err  = all_errs.std(axis=0)
#
#     all_scaled = all_errs / (kappas[None, :]**2 + 1e-300)
#     mean_scaled = all_scaled.mean(axis=0)
#     std_scaled  = all_scaled.std(axis=0)
#
#     slope_mean = np.polyfit(np.log(kappas), np.log(mean_err + 1e-300), 1)[0]
#
#     print(f"\n=== {prefix} Ensemble summary ===")
#     print("avg M =", np.mean(all_M))
#     print("avg degree std =", np.mean(all_deg_std))
#     print("mean(kappa=0) ||phi0_num-phi0||2 =", np.mean(all_err0_phi))
#     print("mean(kappa=0) ||p0_num-pi||1     =", np.mean(all_err0_p))
#     print(f"Estimated slope from mean error curve = {slope_mean:.2f} (expected ~2)")
#
#     out1 = f"{prefix}_100Ensemble_Validation_phi_infty{tag}.pdf"
#     out2 = f"{prefix}_100Ensemble_Scaled_error{tag}.pdf"
#     SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
#     out_dir = os.path.join(SCRIPT_DIR, "results")
#     os.makedirs(out_dir, exist_ok=True)
#
#
#     plt.figure()
#     plt.loglog(kappas, mean_err, marker='o', label='mean error')
#     plt.fill_between(kappas, np.maximum(mean_err - std_err, 1e-300), mean_err + std_err, alpha=0.2, label='±1 std')
#     plt.xlabel(r'$\kappa$')
#     plt.ylabel(r'$\mathbb{E}[\|\phi_\infty^{num}- (\phi_0+\kappa \phi_1)\|_2]$')
#     plt.title(f'{prefix} ensemble (N={N}, r=1..100), slope~{slope_mean:.2f}')
#     plt.grid(True, which='both')
#     plt.legend()
#     plt.tight_layout()
#     plt.savefig(out1, bbox_inches='tight')
#
#     plt.figure()
#     plt.semilogx(kappas, mean_scaled, marker='o', label='mean scaled')
#     plt.fill_between(kappas, np.maximum(mean_scaled - std_scaled, 1e-300), mean_scaled + std_scaled, alpha=0.2, label='±1 std')
#     plt.xlabel(r'$\kappa$')
#     plt.ylabel(r'$\mathbb{E}[\|\phi_\infty^{num}- (\phi_0+\kappa \phi_1)\|_2 / \kappa^2]$')
#     plt.title(f'{prefix} ensemble scaled error')
#     plt.grid(True, which='both')
#     plt.legend()
#     plt.tight_layout()
#     plt.savefig(out2, bbox_inches='tight')
#
#     # ====== 保存数据（npz + csv）======
#     out_dir = "results"
#     os.makedirs(out_dir, exist_ok=True)
#
#     # 保存完整原始数据（建议）
#     npz_path = os.path.join(out_dir, f"{prefix}_ensemble_data{tag}.npz")
#     np.savez_compressed(
#         npz_path,
#         # x 轴
#         kappas=kappas,
#
#         # 原始误差：shape (100, K)
#         all_errs=all_errs,
#         all_scaled=all_scaled,
#
#         # 均值/标准差：shape (K,)
#         mean_err=mean_err,
#         std_err=std_err,
#         mean_scaled=mean_scaled,
#         std_scaled=std_scaled,
#
#         # kappa=0 校验（每张图一个值）
#         all_err0_phi=np.array(all_err0_phi),
#         all_err0_p=np.array(all_err0_p),
#
#         # 网络统计（每张图一个值）
#         all_M=np.array(all_M),
#         all_deg_std=np.array(all_deg_std),
#
#         # 参数（存下来方便复现实验）
#         alpha=alpha, beta=beta, gamma=gamma,
#         dt=dt, tol=tol, check_every=check_every,
#         prefix=prefix, base_dir=base_dir,
#         slope_mean=slope_mean
#     )
#     print(f"[Saved] {npz_path}")
#
#     # 再保存一份“画图用汇总表”（CSV）
#     csv_path = os.path.join(out_dir, f"{prefix}_ensemble_summary{tag}.csv")
#     header = "kappa,mean_err,std_err,mean_scaled,std_scaled"
#     summary = np.column_stack([kappas, mean_err, std_err, mean_scaled, std_scaled])
#     np.savetxt(csv_path, summary, delimiter=",", header=header, comments="")
#     print(f"[Saved] {csv_path}")
#
#     plt.show()
#
# def run_validation_single(base_dir, prefix, r=1):
#     # 读第 r 个 realization
#     W, G, edge_path = build_weight_matrix_from_edges_folder(
#         base_dir=base_dir, prefix=prefix, realization_id=r, N=256
#     )
#
#     # 打印网络统计确认读对了
#     N = W.shape[0]
#     M = G.number_of_edges()
#     degs = np.array([d for _, d in G.degree()])
#     print("\n[Network check]", os.path.basename(edge_path))
#     print("N =", N, "M =", M, "avg_degree =", 2 * M / N)
#     print("min_deg =", degs.min(), "max_deg =", degs.max(), "std_deg =", degs.std())
#     print("connected =", nx.is_connected(G))
#
#     # 参数
#     alpha = 0.05
#     beta  = 0.7
#     gamma = 1.00
#
#     # 稳定/可逆性检查：用 >= 更安全
#     rhoW = np.linalg.eigvalsh(W).max()
#     print("rho(W) =", rhoW, " alpha*rho(W) =", alpha * rhoW, " beta =", beta)
#     if beta <= alpha * rhoW:
#         raise ValueError("beta <= alpha*lambda_max(W): (beta I - alpha W) 可能奇异/不稳定，请调大 beta 或调小 alpha")
#
#     # 理论
#     P0, pi, phi0, DeltaP0, delta_p_th, phi1_th = weak_kappa_theory(W, alpha, beta, gamma, verbose=True)
#
#     kappas = np.array([1e-3, 3e-3, 1e-2, 3e-2, 1e-1])
#     err_phi_abs = []
#     err_phi_scaled = []
#
#     # kappa=0 校验
#     p0_num, phi0_num, steps0, res0 = integrate_to_steady(
#         W, alpha, beta, gamma, kappa=0.0,
#         dt=0.05, max_steps=400000, tol=1e-11,
#         check_every=100, min_steps=2000
#     )
#     print("kappa=0 check:",
#           "||phi0_num - phi0_th||2 =", np.linalg.norm(phi0_num - phi0, 2),
#           "||p0_num - pi||1 =", np.linalg.norm(p0_num - pi, 1))
#
#     for kappa in kappas:
#         p_inf, phi_inf, steps, res = integrate_to_steady(
#             W, alpha, beta, gamma, kappa,
#             dt=0.05, max_steps=200000, tol=1e-11, check_every=100
#         )
#         phi_th = phi0 + kappa * phi1_th
#         e = np.linalg.norm(phi_inf - phi_th, 2)
#         err_phi_abs.append(e)
#         err_phi_scaled.append(e / (kappa**2 + 1e-300))
#
#         print(f"kappa={kappa:.1e} steps={steps:6d} res={res:.3e}  "
#               f"||phi_num-phi_th||2={e:.3e}  scaled={e/(kappa**2 + 1e-300):.3e}")
#
#     err_phi_abs = np.array(err_phi_abs)
#     err_phi_scaled = np.array(err_phi_scaled)
#
#     plt.figure()
#     plt.loglog(kappas, err_phi_abs, marker='o')
#     plt.xlabel(r'$\kappa$')
#     plt.ylabel(r'$\|\phi_\infty^{num}- (\phi_0+\kappa \phi_1)\|_2$')
#     plt.title(f'{prefix} single graph r={r} (expect slope ~ 2)')
#     plt.grid(True, which='both')
#     plt.tight_layout()
#     plt.savefig(f'{prefix}_r{r}_Validation_phi_infty.pdf', bbox_inches='tight')
#
#     plt.figure()
#     plt.semilogx(kappas, err_phi_scaled, marker='o')
#     plt.xlabel(r'$\kappa$')
#     plt.ylabel(r'$\|\phi_\infty^{num}- (\phi_0+\kappa \phi_1)\|_2 / \kappa^2$')
#     plt.title(f'{prefix} single graph r={r} scaled error')
#     plt.grid(True, which='both')
#     plt.tight_layout()
#     plt.savefig(f'{prefix}_r{r}_Scaled_error.pdf', bbox_inches='tight')
#
#     slope_phi = np.polyfit(np.log(kappas), np.log(err_phi_abs + 1e-300), 1)[0]
#     print(f"Estimated slope for phi error ~ {slope_phi:.2f} (expected ~ 2)")
#     plt.show()
#
#
#
# if __name__ == "__main__":
#     print("CWD =", os.getcwd())
#
#     WS_DIR  = "/Users/yuanxianglai/PycharmProjects/Exercise/toy_models/WS_N256"
#     SF2_DIR = "/Users/yuanxianglai/PycharmProjects/Exercise/toy_models/SF2_N256"
#
#     # 你当前这套参数
#     alpha = 0.02
#     # beta  = 0.7
#     beta = 1.2
#     gamma = 1.0
#
#     # # 跑 WS
#     # run_validation_ensemble(WS_DIR, prefix="WS", alpha=alpha, beta=beta, gamma=gamma, tag="_a0p05_b0p7")
#
#     # 跑 SF2（BA）
#     run_validation_ensemble(SF2_DIR, prefix="SF2", alpha=alpha, beta=beta, gamma=gamma, tag="_a0p05_b0p7")
#
#
#
