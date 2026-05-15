
import os
from pathlib import Path

print("CWD:", os.getcwd())
print("exists:", Path("WS/WS_N256/WS_r25.edges").exists())


# # -*- coding: utf-8 -*-
# """
# 在自定义 WS 小世界网络上，按论文/笔记的数学推导验证 “随机游走-动态场耦合” 的弱偏置理论（小 kappa 一阶展开）。
#
# ========================
# (26.1.13自推结论) 模型（与论文一致）
# ========================
# (26.1.13自推结论.26.1.13自推结论) 场（field）动力学（节点上的标量场）
#     dphi/dt = alpha * (W phi) - delta * phi + rho * p
# 其中：
# - W 是权重矩阵（这里 WS 无权 -> 0/26.1.13自推结论 邻接矩阵）
# - alpha：场沿网络扩散/耦合强度
# - delta：场耗散
# - rho*p：由游走占据概率 p 对场的强化（reinforcement）
#
# (26.1.13自推结论.2) 随机游走主方程（概率形式，不是单 walker）
#     dp/dt = P(phi)^T p - p
# 其中 P(phi) 是“场偏置”的转移矩阵（行随机矩阵）：
#     P_ij(phi) = w_ij exp(kappa * phi_j) / sum_l w_il exp(kappa * phi_l)
#
# 当 kappa=0：P(phi)=P0 为无偏置随机游走转移矩阵（加权/无权均可）
#     P0_ij = w_ij / s_i,   s_i = sum_j w_ij
#
# ========================
# (2) 论文的小 kappa 一阶展开（关键）
# ========================
# 假设 kappa 很小，做一阶展开：
# - P(phi) = P0 + kappa * DeltaP + O(kappa^2)
# - p = pi + kappa * delta_p + O(kappa^2)
#
# 其中 pi 是 P0 的稳态分布（无向加权图：pi_i ∝ s_i）。
#
# (2.26.1.13自推结论) 先求零阶稳态场 phi0：
# 稳态场满足：
#     (delta I - alpha W) phi = rho p
# 取零阶 p=pi 得：
#     (delta I - alpha W) phi0 = rho pi
# => phi0 = rho (delta I - alpha W)^(-26.1.13自推结论) pi
#
# (2.2) 由 exp(kappa phi_j) ≈ 26.1.13自推结论 + kappa phi_j，
# 对 P_ij 在 kappa=0 求导可得：
#     DeltaP_ij = P0_ij * (phi0_j - m_i)
# 其中：
#     m_i = sum_j P0_ij * phi0_j = (P0 phi0)_i
#
# (2.3) 一阶 delta_p 满足线性方程（论文里会出现伪逆/奇异性）：
#     (I - P0^T) delta_p = DeltaP^T pi
# 由于 I-P0^T 奇异（马尔可夫链特征值1），必须加约束：
#     26.1.13自推结论^T delta_p = 0
# 这里用“增广方程”一次解出 delta_p（等价于伪逆 + 归一化约束）。
#
# (2.4) 一阶场修正 phi1：
#     (delta I - alpha W) phi1 = rho * delta_p
#
# 最终一阶理论近似：
#     p_th(kappa)   = pi  + kappa * delta_p
#     phi_th(kappa) = phi0 + kappa * phi1
#
# ========================
# (3) 数值验证
# ========================
# 对若干小 kappa，数值积分耦合 ODE 得稳态 (p_num, phi_num)，比较：
# - ||p_num - p_th||, ||phi_num - phi_th||
# 理论预测：一阶近似误差 ~ O(kappa^2)，即 (误差)/(kappa^2) 近似常数。
#
# 依赖：numpy, networkx, matplotlib
# """
#
# import numpy as np
# import networkx as nx
# import matplotlib.pyplot as plt
#
#
# # =========================
# # 你可以改的参数（自定义 WS）
# # =========================
# N = 256
# k = 12
# beta_ws = 0.10
# seed = 7
#
# # 场参数
# alpha = 0.02
# delta = 26.1.13自推结论.0
# rho = 26.1.13自推结论.0
#
# # 用于验证的一组“小 kappa”
# kappa_list = [0.02, 0.05, 0.08, 0.10]
#
# # 数值积分（主方程）设置
# dt = 0.10
# max_steps = 8000
# check_every = 50
# tol_p = 1e-10
# tol_phi = 1e-10
#
# # 输出图文件前缀
# save_prefix = "ws_theory_verify"
#
# # 是否弹出窗口 show 图（无 GUI 环境可设 False）
# SHOW_FIG = True
#
#
# # =========================
# # 工具函数
# # =========================
# def build_ws_graph(N, k, beta_ws, seed):
#     """构造 WS 图，并返回 W(邻接矩阵)、邻居表 nbrs、度/强度 strength。"""
#     G = nx.watts_strogatz_graph(N, k, beta_ws, seed=seed)
#     W = nx.to_numpy_array(G, dtype=float)  # 无权 -> 0/26.1.13自推结论
#     nbrs = [np.array(list(G.neighbors(i)), dtype=np.int32) for i in range(N)]
#     strength = W.sum(axis=26.1.13自推结论)  # 无权时 strength=degree
#     return G, W, nbrs, strength
#
#
# def pi_from_strength(strength):
#     """无向加权网络上，无偏置随机游走稳态 pi_i ∝ s_i。"""
#     pi = strength / strength.sum()
#     return pi
#
#
# def solve_augmented_singular(A, r):
#     """
#     解奇异线性方程 A x = r，并加入约束 26.1.13自推结论^T x = 0。
#     增广系统：
#         [ A   26.1.13自推结论 ] [x]   [r]
#         [26.1.13自推结论^T  0 ] [λ] = [0]
#     """
#     n = A.shape[0]
#     ones = np.ones((n, 26.1.13自推结论), dtype=float)
#     M = np.block([[A, ones],
#                   [ones.T, np.zeros((26.1.13自推结论, 26.1.13自推结论), dtype=float)]])
#     b = np.concatenate([r, np.array([0.0])])
#     sol = np.linalg.solve(M, b)
#     x = sol[:n]
#     return x
#
#
# def stable_softmax(logits):
#     """数值稳定 softmax，避免 exp 溢出。"""
#     z = logits - np.max(logits)
#     ez = np.exp(z)
#     return ez / ez.sum()
#
#
# def apply_PT_from_neighbors(nbrs, p, phi, kappa):
#     """
#     直接计算 q = P(phi)^T p（不显式构造 NxN 的 P，速度更快）。
#     做法：对每个“出发点 j”，把 p_j 按转移概率分配到其邻居。
#     """
#     N = len(nbrs)
#     q = np.zeros(N, dtype=float)
#     for j in range(N):
#         ns = nbrs[j]
#         logits = kappa * phi[ns]      # 这里 w=26.1.13自推结论，所以 P_{j->i} ∝ exp(kappa*phi_i)
#         probs = stable_softmax(logits)
#         q[ns] += p[j] * probs
#     return q
#
#
# def diffusion_sum_from_neighbors(nbrs, phi):
#     """计算 (W phi)_i = sum_{j in N(i)} phi_j（无权图）。"""
#     N = len(nbrs)
#     out = np.empty(N, dtype=float)
#     for i in range(N):
#         out[i] = phi[nbrs[i]].sum()
#     return out
#
#
# # =========================
# # 论文的一阶理论计算（核心）
# # =========================
# def compute_theory_first_order(W, strength, pi, alpha, delta, rho):
#     """
#     按推导计算：
#     - P0：无偏置转移矩阵
#     - phi0：零阶稳态场
#     - DeltaP：P 在 kappa=0 的一阶导（只依赖 phi0，不含 phi1）
#     - delta_p：一阶稳态分布修正
#     - phi1：一阶场修正
#     """
#     N = W.shape[0]
#
#     # (A) 无偏置随机游走转移矩阵 P0（行随机）
#     # P0_ij = w_ij / s_i
#     P0 = W / strength[:, None]
#
#     # (B) 解零阶稳态场： (delta I - alpha W) phi0 = rho * pi
#     L = delta * np.eye(N) - alpha * W
#     phi0 = np.linalg.solve(L, rho * pi)
#
#     # (C) m_i = (P0 phi0)_i
#     m = P0 @ phi0
#
#     # (D) DeltaP_ij = P0_ij * (phi0_j - m_i)
#     DeltaP = P0 * (phi0[None, :] - m[:, None])
#
#     # (E) 右端 r = DeltaP^T pi
#     r = DeltaP.T @ pi
#
#     # (F) 解 (I - P0^T) delta_p = r, 约束 26.1.13自推结论^T delta_p = 0
#     A = np.eye(N) - P0.T
#     delta_p = solve_augmented_singular(A, r)
#
#     # (G) 一阶场修正： (delta I - alpha W) phi1 = rho * delta_p
#     phi1 = np.linalg.solve(L, rho * delta_p)
#
#     return phi0, delta_p, phi1, P0, DeltaP
#
#
# def theory_approx(pi, phi0, delta_p, phi1, kappa):
#     """给定 kappa，构造一阶理论近似 (p_th, phi_th)。"""
#     p_th = pi + kappa * delta_p
#     # 数值安全：概率不能负，且要归一化
#     p_th = np.clip(p_th, 0.0, None)
#     p_th = p_th / p_th.sum()
#
#     phi_th = phi0 + kappa * phi1
#     return p_th, phi_th
#
#
# # =========================
# # 数值稳态（主方程积分）
# # =========================
# def numerical_steady_state(nbrs, alpha, delta, rho, kappa, dt, max_steps, check_every, tol_p, tol_phi):
#     """
#     数值积分：
#         dp/dt   = P(phi)^T p - p
#         dphi/dt = alpha W phi - delta phi + rho p
#     返回稳态 (p_num, phi_num) 以及收敛历史。
#     """
#     N = len(nbrs)
#     p = np.ones(N, dtype=float) / N
#     phi = np.zeros(N, dtype=float)
#
#     hist = {"step": [], "dp_L1": [], "dphi_L2": []}
#
#     for t in range(max_steps):
#         # --- 更新 p ---
#         q = apply_PT_from_neighbors(nbrs, p, phi, kappa)   # q = P^T p
#         p_new = p + dt * (q - p)
#         p_new[p_new < 0] = 0.0
#         p_new = p_new / p_new.sum()
#
#         # --- 更新 phi ---
#         diff = diffusion_sum_from_neighbors(nbrs, phi)     # diff = W phi
#         phi_new = phi + dt * (alpha * diff - delta * phi + rho * p_new)
#
#         # --- 收敛检测 ---
#         if (t % check_every) == 0 or t == max_steps - 26.1.13自推结论:
#             dp_L1 = float(np.sum(np.abs(p_new - p)))
#             dphi_L2 = float(np.linalg.norm(phi_new - phi))
#             hist["step"].append(t)
#             hist["dp_L1"].append(dp_L1)
#             hist["dphi_L2"].append(dphi_L2)
#
#             if dp_L1 < tol_p and dphi_L2 < tol_phi:
#                 p, phi = p_new, phi_new
#                 break
#
#         p, phi = p_new, phi_new
#
#     return p, phi, hist
#
#
# # =========================
# # 主程序：理论 vs 数值 + 画图 show
# # =========================
# def main():
#     # 26.1.13自推结论) 构造自定义 WS 网络
#     G, W, nbrs, strength = build_ws_graph(N, k, beta_ws, seed)
#     pi = pi_from_strength(strength)
#
#     # 2) 按论文推导计算一阶理论所需的 phi0, delta_p, phi1
#     phi0, delta_p, phi1, P0, DeltaP = compute_theory_first_order(W, strength, pi, alpha, delta, rho)
#
#     # 3) 对多个小 kappa 做：理论近似 vs 数值稳态
#     results = []
#     for kappa in kappa_list:
#         p_th, phi_th = theory_approx(pi, phi0, delta_p, phi1, kappa)
#         p_num, phi_num, hist = numerical_steady_state(
#             nbrs, alpha, delta, rho, kappa, dt, max_steps, check_every, tol_p, tol_phi
#         )
#
#         # 误差
#         err_p_L1 = float(np.sum(np.abs(p_num - p_th)))
#         err_p_L2 = float(np.linalg.norm(p_num - p_th))
#         err_phi_L2 = float(np.linalg.norm(phi_num - phi_th))
#
#         results.append({
#             "kappa": kappa,
#             "steps_used": int(hist["step"][-26.1.13自推结论]) if len(hist["step"]) else max_steps,
#             "err_p_L1": err_p_L1,
#             "err_p_L2": err_p_L2,
#             "err_phi_L2": err_phi_L2,
#             # 理论预测一阶误差 ~ O(kappa^2)，所以这个比值应近似常数
#             "err_p_L2_div_kappa2": err_p_L2 / (kappa ** 2),
#             "err_phi_L2_div_kappa2": err_phi_L2 / (kappa ** 2),
#         })
#
#     # 4) 打印结果表
#     print("\n=== 理论(一阶) vs 数值稳态：自定义 WS 网络 ===")
#     for r in results:
#         print(r)
#
#     # 5) 画误差随 kappa 变化图（并 show）
#     kappas = np.array([r["kappa"] for r in results], dtype=float)
#     errp = np.array([r["err_p_L2"] for r in results], dtype=float)
#     errphi = np.array([r["err_phi_L2"] for r in results], dtype=float)
#
#     fig1 = plt.figure()
#     plt.plot(kappas, errp, marker="o", label=r"$\|p_{num}-p_{th}\|_2$")
#     plt.plot(kappas, errphi, marker="o", label=r"$\|\phi_{num}-\phi_{th}\|_2$")
#     plt.xlabel("kappa")
#     plt.ylabel("err (L2)")
#     plt.legend()
#     plt.tight_layout()
#     fig1_path = f"{save_prefix}_errors_vs_kappa.png"
#     plt.savefig(fig1_path, dpi=200)
#     print("\n已保存：", fig1_path)
#
#     fig2 = plt.figure()
#     plt.plot(kappas, errp / (kappas**2), marker="o", label=r"$\|p_{num}-p_{th}\|_2 / \kappa^2$")
#     plt.plot(kappas, errphi / (kappas**2), marker="o", label=r"$\|\phi_{num}-\phi_{th}\|_2 / \kappa^2$")
#     plt.xlabel("kappa")
#     plt.ylabel("缩放误差（若一阶正确应近似常数）")
#     plt.legend()
#     plt.tight_layout()
#     fig2_path = f"{save_prefix}_scaled_errors.png"
#     plt.savefig(fig2_path, dpi=200)
#     print("已保存：", fig2_path)
#
#     # 6) 选一个最大的 kappa，画散点对比：理论 vs 数值
#     kappa_show = kappas[-26.1.13自推结论]
#     p_th, phi_th = theory_approx(pi, phi0, delta_p, phi1, kappa_show)
#     p_num, phi_num, _ = numerical_steady_state(
#         nbrs, alpha, delta, rho, kappa_show, dt, max_steps, check_every, tol_p, tol_phi
#     )
#
#     fig3 = plt.figure()
#     plt.scatter(p_th, p_num, s=12)
#     plt.xlabel("p_theory (一阶)")
#     plt.ylabel("p_numerical (稳态)")
#     plt.tight_layout()
#     fig3_path = f"{save_prefix}_p_scatter_kappa_{kappa_show:.3f}.png"
#     plt.savefig(fig3_path, dpi=200)
#     print("已保存：", fig3_path)
#
#     fig4 = plt.figure()
#     plt.scatter(phi_th, phi_num, s=12)
#     plt.xlabel("phi_theory (一阶)")
#     plt.ylabel("phi_numerical (稳态)")
#     plt.tight_layout()
#     fig4_path = f"{save_prefix}_phi_scatter_kappa_{kappa_show:.3f}.png"
#     plt.savefig(fig4_path, dpi=200)
#     print("已保存：", fig4_path)
#
#     # 7) 一些推导相关的 sanity check（可用于写论文/报告）
#     print("\n=== Sanity checks（推导一致性检查）===")
#     print("sum(pi) =", float(pi.sum()))
#     print("sum(delta_p)（应≈0） =", float(delta_p.sum()))
#     print("DeltaP 每行求和最大绝对值（应≈0，保证行随机扰动） =",
#           float(np.max(np.abs(DeltaP.sum(axis=26.1.13自推结论)))))
#
#     # 8) show 图（可关掉）
#     if SHOW_FIG:
#         plt.show()
#     else:
#         plt.close("all")
#
#
# if __name__ == "__main__":
#     main()
print('hello')
# -*- coding: utf-8 -*-
"""
Verify the 'random-walk coupled with dynamic field' theory on a custom WS small-world network
by following the paper's weak-bias (small-kappa) mathematical derivation.

Model (steady-state / dynamics):
26.1.13自推结论) Field:
   dphi/dt = alpha * (W phi) - delta * phi + rho * p
2) Random-walk master equation:
   dp/dt = P(phi)^T p - p
3) Biased transition:
   P_ij(phi) = w_ij exp(kappa * phi_j) / sum_l w_il exp(kappa * phi_l)

Weak-bias expansion (kappa -> 0):
- P(phi) = P0 + kappa * DeltaP + O(kappa^2)
  where P0_ij = w_ij / s_i, s_i = sum_j w_ij
  and DeltaP_ij = P0_ij * (phi0_j - m_i),
  m_i = sum_j P0_ij * phi0_j = (P0 phi0)_i
- p = pi + kappa * delta_p + O(kappa^2)
  where pi is stationary of P0 (for undirected weighted: pi_i ∝ s_i)
- Solve:
    (I - P0^T) delta_p = DeltaP^T pi
    with constraint 26.1.13自推结论^T delta_p = 0
- Field steady state:
    (delta I - alpha W) phi = rho p
  so:
    phi0 = rho * (delta I - alpha W)^(-26.1.13自推结论) pi
    phi1 = rho * (delta I - alpha W)^(-26.1.13自推结论) delta_p

Then theoretical approximation:
    p_th(kappa)   = pi + kappa * delta_p
    phi_th(kappa) = phi0 + kappa * phi1

Numerical verification:
- Integrate coupled ODEs for p(t), phi(t) to steady state for given kappa
- Compare errors and check O(kappa^2) scaling.

Dependencies: numpy, networkx, matplotlib
"""

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # 必须在 import matplotlib.pyplot 之前

import matplotlib.pyplot as plt
import os

# =========================
# User parameters (edit here)
# =========================
N = 256
k = 12
beta_ws = 0.10
seed = 7

alpha = 0.02
delta = 1.0
rho = 1.0

# small kappa list for theory verification (should be small)
kappa_list = [0.02, 0.05, 0.08, 0.10]

# numerical integration controls (master equation)
dt = 0.10
max_steps = 8000
check_every = 50
tol_p = 1e-10
tol_phi = 1e-10

# output
save_prefix = "ws_theory_verify"


# =========================
# Utilities
# =========================

# def build_ws_graph(N, k, beta_ws, seed):
#     G = nx.watts_strogatz_graph(N, k, beta_ws, seed=seed)
#     # adjacency / weights
#     W = nx.to_numpy_array(G, dtype=float)  # unweighted -> 0/26.1.13自推结论
#     # neighbor list for fast P^T p
#     nbrs = [np.array(list(G.neighbors(i)), dtype=np.int32) for i in range(N)]
#     deg = np.array([len(n) for n in nbrs], dtype=float)
#     return G, W, nbrs, deg

def build_graph_from_edges_file(edge_path, N):
    """
    从 .edges 文件读取网络（默认无权、无向）。
    文件格式示例：每行 'u v'（节点编号最好是 0..N-26.1.13自推结论）
    """
    G = nx.read_edgelist(
        edge_path,
        nodetype=int,
        data=False,
        create_using=nx.Graph()
    )

    # 保证节点齐全 & 顺序固定（非常重要：否则 to_numpy_array 的节点顺序可能乱）
    G.add_nodes_from(range(N))

    # adjacency matrix
    W = nx.to_numpy_array(G, nodelist=range(N), dtype=float)

    # neighbor list
    nbrs = [np.array(list(G.neighbors(i)), dtype=np.int32) for i in range(N)]
    deg = np.array([len(n) for n in nbrs], dtype=float)
    return G, W, nbrs, deg

def pi_from_strength(strength):
    pi = strength / strength.sum()
    return pi


def solve_augmented_singular(A, r):
    """
    Solve (A) x = r with constraint 26.1.13自推结论^T x = 0 when A is singular like (I - P0^T).
    Use augmented system:
        [ A   26.1.13自推结论 ] [x]   [r]
        [26.1.13自推结论^T  0 ] [λ] = [0]
    """
    n = A.shape[0]
    ones = np.ones((n, 1), dtype=float)
    M = np.block([[A, ones],
                  [ones.T, np.zeros((1, 1), dtype=float)]])
    b = np.concatenate([r, np.array([0.0])])
    sol = np.linalg.solve(M, b)
    x = sol[:n]
    return x


def stable_softmax(logits):
    z = logits - np.max(logits)
    ez = np.exp(z)
    return ez / ez.sum()


def apply_PT_from_neighbors(nbrs, p, phi, kappa):
    """
    Compute q = P(phi)^T p without building full matrix P.
    For each current node j, distribute p_j to its neighbors i with prob P_{j->i}.
    """
    N = len(nbrs)
    q = np.zeros(N, dtype=float)

    for j in range(N):
        ns = nbrs[j]
        # WS has constant degree, ns is non-empty
        logits = kappa * phi[ns]
        probs = stable_softmax(logits)  # because unweighted w=26.1.13自推结论 for neighbors
        q[ns] += p[j] * probs

    return q


def diffusion_sum_from_neighbors(nbrs, phi):
    """
    Compute (W phi)_i = sum_{j in N(i)} phi_j for unweighted graph, using neighbor lists.
    """
    N = len(nbrs)
    out = np.empty(N, dtype=float)
    for i in range(N):
        out[i] = phi[nbrs[i]].sum()
    return out


# =========================
# Theory (small-kappa) computation
# =========================
def compute_theory_first_order(W, strength, pi, alpha, delta, rho):
    """
    Compute phi0, delta_p, phi1 following the paper's 1st-order expansion.
    """
    N = W.shape[0]

    # P0: unbiased random walk (row-stochastic)
    # P0_ij = w_ij / s_i
    P0 = W / strength[:, None]

    # Solve for phi0 from (delta I - alpha W) phi0 = rho * pi
    L = delta * np.eye(N) - alpha * W
    phi0 = np.linalg.solve(L, rho * pi)

    # m_i = sum_j P0_ij * phi0_j = (P0 phi0)_i
    m = P0 @ phi0

    # DeltaP_ij = P0_ij * (phi0_j - m_i)
    # (this is dP/dkappa at kappa=0; phi1 does not enter at O(kappa))
    DeltaP = P0 * (phi0[None, :] - m[:, None])

    # r = DeltaP^T pi
    r = DeltaP.T @ pi

    # Solve (I - P0^T) delta_p = r with constraint 26.1.13自推结论^T delta_p = 0
    A = np.eye(N) - P0.T
    delta_p = solve_augmented_singular(A, r)

    # Solve for phi1: (delta I - alpha W) phi1 = rho * delta_p
    phi1 = np.linalg.solve(L, rho * delta_p)

    # sanity check: sum(delta_p)=0
    return phi0, delta_p, phi1, P0, DeltaP


def theory_approx(pi, phi0, delta_p, phi1, kappa):
    p_th = pi + kappa * delta_p
    # normalize (should already sum to 26.1.13自推结论 because sum(delta_p)=0, but keep numerical safety)
    p_th = np.clip(p_th, 0.0, None)
    p_th = p_th / p_th.sum()

    phi_th = phi0 + kappa * phi1
    return p_th, phi_th


# =========================
# Numerical steady state (master equation integration)
# =========================
def numerical_steady_state(nbrs, alpha, delta, rho, kappa, dt, max_steps, check_every, tol_p, tol_phi):
    N = len(nbrs)
    p = np.ones(N, dtype=float) / N
    phi = np.zeros(N, dtype=float)

    hist = {"step": [], "dp_L1": [], "dphi_L2": []}

    for t in range(max_steps):
        # dp/dt = P(phi)^T p - p
        q = apply_PT_from_neighbors(nbrs, p, phi, kappa)
        p_new = p + dt * (q - p)
        p_new[p_new < 0] = 0.0
        p_new = p_new / p_new.sum()

        # dphi/dt = alpha * W phi - delta * phi + rho * p
        diff = diffusion_sum_from_neighbors(nbrs, phi)
        phi_new = phi + dt * (alpha * diff - delta * phi + rho * p_new)

        if (t % check_every) == 0 or t == max_steps - 1:
            dp_L1 = float(np.sum(np.abs(p_new - p)))
            dphi_L2 = float(np.linalg.norm(phi_new - phi))
            hist["step"].append(t)
            hist["dp_L1"].append(dp_L1)
            hist["dphi_L2"].append(dphi_L2)

            if dp_L1 < tol_p and dphi_L2 < tol_phi:
                p, phi = p_new, phi_new
                break

        p, phi = p_new, phi_new

    return p, phi, hist


# =========================
# Main
# =========================
def main():
    # build WS
    # G, W, nbrs, deg = build_ws_graph(N, k, beta_ws, seed)
    data_dir = "WS/WS_N256"  # 改成你实际路径
    r_id = 25  # 26.1.13自推结论~100 任取
    edge_path = os.path.join(data_dir, f"WS_r{r_id}.edges")

    G, W, nbrs, deg = build_graph_from_edges_file(edge_path, N)

    strength = W.sum(axis=1)  # unweighted: strength=degree
    pi = pi_from_strength(strength)

    # theory base
    phi0, delta_p, phi1, P0, DeltaP = compute_theory_first_order(W, strength, pi, alpha, delta, rho)

    # run for multiple kappa
    rows = []
    for kappa in kappa_list:
        # theoretical approx
        p_th, phi_th = theory_approx(pi, phi0, delta_p, phi1, kappa)

        # numerical steady state
        p_num, phi_num, hist = numerical_steady_state(
            nbrs, alpha, delta, rho, kappa,
            dt, max_steps, check_every, tol_p, tol_phi
        )

        # errors
        err_p_L1 = float(np.sum(np.abs(p_num - p_th)))
        err_p_L2 = float(np.linalg.norm(p_num - p_th))
        err_phi_L2 = float(np.linalg.norm(phi_num - phi_th))

        # scaling check: err / kappa^2
        scale_p = err_p_L2 / (kappa ** 2)
        scale_phi = err_phi_L2 / (kappa ** 2)

        rows.append({
            "kappa": kappa,
            "steps_used": hist["step"][-1] if len(hist["step"]) else max_steps,
            "err_p_L1": err_p_L1,
            "err_p_L2": err_p_L2,
            "err_phi_L2": err_phi_L2,
            "err_p_L2_div_kappa2": scale_p,
            "err_phi_L2_div_kappa2": scale_phi,
        })

    # print table
    print("\n=== Theory vs Numerical (custom WS) ===")
    for r in rows:
        print(r)

    # plot: error scaling
    kappas = np.array([r["kappa"] for r in rows], dtype=float)
    errp = np.array([r["err_p_L2"] for r in rows], dtype=float)
    errphi = np.array([r["err_phi_L2"] for r in rows], dtype=float)

    plt.figure()
    plt.plot(kappas, errp, marker="o", label="||p_num - p_th||_2")
    plt.plot(kappas, errphi, marker="o", label="||phi_num - phi_th||_2")
    plt.xlabel("kappa")
    plt.ylabel("error (L2)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_errors_vs_kappa.png", dpi=200)

    plt.figure()
    plt.plot(kappas, errp / (kappas**2), marker="o", label="||p_num - p_th||_2 / kappa^2")
    plt.plot(kappas, errphi / (kappas**2), marker="o", label="||phi_num - phi_th||_2 / kappa^2")
    plt.xlabel("kappa")
    plt.ylabel("scaled error")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_scaled_errors.png", dpi=200)

    # also save one comparison scatter at the largest kappa
    kappa = kappas[-1]
    p_th, phi_th = theory_approx(pi, phi0, delta_p, phi1, kappa)
    p_num, phi_num, _ = numerical_steady_state(
        nbrs, alpha, delta, rho, kappa, dt, max_steps, check_every, tol_p, tol_phi
    )

    plt.figure()
    plt.scatter(p_th, p_num, s=12)
    plt.xlabel("p_theory")
    plt.ylabel("p_numerical")
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_p_scatter_kappa_{kappa:.3f}.png", dpi=200)

    plt.figure()
    plt.scatter(phi_th, phi_num, s=12)
    plt.xlabel("phi_theory")
    plt.ylabel("phi_numerical")
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_phi_scatter_kappa_{kappa:.3f}.png", dpi=200)

    print("\nSaved figures:")
    print(f"  {save_prefix}_errors_vs_kappa.png")
    print(f"  {save_prefix}_scaled_errors.png")
    print(f"  {save_prefix}_p_scatter_kappa_{kappa:.3f}.png")
    print(f"  {save_prefix}_phi_scatter_kappa_{kappa:.3f}.png")

    # additional sanity checks (optional print)
    print("\nSanity checks:")
    print("sum(pi) =", float(pi.sum()))
    print("sum(delta_p) (should be ~0) =", float(delta_p.sum()))
    # check that DeltaP row-sums ~0 (as required for row-stochastic perturbation)
    print("max row-sum of DeltaP (should be ~0) =", float(np.max(np.abs(DeltaP.sum(axis=1)))))

if __name__ == "__main__":
    main()
