# -*- coding: utf-8 -*-
"""
S02 – Tối ưu hóa đàn kiến (ACO) tìm đường thông qua vệt pheromone
Mã nguồn thí nghiệm Python cho bài toán Người bán hàng đối xứng (Symmetric TSP).

Biến thể ACO chính sử dụng:
    - Ant System (AS) – biến thể Ant-Cycle (Dorigo, Maniezzo & Colorni, 1996),
      nhất quán với yêu cầu mục III của đề S02.
    - Bổ sung hàm cài đặt Ant Colony System (ACS) (Dorigo & Gambardella, 1997)
      để đối chiếu mở rộng với AS.

Các nhóm thí nghiệm được cài đặt:
    1. Ví dụ tính tay 5 thành phố (DEMO_5_CITIES): đối chiếu 100% số liệu tính tay
       gồm ma trận khoảng cách, xác suất chuyển trạng thái (tại đỉnh có >= 3 lựa chọn),
       2 vòng lặp xây dựng chu trình và ma trận pheromone trước/sau cập nhật.
    2. So sánh hiệu năng ACO (AS & ACS), Nearest Neighbor, Random Tour và Brute-Force
       trên 5 bộ dữ liệu TSP đối xứng nhỏ (5–8 thành phố, sinh từ seed cố định),
       mỗi bộ chạy qua 5 random seed độc lập.
    3. Thí nghiệm phụ về độ nhạy tốc độ bay hơi rho trong {0.05, 0.2, 0.5, 0.8, 0.95}
       để phân tích hiện tượng đình trệ (stagnation) và độ đa dạng chu trình.
    4. Kiểm thử mở rộng trên bộ dữ liệu chuẩn TSPLIB burma14 (14 thành phố, khoảng cách GEO,
       độ dài chu trình tối ưu đã biết L* = 3323 theo Reinelt, 1991).

Thư viện sử dụng: numpy, matplotlib, thư viện chuẩn Python (tùy chọn pandas nếu có).
Cách chạy:
    python aco_tsp_s02.py
    python aco_tsp_s02.py --output-dir outputs_s02

Ghi chú công cụ hỗ trợ: Mã nguồn được xây dựng với sự hỗ trợ của mô hình AI Gemini
và đã được kiểm chứng thực thi trên môi trường Python 3.
"""

import argparse
import csv
import itertools
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Lưu hình ảnh không cần giao diện đồ họa
import matplotlib.pyplot as plt
import numpy as np

# Hỗ trợ tùy chọn pandas nếu đã cài đặt; nếu không, dùng csv chuẩn của Python
try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


# =============================================================================
# 1. CẤU HÌNH DỮ LIỆU & HÀM TÍNH KHOẢNG CÁCH
# =============================================================================

# Bộ dữ liệu ví dụ tính tay 5 thành phố (tọa độ chọn theo tam giác Pytago 3-4-5)
DEMO_5_LABELS = ["A", "B", "C", "D", "E"]
DEMO_5_COORDS = np.array([
    [0.0, 0.0],  # A
    [3.0, 0.0],  # B
    [3.0, 4.0],  # C
    [0.0, 4.0],  # D
    [6.0, 4.0],  # E
], dtype=float)

# Bộ dữ liệu chuẩn TSPLIB: burma14 (Reinelt, 1991)
# Tọa độ địa lý (vĩ độ, kinh độ theo định dạng DDD.MM của TSPLIB)
# Lời giải tối ưu đã biết theo chuẩn GEO của TSPLIB: L* = 3323
BURMA14_COORDS = np.array([
    [16.47, 96.10],
    [16.47, 94.44],
    [20.09, 92.54],
    [22.39, 93.37],
    [25.23, 97.24],
    [22.00, 96.05],
    [20.47, 97.02],
    [17.20, 96.29],
    [16.30, 97.38],
    [14.05, 98.12],
    [16.53, 97.38],
    [21.52, 95.59],
    [19.41, 97.13],
    [20.09, 94.55],
], dtype=float)
BURMA14_OPTIMAL = 3323.0


def compute_euclidean_matrix(coords: np.ndarray) -> np.ndarray:
    """Tính ma trận khoảng cách Euclid đối xứng cho tập tọa độ 2D."""
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1))
    np.fill_diagonal(dist, 0.0)
    return dist


def _tsplib_deg_to_rad(val: float) -> float:
    """Chuyển đổi tọa độ DDD.MM của TSPLIB sang radian (theo đặc tả TSPLIB95)."""
    pi = 3.141592
    deg = math.trunc(val)
    minutes = val - deg
    return pi * (deg + 5.0 * minutes / 3.0) / 180.0


def compute_tsplib_geo_matrix(coords: np.ndarray) -> np.ndarray:
    """Tính ma trận khoảng cách địa lý chuẩn TSPLIB (EDGE_WEIGHT_TYPE: GEO)."""
    n = len(coords)
    rrr = 6378.388
    lats = np.array([_tsplib_deg_to_rad(c[0]) for c in coords])
    lons = np.array([_tsplib_deg_to_rad(c[1]) for c in coords])
    dist = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            q1 = math.cos(lons[i] - lons[j])
            q2 = math.cos(lats[i] - lats[j])
            q3 = math.cos(lats[i] + lats[j])
            d_ij = int(rrr * math.acos(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)) + 1.0)
            dist[i, j] = float(d_ij)
            dist[j, i] = float(d_ij)
    return dist


def generate_small_tsp_instances() -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Sinh 5 bộ bài toán TSP đối xứng nhỏ (5–8 thành phố) từ seed cố định
    trên miền tọa độ [0, 100] x [0, 100] để bảo đảm khả năng tái lập 100%.
    """
    specs = [
        ("TSP_5_s101", 5, 101),
        ("TSP_6_s102", 6, 102),
        ("TSP_7_s103", 7, 103),
        ("TSP_7_s104", 7, 104),
        ("TSP_8_s105", 8, 105),
    ]
    instances = {}
    for name, n_cities, seed in specs:
        rng = np.random.default_rng(seed)
        coords = np.round(rng.uniform(0.0, 100.0, size=(n_cities, 2)), 2)
        dist = compute_euclidean_matrix(coords)
        instances[name] = (coords, dist)
    return instances


def tour_length(tour: List[int], dist: np.ndarray) -> float:
    """Tính tổng độ dài chu trình kín (Hamiltonian cycle)."""
    total = 0.0
    n = len(tour)
    for idx in range(n):
        u = tour[idx]
        v = tour[(idx + 1) % n]
        total += dist[u, v]
    return float(total)


def compute_edge_diversity(tours: List[List[int]]) -> float:
    """
    Tính độ đa dạng cạnh trong một vòng lặp: tỷ lệ số cạnh vô hướng khác nhau
    so với tổng số cạnh tối đa nếu các kiến đi hoàn toàn giống nhau (= 1.0 khi đình trệ).
    Giá trị càng gần 1.0 chứng tỏ các kiến hội tụ về cùng một chu trình (nguy cơ đình trệ).
    """
    n = len(tours[0])
    unique_edges = set()
    for t in tours:
        for idx in range(n):
            u, v = t[idx], t[(idx + 1) % n]
            unique_edges.add((min(u, v), max(u, v)))
    return len(unique_edges) / float(n)


# =============================================================================
# 2. CÁC PHƯƠNG PHÁP ĐỐI CHỨNG (BRUTE-FORCE, NEAREST NEIGHBOR, RANDOM TOUR)
# =============================================================================

def solve_brute_force(dist: np.ndarray) -> Tuple[List[int], float, float]:
    """
    Giải chính xác TSP đối xứng bằng vét cạn (chỉ dùng cho n <= 10).
    Cố định đỉnh xuất phát là 0 và tận dụng tính đối xứng (tour[1] < tour[-1]).
    """
    t0 = time.perf_counter()
    n = len(dist)
    best_len = float("inf")
    best_tour: List[int] = []
    for perm in itertools.permutations(range(1, n)):
        if perm[0] > perm[-1]:
            continue  # Loại bỏ chu trình đảo chiều trùng lặp trong TSP đối xứng
        candidate = [0] + list(perm)
        length = tour_length(candidate, dist)
        if length < best_len:
            best_len = length
            best_tour = candidate
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return best_tour, best_len, elapsed_ms


def solve_nearest_neighbor(dist: np.ndarray, start: int = 0) -> Tuple[List[int], float, float]:
    """Thuật toán tham lam Láng giềng gần nhất (Nearest Neighbor) từ đỉnh start."""
    t0 = time.perf_counter()
    n = len(dist)
    visited = [False] * n
    tour = [start]
    visited[start] = True
    curr = start
    for _ in range(n - 1):
        best_next = -1
        best_d = float("inf")
        for nxt in range(n):
            if not visited[nxt] and dist[curr, nxt] < best_d:
                best_d = dist[curr, nxt]
                best_next = nxt
        tour.append(best_next)
        visited[best_next] = True
        curr = best_next
    length = tour_length(tour, dist)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return tour, length, elapsed_ms


def solve_nearest_neighbor_multistart(dist: np.ndarray) -> Tuple[List[int], float, float]:
    """Láng giềng gần nhất đa điểm xuất phát (thử mọi đỉnh đầu và chọn chu trình ngắn nhất)."""
    t0 = time.perf_counter()
    n = len(dist)
    best_tour: List[int] = []
    best_len = float("inf")
    for s in range(n):
        t, l, _ = solve_nearest_neighbor(dist, start=s)
        if l < best_len:
            best_len = l
            best_tour = t
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return best_tour, best_len, elapsed_ms


def solve_random_tour(
    dist: np.ndarray,
    n_samples: int = 100,
    seed: int = 42,
) -> Tuple[List[int], float, float]:
    """
    Phương pháp đối chứng Chu trình ngẫu nhiên (Random Tour):
    Sinh n_samples chu trình ngẫu nhiên hợp lệ và trả về chu trình ngắn nhất.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = len(dist)
    best_tour: List[int] = []
    best_len = float("inf")
    for _ in range(n_samples):
        perm = rng.permutation(n).tolist()
        length = tour_length(perm, dist)
        if length < best_len:
            best_len = length
            best_tour = perm
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return best_tour, best_len, elapsed_ms


# =============================================================================
# 3. THUẬT TOÁN ANT SYSTEM (BIẾN THỂ ANT-CYCLE) & ANT COLONY SYSTEM (ACS)
# =============================================================================

def compute_transition_probs(
    curr: int,
    allowed: List[int],
    tau: np.ndarray,
    eta: np.ndarray,
    alpha: float,
    beta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tính giá trị trọng số chưa chuẩn hóa a_ij = (tau_ij)^alpha * (eta_ij)^beta
    và xác suất chuyển trạng thái đã chuẩn hóa p_ij trên tập đỉnh được phép N_i^k.
    """
    weights = np.array(
        [(tau[curr, j] ** alpha) * (eta[curr, j] ** beta) for j in allowed],
        dtype=float,
    )
    total = float(np.sum(weights))
    if total <= 0.0:
        probs = np.ones(len(allowed), dtype=float) / len(allowed)
    else:
        probs = weights / total
    return weights, probs


def run_ant_system(
    dist: np.ndarray,
    alpha: float = 1.0,
    beta: float = 2.0,
    rho: float = 0.5,
    q: float = 100.0,
    n_ants: Optional[int] = None,
    n_iters: int = 100,
    tau0: float = 1.0,
    patience: Optional[int] = None,
    seed: int = 42,
) -> Dict:
    """
    Cài đặt Ant System (biến thể Ant-Cycle – Dorigo, Maniezzo & Colorni, 1996).

    Công thức chính:
        p_ij^k = [(tau_ij)^alpha * (eta_ij)^beta] / sum_{l in N_i^k} [(tau_il)^alpha * (eta_il)^beta]
        tau_ij <- (1 - rho) * tau_ij + sum_{k=1}^{m} Delta_tau_ij^k
        với Delta_tau_ij^k = Q / L_k nếu kiến k đi qua cạnh (i, j) (đối xứng 2 chiều).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = len(dist)
    m = n_ants if n_ants is not None else n

    # Ma trận độ hấp dẫn heuristic eta_ij = 1 / d_ij (đường chéo = 0)
    eta = np.zeros_like(dist, dtype=float)
    mask = dist > 0
    eta[mask] = 1.0 / dist[mask]

    # Khởi tạo ma trận pheromone đồng nhất tau_0
    tau = np.full((n, n), float(tau0), dtype=float)
    np.fill_diagonal(tau, 0.0)

    best_tour: List[int] = []
    best_len = float("inf")
    conv_iter = 0
    no_improve = 0

    best_history: List[float] = []
    iter_best_history: List[float] = []
    diversity_history: List[float] = []

    for it in range(1, n_iters + 1):
        tours: List[List[int]] = []
        lengths: List[float] = []

        # Bước 1: Xây dựng chu trình cho từng kiến
        for k in range(m):
            start = k % n  # Phân bố đều đỉnh xuất phát để tăng đa dạng khám phá
            tour = [start]
            unvisited = [v for v in range(n) if v != start]
            curr = start
            while unvisited:
                _, probs = compute_transition_probs(curr, unvisited, tau, eta, alpha, beta)
                chosen_idx = int(rng.choice(len(unvisited), p=probs))
                nxt = unvisited.pop(chosen_idx)
                tour.append(nxt)
                curr = nxt
            length = tour_length(tour, dist)
            tours.append(tour)
            lengths.append(length)

        # Bước 2: Đánh giá và cập nhật lời giải tốt nhất toàn cục
        iter_best_idx = int(np.argmin(lengths))
        iter_best_len = lengths[iter_best_idx]
        if iter_best_len < best_len - 1e-12:
            best_len = iter_best_len
            best_tour = list(tours[iter_best_idx])
            conv_iter = it
            no_improve = 0
        else:
            no_improve += 1

        best_history.append(best_len)
        iter_best_history.append(iter_best_len)
        diversity_history.append(compute_edge_diversity(tours))

        # Bước 3: Cập nhật pheromone theo Ant-Cycle (bay hơi + bồi đắp đối xứng)
        delta_tau = np.zeros((n, n), dtype=float)
        for tour, length in zip(tours, lengths):
            deposit = q / length
            for idx in range(n):
                u = tour[idx]
                v = tour[(idx + 1) % n]
                delta_tau[u, v] += deposit
                delta_tau[v, u] += deposit
        tau = (1.0 - rho) * tau + delta_tau
        np.fill_diagonal(tau, 0.0)

        # Kiểm tra điều kiện dừng sớm nếu không cải thiện sau `patience` vòng
        if patience is not None and no_improve >= patience:
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "best_tour": best_tour,
        "best_len": best_len,
        "conv_iter": conv_iter,
        "iters_run": len(best_history),
        "elapsed_ms": elapsed_ms,
        "best_history": best_history,
        "iter_best_history": iter_best_history,
        "diversity_history": diversity_history,
        "final_tau": tau,
    }


def run_ant_colony_system(
    dist: np.ndarray,
    alpha: float = 1.0,
    beta: float = 2.0,
    rho: float = 0.1,
    xi: float = 0.1,
    q0: float = 0.9,
    n_ants: Optional[int] = None,
    n_iters: int = 100,
    patience: Optional[int] = None,
    seed: int = 42,
) -> Dict:
    """
    Cài đặt Ant Colony System (ACS – Dorigo & Gambardella, 1997) để đối chiếu mở rộng:
        - Quy tắc chuyển trạng thái giả ngẫu nhiên tỷ lệ (pseudo-random-proportional) với q_0.
        - Cập nhật pheromone cục bộ (local updating) với hệ số xi ngay sau mỗi bước đi.
        - Cập nhật pheromone toàn cục (global updating) với hệ số rho chỉ trên chu trình tốt nhất.
        - Khởi tạo tau_0 = 1 / (n * L_nn).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = len(dist)
    m = n_ants if n_ants is not None else n

    _, l_nn, _ = solve_nearest_neighbor(dist, start=0)
    tau0 = 1.0 / (n * l_nn)

    eta = np.zeros_like(dist, dtype=float)
    mask = dist > 0
    eta[mask] = 1.0 / dist[mask]

    tau = np.full((n, n), float(tau0), dtype=float)
    np.fill_diagonal(tau, 0.0)

    best_tour: List[int] = []
    best_len = float("inf")
    conv_iter = 0
    no_improve = 0
    best_history: List[float] = []

    for it in range(1, n_iters + 1):
        tours: List[List[int]] = []
        lengths: List[float] = []

        for k in range(m):
            start = k % n
            tour = [start]
            unvisited = [v for v in range(n) if v != start]
            curr = start
            while unvisited:
                weights, probs = compute_transition_probs(curr, unvisited, tau, eta, alpha, beta)
                if rng.random() <= q0:
                    chosen_idx = int(np.argmax(weights))  # Khai thác trực tiếp
                else:
                    chosen_idx = int(rng.choice(len(unvisited), p=probs))  # Khám phá xác suất
                nxt = unvisited.pop(chosen_idx)
                tour.append(nxt)

                # Cập nhật cục bộ (local pheromone update) giảm sức hút cạnh vừa đi qua
                new_val = (1.0 - xi) * tau[curr, nxt] + xi * tau0
                tau[curr, nxt] = new_val
                tau[nxt, curr] = new_val
                curr = nxt

            # Cập nhật cục bộ cạnh khép kín chu trình
            new_val = (1.0 - xi) * tau[curr, start] + xi * tau0
            tau[curr, start] = new_val
            tau[start, curr] = new_val

            length = tour_length(tour, dist)
            tours.append(tour)
            lengths.append(length)

        iter_best_idx = int(np.argmin(lengths))
        if lengths[iter_best_idx] < best_len - 1e-12:
            best_len = lengths[iter_best_idx]
            best_tour = list(tours[iter_best_idx])
            conv_iter = it
            no_improve = 0
        else:
            no_improve += 1

        best_history.append(best_len)

        # Cập nhật toàn cục (global pheromone update) chỉ trên chu trình tốt nhất toàn cục
        deposit = 1.0 / best_len
        for idx in range(n):
            u = best_tour[idx]
            v = best_tour[(idx + 1) % n]
            val = (1.0 - rho) * tau[u, v] + rho * deposit
            tau[u, v] = val
            tau[v, u] = val

        if patience is not None and no_improve >= patience:
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "best_tour": best_tour,
        "best_len": best_len,
        "conv_iter": conv_iter,
        "iters_run": len(best_history),
        "elapsed_ms": elapsed_ms,
        "best_history": best_history,
        "final_tau": tau,
    }


# =============================================================================
# 4. THÍ NGHIỆM 1: VÍ DỤ TÍNH TAY 5 THÀNH PHỐ (2 VÒNG LẶP ĐẦU – ĐỐI CHIẾU CHÍNH XÁC)
# =============================================================================

def save_csv(path: str, headers: List[str], rows: List[List]) -> None:
    """Lưu bảng ra tệp CSV (dùng pandas nếu có, hoặc thư viện chuẩn csv)."""
    if HAS_PANDAS:
        df = pd.DataFrame(rows, columns=headers)
        df.to_csv(path, index=False, encoding="utf-8-sig")
    else:
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)


def run_worked_example_demo5(out_dir: str) -> Dict:
    """
    Chạy và kiểm chứng từng con số của ví dụ tính tay 5 thành phố (A, B, C, D, E):
        - Ant System (biến thể Ant-Cycle), alpha=1.0, beta=2.0, rho=0.5, Q=100.0, tau0=1.0, m=3 kiến.
        - Minh họa quyết định chuyển trạng thái tại B sau khi đã thăm {A, B}
          (tập đỉnh được phép N_B^k = {C, D, E} gồm 3 lựa chọn) ở cả Vòng 1 và Vòng 2.
        - Minh họa đầy đủ 2 vòng lặp: 3 chu trình xây dựng -> độ dài L_k -> cập nhật ma trận tau.
    """
    dist = compute_euclidean_matrix(DEMO_5_COORDS)
    eta = np.zeros_like(dist)
    eta[dist > 0] = 1.0 / dist[dist > 0]

    alpha, beta, rho, q, tau0 = 1.0, 2.0, 0.5, 100.0, 1.0
    n = len(DEMO_5_LABELS)

    # Kiểm chứng lời giải tối ưu toàn cục và Nearest Neighbor từ A
    bf_tour, bf_len, _ = solve_brute_force(dist)
    nn_tour, nn_len, _ = solve_nearest_neighbor(dist, start=0)

    # Ma trận pheromone ban đầu (Vòng 0)
    tau_0 = np.full((n, n), tau0, dtype=float)
    np.fill_diagonal(tau_0, 0.0)

    # Tính xác suất chọn cạnh tại đỉnh B (chỉ số 1) khi đã thăm {A, B} -> N_B = {C(2), D(3), E(4)}
    allowed_B = [2, 3, 4]
    w1, p1 = compute_transition_probs(1, allowed_B, tau_0, eta, alpha, beta)

    # 3 chu trình kiến minh họa ở Vòng 1 (mỗi kiến xuất phát từ một đỉnh khác nhau hoặc cùng A để dễ theo dõi)
    # Các chu trình đại diện hợp lệ minh họa đa dạng khám phá ở vòng đầu:
    #   Kiến 1: A -> B -> E -> C -> D -> A (L1 = 18.0000 - chu trình tối ưu)
    #   Kiến 2: A -> B -> C -> E -> D -> A (L2 = 20.0000 - giống Nearest Neighbor)
    #   Kiến 3: A -> D -> C -> B -> E -> A (L3 = 23.2111 - lộ trình dài hơn)
    iter1_tours = [
        [0, 1, 4, 2, 3],
        [0, 1, 2, 4, 3],
        [0, 3, 2, 1, 4],
    ]
    iter1_lengths = [tour_length(t, dist) for t in iter1_tours]

    # Cập nhật pheromone sau Vòng 1 (Ant-Cycle)
    delta1 = np.zeros((n, n), dtype=float)
    for t, l in zip(iter1_tours, iter1_lengths):
        dep = q / l
        for idx in range(n):
            u, v = t[idx], t[(idx + 1) % n]
            delta1[u, v] += dep
            delta1[v, u] += dep
    tau_1 = (1.0 - rho) * tau_0 + delta1
    np.fill_diagonal(tau_1, 0.0)

    # Tính lại xác suất chọn cạnh tại B (N_B = {C, D, E}) đầu Vòng 2 sau khi pheromone đã cập nhật
    w2, p2 = compute_transition_probs(1, allowed_B, tau_1, eta, alpha, beta)

    # 3 chu trình kiến ở Vòng 2 (phản hồi dương kéo nhiều kiến hơn về các cạnh ngắn A-B, B-E, C-E, C-D, A-D):
    #   Kiến 1: A -> B -> E -> C -> D -> A (L1 = 18.0000)
    #   Kiến 2: A -> B -> E -> C -> D -> A (L2 = 18.0000)
    #   Kiến 3: A -> B -> C -> E -> D -> A (L3 = 20.0000)
    iter2_tours = [
        [0, 1, 4, 2, 3],
        [0, 1, 4, 2, 3],
        [0, 1, 2, 4, 3],
    ]
    iter2_lengths = [tour_length(t, dist) for t in iter2_tours]

    delta2 = np.zeros((n, n), dtype=float)
    for t, l in zip(iter2_tours, iter2_lengths):
        dep = q / l
        for idx in range(n):
            u, v = t[idx], t[(idx + 1) % n]
            delta2[u, v] += dep
            delta2[v, u] += dep
    tau_2 = (1.0 - rho) * tau_1 + delta2
    np.fill_diagonal(tau_2, 0.0)

    # Xuất các bảng CSV bắt buộc cho ví dụ tính tay
    save_csv(
        os.path.join(out_dir, "table1_demo5_distance_matrix.csv"),
        ["Thanh_pho"] + DEMO_5_LABELS,
        [[DEMO_5_LABELS[i]] + [round(float(dist[i, j]), 4) for j in range(n)] for i in range(n)],
    )

    prob_rows = []
    for idx_j, j in enumerate(allowed_B):
        prob_rows.append([
            "Vong_1 (truoc cap nhat)", f"B -> {DEMO_5_LABELS[j]}",
            round(float(dist[1, j]), 4), round(float(eta[1, j]), 4),
            round(float(tau_0[1, j]), 4), round(float(w1[idx_j]), 6),
            round(float(p1[idx_j]), 6), f"{p1[idx_j]*100:.2f}%"
        ])
    for idx_j, j in enumerate(allowed_B):
        prob_rows.append([
            "Vong_2 (sau Vong 1)", f"B -> {DEMO_5_LABELS[j]}",
            round(float(dist[1, j]), 4), round(float(eta[1, j]), 4),
            round(float(tau_1[1, j]), 4), round(float(w2[idx_j]), 6),
            round(float(p2[idx_j]), 6), f"{p2[idx_j]*100:.2f}%"
        ])
    save_csv(
        os.path.join(out_dir, "table2_demo5_transition_probs.csv"),
        ["Giai_doan", "Canh", "d_ij", "eta_ij", "tau_ij", "tau^a * eta^b", "p_ij", "Phan_tram"],
        prob_rows,
    )

    for tag, mat in [("iter0", tau_0), ("iter1", tau_1), ("iter2", tau_2)]:
        save_csv(
            os.path.join(out_dir, f"table3_demo5_pheromone_{tag}.csv"),
            ["Thanh_pho"] + DEMO_5_LABELS,
            [[DEMO_5_LABELS[i]] + [round(float(mat[i, j]), 4) for j in range(n)] for i in range(n)],
        )

    # Vẽ Hình 1: Đồ thị 5 thành phố cùng chu trình tối ưu (ACO) và chu trình Nearest Neighbor
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, tour, title, color in [
        (axes[0], bf_tour, f"Chu trình tối ưu / ACO (L = {bf_len:.2f})", "#1f77b4"),
        (axes[1], nn_tour, f"Láng giềng gần nhất từ A (L = {nn_len:.2f})", "#d62728"),
    ]:
        # Vẽ tất cả các cạnh đầy đủ mờ để thấy đồ thị đầy đủ K_5
        for i in range(n):
            for j in range(i + 1, n):
                ax.plot(
                    [DEMO_5_COORDS[i, 0], DEMO_5_COORDS[j, 0]],
                    [DEMO_5_COORDS[i, 1], DEMO_5_COORDS[j, 1]],
                    color="#cccccc", linestyle="--", linewidth=0.9, zorder=1,
                )
        # Vẽ chu trình
        cyc = tour + [tour[0]]
        xs = DEMO_5_COORDS[cyc, 0]
        ys = DEMO_5_COORDS[cyc, 1]
        ax.plot(xs, ys, color=color, linewidth=2.5, zorder=2)
        ax.scatter(DEMO_5_COORDS[:, 0], DEMO_5_COORDS[:, 1], s=140, color="#222222", zorder=3)
        for i, lbl in enumerate(DEMO_5_LABELS):
            ax.annotate(
                f"{lbl} ({int(DEMO_5_COORDS[i,0])},{int(DEMO_5_COORDS[i,1])})",
                (DEMO_5_COORDS[i, 0], DEMO_5_COORDS[i, 1]),
                textcoords="offset points", xytext=(6, 7), fontsize=9.5, fontweight="bold",
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Tọa độ X")
        ax.set_ylabel("Tọa độ Y")
        ax.set_xlim(-1.0, 7.6)
        ax.set_ylim(-1.0, 5.2)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig1_demo5_tour.png"), dpi=200)
    plt.close()

    # Vẽ Hình 2: Bản đồ nhiệt ma trận pheromone trước và sau 2 vòng lặp
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    vmax = float(np.max(tau_2))
    for ax, mat, title in [
        (axes[0], tau_0, "Khởi tạo (Vòng 0)"),
        (axes[1], tau_1, "Sau Vòng 1 (Ant-Cycle)"),
        (axes[2], tau_2, "Sau Vòng 2 (Ant-Cycle)"),
    ]:
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=vmax)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(DEMO_5_LABELS)
        ax.set_yticklabels(DEMO_5_LABELS)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if mat[i, j] > 0.65 * vmax else "black")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="Mức pheromone τ_ij")
    plt.suptitle("Diễn biến ma trận pheromone trên ví dụ 5 thành phố (α=1, β=2, ρ=0.5, Q=100)", fontsize=11.5)
    plt.savefig(os.path.join(out_dir, "fig2_demo5_pheromone_evolution.png"), dpi=200, bbox_inches="tight")
    plt.close()

    return {
        "dist": dist, "eta": eta,
        "bf_tour": bf_tour, "bf_len": bf_len,
        "nn_tour": nn_tour, "nn_len": nn_len,
        "tau_0": tau_0, "tau_1": tau_1, "tau_2": tau_2,
        "w1": w1, "p1": p1, "w2": w2, "p2": p2,
        "iter1_tours": iter1_tours, "iter1_lengths": iter1_lengths,
        "iter2_tours": iter2_tours, "iter2_lengths": iter2_lengths,
        "delta1": delta1, "delta2": delta2,
    }


# =============================================================================
# 5. THÍ NGHIỆM 2, 3, 4: SO SÁNH PHƯƠNG PHÁP, ĐỘ NHẠY RHO, TSPLIB BURMA14
# =============================================================================

def run_benchmark_experiments(out_dir: str) -> None:
    """Chạy đầy đủ thí nghiệm so sánh trên 5 instance nhỏ, độ nhạy rho và TSPLIB burma14."""
    instances = generate_small_tsp_instances()
    seeds = [10, 20, 30, 40, 50]

    # Tham số chuẩn cho thí nghiệm chính
    alpha, beta, rho, q, max_iters, patience = 1.0, 2.0, 0.5, 100.0, 100, 30

    comp_rows = []
    conv_curves: Dict[str, np.ndarray] = {}

    for inst_name, (coords, dist) in instances.items():
        n = len(dist)
        bf_tour, bf_len, bf_ms = solve_brute_force(dist)
        nn_tour, nn_len, nn_ms = solve_nearest_neighbor(dist, start=0)
        nn_ms_tour, nn_ms_len, nn_ms_time = solve_nearest_neighbor_multistart(dist)

        # Chạy AS (Ant-Cycle), ACS và Random Tour qua 5 seed cố định
        as_lens, as_iters, as_times, as_hists = [], [], [], []
        acs_lens, acs_iters, acs_times = [], [], []
        rnd_lens, rnd_times = [], []

        for s in seeds:
            res_as = run_ant_system(
                dist, alpha=alpha, beta=beta, rho=rho, q=q,
                n_ants=n, n_iters=max_iters, tau0=1.0, patience=patience, seed=s,
            )
            as_lens.append(res_as["best_len"])
            as_iters.append(res_as["conv_iter"])
            as_times.append(res_as["elapsed_ms"])
            # Chuẩn hóa chiều dài đường hội tụ về max_iters để tính trung bình trực quan
            hist = res_as["best_history"]
            padded = hist + [hist[-1]] * (max_iters - len(hist))
            as_hists.append(padded)

            res_acs = run_ant_colony_system(
                dist, alpha=alpha, beta=beta, rho=0.1, xi=0.1, q0=0.9,
                n_ants=n, n_iters=max_iters, patience=patience, seed=s,
            )
            acs_lens.append(res_acs["best_len"])
            acs_iters.append(res_acs["conv_iter"])
            acs_times.append(res_acs["elapsed_ms"])

            _, r_len, r_ms = solve_random_tour(dist, n_samples=n * max_iters, seed=s)
            rnd_lens.append(r_len)
            rnd_times.append(r_ms)

        conv_curves[inst_name] = np.mean(np.array(as_hists), axis=0)

        def _gap(val: float) -> float:
            return ((val - bf_len) / bf_len) * 100.0

        comp_rows.append([
            inst_name, n, "Brute-Force (Toi uu)",
            round(bf_len, 4), round(bf_len, 4), 0.0, "-", round(bf_ms, 3), 0.0
        ])
        comp_rows.append([
            inst_name, n, "ACO - Ant System (Ant-Cycle)",
            round(float(np.min(as_lens)), 4), round(float(np.mean(as_lens)), 4),
            round(float(np.std(as_lens)), 4), round(float(np.mean(as_iters)), 2),
            round(float(np.mean(as_times)), 3), round(_gap(float(np.mean(as_lens))), 2)
        ])
        comp_rows.append([
            inst_name, n, "ACO - Ant Colony System (ACS)",
            round(float(np.min(acs_lens)), 4), round(float(np.mean(acs_lens)), 4),
            round(float(np.std(acs_lens)), 4), round(float(np.mean(acs_iters)), 2),
            round(float(np.mean(acs_times)), 3), round(_gap(float(np.mean(acs_lens))), 2)
        ])
        comp_rows.append([
            inst_name, n, "Nearest Neighbor (tu dinh 0)",
            round(nn_len, 4), round(nn_len, 4), 0.0, 1, round(nn_ms, 3), round(_gap(nn_len), 2)
        ])
        comp_rows.append([
            inst_name, n, "Nearest Neighbor (da diem bat dau)",
            round(nn_ms_len, 4), round(nn_ms_len, 4), 0.0, n, round(nn_ms_time, 3), round(_gap(nn_ms_len), 2)
        ])
        comp_rows.append([
            inst_name, n, f"Random Tour ({n*max_iters} mau)",
            round(float(np.min(rnd_lens)), 4), round(float(np.mean(rnd_lens)), 4),
            round(float(np.std(rnd_lens)), 4), "-", round(float(np.mean(rnd_times)), 3),
            round(_gap(float(np.mean(rnd_lens))), 2)
        ])

    save_csv(
        os.path.join(out_dir, "table4_method_comparison.csv"),
        ["Bo_du_lieu", "So_TP", "Phuong_phap", "Tot_nhat", "Trung_binh", "Do_lech_chuan",
         "Vong_hoi_tu_TB", "Thoi_gian_ms_TB", "Gap_so_voi_toi_uu_%"],
        comp_rows,
    )

    # Vẽ Hình 3: Đồ thị hội tụ best-so-far qua các vòng lặp trên 5 bộ TSP nhỏ
    plt.figure(figsize=(8.5, 4.8))
    for inst_name, curve in conv_curves.items():
        plt.plot(range(1, max_iters + 1), curve, linewidth=2.0, label=inst_name)
    plt.title("Diễn biến độ dài chu trình tốt nhất (best-so-far) của Ant System qua các vòng lặp", fontsize=11, fontweight="bold")
    plt.xlabel("Vòng lặp")
    plt.ylabel("Độ dài chu trình tốt nhất trung bình (5 seed)")
    plt.legend()
    plt.grid(True, alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig3_convergence_curves.png"), dpi=200)
    plt.close()

    # -------------------------------------------------------------------------
    # Thí nghiệm 3: Phân tích độ nhạy tốc độ bay hơi rho và hiện tượng đình trệ
    # -------------------------------------------------------------------------
    rho_values = [0.05, 0.2, 0.5, 0.8, 0.95]
    burma_dist = compute_tsplib_geo_matrix(BURMA14_COORDS)
    rho_rows = []

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for rho_val in rho_values:
        b_lens, b_iters, b_times, b_hists, b_divs = [], [], [], [], []
        for s in seeds:
            res = run_ant_system(
                burma_dist, alpha=1.0, beta=2.0, rho=rho_val, q=100.0,
                n_ants=14, n_iters=150, tau0=1.0, patience=None, seed=s,
            )
            b_lens.append(res["best_len"])
            b_iters.append(res["conv_iter"])
            b_times.append(res["elapsed_ms"])
            b_hists.append(res["best_history"])
            b_divs.append(res["diversity_history"])

        mean_hist = np.mean(np.array(b_hists), axis=0)
        mean_div = np.mean(np.array(b_divs), axis=0)
        axes[0].plot(range(1, 151), mean_hist, linewidth=1.9, label=f"ρ = {rho_val}")
        axes[1].plot(range(1, 151), mean_div, linewidth=1.9, label=f"ρ = {rho_val}")

        gap_pct = ((float(np.mean(b_lens)) - BURMA14_OPTIMAL) / BURMA14_OPTIMAL) * 100.0
        rho_rows.append([
            "burma14 (TSPLIB)", rho_val,
            round(float(np.min(b_lens)), 2), round(float(np.mean(b_lens)), 2),
            round(float(np.std(b_lens)), 2), round(float(np.mean(b_iters)), 2),
            round(float(mean_div[-1]), 3), round(float(np.mean(b_times)), 2),
            round(gap_pct, 2),
        ])

    axes[0].axhline(BURMA14_OPTIMAL, color="black", linestyle="--", linewidth=1.2, label=f"Tối ưu TSPLIB ({int(BURMA14_OPTIMAL)})")
    axes[0].set_title("Hội tụ best-so-far theo tốc độ bay hơi ρ (burma14)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Vòng lặp")
    axes[0].set_ylabel("Độ dài chu trình (GEO)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, alpha=0.35)

    axes[1].axhline(1.0, color="red", linestyle=":", linewidth=1.2, label="Mức đình trệ hoàn toàn (= 1.0)")
    axes[1].set_title("Độ đa dạng cạnh theo vòng lặp (chỉ báo đình trệ)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Vòng lặp")
    axes[1].set_ylabel("Tỷ lệ cạnh khác biệt / n")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, alpha=0.35)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig4_rho_sensitivity_stagnation.png"), dpi=200)
    plt.close()

    save_csv(
        os.path.join(out_dir, "table5_rho_sensitivity.csv"),
        ["Bo_du_lieu", "rho", "Tot_nhat", "Trung_binh", "Do_lech_chuan",
         "Vong_hoi_tu_TB", "Da_dang_canh_cuoi", "Thoi_gian_ms_TB", "Gap_so_voi_L*_3323_%"],
        rho_rows,
    )

    # -------------------------------------------------------------------------
    # Thí nghiệm 4: So sánh tổng hợp trên TSPLIB burma14 (14 thành phố)
    # -------------------------------------------------------------------------
    nn_b_tour, nn_b_len, nn_b_ms = solve_nearest_neighbor(burma_dist, start=0)
    nn_bms_tour, nn_bms_len, nn_bms_ms = solve_nearest_neighbor_multistart(burma_dist)

    as_b_lens, as_b_iters, as_b_times = [], [], []
    acs_b_lens, acs_b_iters, acs_b_times = [], [], []
    rnd_b_lens, rnd_b_times = [], []
    best_burma_tour = []
    best_burma_len = float("inf")

    for s in seeds:
        r_as = run_ant_system(burma_dist, alpha=1.0, beta=2.0, rho=0.5, q=100.0, n_ants=14, n_iters=150, seed=s)
        as_b_lens.append(r_as["best_len"])
        as_b_iters.append(r_as["conv_iter"])
        as_b_times.append(r_as["elapsed_ms"])
        if r_as["best_len"] < best_burma_len:
            best_burma_len = r_as["best_len"]
            best_burma_tour = r_as["best_tour"]

        r_acs = run_ant_colony_system(burma_dist, alpha=1.0, beta=2.0, rho=0.1, xi=0.1, q0=0.9, n_ants=14, n_iters=150, seed=s)
        acs_b_lens.append(r_acs["best_len"])
        acs_b_iters.append(r_acs["conv_iter"])
        acs_b_times.append(r_acs["elapsed_ms"])
        if r_acs["best_len"] < best_burma_len:
            best_burma_len = r_acs["best_len"]
            best_burma_tour = r_acs["best_tour"]

        _, rl, rt = solve_random_tour(burma_dist, n_samples=14 * 150, seed=s)
        rnd_b_lens.append(rl)
        rnd_b_times.append(rt)

    def _gap_b(v: float) -> float:
        return ((v - BURMA14_OPTIMAL) / BURMA14_OPTIMAL) * 100.0

    burma_rows = [
        ["TSPLIB Optimal (Reinelt, 1991)", BURMA14_OPTIMAL, BURMA14_OPTIMAL, 0.0, "-", "-", 0.0],
        ["ACO - Ant System (Ant-Cycle)", round(float(np.min(as_b_lens)), 2), round(float(np.mean(as_b_lens)), 2),
         round(float(np.std(as_b_lens)), 2), round(float(np.mean(as_b_iters)), 2), round(float(np.mean(as_b_times)), 2),
         round(_gap_b(float(np.mean(as_b_lens))), 2)],
        ["ACO - Ant Colony System (ACS)", round(float(np.min(acs_b_lens)), 2), round(float(np.mean(acs_b_lens)), 2),
         round(float(np.std(acs_b_lens)), 2), round(float(np.mean(acs_b_iters)), 2), round(float(np.mean(acs_b_times)), 2),
         round(_gap_b(float(np.mean(acs_b_lens))), 2)],
        ["Nearest Neighbor (tu dinh 1)", nn_b_len, nn_b_len, 0.0, 1, round(nn_b_ms, 3), round(_gap_b(nn_b_len), 2)],
        ["Nearest Neighbor (da diem bat dau)", nn_bms_len, nn_bms_len, 0.0, 14, round(nn_bms_ms, 3), round(_gap_b(nn_bms_len), 2)],
        ["Random Tour (2100 mau)", round(float(np.min(rnd_b_lens)), 2), round(float(np.mean(rnd_b_lens)), 2),
         round(float(np.std(rnd_b_lens)), 2), "-", round(float(np.mean(rnd_b_times)), 2),
         round(_gap_b(float(np.mean(rnd_b_lens))), 2)],
    ]
    save_csv(
        os.path.join(out_dir, "table6_burma14_comparison.csv"),
        ["Phuong_phap", "Tot_nhat", "Trung_binh", "Do_lech_chuan", "Vong_hoi_tu_TB", "Thoi_gian_ms_TB", "Gap_%"],
        burma_rows,
    )

    # Vẽ Hình 5: Chu trình tốt nhất tìm được trên TSPLIB burma14
    plt.figure(figsize=(6.8, 5.2))
    cyc = best_burma_tour + [best_burma_tour[0]]
    # Trục hoành là kinh độ (cột 1), trục tung là vĩ độ (cột 0)
    plt.plot(BURMA14_COORDS[cyc, 1], BURMA14_COORDS[cyc, 0], "-o", color="#2ca02c", linewidth=2.2, markersize=7)
    for idx in range(len(BURMA14_COORDS)):
        plt.annotate(str(idx + 1), (BURMA14_COORDS[idx, 1], BURMA14_COORDS[idx, 0]),
                     textcoords="offset points", xytext=(5, 4), fontsize=9)
    plt.title(f"Chu trình tốt nhất của ACO trên TSPLIB burma14 (L = {int(best_burma_len)}, L* = {int(BURMA14_OPTIMAL)})",
              fontsize=10.5, fontweight="bold")
    plt.xlabel("Kinh độ (°E)")
    plt.ylabel("Vĩ độ (°N)")
    plt.grid(True, alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig5_burma14_tour.png"), dpi=200)
    plt.close()


# =============================================================================
# 6. ĐIỂM VÀO CHƯƠNG TRÌNH CHÍNH
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chạy thí nghiệm ACO cho đề tài S02 (Symmetric TSP)."
    )
    parser.add_argument(
        "--output-dir",
        default="outputs_s02",
        help="Thư mục lưu các tệp CSV và hình ảnh đầu ra (mặc định: outputs_s02).",
    )
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=== [1/2] KIỂM CHỨNG VÍ DỤ TÍNH TAY 5 THÀNH PHỐ (ANT-CYCLE, 2 VÒNG LẶP) ===")
    demo = run_worked_example_demo5(args.output_dir)
    print("Ma trận khoảng cách d_ij:")
    print(np.round(demo["dist"], 4))
    print(f"Tối ưu toàn cục (Brute-Force): {[DEMO_5_LABELS[i] for i in demo['bf_tour']]} -> L* = {demo['bf_len']:.4f}")
    print(f"Nearest Neighbor từ A:         {[DEMO_5_LABELS[i] for i in demo['nn_tour']]} -> L_NN = {demo['nn_len']:.4f}")
    print("\nXác suất chọn cạnh tại B (N_B = {C, D, E}) - Vòng 1 (tau_0 = 1.0):")
    for j, w, p in zip([2, 3, 4], demo["w1"], demo["p1"]):
        print(f"  B -> {DEMO_5_LABELS[j]}: weight = {w:.6f}, p = {p:.6f} ({p*100:.2f}%)")
    print("\nVòng 1 - Độ dài chu trình 3 kiến:", [round(x, 4) for x in demo["iter1_lengths"]])
    print("Ma trận pheromone tau^(1) sau Vòng 1:")
    print(np.round(demo["tau_1"], 4))
    print("\nXác suất chọn cạnh tại B (N_B = {C, D, E}) - Đầu Vòng 2 (sau cập nhật Vòng 1):")
    for j, w, p in zip([2, 3, 4], demo["w2"], demo["p2"]):
        print(f"  B -> {DEMO_5_LABELS[j]}: weight = {w:.6f}, p = {p:.6f} ({p*100:.2f}%)")
    print("\nVòng 2 - Độ dài chu trình 3 kiến:", [round(x, 4) for x in demo["iter2_lengths"]])
    print("Ma trận pheromone tau^(2) sau Vòng 2:")
    print(np.round(demo["tau_2"], 4))

    print("\n=== [2/2] CHẠY THÍ NGHIỆM SO SÁNH, ĐỘ NHẠY RHO VÀ TSPLIB BURMA14 ===")
    run_benchmark_experiments(args.output_dir)
    print(f"Hoàn tất! Toàn bộ bảng (.csv) và hình (.png) đã được lưu tại: {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
