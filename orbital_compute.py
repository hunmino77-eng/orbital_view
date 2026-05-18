"""
orbital_compute.py — 누리온(HPC) 실행용
========================================
슈뢰딩거 방정식으로 파티클 좌표 및 색상을 계산하고 .npy 파일로 저장합니다.

실행 방법:
    python orbital_compute.py --n 3 --l 1 --m 1 --N 100000

의존성 (누리온에서 설치):
    pip install numpy scipy --user
"""

import numpy as np
from scipy.special import eval_genlaguerre, lpmv
import math
import argparse
import os

# ================= 상수 =================
a0 = 1.0
hbar = 1.0
m_e = 1.0


# ================= 물리 샘플링 =================

def sample_R(n, l, N):
    N_cdf = 4096
    r_max = 10.0 * n * n * a0
    r_vals = np.linspace(0, r_max, N_cdf)
    rho = 2.0 * r_vals / (n * a0)

    k = n - l - 1
    alpha = 2 * l + 1
    L = eval_genlaguerre(k, alpha, rho)

    norm = (2.0 / (n * a0))**3 * math.factorial(n - l - 1) / (2 * n * math.factorial(n + l))
    R_func = np.sqrt(norm) * np.exp(-rho / 2.0) * rho**l * L
    pdf = r_vals**2 * R_func**2
    pdf = np.maximum(pdf, 0)

    cdf = np.cumsum(pdf)
    if cdf[-1] == 0:
        return np.zeros(N)
    cdf /= cdf[-1]

    u = np.random.uniform(0, 1, N)
    idx = np.searchsorted(cdf, u)
    idx = np.clip(idx, 0, N_cdf - 1)
    return (idx * (r_max / (N_cdf - 1))).astype(np.float32)


def sample_theta(l, m, N):
    N_cdf = 2048
    theta_vals = np.linspace(0, np.pi, N_cdf)
    x = np.cos(theta_vals)

    abs_m = abs(m)
    Plm = lpmv(abs_m, l, x)
    pdf = np.sin(theta_vals) * Plm**2
    pdf = np.maximum(pdf, 0)

    cdf = np.cumsum(pdf)
    if cdf[-1] == 0:
        return np.random.uniform(0, np.pi, N)
    cdf /= cdf[-1]

    u = np.random.uniform(0, 1, N)
    idx = np.searchsorted(cdf, u)
    idx = np.clip(idx, 0, N_cdf - 1)
    return (idx * (np.pi / (N_cdf - 1))).astype(np.float32)


def sample_phi(N):
    return np.random.uniform(0, 2 * np.pi, N).astype(np.float32)


def spherical_to_cartesian(r, theta, phi):
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.cos(theta)
    z = r * np.sin(theta) * np.sin(phi)
    return np.stack([x, y, z], axis=-1)


def heatmap_fire(value):
    value = np.clip(value, 0.0, 1.0)
    colors = np.array([
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.99],
        [0.8, 0.0, 0.0],
        [1.0, 0.5, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
    ])
    scaled = value * (len(colors) - 1)
    i = np.floor(scaled).astype(int)
    i = np.clip(i, 0, len(colors) - 2)
    t = scaled - i
    c0 = colors[i]
    c1 = colors[i + 1]
    return (c0 + t[..., None] * (c1 - c0)).astype(np.float32)


def compute_color(pos, n, l, m):
    r = np.linalg.norm(pos, axis=1)
    r = np.maximum(r, 1e-10)
    rho = 2.0 * r / (n * a0)

    k = n - l - 1
    alpha = 2 * l + 1
    L = eval_genlaguerre(k, alpha, rho)

    norm = (2.0 / (n * a0))**3 * math.factorial(n - l - 1) / (2 * n * math.factorial(n + l))
    R_func = np.sqrt(norm) * np.exp(-rho / 2.0) * rho**l * L
    radial = R_func**2

    cos_theta = pos[:, 1] / r
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    Plm = lpmv(abs(m), l, cos_theta)
    angular = Plm**2

    intensity = radial * angular
    value = np.clip(intensity * 1.5 * (5 ** n), 0.0, 1.0)
    return heatmap_fire(value)


def generate_and_save(n, l, m, N, output_dir="."):
    print(f"계산 시작: n={n}, l={l}, m={m}, N={N:,}")

    r = sample_R(n, l, N)
    theta = sample_theta(l, m, N)
    phi = sample_phi(N)

    print("  좌표 변환 중...")
    positions = spherical_to_cartesian(r, theta, phi).astype(np.float32)

    print("  색상 계산 중...")
    colors = compute_color(positions, n, l, m)

    # 저장
    os.makedirs(output_dir, exist_ok=True)
    filename = f"orbital_n{n}_l{l}_m{m}_N{N}"
    pos_path = os.path.join(output_dir, filename + "_pos.npy")
    col_path = os.path.join(output_dir, filename + "_col.npy")

    np.save(pos_path, positions)
    np.save(col_path, colors)

    print(f"  저장 완료:")
    print(f"    위치: {pos_path}  ({os.path.getsize(pos_path)/1024:.1f} KB)")
    print(f"    색상: {col_path}  ({os.path.getsize(col_path)/1024:.1f} KB)")
    return pos_path, col_path


# ================= 메인 =================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="수소 궤도 파티클 계산 (누리온용)")
    parser.add_argument("--n", type=int, default=3, help="주양자수 (기본값: 3)")
    parser.add_argument("--l", type=int, default=1, help="부양자수 (기본값: 1)")
    parser.add_argument("--m", type=int, default=1, help="자기양자수 (기본값: 1)")
    parser.add_argument("--N", type=int, default=100000, help="파티클 수 (기본값: 100000)")
    parser.add_argument("--out", type=str, default="orbital_data", help="출력 폴더 (기본값: orbital_data)")

    # 여러 양자수 조합을 한번에 계산
    parser.add_argument("--batch", action="store_true", help="여러 궤도 한번에 계산")

    args = parser.parse_args()

    # 유효 범위 클램프
    args.l = min(args.l, args.n - 1)
    args.m = max(-args.l, min(args.l, args.m))

    if args.batch:
        # 배치 모드: n=1~4의 주요 궤도 전부 계산
        combos = []
        for n in range(1, 5):
            for l in range(n):
                for m in range(-l, l+1):
                    combos.append((n, l, m))
        print(f"배치 모드: {len(combos)}개 궤도 계산")
        for n, l, m in combos:
            generate_and_save(n, l, m, args.N, args.out)
    else:
        generate_and_save(args.n, args.l, args.m, args.N, args.out)

    print("\n완료! orbital_viewer.py로 로컬에서 시각화하세요.")
