"""
orbital_viewer.py — 로컬 PC 실행용
=====================================
orbital_compute.py가 저장한 .npy 파일을 불러와 실시간 3D 시각화합니다.

실행 방법:
    python orbital_viewer.py --n 3 --l 1 --m 1 --N 100000
    python orbital_viewer.py --file orbital_data/orbital_n3_l1_m1_N100000

의존성 (로컬에서 설치):
    pip install moderngl pygame numpy
"""

import numpy as np
import moderngl
import pygame
from pygame.locals import *
import math
import argparse
import os
import sys

# ================= 셰이더 =================

VERTEX_SHADER = """
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 instancePos;
layout(location=2) in vec3 instanceColor;

uniform mat4 view;
uniform mat4 projection;
uniform float electronR;

out float lightIntensity;
out vec3 fragColor;

void main() {
    vec3 worldPos = aPos * electronR + instancePos;
    gl_Position = projection * view * vec4(worldPos, 1.0);
    vec3 normal = normalize(aPos);
    vec3 lightDir = normalize(vec3(1.0, 1.0, 1.0));
    lightIntensity = max(dot(normal, lightDir), 0.5);
    fragColor = instanceColor;
}
"""

FRAGMENT_SHADER = """
#version 330 core
in float lightIntensity;
in vec3 fragColor;
out vec4 FragColor;

void main() {
    FragColor = vec4(fragColor * lightIntensity, 1.0);
}
"""

# ================= 유틸 =================

def create_sphere_mesh(radius=0.05, stacks=10, sectors=10):
    vertices = []
    for i in range(stacks):
        t1 = i / stacks * math.pi
        t2 = (i + 1) / stacks * math.pi
        for j in range(sectors):
            p1 = j / sectors * 2 * math.pi
            p2 = (j + 1) / sectors * 2 * math.pi
            def get_pos(t, p):
                return [radius*math.sin(t)*math.cos(p),
                        radius*math.cos(t),
                        radius*math.sin(t)*math.sin(p)]
            v1, v2 = get_pos(t1, p1), get_pos(t1, p2)
            v3, v4 = get_pos(t2, p1), get_pos(t2, p2)
            vertices += v1 + v2 + v3
            vertices += v2 + v4 + v3
    return np.array(vertices, dtype=np.float32)


def make_view_matrix(eye, target, up):
    f = target - eye; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    view = np.eye(4, dtype=np.float32)
    view[0, :3] = r;  view[0, 3] = -np.dot(r, eye)
    view[1, :3] = u;  view[1, 3] = -np.dot(u, eye)
    view[2, :3] = -f; view[2, 3] =  np.dot(f, eye)
    return view


def make_proj_matrix(fov_deg, aspect, near, far):
    t = math.tan(math.radians(fov_deg) / 2)
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = 1 / (aspect * t)
    proj[1, 1] = 1 / t
    proj[2, 2] = -(far + near) / (far - near)
    proj[2, 3] = -2 * far * near / (far - near)
    proj[3, 2] = -1
    return proj


def calculate_probability_flow(pos, n, l, m, dt=0.5):
    """확률 흐름 애니메이션 (m != 0일 때만 의미있음)"""
    r = np.linalg.norm(pos, axis=1, keepdims=True)
    r = np.maximum(r, 1e-6)
    theta = np.arccos(np.clip(pos[:, 1:2] / r, -1, 1))
    phi = np.arctan2(pos[:, 2:3], pos[:, 0:1])

    sin_theta = np.sin(theta)
    sin_theta = np.where(np.abs(sin_theta) < 1e-4, 1e-4, sin_theta)

    v_mag = 1.0 * m / (1.0 * r * sin_theta)  # hbar=m_e=1
    vx = -v_mag * np.sin(phi)
    vz =  v_mag * np.cos(phi)

    temp_x = pos[:, 0:1] + vx * dt
    temp_z = pos[:, 2:3] + vz * dt
    new_phi = np.arctan2(temp_z, temp_x)

    r_s = r[:, 0];  t_s = theta[:, 0];  p_s = new_phi[:, 0]
    new_x = r_s * np.sin(t_s) * np.cos(p_s)
    new_y = r_s * np.cos(t_s)
    new_z = r_s * np.sin(t_s) * np.sin(p_s)
    return np.stack([new_x, new_y, new_z], axis=-1).astype(np.float32)


def load_data(base_path):
    pos_path = base_path + "_pos.npy"
    col_path = base_path + "_col.npy"
    if not os.path.exists(pos_path) or not os.path.exists(col_path):
        print(f"오류: 파일을 찾을 수 없습니다.\n  {pos_path}\n  {col_path}")
        print("먼저 orbital_compute.py를 실행해서 데이터를 생성하세요.")
        sys.exit(1)
    positions = np.load(pos_path).astype(np.float32)
    colors    = np.load(col_path).astype(np.float32)
    print(f"데이터 로드 완료: {len(positions):,}개 파티클  ({pos_path})")
    return positions, colors


# ================= 메인 =================

def main():
    parser = argparse.ArgumentParser(description="궤도 시각화 (로컬용)")
    parser.add_argument("--n",    type=int, default=3)
    parser.add_argument("--l",    type=int, default=1)
    parser.add_argument("--m",    type=int, default=1)
    parser.add_argument("--N",    type=int, default=100000)
    parser.add_argument("--dir",  type=str, default="orbital_data", help="데이터 폴더")
    parser.add_argument("--file", type=str, default=None, help="파일 경로 직접 지정 (확장자 제외)")
    args = parser.parse_args()

    # 파일 경로 결정
    if args.file:
        base_path = args.file
    else:
        base_path = os.path.join(args.dir, f"orbital_n{args.n}_l{args.l}_m{args.m}_N{args.N}")

    positions, colors = load_data(base_path)
    n, l, m = args.n, args.l, args.m
    electron_r = n / 3.0

    # pygame + moderngl 초기화
    pygame.init()
    screen = pygame.display.set_mode((800, 600), DOUBLEBUF | OPENGL)
    pygame.display.set_caption("Quantum Orbital Viewer")

    ctx = moderngl.create_context()
    ctx.enable(moderngl.DEPTH_TEST)
    ctx.enable(moderngl.BLEND)
    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE

    prog = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)

    sphere_verts = create_sphere_mesh(radius=0.05)
    sphere_vbo = ctx.buffer(sphere_verts.tobytes())
    pos_vbo = ctx.buffer(positions.tobytes(), dynamic=True)
    col_vbo = ctx.buffer(colors.tobytes())

    vao = ctx.vertex_array(prog, [
        (sphere_vbo, '3f',    'aPos'),
        (pos_vbo,    '3f /i', 'instancePos'),
        (col_vbo,    '3f /i', 'instanceColor'),
    ])

    # 카메라
    cam_radius = 50.0
    cam_azimuth = 0.0
    cam_elevation = math.pi / 2.0
    dragging = False
    last_mouse = (0, 0)

    clock = pygame.time.Clock()
    print("시작! 마우스 드래그=회전, 스크롤=줌, ESC=종료")

    while True:
        for event in pygame.event.get():
            if event.type == QUIT:
                pygame.quit(); return
            elif event.type == KEYDOWN:
                if event.key == K_ESCAPE:
                    pygame.quit(); return
            elif event.type == MOUSEBUTTONDOWN:
                if event.button == 1:
                    dragging = True; last_mouse = event.pos
                elif event.button == 4:
                    cam_radius = max(1.0, cam_radius - 5.0)
                elif event.button == 5:
                    cam_radius += 5.0
            elif event.type == MOUSEBUTTONUP:
                if event.button == 1: dragging = False
            elif event.type == MOUSEMOTION:
                if dragging:
                    dx = event.pos[0] - last_mouse[0]
                    dy = event.pos[1] - last_mouse[1]
                    cam_azimuth   += dx * 0.01
                    cam_elevation -= dy * 0.01
                    cam_elevation  = max(0.01, min(math.pi - 0.01, cam_elevation))
                    last_mouse = event.pos

        # 확률 흐름 애니메이션
        if m != 0:
            positions = calculate_probability_flow(positions, n, l, m)
            pos_vbo.write(positions.tobytes())

        # 카메라
        eye = np.array([
            cam_radius * math.sin(cam_elevation) * math.cos(cam_azimuth),
            cam_radius * math.cos(cam_elevation),
            cam_radius * math.sin(cam_elevation) * math.sin(cam_azimuth),
        ], dtype=np.float32)

        view = make_view_matrix(eye, np.zeros(3, dtype=np.float32), np.array([0,1,0], dtype=np.float32))
        proj = make_proj_matrix(45, 800/600, 0.1, 2000.0)

        prog['view'].write(view.T.tobytes())
        prog['projection'].write(proj.T.tobytes())
        prog['electronR'].value = electron_r

        ctx.clear(0.0, 0.0, 0.0, 1.0)
        vao.render(moderngl.TRIANGLES, instances=len(positions))

        pygame.display.flip()
        clock.tick(60)
        pygame.display.set_caption(
            f"Orbital n={n} l={l} m={m} | {len(positions):,} particles | FPS: {clock.get_fps():.1f}"
        )


if __name__ == "__main__":
    main()
