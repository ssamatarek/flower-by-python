import os
import sys
import math
import time
import ctypes
import numpy as np
import glfw
from OpenGL.GL import *
import imageio
FPS = 30
RECORD_DURATION_SEC = 15.0
TOTAL_RECORD_FRAMES = int(FPS * RECORD_DURATION_SEC)
REVEAL_DURATION_SEC = 9.5
OUTPUT_FILENAME = "bouquet_3d.mp4"

GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))
RNG = np.random.default_rng(2026)

# Burgundy / wine roses & buds
COL_BURG_VELVET = np.array([0.11, 0.014, 0.035], dtype=np.float32)
COL_BURG_DARK   = np.array([0.46, 0.08, 0.17], dtype=np.float32)
COL_BURG_MID    = np.array([0.78, 0.24, 0.36], dtype=np.float32)
COL_BURG_BRIGHT = np.array([0.96, 0.52, 0.62], dtype=np.float32)
COL_BURG_RIM    = np.array([1.00, 0.90, 0.93], dtype=np.float32)

# Champagne / ivory roses
COL_CHAMP_VELVET = np.array([0.11, 0.08, 0.05], dtype=np.float32)
COL_CHAMP_DARK   = np.array([0.52, 0.41, 0.30], dtype=np.float32)
COL_CHAMP_MID    = np.array([0.84, 0.75, 0.64], dtype=np.float32)
COL_CHAMP_BRIGHT = np.array([0.98, 0.93, 0.85], dtype=np.float32)
COL_CHAMP_RIM    = np.array([1.00, 0.99, 0.96], dtype=np.float32)

# Pleated bouquet wrap
COL_WRAP_VELVET = np.array([0.075, 0.010, 0.024], dtype=np.float32)
COL_WRAP_DARK   = np.array([0.36, 0.045, 0.11], dtype=np.float32)
COL_WRAP_MID    = np.array([0.74, 0.18, 0.30], dtype=np.float32)
COL_WRAP_RIM    = np.array([1.00, 0.78, 0.84], dtype=np.float32)

# Ribbon, leaves, baby's breath, heart trail & snowflakes
COL_GOLD_DEEP   = np.array([0.62, 0.44, 0.24], dtype=np.float32)
COL_GOLD_WARM   = np.array([0.98, 0.77, 0.50], dtype=np.float32)
COL_GOLD_BRIGHT = np.array([1.00, 0.91, 0.74], dtype=np.float32)
COL_PEARL_WHITE = np.array([1.00, 0.97, 0.92], dtype=np.float32)
COL_LEAF_VELVET = np.array([0.07, 0.05, 0.02], dtype=np.float32)
COL_SNOW_WHITE  = np.array([1.00, 0.96, 0.90], dtype=np.float32)
COL_TRAIL_PEACH = np.array([1.00, 0.74, 0.52], dtype=np.float32)


# =============================================================================
# Math & Matrix Helpers
# =============================================================================
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(a, b, t):
    return a * (1.0 - t) + b * t


def rotation_basis(direction):
    """Orthonormal 3x3 basis whose +Y axis points along `direction`."""
    y = np.asarray(direction, dtype=np.float32)
    y = y / (np.linalg.norm(y) + 1e-8)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(y, ref))) > 0.94:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    x = np.cross(ref, y)
    x = x / (np.linalg.norm(x) + 1e-8)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1).astype(np.float32)


def mat4_perspective(fovy_deg, aspect, znear, zfar):
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-5)
    m[1, 1] = f
    m[2, 2] = (zfar + znear) / (znear - zfar)
    m[2, 3] = (2.0 * zfar * znear) / (znear - zfar)
    m[3, 2] = -1.0
    return m


def mat4_look_at(eye, target, up=(0.0, 1.0, 0.0)):
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)
    f = target - eye
    f = f / (np.linalg.norm(f) + 1e-8)
    s = np.cross(f, up)
    s = s / (np.linalg.norm(s) + 1e-8)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def mat4_rot_y(angle_rad):
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = c
    m[0, 2] = s
    m[2, 0] = -s
    m[2, 2] = c
    return m


def mat4_rot_x(angle_rad):
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    m = np.eye(4, dtype=np.float32)
    m[1, 1] = c
    m[1, 2] = -s
    m[2, 1] = s
    m[2, 2] = c
    return m


def catmull_rom_chain(ctrl_pts, samples_per_seg=48):
    """Evaluates a smooth 3D Catmull-Rom spline passing through all ctrl_pts."""
    pts = np.asarray(ctrl_pts, dtype=np.float32)
    p_start = pts[0] + (pts[0] - pts[1])
    p_end = pts[-1] + (pts[-1] - pts[-2])
    ext = np.vstack([p_start, pts, p_end])

    out = []
    n_seg = len(pts) - 1
    for i in range(n_seg):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        t = np.linspace(0.0, 1.0, samples_per_seg, endpoint=(i == n_seg - 1), dtype=np.float32)[:, None]
        t2 = t * t
        t3 = t2 * t
        seg = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        out.append(seg)
    return np.vstack(out).astype(np.float32)


# =============================================================================
# Geometry Collectors (Particles + Velvet Occlusion Mesh)
# =============================================================================
class SceneBuilder:
    def __init__(self):
        self.p_pos = []
        self.p_col = []
        self.p_size = []
        self.p_order = []
        self.p_phase = []
        self.p_type = []
        self.p_trail = []

        self.m_pos = []
        self.m_col = []
        self.m_order = []

    def add_points(self, pos, col, size, order, ptype=0.0, phase=None, trail=-1.0):
        pos = np.asarray(pos, dtype=np.float32).reshape(-1, 3)
        n = pos.shape[0]
        if n == 0:
            return

        col = np.asarray(col, dtype=np.float32)
        if col.ndim == 1:
            col = np.broadcast_to(col.reshape(1, 3), (n, 3)).copy()
        else:
            col = col.reshape(-1, 3)

        def _expand_1d(val):
            arr = np.asarray(val, dtype=np.float32)
            if arr.ndim == 0:
                return np.full(n, float(arr), dtype=np.float32)
            return arr.reshape(-1).astype(np.float32)

        size_a = _expand_1d(size)
        order_a = _expand_1d(order)
        type_a = _expand_1d(ptype)
        trail_a = _expand_1d(trail)
        if phase is None:
            phase_a = RNG.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)
        else:
            phase_a = _expand_1d(phase)

        self.p_pos.append(pos)
        self.p_col.append(col)
        self.p_size.append(size_a)
        self.p_order.append(order_a)
        self.p_phase.append(phase_a)
        self.p_type.append(type_a)
        self.p_trail.append(trail_a)

    def add_velvet_grid(self, grid_xyz, col_rgb, order_grid):
        g = np.asarray(grid_xyz, dtype=np.float32)
        h, w, _ = g.shape
        if h < 2 or w < 2:
            return

        p00 = g[:-1, :-1]
        p10 = g[1:, :-1]
        p11 = g[1:, 1:]
        p01 = g[:-1, 1:]
        tris = np.stack([p00, p10, p11, p00, p11, p01], axis=2).reshape(-1, 3)

        c = np.asarray(col_rgb, dtype=np.float32)
        if c.ndim == 1:
            t_col = np.broadcast_to(c.reshape(1, 3), (tris.shape[0], 3)).copy()
        else:
            c00 = c[:-1, :-1]
            c10 = c[1:, :-1]
            c11 = c[1:, 1:]
            c01 = c[:-1, 1:]
            t_col = np.stack([c00, c10, c11, c00, c11, c01], axis=2).reshape(-1, 3)

        o = np.asarray(order_grid, dtype=np.float32)
        if o.ndim == 0:
            t_ord = np.full(tris.shape[0], float(o), dtype=np.float32)
        else:
            o00 = o[:-1, :-1]
            o10 = o[1:, :-1]
            o11 = o[1:, 1:]
            o01 = o[:-1, 1:]
            t_ord = np.stack([o00, o10, o11, o00, o11, o01], axis=2).reshape(-1)

        self.m_pos.append(tris.astype(np.float32))
        self.m_col.append(t_col.astype(np.float32))
        self.m_order.append(t_ord.astype(np.float32))

    def build_buffers(self):
        pos = np.concatenate(self.p_pos, axis=0)
        col = np.concatenate(self.p_col, axis=0)
        sz  = np.concatenate(self.p_size, axis=0)[:, None]
        ord_ = np.concatenate(self.p_order, axis=0)[:, None]
        phs = np.concatenate(self.p_phase, axis=0)[:, None]
        typ = np.concatenate(self.p_type, axis=0)[:, None]
        trl = np.concatenate(self.p_trail, axis=0)[:, None]
        particles = np.ascontiguousarray(np.hstack([pos, col, sz, ord_, phs, typ, trl]), dtype=np.float32)

        mpos = np.concatenate(self.m_pos, axis=0)
        mcol = np.concatenate(self.m_col, axis=0)
        mord = np.concatenate(self.m_order, axis=0)[:, None]
        mesh = np.ascontiguousarray(np.hstack([mpos, mcol, mord]), dtype=np.float32)

        return particles, mesh


# =============================================================================
# 1. Sculpted Pleated Wrapping Paper
# =============================================================================
def add_bouquet_wrap(sc):
    y_waist = -2.12

    # Lower pleated skirt cone
    nt_sk, ns_sk = 64, 34
    ang = np.linspace(0.0, 2.0 * math.pi, nt_sk, endpoint=False)[:, None]
    s = np.linspace(0.0, 1.0, ns_sk)[None, :]

    hem_drop = -4.88 + 0.34 * (np.sin(ang) ** 2) + 0.04 * np.cos(ang * 12.0)
    y_sk = mix(hem_drop, y_waist, s)
    r_base = mix(1.06, 0.34, s ** 0.72)
    pleat = 0.055 * np.sin(ang * 16.0) * (1.0 - 0.65 * s)
    r_sk = r_base + pleat

    x_sk, y_sk, z_sk = np.broadcast_arrays(
        r_sk * np.sin(ang),
        y_sk,
        r_sk * np.cos(ang) * 0.78,
    )
    skirt_pts = np.stack([x_sk, y_sk, z_sk], axis=-1)

    skirt_velvet = np.stack([x_sk * 0.96, y_sk, z_sk * 0.96], axis=-1)
    sk_ord = np.broadcast_to(0.02 + 0.24 * s, (nt_sk, ns_sk))
    sk_vcol = mix(COL_WRAP_VELVET * 0.85, COL_WRAP_VELVET * 1.45, np.broadcast_to(s, (nt_sk, ns_sk))[..., None])
    sc.add_velvet_grid(skirt_velvet, sk_vcol, sk_ord)

    pleat_lit = np.broadcast_to(0.5 + 0.5 * np.sin(ang * 16.0), (nt_sk, ns_sk)).reshape(-1, 1)
    s_flat = np.broadcast_to(s, (nt_sk, ns_sk)).reshape(-1, 1)
    edge_bot = smoothstep(0.08, 0.0, s_flat)
    col_sk = mix(COL_WRAP_DARK, COL_WRAP_MID, np.clip(0.28 + 0.55 * pleat_lit + 0.18 * (1.0 - s_flat), 0.0, 1.0))
    col_sk = mix(col_sk, COL_WRAP_RIM, edge_bot * 0.82)
    sz_sk = 2.6 + 1.8 * edge_bot.squeeze() + 0.8 * pleat_lit.squeeze()
    sc.add_points(skirt_pts.reshape(-1, 3), col_sk, sz_sk, sk_ord.reshape(-1), ptype=0.0)

    hem_ang = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    hem_y = -4.88 + 0.34 * (np.sin(hem_ang) ** 2) + 0.04 * np.cos(hem_ang * 12.0)
    hem_r = 1.06 + 0.055 * np.sin(hem_ang * 16.0)
    hem_pts = np.stack([hem_r * np.sin(hem_ang), hem_y, hem_r * np.cos(hem_ang) * 0.78], axis=-1)
    sc.add_points(hem_pts, COL_WRAP_RIM, 3.8, 0.03, ptype=0.0)

    # Rear Fan Collar
    nt_b, ns_b = 58, 30
    u_b = np.linspace(-1.0, 1.0, nt_b)[:, None]
    s_b = np.linspace(0.0, 1.0, ns_b)[None, :]
    fan_ang = u_b * 1.48
    r_b = mix(0.36, 2.68, s_b ** 0.86) + 0.06 * np.sin(u_b * 26.0) * s_b
    y_b = mix(y_waist, 0.92 - 0.18 * (u_b ** 2), s_b)
    x_b, y_b, z_b = np.broadcast_arrays(
        r_b * np.sin(fan_ang),
        y_b,
        -np.abs(r_b * np.cos(fan_ang) * 0.42) - 0.12 - 0.32 * s_b,
    )
    back_pts = np.stack([x_b, y_b, z_b], axis=-1)
    back_vel = np.stack([x_b * 0.99, y_b, z_b - 0.06], axis=-1)
    ord_b = np.broadcast_to(0.14 + 0.16 * s_b, (nt_b, ns_b))
    sc.add_velvet_grid(back_vel, COL_WRAP_VELVET * 0.95, ord_b)

    stripe_b = np.broadcast_to(0.5 + 0.5 * np.sin(u_b * 36.0), (nt_b, ns_b)).reshape(-1, 1)
    s_b_f = np.broadcast_to(s_b, (nt_b, ns_b)).reshape(-1, 1)
    rim_b = smoothstep(0.88, 1.0, s_b_f)
    col_b = mix(COL_WRAP_DARK * 0.9, COL_WRAP_MID, 0.35 + 0.5 * stripe_b)
    col_b = mix(col_b, COL_WRAP_RIM, rim_b * 0.85)
    sc.add_points(back_pts.reshape(-1, 3), col_b, 2.5 + 2.0 * rim_b.squeeze(), ord_b.reshape(-1), ptype=0.0)

    # Two Overlapping Front Diagonal V-Flaps
    for side, z_bias in ((-1.0, 0.08), (1.0, 0.0)):
        nu_f, ns_f = 54, 34
        u = np.linspace(0.0, 1.0, nu_f)[:, None]
        s = np.linspace(0.0, 1.0, ns_f)[None, :]

        top_x = side * mix(2.74, -0.35, u)
        top_y = mix(0.68 if side < 0 else 0.78, -0.82, u ** 1.15)
        bot_x = side * mix(0.36, -0.18, u)
        bot_y = y_waist + 0.02

        x_f = mix(bot_x, top_x, s)
        y_f = mix(bot_y, top_y, s) + 0.05 * np.sin(u * 22.0) * s
        bow_curve = 0.52 + 0.55 * (1.0 - (u - 0.55) ** 2 * 1.8)
        z_f = bow_curve * mix(0.62, 0.96, s) + z_bias - 0.55 * ((1.0 - u) ** 1.8) * s
        z_f += 0.03 * np.sin(u * 30.0) * s

        x_f, y_f, z_f = np.broadcast_arrays(x_f, y_f, z_f)
        flap_pts = np.stack([x_f, y_f, z_f], axis=-1)
        flap_vel = np.stack([x_f * 0.985, y_f, z_f - 0.045], axis=-1)
        ord_f = np.broadcast_to(0.18 + 0.14 * s, (nu_f, ns_f))
        sc.add_velvet_grid(flap_vel, COL_WRAP_VELVET * (1.15 if side < 0 else 1.0), ord_f)

        u_fl = np.broadcast_to(u, (nu_f, ns_f)).reshape(-1, 1)
        s_fl = np.broadcast_to(s, (nu_f, ns_f)).reshape(-1, 1)
        pleat_f = 0.5 + 0.5 * np.sin(u_fl * 42.0)
        rim_top = smoothstep(0.90, 1.0, s_fl)
        rim_inner = smoothstep(0.92, 1.0, u_fl)
        rim_outer = smoothstep(0.06, 0.0, u_fl)
        rim_all = np.clip(rim_top + rim_inner * 0.9 + rim_outer * 0.85, 0.0, 1.0)

        col_f = mix(COL_WRAP_DARK, COL_WRAP_MID, np.clip(0.25 + 0.58 * pleat_f + 0.15 * s_fl, 0.0, 1.0))
        col_f = mix(col_f, COL_WRAP_RIM, rim_all * 0.92)
        sz_f = 2.6 + 2.2 * rim_all.squeeze() + 0.7 * pleat_f.squeeze()
        sc.add_points(flap_pts.reshape(-1, 3), col_f, sz_f, ord_f.reshape(-1), ptype=0.0)

        sc.add_points(flap_pts[:, -1, :], COL_BURG_RIM, 4.1, 0.31, ptype=0.0)
        sc.add_points(flap_pts[-1, :, :], COL_WRAP_RIM, 3.6, 0.28, ptype=0.0)
        sc.add_points(flap_pts[0, :, :], COL_WRAP_RIM, 3.8, 0.28, ptype=0.0)


# =============================================================================
# 2. Couture Champagne-Gold Ribbon Bow & Swallowtail Ribbons
# =============================================================================
def add_ribbon_bow(sc):
    y_c = -2.12
    z_f = 0.58
    ord_base = 0.29

    t_band = np.linspace(-math.pi * 0.65, math.pi * 0.65, 90)[:, None]
    y_band = np.linspace(-0.14, 0.14, 7)[None, :]
    bx, by, bz = np.broadcast_arrays(
        0.44 * np.sin(t_band),
        y_c + y_band,
        0.42 * np.cos(t_band) + 0.16,
    )
    sc.add_points(np.stack([bx, by, bz], axis=-1).reshape(-1, 3), COL_GOLD_BRIGHT, 3.2, ord_base, ptype=0.0)

    u_k = np.linspace(-1.0, 1.0, 18)[:, None]
    v_k = np.linspace(-1.0, 1.0, 14)[None, :]
    kx, ky, kz = np.broadcast_arrays(
        0.21 * u_k,
        y_c + 0.16 * v_k * (1.0 - 0.16 * u_k * u_k),
        z_f + 0.18 * np.cos(u_k * 1.15) * np.cos(v_k * 0.75) + 0.05,
    )
    sc.add_points(np.stack([kx, ky, kz], axis=-1).reshape(-1, 3), COL_PEARL_WHITE, 4.2, ord_base + 0.02, ptype=0.0)
    sc.add_points(np.array([[0.0, y_c, z_f + 0.28]]), COL_GOLD_WARM, 28.0, ord_base + 0.03, ptype=1.0)
    sc.add_points(np.array([[0.0, y_c, z_f + 0.30]]), COL_PEARL_WHITE, 20.0, ord_base + 0.04, ptype=2.0)

    loop_configs = [
        (1.42, 0.56, 0.26, 0.36, 0.10, 0.02),
        (1.18, 0.28, 0.20, 0.26, -0.22, 0.04),
    ]
    for side in (-1.0, 1.0):
        for xr, ya, wd, zb, yt, oo in loop_configs:
            u = np.linspace(0.0, math.pi, 72)[:, None]
            v = np.linspace(-1.0, 1.0, 11)[None, :]
            su = np.sin(u)
            lx = side * (0.14 + xr * (su ** 0.78))
            ly = y_c + ya * np.sin(u * 2.0) * 0.58 + yt * su + v * wd * (0.45 + 0.75 * su)
            lz = z_f + zb * su + 0.12 * np.cos(v * 1.4) * su + 0.05
            lx, ly, lz = np.broadcast_arrays(lx, ly, lz)
            pts = np.stack([lx, ly, lz], axis=-1).reshape(-1, 3)

            edge = np.broadcast_to(smoothstep(0.68, 1.0, np.abs(v)), lx.shape).reshape(-1, 1)
            col = mix(COL_GOLD_WARM, COL_PEARL_WHITE, edge * 0.85)
            sz = 2.6 + 2.1 * edge.squeeze()
            sc.add_points(pts, col, sz, ord_base + oo, ptype=0.0)

            sc.add_points(pts.reshape(72, 11, 3)[:, 0, :], COL_PEARL_WHITE, 4.0, ord_base + oo, ptype=0.0)
            sc.add_points(pts.reshape(72, 11, 3)[:, -1, :], COL_PEARL_WHITE, 4.0, ord_base + oo, ptype=0.0)

    def _build_tail(ctrl_pts, width_start, width_end, ord_start):
        center = catmull_rom_chain(ctrl_pts, samples_per_seg=34)
        n = center.shape[0]
        tang = np.zeros_like(center)
        tang[1:-1] = center[2:] - center[:-2]
        tang[0] = center[1] - center[0]
        tang[-1] = center[-1] - center[-2]
        tang /= (np.linalg.norm(tang, axis=1, keepdims=True) + 1e-8)

        fwd = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        side_vec = np.cross(tang, fwd)
        side_vec /= (np.linalg.norm(side_vec, axis=1, keepdims=True) + 1e-8)

        u = np.linspace(0.0, 1.0, n)[:, None]
        v = np.linspace(-1.0, 1.0, 12)[None, :]
        width = mix(width_start, width_end, u ** 0.7)

        pts_grid = (
            center[:, None, :]
            + side_vec[:, None, :] * (v[..., None] * width[..., None])
            + tang[:, None, :] * (-(1.0 - np.abs(v[..., None])) * 0.28 * smoothstep(0.84, 1.0, u[..., None]))
        )
        edge = np.broadcast_to(smoothstep(0.68, 1.0, np.abs(v)), (n, 12)).reshape(-1, 1)
        end_rim = np.broadcast_to(smoothstep(0.92, 1.0, u), (n, 12)).reshape(-1, 1)
        rim = np.clip(edge + end_rim * 0.8, 0.0, 1.0)
        col = mix(COL_GOLD_WARM, COL_PEARL_WHITE, rim * 0.85)
        ord_a = np.broadcast_to(ord_start + 0.09 * u, (n, 12)).reshape(-1)
        sc.add_points(pts_grid.reshape(-1, 3), col, 2.7 + 2.0 * rim.squeeze(), ord_a, ptype=0.0)
        sc.add_points(pts_grid[:, 0, :], COL_PEARL_WHITE, 3.8, ord_start + 0.03, ptype=0.0)
        sc.add_points(pts_grid[:, -1, :], COL_PEARL_WHITE, 3.8, ord_start + 0.03, ptype=0.0)

    _build_tail(
        [
            [-0.10, y_c - 0.08, z_f + 0.14],
            [-0.68, y_c - 0.62, z_f + 0.34],
            [-1.32, y_c - 1.48, z_f + 0.36],
            [-1.42, y_c - 2.15, z_f + 0.22],
            [-1.08, y_c - 2.42, z_f + 0.10],
        ],
        0.13, 0.22, ord_base + 0.03,
    )
    _build_tail(
        [
            [0.10, y_c - 0.08, z_f + 0.12],
            [0.65, y_c - 0.58, z_f + 0.30],
            [0.98, y_c - 1.18, z_f + 0.22],
            [0.72, y_c - 1.72, z_f + 0.06],
            [0.42, y_c - 1.98, z_f - 0.08],
        ],
        0.13, 0.21, ord_base + 0.04,
    )


# =============================================================================
# 3. Sculptural Jewel-Beaded Roses & Buds
# =============================================================================
def add_rose(sc, center, direction, scale=1.0, is_champagne=False,
             petals=26, is_bud=False, order_base=0.38):
    basis = rotation_basis(direction)
    center = np.asarray(center, dtype=np.float32)

    c_vel  = COL_CHAMP_VELVET if is_champagne else COL_BURG_VELVET
    c_dark = COL_CHAMP_DARK   if is_champagne else COL_BURG_DARK
    c_mid  = COL_CHAMP_MID    if is_champagne else COL_BURG_MID
    c_hi   = COL_CHAMP_BRIGHT if is_champagne else COL_BURG_BRIGHT
    c_rim  = COL_CHAMP_RIM    if is_champagne else COL_BURG_RIM

    if not is_bud:
        sc.add_points(center + basis[:, 1] * (0.14 * scale), c_hi, 19.0 * scale, order_base, ptype=1.0)

    for k in range(petals):
        q = k / float(max(1, petals - 1))
        if is_bud:
            reach = scale * (0.42 + 0.58 * q)
            lean_deg = 6.0 + 30.0 * (q ** 1.1)
            curl_amt = 0.22 * (q ** 1.3)
            span = 1.45 - 0.15 * q
            ns, nu = 10, 12
        else:
            reach = scale * (0.28 + 0.78 * (q ** 0.92))
            lean_deg = 8.0 + 68.0 * (q ** 1.08)
            curl_amt = 0.58 * (q ** 1.15)
            span = 1.18 + 0.34 * q
            ns = 12 if q < 0.45 else 14
            nu = 14 if q < 0.4 else (18 if q < 0.75 else 22)

        s = np.linspace(0.08, 1.0, ns)[:, None]
        u = np.linspace(-1.0, 1.0, nu)[None, :]

        lean = math.radians(lean_deg)
        curl = curl_amt * smoothstep(0.56, 1.0, s)
        tip_point = 0.13 * np.exp(-((u / 0.38) ** 2)) * smoothstep(0.62, 1.0, s)
        edge_shape = 1.0 - 0.28 * (np.abs(u) ** 2.35) + tip_point
        ruffle = 0.032 * np.sin(u * 4.2 + k * 1.9) * smoothstep(0.65, 1.0, s)

        cup_r = reach * (0.14 + 0.86 * s) * (edge_shape * math.sin(lean) + 0.22 * curl + ruffle)
        cup_h = reach * (0.04 + (s * edge_shape) * math.cos(lean) - 0.24 * curl * (0.7 + 0.3 * (1.0 - np.abs(u))))
        ang = GOLDEN_ANGLE * k + u * span * 0.58

        lx, ly, lz = np.broadcast_arrays(
            cup_r * np.cos(ang),
            cup_h,
            cup_r * np.sin(ang),
        )
        local = np.stack([lx, ly, lz], axis=-1)
        world = center + local @ basis.T

        ord_p = order_base + 0.14 * q

        vel_r = cup_r * 0.96
        vx, vy, vz = np.broadcast_arrays(
            vel_r * np.cos(ang),
            cup_h - 0.035 * scale,
            vel_r * np.sin(ang),
        )
        vel_world = center + np.stack([vx, vy, vz], axis=-1) @ basis.T
        vel_col = mix(c_vel * 0.65, c_vel * 1.55, np.broadcast_to(s, (ns, nu))[..., None])
        sc.add_velvet_grid(vel_world, vel_col, ord_p)

        s_f = np.broadcast_to(s, (ns, nu)).reshape(-1, 1)
        u_f = np.broadcast_to(u, (ns, nu)).reshape(-1, 1)
        rim_top = smoothstep(0.82, 1.0, s_f)
        rim_side = smoothstep(0.86, 1.0, np.abs(u_f)) * smoothstep(0.28, 0.72, s_f)
        rim = np.clip(rim_top + 0.85 * rim_side, 0.0, 1.0)

        shade = np.clip(0.14 + 0.56 * s_f + 0.24 * q - 0.08 * (u_f ** 2), 0.0, 1.0)
        col = mix(c_dark, c_mid, shade)
        col = mix(col, c_hi, smoothstep(0.55, 0.95, s_f) * 0.55)
        col = mix(col, c_rim, rim * 0.95)

        sz = (2.35 + 1.9 * rim.squeeze()) * (0.85 + 0.28 * scale)
        sc.add_points(world.reshape(-1, 3), col, sz, ord_p + 0.02 * s_f.squeeze(), ptype=0.0)

        top_edge = world[-1, :, :]
        left_edge = world[2:, 0, :]
        right_edge = world[2:, -1, :]
        top_mid = 0.5 * (top_edge[:-1] + top_edge[1:])
        rim_all = np.vstack([top_edge, top_mid, left_edge, right_edge])
        rim_sz = (3.4 + 1.0 * q) * (0.85 + 0.2 * scale)
        sc.add_points(rim_all, c_rim, rim_sz, ord_p + 0.025, ptype=0.0)

        if (not is_bud) and k >= petals - 7 and k % 2 == 0:
            glint_pt = world[-1, nu // 2, :][None, :]
            sc.add_points(glint_pt, c_rim, 14.0 * scale, ord_p + 0.04, ptype=2.0)


def add_stem(sc, p_start, p_end, order=0.34):
    p0 = np.asarray(p_start, dtype=np.float32)
    p2 = np.asarray(p_end, dtype=np.float32)
    mid = 0.5 * (p0 + p2) + np.array([RNG.uniform(-0.18, 0.18), 0.1, -0.10], dtype=np.float32)
    t = np.linspace(0.0, 1.0, 32)[:, None]
    pts = (1.0 - t) ** 2 * p0 + 2.0 * (1.0 - t) * t * mid + t ** 2 * p2
    sc.add_points(pts, COL_GOLD_DEEP * 1.15, 2.5, order, ptype=0.0)


# =============================================================================
# 4. Filigree Golden Rose Leaves & Baby's Breath Sprigs
# =============================================================================
def add_golden_leaf(sc, base, direction, length=1.05, width=0.38, order=0.55):
    basis = rotation_basis(direction)
    base = np.asarray(base, dtype=np.float32)

    ns, nu = 15, 9
    s = np.linspace(0.0, 1.0, ns)[:, None]
    u = np.linspace(-1.0, 1.0, nu)[None, :]
    profile = np.sin(s * math.pi) ** 0.78 * (1.0 - 0.18 * s)
    arch = -0.16 * length * (s ** 1.8) + 0.06 * width * (1.0 - np.abs(u))

    lx, ly, lz = np.broadcast_arrays(u * width * profile, s * length, arch)
    world = base + np.stack([lx, ly, lz], axis=-1) @ basis.T
    sc.add_velvet_grid(world - basis[:, 2] * 0.03, COL_LEAF_VELVET, order)

    edge = np.broadcast_to(smoothstep(0.68, 1.0, np.abs(u)), (ns, nu)).reshape(-1, 1)
    midrib = np.broadcast_to(smoothstep(0.28, 0.0, np.abs(u)), (ns, nu)).reshape(-1, 1)
    col = mix(COL_GOLD_DEEP, COL_GOLD_BRIGHT, np.clip(edge * 0.85 + midrib * 0.7, 0.0, 1.0))
    sc.add_points(world.reshape(-1, 3), col, 2.3 + 1.5 * edge.squeeze(), order + 0.02, ptype=0.0)

    sc.add_points(world[:, 0, :], COL_GOLD_BRIGHT, 3.2, order + 0.03, ptype=0.0)
    sc.add_points(world[:, -1, :], COL_GOLD_BRIGHT, 3.2, order + 0.03, ptype=0.0)
    sc.add_points(world[:, nu // 2, :], COL_GOLD_BRIGHT, 3.0, order + 0.03, ptype=0.0)


def add_babys_breath_sprig(sc, base, direction, height=1.25, spread=0.55, order=0.60):
    basis = rotation_basis(direction)
    base = np.asarray(base, dtype=np.float32)

    def _blossom_cluster(tip_world, ord_t):
        n_buds = int(RNG.integers(4, 7))
        for _ in range(n_buds):
            off = RNG.normal(0.0, 0.068, 3).astype(np.float32)
            b_pos = tip_world + off
            ring_ang = np.linspace(0.0, 2.0 * math.pi, 5, endpoint=False)
            r_b = 0.032
            pet = np.stack([r_b * np.cos(ring_ang), r_b * np.sin(ring_ang), np.zeros(5)], axis=-1)
            pet = pet @ basis.T + b_pos
            sc.add_points(pet, COL_PEARL_WHITE, 2.7, ord_t, ptype=0.0)
            sc.add_points(b_pos[None, :], COL_GOLD_BRIGHT, 3.8, ord_t, ptype=0.0)
        if RNG.random() < 0.35:
            sc.add_points(tip_world[None, :], COL_PEARL_WHITE, 10.5, ord_t + 0.02, ptype=2.0)

    n_branches = 6
    for i in range(n_branches):
        t0 = 0.25 + 0.65 * (i / float(n_branches - 1))
        phi = i * 2.15 + RNG.uniform(-0.35, 0.35)
        start_local = np.array([0.0, height * t0 * 0.65, 0.0], dtype=np.float32)
        end_local = np.array([
            spread * (0.45 + 0.55 * (i % 2)) * math.cos(phi),
            height * (0.55 + 0.50 * (i / float(n_branches - 1))),
            spread * 0.45 * math.sin(phi),
        ], dtype=np.float32)
        s_w = base + start_local @ basis.T
        e_w = base + end_local @ basis.T

        t = np.linspace(0.0, 1.0, 16)[:, None]
        twig = mix(s_w, e_w, t)
        sc.add_points(twig, COL_GOLD_WARM * 0.82, 2.0, order, ptype=0.0)
        _blossom_cluster(e_w, order + 0.03)

    top_w = base + np.array([0.0, height, 0.0], dtype=np.float32) @ basis.T
    t = np.linspace(0.0, 1.0, 20)[:, None]
    sc.add_points(mix(base, top_w, t), COL_GOLD_WARM * 0.85, 2.1, order, ptype=0.0)
    _blossom_cluster(top_w, order + 0.04)


# =============================================================================
# 5. Intricate 6-Pointed Crystalline Snowflakes
# =============================================================================
def add_snowflake(sc, center, radius=0.45, order=0.80, tilt_z=0.0, tilt_y=0.0):
    c = np.asarray(center, dtype=np.float32)
    rz = np.array([
        [math.cos(tilt_z), -math.sin(tilt_z), 0.0],
        [math.sin(tilt_z),  math.cos(tilt_z), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    ry = np.array([
        [ math.cos(tilt_y), 0.0, math.sin(tilt_y)],
        [ 0.0, 1.0, 0.0],
        [-math.sin(tilt_y), 0.0, math.cos(tilt_y)],
    ], dtype=np.float32)
    rot = rz @ ry

    pts = []
    sizes = []

    for k in range(6):
        ang = k * (math.pi / 3.0)
        dx, dy = math.cos(ang), math.sin(ang)

        rs = np.linspace(0.0, radius, 15)
        arm = np.stack([rs * dx, rs * dy, np.zeros_like(rs)], axis=-1)
        pts.append(arm)
        sizes.append(np.linspace(3.4, 2.4, len(rs)))

        for frac, blen in ((0.30, 0.18), (0.56, 0.34), (0.79, 0.22)):
            bx, by = radius * frac * dx, radius * frac * dy
            for sgn in (-1.0, 1.0):
                b_ang = ang + sgn * 0.92
                br = np.linspace(0.0, radius * blen, 7)
                barb = np.stack([bx + br * math.cos(b_ang), by + br * math.sin(b_ang), np.zeros_like(br)], axis=-1)
                pts.append(barb)
                sizes.append(np.full(len(br), 2.55))

        next_ang = (k + 1) * (math.pi / 3.0)
        hr = radius * 0.24
        p_a = np.array([hr * dx, hr * dy, 0.0], dtype=np.float32)
        p_b = np.array([hr * math.cos(next_ang), hr * math.sin(next_ang), 0.0], dtype=np.float32)
        ht = np.linspace(0.0, 1.0, 6)[:, None]
        pts.append(mix(p_a, p_b, ht))
        sizes.append(np.full(6, 2.2))

    all_pts = np.vstack(pts) @ rot.T + c
    all_sz = np.concatenate(sizes)
    sc.add_points(all_pts, COL_SNOW_WHITE, all_sz, order, ptype=3.0)
    sc.add_points(c[None, :], COL_GOLD_BRIGHT, 30.0 * radius, order, ptype=1.0)
    sc.add_points(c[None, :], COL_PEARL_WHITE, 28.0 * radius, order + 0.01, ptype=2.0)


# =============================================================================
# 6. Swirling Spiral -> Giant Heart Light Trail & Ambient Starbursts
# =============================================================================
def add_spiral_heart_trail(sc):
    ctrl = [
        [-0.55, -5.22,  0.55],
        [ 0.35, -4.80,  0.96],
        [ 1.32, -4.28,  0.76],
        [ 1.85, -3.65,  0.10],
        [ 1.15, -3.02, -0.95],
        [-0.78, -3.28, -1.08],
        [-2.02, -3.22, -0.25],
        [-2.62, -2.42,  0.65],
        [-1.92, -1.55,  1.26],
        [-0.18, -0.82,  1.50],
        [ 1.52, -0.68,  1.22],
        [ 2.68, -0.45,  0.62],
        [ 3.08,  0.62, -0.02],
        [ 2.55,  1.96, -0.62],
        [ 2.95,  3.18, -0.32],
        [ 2.38,  4.46, -0.05],
        [ 1.18,  4.86,  0.14],
        [ 0.12,  4.22, -0.18],
        [-0.95,  4.48,  0.12],
        [-2.18,  3.96,  0.26],
        [-2.92,  2.88,  0.02],
        [-2.58,  1.95, -0.35],
    ]
    curve = catmull_rom_chain(ctrl, samples_per_seg=48)
    n = curve.shape[0]
    t_param = np.linspace(0.0, 1.0, n, dtype=np.float32)
    ord_trail = 0.60 + 0.34 * t_param

    sc.add_points(curve, COL_TRAIL_PEACH, 3.4, ord_trail, ptype=0.0, trail=t_param)
    sc.add_points(curve[::4], COL_GOLD_WARM, 15.0, ord_trail[::4], ptype=1.0, trail=t_param[::4])
    pearl_idx = np.arange(0, n, 18)
    sc.add_points(curve[pearl_idx], COL_PEARL_WHITE, 5.6, ord_trail[pearl_idx], ptype=0.0, trail=t_param[pearl_idx])
    star_idx = np.arange(6, n, 32)
    sc.add_points(curve[star_idx], COL_PEARL_WHITE, 21.5, ord_trail[star_idx] + 0.01, ptype=2.0, trail=t_param[star_idx])

    dust_idx = RNG.integers(0, n, 520)
    dust_pts = curve[dust_idx] + RNG.normal(0.0, 0.15, (520, 3)).astype(np.float32)
    sc.add_points(
        dust_pts,
        mix(COL_TRAIL_PEACH, COL_PEARL_WHITE, RNG.uniform(0.0, 1.0, (520, 1))),
        RNG.uniform(1.7, 3.8, 520),
        ord_trail[dust_idx],
        ptype=0.0,
        trail=t_param[dust_idx],
    )

    arc_ctrl = [
        [ 0.12,  4.22, -0.18],
        [-0.38,  3.52, -0.35],
        [-1.08,  3.92,  0.18],
        [-1.85,  4.28,  0.22],
        [-2.75,  3.60,  0.10],
    ]
    arc = catmull_rom_chain(arc_ctrl, samples_per_seg=30)
    ta = np.linspace(0.75, 1.0, len(arc), dtype=np.float32)
    sc.add_points(arc, COL_GOLD_WARM, 2.8, 0.78 + 0.14 * np.linspace(0, 1, len(arc)), ptype=0.0, trail=ta)
    sc.add_points(arc[::16], COL_PEARL_WHITE, 15.0, 0.85, ptype=2.0, trail=ta[::16])

    snowflakes = [
        (( 1.55,  4.78,  0.18), 0.58, 0.88, 0.12, -0.12),
        ((-1.82,  4.06,  0.28), 0.50, 0.90, -0.15, 0.14),
        (( 1.78,  0.96,  0.88), 0.42, 0.78, 0.25, -0.18),
        (( 2.52, -0.52,  0.76), 0.44, 0.74, -0.10, -0.22),
        (( 0.20, -0.82,  1.48), 0.38, 0.72, 0.18, 0.04),
        ((-1.68, -1.66,  1.12), 0.26, 0.70, -0.22, 0.18),
        ((-1.78, -3.28,  0.65), 0.30, 0.68, 0.14, 0.20),
        (( 1.08, -4.18,  0.80), 0.29, 0.64, -0.12, -0.15),
    ]
    for pos, rad, ord_s, tz, ty in snowflakes:
        add_snowflake(sc, pos, radius=rad, order=ord_s, tilt_z=tz, tilt_y=ty)

    ambient_stars = [
        (-2.55,  2.72,  0.30, 20.0),
        (-2.82,  1.75,  0.25, 18.0),
        (-1.42,  4.48,  0.10, 19.0),
        ( 2.85,  2.22, -0.20, 18.0),
        (-2.52, -0.88,  0.65, 21.0),
        ( 1.98, -1.78,  0.55, 20.0),
        (-0.88, -1.95,  1.25, 17.0),
        ( 2.28, -2.55,  0.35, 18.0),
        ( 0.00,  5.35,  0.20, 22.0),
        (-3.20,  0.40,  0.40, 19.0),
    ]
    for sx, sy, sz, ss in ambient_stars:
        sc.add_points(np.array([[sx, sy, sz]]), COL_PEARL_WHITE, ss, RNG.uniform(0.68, 0.96), ptype=2.0)

    n_sky = 340
    sky = np.stack([
        RNG.uniform(-3.6, 3.6, n_sky),
        RNG.uniform(-5.6, 5.6, n_sky),
        RNG.uniform(-2.0, 2.0, n_sky),
    ], axis=-1)
    sc.add_points(sky, COL_GOLD_BRIGHT, RNG.uniform(1.6, 3.8, n_sky), RNG.uniform(0.20, 0.98, n_sky), ptype=0.0)


# =============================================================================
# Build Complete 3D Bouquet Scene
# =============================================================================
def build_scene():
    sc = SceneBuilder()

    add_bouquet_wrap(sc)
    add_ribbon_bow(sc)

    roses = [
        (( 0.00,  0.18,  0.82), ( 0.00, 0.44, 0.90), 1.18, True,  28, False, 0.34),
        ((-1.48,  0.94,  0.32), (-0.40, 0.48, 0.78), 1.05, False, 26, False, 0.38),
        (( 0.82,  1.38,  0.26), ( 0.24, 0.50, 0.83), 1.06, False, 26, False, 0.40),
        ((-0.78,  2.26, -0.06), (-0.22, 0.58, 0.78), 1.04, True,  26, False, 0.42),
        (( 0.58,  2.86, -0.34), ( 0.14, 0.62, 0.77), 0.96, False, 24, False, 0.45),
        (( 1.68,  2.14, -0.10), ( 0.56, 0.46, 0.69), 0.84, True,  22, False, 0.46),
        (( 1.40,  0.36,  0.64), ( 0.46, 0.42, 0.78), 0.70, False, 20, False, 0.44),
        ((-0.62,  3.56, -0.28), (-0.18, 0.88, 0.44), 0.46, False, 14, True,  0.50),
        ((-2.08,  2.66,  0.04), (-0.68, 0.66, 0.32), 0.38, False, 13, True,  0.51),
        (( 2.34,  1.56,  0.08), ( 0.76, 0.56, 0.32), 0.38, False, 13, True,  0.52),
    ]
    for pos, d, s, is_ch, n_pet, bud, ord_b in roses:
        add_rose(sc, pos, d, scale=s, is_champagne=is_ch, petals=n_pet, is_bud=bud, order_base=ord_b)
        add_stem(sc, (pos[0] * 0.18, -1.65, pos[2] * 0.15 - 0.1), pos, order=0.33)

    leaves = [
        ((-1.95,  1.10,  0.22), (-0.96,  0.26,  0.10), 1.12, 0.34),
        ((-2.05,  1.52,  0.06), (-0.88,  0.46,  0.02), 0.74, 0.24),
        (( 1.98,  0.96,  0.26), ( 0.96,  0.20,  0.12), 1.04, 0.32),
        (( 1.16,  3.06, -0.35), ( 0.38,  0.92, -0.08), 0.92, 0.26),
        (( 1.24,  2.98, -0.36), ( 0.86,  0.50, -0.05), 0.68, 0.20),
        (( 1.06,  3.00, -0.32), (-0.28,  0.95, -0.04), 0.60, 0.18),
        (( 0.80,  0.06,  0.70), ( 0.78, -0.35,  0.48), 0.56, 0.18),
    ]
    for b, d, ln, wd in leaves:
        add_golden_leaf(sc, b, d, length=ln, width=wd, order=0.52)

    sprigs = [
        (( 0.00,  0.90,  0.42), (-0.18, 0.94, 0.26), 1.35, 0.55),
        (( 0.22,  0.86,  0.34), ( 0.24, 0.94, 0.22), 1.48, 0.52),
        ((-0.55,  1.25,  0.25), (-0.42, 0.88, 0.20), 1.15, 0.45),
        ((-1.42,  1.45,  0.28), (-0.65, 0.72, 0.24), 1.12, 0.44),
        ((-1.15,  2.10, -0.05), (-0.52, 0.84, 0.12), 1.02, 0.42),
        ((-0.12,  2.42, -0.22), ( 0.05, 0.98, 0.05), 1.38, 0.46),
        (( 0.98,  2.05, -0.08), ( 0.46, 0.88, 0.12), 1.08, 0.42),
        (( 1.56,  1.50,  0.24), ( 0.68, 0.70, 0.22), 1.05, 0.40),
        (( 1.85,  2.22, -0.08), ( 0.78, 0.60, 0.15), 0.95, 0.36),
        ((-0.82,  0.02,  0.65), (-0.68, 0.55, 0.46), 0.78, 0.34),
        (( 0.72, -0.02,  0.68), ( 0.68, 0.52, 0.48), 0.76, 0.34),
        ((-1.82,  1.95,  0.14), (-0.82, 0.55, 0.12), 0.88, 0.35),
        (( 0.38,  3.12, -0.35), (-0.18, 0.96, 0.06), 0.95, 0.34),
        (( 1.18,  2.95, -0.28), ( 0.58, 0.80, 0.06), 0.90, 0.34),
    ]
    for b, d, h, sp in sprigs:
        add_babys_breath_sprig(sc, b, d, height=h, spread=sp, order=0.56)

    add_spiral_heart_trail(sc)

    return sc.build_buffers()


# =============================================================================
# GLSL Shaders
# =============================================================================
VELVET_VERT = """
#version 120
attribute vec3 aPos;
attribute vec3 aCol;
attribute float aOrder;

uniform mat4 uProj;
uniform mat4 uView;
uniform mat4 uModel;
uniform float uReveal;

varying vec3 vCol;
varying float vOrder;

void main() {
    vCol = aCol;
    vOrder = aOrder;
    gl_Position = uProj * uView * uModel * vec4(aPos, 1.0);
}
"""

VELVET_FRAG = """
#version 120
uniform float uReveal;
varying vec3 vCol;
varying float vOrder;

void main() {
    if (vOrder > uReveal) discard;
    float fade = smoothstep(uReveal + 0.01, uReveal - 0.06, vOrder);
    gl_FragColor = vec4(vCol * fade, 1.0);
}
"""

PARTICLE_VERT = """
#version 120
attribute vec3 aPos;
attribute vec3 aCol;
attribute float aSize;
attribute float aOrder;
attribute float aPhase;
attribute float aType;
attribute float aTrail;

uniform mat4 uProj;
uniform mat4 uView;
uniform mat4 uModel;
uniform float uTime;
uniform float uReveal;
uniform float uPointScale;

varying vec3 vCol;
varying float vAlpha;
varying float vType;
varying float vPhase;

void main() {
    vec4 eyePos = uView * uModel * vec4(aPos, 1.0);
    gl_Position = uProj * eyePos;

    if (aOrder > uReveal + 0.015) {
        gl_PointSize = 0.0;
        vAlpha = 0.0;
        vCol = vec3(0.0);
        vType = aType;
        vPhase = aPhase;
        return;
    }

    float age = uReveal - aOrder;
    float appear = smoothstep(-0.015, 0.045, age);
    float pop = exp(-pow((age - 0.022) / 0.032, 2.0));

    float twinkle = 0.74 + 0.26 * sin(uTime * 3.6 + aPhase);
    if (aType > 1.5 && aType < 2.5) {
        twinkle = 0.52 + 0.48 * sin(uTime * 4.4 + aPhase * 1.7);
    }

    float pulse = 0.0;
    if (aTrail >= 0.0) {
        float head1 = fract(uTime * 0.14);
        float head2 = fract(uTime * 0.14 + 0.50);
        float d1 = min(abs(aTrail - head1), 1.0 - abs(aTrail - head1));
        float d2 = min(abs(aTrail - head2), 1.0 - abs(aTrail - head2));
        pulse = 0.72 * exp(-pow(d1 / 0.068, 2.0)) + 0.50 * exp(-pow(d2 / 0.068, 2.0));
    }

    float dist = max(1.5, -eyePos.z);
    float sizeFactor = appear * (1.0 + 0.60 * pop + 0.50 * pulse);
    if (aType > 1.5 && aType < 2.5) {
        sizeFactor *= (0.72 + 0.46 * twinkle);
    }
    gl_PointSize = clamp(aSize * uPointScale * (13.6 / dist) * sizeFactor, 1.0, 108.0);

    vec3 boosted = aCol * (0.88 + 0.34 * twinkle + 0.90 * pop + 0.95 * pulse);
    vCol = clamp(boosted, 0.0, 1.65);
    vAlpha = appear * (0.88 + 0.12 * twinkle + 0.25 * pop);
    vType = aType;
    vPhase = aPhase;
}
"""

PARTICLE_FRAG = """
#version 120
varying vec3 vCol;
varying float vAlpha;
varying float vType;
varying float vPhase;

void main() {
    if (vAlpha <= 0.005) discard;
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r = length(p);
    if (r > 1.0) discard;

    float intensity = 0.0;
    vec3 outCol = vCol;

    if (vType < 0.5) {
        float core = exp(-r * r * 14.0);
        float halo = exp(-r * r * 4.2) * 0.46;
        intensity = (core + halo) * 0.90;
        outCol = mix(vCol, vec3(1.0, 0.99, 0.96), core * 0.45);
    } else if (vType < 1.5) {
        float glow = pow(clamp(1.0 - r, 0.0, 1.0), 2.4);
        intensity = glow * 0.28;
    } else if (vType < 2.5) {
        float ax = abs(p.x);
        float ay = abs(p.y);
        float spikeH = exp(-ay * 17.0) * pow(clamp(1.0 - ax, 0.0, 1.0), 1.55);
        float spikeV = exp(-ax * 17.0) * pow(clamp(1.0 - ay, 0.0, 1.0), 1.55);
        float dx = abs(p.x * 0.7071 - p.y * 0.7071);
        float dy = abs(p.x * 0.7071 + p.y * 0.7071);
        float diag = (exp(-dy * 23.0) * pow(clamp(1.0 - dx * 1.4, 0.0, 1.0), 2.1)
                    + exp(-dx * 23.0) * pow(clamp(1.0 - dy * 1.4, 0.0, 1.0), 2.1)) * 0.42;
        float center = exp(-r * r * 19.0);
        intensity = (center * 1.25 + spikeH + spikeV + diag) * 0.95;
        outCol = mix(vCol, vec3(1.0, 0.99, 0.97), clamp(center + 0.38 * (spikeH + spikeV), 0.0, 1.0));
    } else {
        float core = exp(-r * r * 16.0);
        float halo = exp(-r * r * 5.0) * 0.50;
        intensity = (core * 1.15 + halo) * 0.92;
        outCol = mix(vCol, vec3(1.0, 1.0, 1.0), core * 0.58);
    }

    gl_FragColor = vec4(outCol * intensity * vAlpha, intensity * vAlpha);
}
"""


def compile_program(vert_src, frag_src):
    def _compile(src, stype):
        sh = glCreateShader(stype)
        glShaderSource(sh, src)
        glCompileShader(sh)
        if not glGetShaderiv(sh, GL_COMPILE_STATUS):
            log = glGetShaderInfoLog(sh).decode("utf-8", errors="replace")
            raise RuntimeError(f"Shader compile error:\n{log}")
        return sh

    vs = _compile(vert_src, GL_VERTEX_SHADER)
    fs = _compile(frag_src, GL_FRAGMENT_SHADER)
    prog = glCreateProgram()
    glAttachShader(prog, vs)
    glAttachShader(prog, fs)
    glLinkProgram(prog)
    if not glGetProgramiv(prog, GL_LINK_STATUS):
        log = glGetProgramInfoLog(prog).decode("utf-8", errors="replace")
        raise RuntimeError(f"Program link error:\n{log}")
    glDeleteShader(vs)
    glDeleteShader(fs)
    return prog


def upload_vbo(data):
    vbo = int(glGenBuffers(1))
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)
    glBindBuffer(GL_ARRAY_BUFFER, 0)
    return vbo


# =============================================================================
# Main Live Window + MP4 Export
# =============================================================================
def main():
    print("=" * 56)
    print("  Building 3D Sparkling Flower Bouquet...")
    print("=" * 56)
    t_build = time.perf_counter()
    particles, velvet_mesh = build_scene()
    n_particles = particles.shape[0]
    n_mesh_verts = velvet_mesh.shape[0]
    print(f"  Particles : {n_particles:,}")
    print(f"  Velvet tris: {n_mesh_verts // 3:,}")
    print(f"  Built in  : {time.perf_counter() - t_build:.2f}s")

    if not glfw.init():
        sys.exit("Failed to initialize GLFW.")

    screen_w, screen_h = 1920, 1080
    try:
        monitor = glfw.get_primary_monitor()
        if monitor:
            mode = glfw.get_video_mode(monitor)
            screen_w, screen_h = mode.size.width, mode.size.height
    except Exception:
        pass

    # Much larger vertical window filling almost the entire screen height
    win_h = int(min(1760, max(860, screen_h * 0.99)))
    win_h = (win_h // 2) * 2
    win_w = int(round(win_h * 9.0 / 16.0))
    win_w = (win_w // 2) * 2

    glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
    glfw.window_hint(glfw.FOCUSED, glfw.TRUE)
    glfw.window_hint(glfw.RESIZABLE, glfw.TRUE)
    glfw.window_hint(glfw.SAMPLES, 4)

    window = glfw.create_window(win_w, win_h, "3D Sparkling Flower Bouquet  |  Drag to Rotate  |  R to Replay", None, None)
    if not window:
        glfw.terminate()
        sys.exit("Failed to create OpenGL window.")

    glfw.set_window_pos(window, max(4, (screen_w - win_w) // 2), max(4, (screen_h - win_h) // 2))
    glfw.make_context_current(window)
    glfw.swap_interval(1)

    state = {
        "dragging": False,
        "last_x": 0.0,
        "last_y": 0.0,
        "user_yaw": 0.0,
        "user_pitch": 0.0,
        "user_zoom": 0.0,
        "start_time": time.perf_counter(),
        "replay_reset": False,
    }

    def on_mouse_btn(win, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT:
            state["dragging"] = (action == glfw.PRESS)
            if state["dragging"]:
                state["last_x"], state["last_y"] = glfw.get_cursor_pos(win)

    def on_cursor(win, xpos, ypos):
        if state["dragging"]:
            dx = xpos - state["last_x"]
            dy = ypos - state["last_y"]
            state["last_x"], state["last_y"] = xpos, ypos
            state["user_yaw"] += dx * 0.0085
            state["user_pitch"] = float(np.clip(state["user_pitch"] + dy * 0.006, -0.55, 0.55))

    def on_scroll(win, xoff, yoff):
        state["user_zoom"] = float(np.clip(state["user_zoom"] - yoff * 0.75, -6.5, 6.0))

    def on_key(win, key, scancode, action, mods):
        if action == glfw.PRESS:
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(win, True)
            elif key == glfw.KEY_R:
                state["replay_reset"] = True
                state["user_yaw"] = 0.0
                state["user_pitch"] = 0.0
                state["user_zoom"] = 0.0

    glfw.set_mouse_button_callback(window, on_mouse_btn)
    glfw.set_cursor_pos_callback(window, on_cursor)
    glfw.set_scroll_callback(window, on_scroll)
    glfw.set_key_callback(window, on_key)

    glClearColor(0.0, 0.0, 0.0, 1.0)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_POINT_SPRITE)
    glEnable(GL_PROGRAM_POINT_SIZE)
    glPixelStorei(GL_PACK_ALIGNMENT, 1)

    velvet_prog = compile_program(VELVET_VERT, VELVET_FRAG)
    part_prog   = compile_program(PARTICLE_VERT, PARTICLE_FRAG)

    vbo_mesh = upload_vbo(velvet_mesh)
    vbo_part = upload_vbo(particles)

    v_loc_pos   = glGetAttribLocation(velvet_prog, "aPos")
    v_loc_col   = glGetAttribLocation(velvet_prog, "aCol")
    v_loc_order = glGetAttribLocation(velvet_prog, "aOrder")
    v_u_proj    = glGetUniformLocation(velvet_prog, "uProj")
    v_u_view    = glGetUniformLocation(velvet_prog, "uView")
    v_u_model   = glGetUniformLocation(velvet_prog, "uModel")
    v_u_reveal  = glGetUniformLocation(velvet_prog, "uReveal")

    p_loc_pos   = glGetAttribLocation(part_prog, "aPos")
    p_loc_col   = glGetAttribLocation(part_prog, "aCol")
    p_loc_size  = glGetAttribLocation(part_prog, "aSize")
    p_loc_order = glGetAttribLocation(part_prog, "aOrder")
    p_loc_phase = glGetAttribLocation(part_prog, "aPhase")
    p_loc_type  = glGetAttribLocation(part_prog, "aType")
    p_loc_trail = glGetAttribLocation(part_prog, "aTrail")
    p_u_proj    = glGetUniformLocation(part_prog, "uProj")
    p_u_view    = glGetUniformLocation(part_prog, "uView")
    p_u_model   = glGetUniformLocation(part_prog, "uModel")
    p_u_time    = glGetUniformLocation(part_prog, "uTime")
    p_u_reveal  = glGetUniformLocation(part_prog, "uReveal")
    p_u_scale   = glGetUniformLocation(part_prog, "uPointScale")

    # Setup MP4 writer with safe fallback folders so OneDrive locks never abort recording
    script_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    candidate_dirs = [
        script_dir,
        os.path.join(os.path.expanduser("~"), "Videos"),
        os.path.join(os.path.expanduser("~"), "Documents"),
        os.getcwd(),
    ]
    output_path = os.path.join(script_dir, OUTPUT_FILENAME)
    writer = None
    record_active = False
    recorded_frames = 0

    for folder in candidate_dirs:
        try:
            os.makedirs(folder, exist_ok=True)
            candidate_path = os.path.join(folder, OUTPUT_FILENAME)
            if os.path.exists(candidate_path):
                stem, ext = os.path.splitext(OUTPUT_FILENAME)
                candidate_path = os.path.join(folder, f"{stem}_{int(time.time()) % 10000}{ext}")
            writer = imageio.get_writer(
                candidate_path,
                fps=FPS,
                codec="libx264",
                pixelformat="yuv420p",
                quality=9,
                macro_block_size=1,
                ffmpeg_params=["-preset", "fast"],
            )
            output_path = candidate_path
            record_active = True
            print(f"  Live window open! Recording 15s MP4 to: {output_path}")
            break
        except Exception:
            writer = None

    if not record_active:
        print("  Live window open! (MP4 export skipped; live showcase runs normally.)")

    try:
        last_record_ts = 0.0
        while not glfw.window_should_close(window):
            glfw.poll_events()
            now = time.perf_counter()
            if state["replay_reset"]:
                state["start_time"] = now
                state["replay_reset"] = False

            if record_active:
                t_sec = recorded_frames / float(FPS)
            else:
                t_sec = now - state["start_time"]

            fb_w, fb_h = glfw.get_framebuffer_size(window)
            if fb_w < 2 or fb_h < 2:
                continue
            glViewport(0, 0, fb_w, fb_h)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

            aspect = fb_w / float(fb_h)
            proj = mat4_perspective(48.0, aspect, 0.2, 80.0)
            reveal_norm = float(smoothstep(0.0, REVEAL_DURATION_SEC, t_sec))
            reveal = reveal_norm * 1.15

            # Bold, dramatic framing with gentle cinematic zoom-in over the 15s showcase
            cam_dist = 11.45 - 1.35 * float(smoothstep(0.0, 13.0, t_sec)) + state["user_zoom"]
            cam_dist = max(4.0, cam_dist)
            view = mat4_look_at((0.0, 0.02, cam_dist), (0.0, 0.02, 0.0))

            auto_yaw = math.sin(t_sec * 0.45) * 0.30
            auto_pitch = math.sin(t_sec * 0.30) * 0.065
            model = mat4_rot_x(auto_pitch + state["user_pitch"]) @ mat4_rot_y(auto_yaw + state["user_yaw"])

            proj_gl  = np.ascontiguousarray(proj.T, dtype=np.float32)
            view_gl  = np.ascontiguousarray(view.T, dtype=np.float32)
            model_gl = np.ascontiguousarray(model.T, dtype=np.float32)

            pt_scale = (fb_h / 960.0) * 1.42

            # ---- PASS 1: Solid dark-velvet depth occlusion pass ----
            glDisable(GL_BLEND)
            glDepthMask(GL_TRUE)
            glEnable(GL_POLYGON_OFFSET_FILL)
            glPolygonOffset(2.5, 2.5)
            glUseProgram(velvet_prog)
            glUniformMatrix4fv(v_u_proj, 1, GL_FALSE, proj_gl)
            glUniformMatrix4fv(v_u_view, 1, GL_FALSE, view_gl)
            glUniformMatrix4fv(v_u_model, 1, GL_FALSE, model_gl)
            glUniform1f(v_u_reveal, reveal)

            glBindBuffer(GL_ARRAY_BUFFER, vbo_mesh)
            stride_m = 7 * 4
            if v_loc_pos >= 0:
                glEnableVertexAttribArray(v_loc_pos)
                glVertexAttribPointer(v_loc_pos, 3, GL_FLOAT, GL_FALSE, stride_m, ctypes.c_void_p(0))
            if v_loc_col >= 0:
                glEnableVertexAttribArray(v_loc_col)
                glVertexAttribPointer(v_loc_col, 3, GL_FLOAT, GL_FALSE, stride_m, ctypes.c_void_p(12))
            if v_loc_order >= 0:
                glEnableVertexAttribArray(v_loc_order)
                glVertexAttribPointer(v_loc_order, 1, GL_FLOAT, GL_FALSE, stride_m, ctypes.c_void_p(24))

            glDrawArrays(GL_TRIANGLES, 0, n_mesh_verts)

            for loc in (v_loc_pos, v_loc_col, v_loc_order):
                if loc >= 0:
                    glDisableVertexAttribArray(loc)
            glDisable(GL_POLYGON_OFFSET_FILL)

            # ---- PASS 2: Additive luminous crystal particles & starbursts ----
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            glDepthMask(GL_FALSE)
            glUseProgram(part_prog)
            glUniformMatrix4fv(p_u_proj, 1, GL_FALSE, proj_gl)
            glUniformMatrix4fv(p_u_view, 1, GL_FALSE, view_gl)
            glUniformMatrix4fv(p_u_model, 1, GL_FALSE, model_gl)
            glUniform1f(p_u_time, t_sec)
            glUniform1f(p_u_reveal, reveal)
            glUniform1f(p_u_scale, pt_scale)

            glBindBuffer(GL_ARRAY_BUFFER, vbo_part)
            stride_p = 11 * 4
            attribs = [
                (p_loc_pos,   3, 0),
                (p_loc_col,   3, 12),
                (p_loc_size,  1, 24),
                (p_loc_order, 1, 28),
                (p_loc_phase, 1, 32),
                (p_loc_type,  1, 36),
                (p_loc_trail, 1, 40),
            ]
            for loc, comp, off in attribs:
                if loc >= 0:
                    glEnableVertexAttribArray(loc)
                    glVertexAttribPointer(loc, comp, GL_FLOAT, GL_FALSE, stride_p, ctypes.c_void_p(off))

            glDrawArrays(GL_POINTS, 0, n_particles)

            for loc, _, _ in attribs:
                if loc >= 0:
                    glDisableVertexAttribArray(loc)

            glBindBuffer(GL_ARRAY_BUFFER, 0)
            glDepthMask(GL_TRUE)
            glDisable(GL_BLEND)

            if record_active and writer is not None:
                try:
                    raw = glReadPixels(0, 0, fb_w, fb_h, GL_RGB, GL_UNSIGNED_BYTE)
                    img = np.frombuffer(raw, dtype=np.uint8).reshape(fb_h, fb_w, 3)
                    ew, eh = (fb_w // 2) * 2, (fb_h // 2) * 2
                    img = np.flipud(img[:eh, :ew])
                    writer.append_data(img)
                    recorded_frames += 1
                    if recorded_frames % 60 == 0 or recorded_frames == TOTAL_RECORD_FRAMES:
                        print(f"  MP4 progress: {recorded_frames}/{TOTAL_RECORD_FRAMES} frames")
                    if recorded_frames >= TOTAL_RECORD_FRAMES:
                        writer.close()
                        writer = None
                        record_active = False
                        state["start_time"] = time.perf_counter() - t_sec
                        print(f"  Saved 15s MP4 to: {output_path}")
                        print("  Live showcase continues! Drag to rotate, scroll to zoom, R to replay, ESC to quit.")
                except Exception as exc:
                    print(f"  Stopped MP4 recording: {exc}")
                    record_active = False
                    if writer is not None:
                        try:
                            writer.close()
                        except Exception:
                            pass
                        writer = None

            glfw.swap_buffers(window)

            if record_active:
                dt = time.perf_counter() - last_record_ts
                if dt < (1.0 / FPS) * 0.85:
                    time.sleep((1.0 / FPS) * 0.85 - dt)
                last_record_ts = time.perf_counter()

    finally:
        if writer is not None:
            try:
                writer.close()
                print(f"  Saved partial MP4 ({recorded_frames} frames) to: {output_path}")
            except Exception:
                pass
        try:
            glDeleteBuffers(2, [vbo_mesh, vbo_part])
            glDeleteProgram(velvet_prog)
            glDeleteProgram(part_prog)
        except Exception:
            pass
        glfw.terminate()
        print("  Done!")


if __name__ == "__main__":
    main()
