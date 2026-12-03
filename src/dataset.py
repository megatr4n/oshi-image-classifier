"""RGB 28x28 visual object dataset (8 classes) rendered with Pillow anti-aliasing."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


CLASS_NAMES = [
    "Сонце",
    "Будинок",
    "Дерево",
    "Авто",
    "Зірка",
    "Серце",
    "Ракета",
    "Місяць",
]


@dataclass
class ImageDataset:
    X_train: np.ndarray  # (N_train, 28, 28, 3) float64 in [0, 1]
    y_train: np.ndarray  # (N_train,) int64
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    class_names: list[str]

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


def _clamp_rgb(rgb: tuple[float, float, float]) -> tuple[int, int, int]:
    return tuple(int(max(0, min(255, round(c)))) for c in rgb)  # type: ignore[return-value]


def _jitter_color(
    base: tuple[int, int, int], rng: np.random.Generator, spread: int = 22
) -> tuple[int, int, int]:
    delta = rng.integers(-spread, spread + 1, size=3)
    return _clamp_rgb((base[0] + delta[0], base[1] + delta[1], base[2] + delta[2]))


def _rotate_points(
    pts: list[tuple[float, float]], cx: float, cy: float, angle_rad: float
) -> list[tuple[float, float]]:
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    out = []
    for x, y in pts:
        dx, dy = x - cx, y - cy
        out.append((cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a))
    return out


def _draw_object(class_id: int, rng: np.random.Generator, size: int = 112, out_size: int = 28) -> np.ndarray:
    """Render one anti-aliased 28x28 RGB image with shift, scale, rotation, and background variation."""
    # Random soft background tint (light or muted medium so all classes appear on varied backgrounds)
    bg_base = rng.integers(200, 248, size=3)
    if rng.random() < 0.25:
        bg_base = rng.integers(35, 85, size=3)
    img = Image.new("RGB", (size, size), _clamp_rgb(tuple(bg_base)))
    draw = ImageDraw.Draw(img)

    cx = size / 2.0 + float(rng.uniform(-18.0, 18.0))
    cy = size / 2.0 + float(rng.uniform(-18.0, 18.0))
    s = float(rng.uniform(0.78, 1.08)) * (size / 112.0)
    angle = math.radians(float(rng.uniform(-20.0, 20.0)))

    if class_id == 0:  # Сонце
        col = _jitter_color((250, 195, 25), rng)
        ray_col = _jitter_color((245, 145, 20), rng)
        r = 18 * s
        n_rays = 8
        for k in range(n_rays):
            a = angle + 2.0 * math.pi * k / n_rays
            x1 = cx + (r + 4 * s) * math.cos(a)
            y1 = cy + (r + 4 * s) * math.sin(a)
            x2 = cx + (r + 15 * s) * math.cos(a)
            y2 = cy + (r + 15 * s) * math.sin(a)
            draw.line([(x1, y1), (x2, y2)], fill=ray_col, width=max(2, int(5 * s)))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col, outline=ray_col, width=max(1, int(2 * s)))

    elif class_id == 1:  # Будинок
        wall_col = _jitter_color((225, 195, 145), rng)
        roof_col = _jitter_color((195, 60, 50), rng)
        door_col = _jitter_color((105, 65, 35), rng)
        win_col = _jitter_color((90, 175, 235), rng)

        # Wall rectangle
        w, h = 42 * s, 30 * s
        wall_pts = _rotate_points(
            [(cx - w / 2, cy - 2 * s), (cx + w / 2, cy - 2 * s), (cx + w / 2, cy + h - 2 * s), (cx - w / 2, cy + h - 2 * s)],
            cx,
            cy,
            angle,
        )
        draw.polygon(wall_pts, fill=wall_col)

        # Roof triangle
        roof_pts = _rotate_points(
            [(cx - w * 0.65, cy - 1 * s), (cx, cy - 28 * s), (cx + w * 0.65, cy - 1 * s)],
            cx,
            cy,
            angle,
        )
        draw.polygon(roof_pts, fill=roof_col)

        # Door
        door_pts = _rotate_points(
            [(cx - 6 * s, cy + 10 * s), (cx + 6 * s, cy + 10 * s), (cx + 6 * s, cy + h - 2 * s), (cx - 6 * s, cy + h - 2 * s)],
            cx,
            cy,
            angle,
        )
        draw.polygon(door_pts, fill=door_col)

        # Window
        win_pts = _rotate_points(
            [(cx + 9 * s, cy + 4 * s), (cx + 17 * s, cy + 4 * s), (cx + 17 * s, cy + 12 * s), (cx + 9 * s, cy + 12 * s)],
            cx,
            cy,
            angle,
        )
        draw.polygon(win_pts, fill=win_col)

    elif class_id == 2:  # Дерево (Ялинка)
        trunk_col = _jitter_color((120, 75, 40), rng)
        leaf_col1 = _jitter_color((35, 155, 65), rng)
        leaf_col2 = _jitter_color((25, 125, 50), rng)

        trunk = _rotate_points(
            [(cx - 5 * s, cy + 14 * s), (cx + 5 * s, cy + 14 * s), (cx + 5 * s, cy + 31 * s), (cx - 5 * s, cy + 31 * s)],
            cx,
            cy,
            angle,
        )
        draw.polygon(trunk, fill=trunk_col)

        t1 = _rotate_points([(cx - 26 * s, cy + 16 * s), (cx, cy - 10 * s), (cx + 26 * s, cy + 16 * s)], cx, cy, angle)
        t2 = _rotate_points([(cx - 21 * s, cy + 2 * s), (cx, cy - 21 * s), (cx + 21 * s, cy + 2 * s)], cx, cy, angle)
        t3 = _rotate_points([(cx - 15 * s, cy - 11 * s), (cx, cy - 31 * s), (cx + 15 * s, cy - 11 * s)], cx, cy, angle)
        draw.polygon(t1, fill=leaf_col2)
        draw.polygon(t2, fill=leaf_col1)
        draw.polygon(t3, fill=leaf_col2)

    elif class_id == 3:  # Авто
        body_col = _jitter_color((45, 125, 225), rng)
        cabin_col = _jitter_color((165, 215, 250), rng)
        wheel_col = (30, 30, 35)

        body = _rotate_points(
            [(cx - 31 * s, cy - 2 * s), (cx + 31 * s, cy - 2 * s), (cx + 31 * s, cy + 14 * s), (cx - 31 * s, cy + 14 * s)],
            cx,
            cy,
            angle,
        )
        cabin = _rotate_points(
            [(cx - 18 * s, cy - 16 * s), (cx + 14 * s, cy - 16 * s), (cx + 22 * s, cy - 2 * s), (cx - 22 * s, cy - 2 * s)],
            cx,
            cy,
            angle,
        )
        draw.polygon(body, fill=body_col)
        draw.polygon(cabin, fill=cabin_col)

        for wx in (-17 * s, 17 * s):
            w_center = _rotate_points([(cx + wx, cy + 15 * s)], cx, cy, angle)[0]
            wr = 8.5 * s
            draw.ellipse([w_center[0] - wr, w_center[1] - wr, w_center[0] + wr, w_center[1] + wr], fill=wheel_col)

    elif class_id == 4:  # Зірка
        star_col = _jitter_color((250, 200, 30), rng)
        edge_col = _jitter_color((215, 130, 15), rng)
        pts = []
        r_out = 30 * s
        r_in = 12.5 * s
        for k in range(10):
            a = angle - math.pi / 2 + k * math.pi / 5
            r = r_out if k % 2 == 0 else r_in
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        draw.polygon(pts, fill=star_col, outline=edge_col)

    elif class_id == 5:  # Серце
        heart_col = _jitter_color((225, 40, 70), rng)
        pts = []
        for i in range(60):
            t = 2.0 * math.pi * i / 60
            hx = 16 * (math.sin(t) ** 3)
            hy = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
            pts.append((cx + hx * 1.65 * s, cy + hy * 1.65 * s))
        pts = _rotate_points(pts, cx, cy, angle)
        draw.polygon(pts, fill=heart_col)

    elif class_id == 6:  # Ракета
        hull_col = _jitter_color((235, 238, 245), rng)
        nose_col = _jitter_color((215, 55, 50), rng)
        flame_col = _jitter_color((255, 155, 25), rng)
        win_col = _jitter_color((60, 165, 230), rng)

        # Flame
        flame = _rotate_points([(cx - 7 * s, cy + 16 * s), (cx, cy + 33 * s), (cx + 7 * s, cy + 16 * s)], cx, cy, angle)
        draw.polygon(flame, fill=flame_col)
        # Left & right fins
        fin_l = _rotate_points([(cx - 10 * s, cy + 4 * s), (cx - 21 * s, cy + 20 * s), (cx - 10 * s, cy + 16 * s)], cx, cy, angle)
        fin_r = _rotate_points([(cx + 10 * s, cy + 4 * s), (cx + 21 * s, cy + 20 * s), (cx + 10 * s, cy + 16 * s)], cx, cy, angle)
        draw.polygon(fin_l, fill=nose_col)
        draw.polygon(fin_r, fill=nose_col)
        # Body
        body = _rotate_points(
            [(cx - 10 * s, cy - 12 * s), (cx + 10 * s, cy - 12 * s), (cx + 10 * s, cy + 16 * s), (cx - 10 * s, cy + 16 * s)],
            cx,
            cy,
            angle,
        )
        draw.polygon(body, fill=hull_col)
        # Nose cone
        nose = _rotate_points([(cx - 10 * s, cy - 12 * s), (cx, cy - 32 * s), (cx + 10 * s, cy - 12 * s)], cx, cy, angle)
        draw.polygon(nose, fill=nose_col)
        # Porthole
        wc = _rotate_points([(cx, cy - 1 * s)], cx, cy, angle)[0]
        wr = 5.5 * s
        draw.ellipse([wc[0] - wr, wc[1] - wr, wc[0] + wr, wc[1] + wr], fill=win_col)

    elif class_id == 7:  # Місяць (півмісяць)
        moon_col = _jitter_color((245, 215, 75), rng)
        bg_rgb = tuple(int(c) for c in bg_base)
        r_outer = 26 * s
        draw.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], fill=moon_col)
        off_pt = _rotate_points([(cx + 12 * s, cy - 6 * s)], cx, cy, angle)[0]
        r_cut = 21 * s
        draw.ellipse(
            [off_pt[0] - r_cut, off_pt[1] - r_cut, off_pt[0] + r_cut, off_pt[1] + r_cut],
            fill=bg_rgb,
        )

    small = img.resize((out_size, out_size), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.float64) / 255.0
    noise = rng.normal(0.0, 0.02, size=arr.shape)
    return np.clip(arr + noise, 0.0, 1.0)


def build_or_load_dataset(
    cache_path: str | Path,
    samples_per_class: int = 350,
    seed: int = 42,
) -> ImageDataset:
    """Create (or load cached) 28x28 RGB dataset and split deterministically 70/15/15."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        return ImageDataset(
            X_train=data["X_train"],
            y_train=data["y_train"],
            X_val=data["X_val"],
            y_val=data["y_val"],
            X_test=data["X_test"],
            y_test=data["y_test"],
            class_names=list(CLASS_NAMES),
        )

    rng = np.random.default_rng(seed)
    images = []
    labels = []
    for cid in range(len(CLASS_NAMES)):
        for _ in range(samples_per_class):
            images.append(_draw_object(cid, rng))
            labels.append(cid)

    X = np.stack(images, axis=0)
    y = np.asarray(labels, dtype=np.int64)

    perm = rng.permutation(len(X))
    X = X[perm]
    y = y[perm]

    n = len(X)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train : n_train + n_val], y[n_train : n_train + n_val]
    X_test, y_test = X[n_train + n_val :], y[n_train + n_val :]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )

    return ImageDataset(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        class_names=list(CLASS_NAMES),
    )
