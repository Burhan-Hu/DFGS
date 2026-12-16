"""D-NeRF style dataset reader (transforms_{train,test}.json) + Camera."""

import json
import math
import os

import numpy as np
import torch
from PIL import Image

from utils import focal2fov, fov2focal, getProjectionMatrix, getWorld2View2


class Camera:
    def __init__(self, R, T, fovx, fovy, image, name, timestamp, device="cuda", bg_mask=None):
        self.R, self.T = R, T
        self.FoVx, self.FoVy = fovx, fovy
        self.image_name = name
        self.timestamp = float(timestamp)
        self.original_image = image.clamp(0, 1).to(device)
        self.image_height, self.image_width = image.shape[1], image.shape[2]
        # 1 where the GT background is (alpha == 0), used by the bg-suppression loss
        self.bg_mask = bg_mask.to(device) if bg_mask is not None else None
        self.znear, self.zfar = 0.01, 100.0
        self.world_view_transform = torch.tensor(
            getWorld2View2(R, T), dtype=torch.float32, device=device
        ).transpose(0, 1)
        self.projection_matrix = getProjectionMatrix(self.znear, self.zfar, fovx, fovy).to(device).transpose(0, 1)
        self.full_proj_transform = (
            self.world_view_transform[None].bmm(self.projection_matrix[None])
        ).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
        self.tanfovx = math.tan(fovx * 0.5)
        self.tanfovy = math.tan(fovy * 0.5)


def _load_image(path, white_background, downscale):
    img = Image.open(path)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    bg_mask = None
    if arr.shape[-1] == 4:
        rgb, alpha = arr[..., :3], arr[..., 3:4]
        bg_mask = torch.from_numpy((alpha[..., 0] < 0.5).astype(np.float32))
        bg = 1.0 if white_background else 0.0
        arr = rgb * alpha + bg * (1.0 - alpha)
    t = torch.from_numpy(arr).permute(2, 0, 1)
    if downscale > 1:
        h, w = max(1, round(t.shape[1] / downscale)), max(1, round(t.shape[2] / downscale))
        t = torch.nn.functional.interpolate(t[None], size=(h, w), mode="area").squeeze(0)
        if bg_mask is not None:
            bg_mask = torch.nn.functional.interpolate(
                bg_mask[None, None], size=(h, w), mode="area"
            ).squeeze()
    return t, bg_mask


def _resolve(scene_dir, file_path, split):
    cands = [
        file_path if os.path.isabs(file_path) else os.path.join(scene_dir, file_path),
        os.path.join(scene_dir, split, os.path.basename(file_path)),
        os.path.join(scene_dir, os.path.basename(file_path)),
    ]
    for c in cands:
        for ext in ("", ".png", ".jpg"):
            if os.path.isfile(c + ext):
                return c + ext
    raise FileNotFoundError(f"{file_path} not found under {scene_dir}")


def read_dnerf(scene_dir, split, white_background=True, downscale=2.0, device="cuda",
               per_frame_intrinsics=False):
    """Read a D-NeRF style `transforms_{split}.json`.

    `per_frame_intrinsics=False` (default) reproduces the original behaviour: one
    global `camera_angle_x` for every frame. This is the assumption all existing
    NeRF/3DGS-family pipelines make, and it is the *fixed-intrinsics* setting.

    `per_frame_intrinsics=True` reads the optional `fl_x` / `fl_y` fields that our
    InFlux++ Synth converter writes on every frame, giving each camera its own
    FOV. Files without those fields behave exactly as before, so D-NeRF data is
    unaffected.

    Note: only the FOV is made per-frame here. A per-frame *principal point*
    would additionally require an asymmetric projection matrix; InFlux++ Synth
    always has cx = W/2, cy = H/2, so a symmetric FoV is exact for this data.
    """
    with open(os.path.join(scene_dir, f"transforms_{split}.json")) as f:
        meta = json.load(f)
    fovx = float(meta["camera_angle_x"])
    # full-resolution reference size for frames carrying pixel-space fl_x/fl_y
    w_ref = float(meta.get("w", 0) or 0)
    h_ref = float(meta.get("h", 0) or 0)

    cams = []
    for i, frame in enumerate(meta["frames"]):
        path = _resolve(scene_dir, frame["file_path"], split)
        img, bg_mask = _load_image(path, white_background, downscale)
        h, w = img.shape[1], img.shape[2]

        if per_frame_intrinsics and "fl_x" in frame:
            # FOV is invariant to downscaling, so use the full-resolution width
            fovx_i = 2.0 * math.atan((w_ref / 2.0) / float(frame["fl_x"])) if w_ref else fovx
            if "fl_y" in frame and h_ref:
                fovy = 2.0 * math.atan((h_ref / 2.0) / float(frame["fl_y"]))
            else:
                fovy = focal2fov(fov2focal(fovx_i, w), h)
        else:
            fovx_i = fovx
            fovy = focal2fov(fov2focal(fovx, w), h)

        c2w = np.array(frame["transform_matrix"], dtype=np.float64)
        c2w[:3, 1:3] *= -1  # Blender -> COLMAP convention
        w2c = np.linalg.inv(c2w)
        R = np.transpose(w2c[:3, :3])
        T = w2c[:3, 3]

        cams.append(
            Camera(R, T, fovx_i, fovy, img, os.path.basename(path), frame.get("time", 0.0),
                   device, bg_mask=bg_mask)
        )
    return cams


def random_point_cloud(center, radius, n=100_000, seed=0):
    """100k random points in a cube encompassing the scene (paper sec. 5.1)."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1.0, 1.0, size=(n, 3)) * radius + center
    colors = rng.random((n, 3))
    return pts.astype(np.float32), colors.astype(np.float32)
