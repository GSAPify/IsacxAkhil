"""NVIDIA Warp pinhole renderer for a single oriented box, in camera metres."""

import argparse
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image

from isaacx.perception.backproject import intrinsics_from_fov


@wp.kernel
def raycast(
    k: wp.vec4,
    half: wp.vec3,
    centers: wp.array(dtype=wp.vec3),
    rotations: wp.array(dtype=wp.mat33),
    depth: wp.array3d(dtype=float),
):
    frame, v, u = wp.tid()
    # Unnormalised rays make t optical depth, not slant range.
    camera_ray = wp.vec3((float(u) + 0.5 - k[2]) / k[0], (float(v) + 0.5 - k[3]) / k[1], 1.0)
    inverse = wp.transpose(rotations[frame])
    origin = inverse * (-centers[frame])
    ray = inverse * camera_ray
    near = wp.float32(0.0)
    far = wp.float32(1.0e8)
    for axis in range(3):
        if wp.abs(ray[axis]) < 1.0e-8:
            if wp.abs(origin[axis]) > half[axis]:
                far = -1.0
        else:
            a = (-half[axis] - origin[axis]) / ray[axis]
            b = (half[axis] - origin[axis]) / ray[axis]
            near = wp.max(near, wp.min(a, b))
            far = wp.min(far, wp.max(a, b))
    if near < far:
        depth[frame, v, u] = near


def render(centers, rotations, size, width, height, k, device):
    shape = (len(centers), height, width)
    with wp.ScopedDevice(device):
        output = wp.zeros(shape, dtype=wp.float32)
        wp.launch(
            raycast,
            dim=shape,
            inputs=[
                wp.vec4(k.fx, k.fy, k.cx, k.cy),
                wp.vec3(*(size / 2)),
                wp.array(centers, dtype=wp.vec3),
                wp.array(rotations, dtype=wp.mat33),
            ],
            outputs=[output],
        )
        return output.numpy().copy()


def samples(count, seed):
    rng = np.random.default_rng(seed)
    centers = rng.uniform([-0.05, -0.04, 0.52], [0.05, 0.04, 0.74], size=(count, 3))
    rotations = []
    for _ in range(count):
        # QR yields orthogonal axes. Correct the handedness for SO(3).
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q *= np.sign(np.diag(r))
        q[:, 2] *= np.linalg.det(q)
        rotations.append(q)
    return centers, np.array(rotations)


def generate(out, count, seed, device):
    k = intrinsics_from_fov(320, 240, 52)
    size = np.array([0.14, 0.085, 0.045])
    centers, rotations = samples(count, seed)
    out.mkdir(parents=True, exist_ok=True)
    # Cap device memory independently of the requested dataset size.
    for start in range(0, count, 32):
        batch = slice(start, start + 32)
        frames = render(centers[batch], rotations[batch], size, 320, 240, k, device)
        for i, frame in enumerate(frames, start):
            mm = np.rint(frame * 1000).astype(np.uint16)
            Image.fromarray(mm).save(out / f"{i:05}.png")
    np.savez(
        out / "labels.npz",
        centers=centers,
        rotations=rotations,
        size=size,
        intrinsics=[k.fx, k.fy, k.cx, k.cy],
        seed=seed,
    )
    print(f"Wrote {count} synthetic optical-depth frames to {out} on {device}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--count", type=int, default=100)
    cli.add_argument("--out", type=Path, default=Path("runs/warp"))
    args = cli.parse_args()
    if args.count < 1:
        cli.error("count must be positive")
    generate(args.out, args.count, args.seed, args.device)
