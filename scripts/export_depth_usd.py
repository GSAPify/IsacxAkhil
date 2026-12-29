"""Export a scored Warp run as a time-sampled, self-contained OpenUSD stage."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Usd, UsdGeom, Vt

# Computer vision camera (right, down, forward) -> Z-up world (right, forward, up).
WORLD = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
SIGNS = np.array(list(product([-1, 1], repeat=3)))
EDGES = [vertex for i in range(8) for bit in (1, 2, 4) if not i & bit for vertex in (i, i | bit)]


def lines(stage, path, color):
    shape = UsdGeom.BasisCurves.Define(stage, path)
    shape.CreateTypeAttr("linear")
    shape.CreateWrapAttr("nonperiodic")
    shape.CreateCurveVertexCountsAttr([2] * 12)
    shape.CreateWidthsAttr([0.0013])
    shape.SetWidthsInterpolation("constant")
    shape.CreateDisplayColorAttr([color])
    return shape


def set_points(shape, xyz, t):
    points = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(xyz, dtype=np.float32))
    shape.GetPointsAttr().Set(points, t)
    if t == 0:
        shape.GetPointsAttr().Set(points)


def export(folder: Path, path: Path):
    records = json.loads((folder / "scores.json").read_text())["frames"]
    with np.load(folder / "labels.npz") as labels:
        centers, rotations = labels["centers"], labels["rotations"]
        size = labels["size"]
        fx, fy, cx, cy = labels["intrinsics"]
    if not records or [r["frame"] for r in records] != list(range(len(centers))):
        raise ValueError("incomplete frame sequence")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(records) - 1)
    stage.SetTimeCodesPerSecond(2)
    stage.SetFramesPerSecond(2)
    root = UsdGeom.Xform.Define(stage, "/Replay")
    stage.SetDefaultPrim(root.GetPrim())
    camera = UsdGeom.Camera.Define(stage, "/Replay/Camera")
    camera.AddRotateXOp().Set(90.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10))
    camera.CreateFocalLengthAttr(1.0)
    camera.CreateHorizontalApertureAttr(float(2 * cx / fx))
    camera.CreateVerticalApertureAttr(float(2 * cy / fy))
    cloud = UsdGeom.Points.Define(stage, "/Replay/Depth")
    cloud.CreateWidthsAttr([0.0018])
    cloud.SetWidthsInterpolation("constant")
    cloud.CreateDisplayColorAttr([(0.11, 0.63, 1.0)])
    truth = lines(stage, "/Replay/Reference", (1.0, 0.38, 0.08))
    estimate = lines(stage, "/Replay/Estimate", (0.14, 1.0, 0.45))
    for t, record in enumerate(records):
        with Image.open(folder / f"{t:05}.png") as image:
            depth = np.asarray(image, dtype=float) / 1000
        v, u = np.nonzero(depth)
        z = depth[v, u]
        xyz = np.column_stack(((u + 0.5 - cx) * z / fx, (v + 0.5 - cy) * z / fy, z))
        set_points(cloud, xyz @ WORLD.T, t)
        # Draw the estimate slightly outside the reference for visual separation.
        corners = SIGNS[EDGES] * size / 2
        actual = (corners @ rotations[t].T + centers[t]) @ WORLD.T
        set_points(truth, actual, t)
        rejected = "rejected" in record
        visible = "invisible" if rejected else "inherited"
        estimate.GetVisibilityAttr().Set(visible, t)
        if t == 0:
            estimate.GetVisibilityAttr().Set(visible)
        if not rejected:
            predicted = (
                corners * 1.03 @ np.asarray(record["rotation"]).T + record["center"]
            ) @ WORLD.T
            set_points(estimate, predicted, t)
    if not stage.GetRootLayer().Export(str(path.resolve())):
        raise RuntimeError("USD export failed")
    # Reopen from disk to catch missing time samples and broken visibility.
    check = Usd.Stage.Open(str(path.resolve()))
    points = UsdGeom.Points.Get(check, "/Replay/Depth").GetPointsAttr()
    vis = UsdGeom.BasisCurves.Get(check, "/Replay/Estimate").GetVisibilityAttr()
    for t, record in enumerate(records):
        if not len(points.Get(t)) or (vis.Get(t) == "invisible") != ("rejected" in record):
            raise RuntimeError(f"invalid USD replay at frame {t}")
    print(f"Verified {len(records)} frames in {path}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    export(args.folder, args.output)
