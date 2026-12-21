"""Read .vtu files with the official VTK library and check that they hold a sound cubed-sphere mesh.

Usage:
    pip install numpy vtk
    python scripts/check_vtu.py --radius 1.0 out/anim/*.vtu
"""

import argparse
import sys

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonDataModel import VTK_QUAD
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader


def check(path: str, radius: float, field: str) -> str:
    reader = vtkXMLUnstructuredGridReader()
    errors = []
    reader.AddObserver("ErrorEvent", lambda *_: errors.append("VTK reported an error"))
    reader.SetFileName(path)
    reader.Update()
    grid = reader.GetOutput()
    if errors or reader.GetErrorCode() != 0 or grid.GetNumberOfCells() == 0:
        raise ValueError(f"VTK cannot read the file (code {reader.GetErrorCode()})")

    points = vtk_to_numpy(grid.GetPoints().GetData())
    single = points.dtype == np.float32
    if not np.allclose(np.linalg.norm(points, axis=1), radius, rtol=1e-6 if single else 1e-14):
        raise ValueError("points are not on the sphere")

    cell_types = {grid.GetCellType(c) for c in range(grid.GetNumberOfCells())}
    if cell_types != {VTK_QUAD}:
        raise ValueError(f"unexpected cell types {cell_types}")
    quads = vtk_to_numpy(grid.GetCells().GetConnectivityArray()).reshape(-1, 4)
    corners = points[quads].astype(float)
    normals = 0.5 * np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    if not (np.einsum("ij,ij->i", normals, corners.mean(axis=1)) > 0).all():
        raise ValueError("some cells are degenerate or face inwards")
    # Flat cells approach the area of the sphere from below.
    area = np.linalg.norm(normals, axis=1).sum() / (4 * np.pi * radius**2)
    if not 0.9 < area < 1.0:
        raise ValueError(f"cells cover {area:.4f} of the sphere")

    data = grid.GetPointData().GetArray(field)
    if data is None:
        raise ValueError(f"no point field '{field}'")
    values = vtk_to_numpy(data)
    if len(values) != len(points) or not np.isfinite(values).all() or np.ptp(values) == 0:
        raise ValueError(f"field '{field}' is incomplete, not finite, or constant")
    return f"{len(points)} points, {len(quads)} cells, {field} in [{values.min():.4g}, {values.max():.4g}]"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", help=".vtu files written by cubesphere")
    parser.add_argument("--radius", type=float, default=1.0, help="Sphere radius (default: 1).")
    parser.add_argument("--field", default="phi", help="Point field to check (default: phi).")
    args = parser.parse_args()
    failed = False
    for path in args.files:
        try:
            print(f"{path}: {check(path, args.radius, args.field)}")
        except ValueError as err:
            failed = True
            print(f"{path}: FAILED: {err}", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
