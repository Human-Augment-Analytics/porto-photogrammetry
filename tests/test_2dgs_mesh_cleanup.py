"""Exercise native mesh cleanup without importing the CUDA renderer."""
import ast
from pathlib import Path
import numpy as np
import pytest

o3d = pytest.importorskip("open3d")

@pytest.fixture
def cleanup():
    source = Path(__file__).resolve().parents[1] / "src/libs/2dgs/utils/mesh_utils.py"
    node = next(n for n in ast.parse(source.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "post_process_mesh")
    namespace = {"np": np, "o3d": o3d}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["post_process_mesh"]

def spheres(count):
    mesh = o3d.geometry.TriangleMesh()
    for i in range(count):
        mesh += o3d.geometry.TriangleMesh.create_sphere(resolution=6).translate([i * 4., 0, 0])
    return mesh

@pytest.mark.parametrize("count", [1, 37, 50, 51])
def test_fewer_components_and_existing_tie_semantics(cleanup, count):
    mesh = spheres(count)
    original = np.asarray(mesh.triangles).copy()
    result = cleanup(mesh, cluster_to_keep=50)
    assert len(result.triangles) == len(mesh.triangles)
    assert np.array_equal(original, np.asarray(mesh.triangles))

def test_small_component_filter_is_preserved(cleanup):
    large = spheres(1)
    mesh = large + o3d.geometry.TriangleMesh.create_tetrahedron().translate([100., 0, 0])
    assert len(cleanup(mesh, 50).triangles) == len(large.triangles)

def test_empty_mesh_has_clear_error(cleanup):
    with pytest.raises(ValueError, match="no triangle clusters"):
        cleanup(o3d.geometry.TriangleMesh(), 50)

@pytest.mark.parametrize("count", [0, -1])
def test_invalid_component_count_has_clear_error(cleanup, count):
    with pytest.raises(ValueError, match="must be positive"):
        cleanup(spheres(1), count)
