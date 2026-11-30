"""find_mesh_file: the tracked mesh is the one file directly in an object's mesh folder.

  cd vision && /opt/conda-envs/vision/bin/python -m unittest tests.test_run_folder -v
"""

import tempfile
import unittest
from pathlib import Path

from pipeline.run_folder import find_mesh_file


class FindMeshFileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.obj = Path(self.tmp.name) / "obj1"

    def tearDown(self):
        self.tmp.cleanup()

    def _mesh_folder(self, *files):
        for f in files:
            path = self.obj / "tape_adjusted" / f
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")

    def test_collision_parts_in_a_subfolder_are_ignored(self):
        self._mesh_folder("mesh.obj", "mesh.mtl", "texture.png", "collision/part_00.obj", "collision/part_01.obj")
        self.assertEqual(find_mesh_file(self.obj), self.obj / "tape_adjusted" / "mesh.obj")

    def test_several_meshes_in_the_folder_are_refused(self):
        self._mesh_folder("a.obj", "b.ply")
        with self.assertRaises(ValueError):
            find_mesh_file(self.obj)

    def test_no_mesh_folder_is_none(self):
        self.obj.mkdir(parents=True)
        self.assertIsNone(find_mesh_file(self.obj))


if __name__ == "__main__":
    unittest.main()
