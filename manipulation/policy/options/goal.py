"""The release goal, demonstrated by hand.

With --pick-goal: put the block where it should be released (e.g. across the supports) and
click it in the camera window. Its tracked pose (T_base_camera @ center_pose @ to_origin; the
pose must not be untrusted) becomes the goal and is written to the run folder. Then move the
block back to its start and press Enter; only then can the sequence be armed. Runs without
--pick-goal read the saved goal. Transport and release use the goal's box-symmetric copy
closest to the held block, so which of the block's symmetric poses was saved does not matter.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from ..observations import pose7

PICK_TOLERANCE_PX = 15.0
ENTER_KEYS = (10, 13)
PICK, CONFIRM, READY = "pick", "confirm", "ready"


class ReleaseGoal:
    def __init__(self, path: Path, pick: bool):
        self.path = Path(path)
        self.T_base_goal: Optional[np.ndarray] = None
        if pick:
            self.state, self.message = PICK, "put the block at the release goal and click it"
            return
        if not self.path.is_file():
            raise ValueError(f"no release goal at {self.path}: pass --pick-goal to demonstrate it")
        self.T_base_goal = np.asarray(json.loads(self.path.read_text())["T_base_goal"], dtype=np.float64)
        self.state, self.message = READY, f"release goal from {self.path.name}"

    @property
    def ready(self) -> bool:
        return self.state == READY

    def click(self, x: int, y: int, block, K: np.ndarray, T_base_camera: np.ndarray, trusted: bool) -> None:
        """A left click while picking: if it is on the block, its pose is the goal."""
        if self.state != PICK:
            return
        import cv2

        from ...common.drawing import box_hull

        hull = box_hull(block, K)
        if hull is None or cv2.pointPolygonTest(hull, (float(x), float(y)), True) < -PICK_TOLERANCE_PX:
            self.message = "click on the tracked block"
            return
        if not trusted:
            self.message = "block pose untrusted: wait for a SAM match, then click again"
            return
        self.T_base_goal = T_base_camera @ block.center_pose @ block.to_origin
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({
            "T_base_goal": self.T_base_goal.tolist(), "goal_pose": pose7(self.T_base_goal).tolist(),
            "tracked_name": block.name, "picked_at": datetime.now().isoformat(timespec="seconds")}, indent=2) + "\n")
        self.state = CONFIRM
        self.message = (f"goal at {np.round(self.T_base_goal[:3, 3], 3).tolist()} m saved to {self.path.name}: "
                        "move the block back to its start, then press Enter")
        print(f"[policy] {self.message}")

    def key(self, key: int) -> bool:
        """Enter after the block is back: the goal is ready. True if the key was used."""
        if self.state != CONFIRM or key not in ENTER_KEYS:
            return False
        self.state, self.message = READY, "release goal set; the block is back at its start"
        print(f"[policy] {self.message}")
        return True
