"""The tracked block's symmetry-corrected pose, shared by every option of the session.

FoundationPose may report any of the box's symmetric poses; observations use the one closest
to a reference orientation (an object with symmetry "none" has only its tracked pose):
  - after reset() (each new sequence) and until the first trusted pose, the training reset
    orientation; restart() picks a pose against it and makes that pose the reference (the
    grasp option's start);
  - otherwise the last trusted (SAM-verified) corrected pose (note_verified, every frame).
A re-registration therefore resolves against the last trusted pose, never against a pose
FoundationPose produced while it was failing. The reference carries across options, so the
release policy sees the symmetry choice the grasp made, as in sim, where release starts come
from that grasp.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .symmetry import SYMMETRY_NAMES, SymmetryChoice, select_closest, symmetries


class ObjectPose:
    def __init__(self, box_center, R_training: np.ndarray, symmetry: str = "box"):
        self.symmetries = symmetries(symmetry, box_center)
        self.names = SYMMETRY_NAMES[symmetry]
        self.R_training = np.asarray(R_training, dtype=np.float64)
        self.last_trusted: Optional[np.ndarray] = None
        self.last_trusted_frame: Optional[int] = None

    def reset(self) -> None:
        """A new sequence resolves against training, not the previous run."""
        self.last_trusted = self.last_trusted_frame = None

    def reference(self) -> Tuple[np.ndarray, str]:
        if self.last_trusted is not None:
            return self.last_trusted[:3, :3], "last_trusted"
        return self.R_training, "training"

    def correct(self, T_raw: Optional[np.ndarray]) -> Tuple[Optional[SymmetryChoice], Optional[str]]:
        """(choice, reference name) for a raw pose, or (None, None) without one."""
        if T_raw is None:
            return None, None
        R_ref, name = self.reference()
        return select_closest(T_raw, self.symmetries, R_ref), name

    def restart(self, T_raw: np.ndarray, frame_number: int) -> SymmetryChoice:
        """Pick against the training orientation and make that the trusted pose."""
        choice = select_closest(T_raw, self.symmetries, self.R_training)
        self.last_trusted, self.last_trusted_frame = choice.T, frame_number
        return choice

    def note_verified(self, T_raw: np.ndarray, frame_number: int) -> None:
        """A SAM-verified frame (any frame, tick or not): its corrected pose becomes last trusted."""
        choice, _ = self.correct(T_raw)
        self.last_trusted, self.last_trusted_frame = choice.T, frame_number

    def closest(self, T: np.ndarray, R_ref: np.ndarray) -> SymmetryChoice:
        """The symmetric copy of any box pose T (e.g. a goal) closest to R_ref."""
        return select_closest(T, self.symmetries, R_ref)
