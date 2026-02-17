from pathlib import Path

import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from skspatial.objects import Plane, Point, Points
from skspatial.plotting import plot_3d

from utils import circle_fit_centre, extract_measurements_from_json, sphere_fit_centre


class Scapula:
    def __init__(self, landmarks_path: Path):
        self.landmarks_path = Path(landmarks_path)
        self.landmarks = extract_measurements_from_json(self.landmarks_path)
        self.mesh = None  # Placeholder for the mesh object
        self.id = self.landmarks_path.stem[:5]  # Assumes paths start with id
        
        self._calculate_glenoid_centre()
        self.scapula_plane = self._create_scapula_plane()
        self.measurements = {}
        self.calculate_measurements()

    def __str__(self):
        return (
            f"Scapula ID: {self.id}\n"
            # f"Landmarks: {len(self.landmarks)}\n"
            f"Measurements: {self.measurements}"
        )