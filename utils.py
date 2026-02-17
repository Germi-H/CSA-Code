# %% Convert stl to obj and mirror left to right if neededs

import json
import shutil
from pathlib import Path

import numpy as np
import pyvista as pv
from skspatial.objects import Circle, Plane, Point, Points


def extract_measurements_from_json(json_path : str | Path) -> dict:
    """Extract measurement points from a 3D Slicer markups JSON file.

    Args:
        json_path (str): Path to the input JSON file.

    Returns:
        dict: A dictionary mapping label names to their 3D positions.
    """
    json_path = Path(json_path)
    with open(json_path, 'r') as f:
        data = json.load(f)

    result = {}
    for markup in data.get("markups", []):
        for cp in markup.get("controlPoints", []):
            label = cp.get("label")
            position = cp.get("position")
            if label is not None and position is not None:
                result[label] = position
    return result

def sphere_fit_centre(point_coordinates):
    """Fits a sphere to a set of 3D points using least squares method.

    Args:
        point_coordinates (list): List of 3D point coordinates in the form [(x1, y1, z1), (x2, y2, z2), ...].

    Returns:
        tuple: A tuple containing the radius of the fitted sphere
        mathutils.Vector: center coordinates of the fitted sphere
    """
    # https://jekel.me/2015/Least-Squares-Sphere-Fit/
    #   Assemble the A matrix
    point_coordinates = np.array(point_coordinates)
    spX = np.array(point_coordinates[:,0])
    spY = np.array(point_coordinates[:,1])
    spZ = np.array(point_coordinates[:,2])
    
    A = np.zeros((len(spX),4))
    A[:,0] = spX*2
    A[:,1] = spY*2
    A[:,2] = spZ*2
    A[:,3] = 1

    #   Assemble the f matrix
    f = np.zeros((len(spX),1))
    f[:,0] = (spX*spX) + (spY*spY) + (spZ*spZ)
    C, residuals, rank, singval = np.linalg.lstsq(A,f, rcond=None)

    # #   solve for the radius
    # t = (C[0]*C[0])+(C[1]*C[1])+(C[2]*C[2])+C[3]
    # radius = np.sqrt(t)
    # return float(radius), C[:3].flatten()

    return C[:3].flatten()  # return center coordinates only

def circle_fit_centre(points_coordinates_3d):
    """Fit a circle to 3D points by projecting to best-fit plane.

    Args:
        points_coordinates_3d (array-like): Array of 3D point coordinates with shape (n, 3), where n >= 3.

    Raises:
        ValueError: If input is not an array of shape (n, 3) with n >= 3.

    Returns:
        np.ndarray: 3D coordinates of the fitted circle center.
    """

    pts = np.asarray(points_coordinates_3d, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 3:
        raise ValueError("Need an array of shape (n, 3) with n >= 3.")

    # project points to best fit plane
    spatial_points = Points(pts)
    plane = Plane.best_fit(spatial_points)
    points_projected = plane.project_points(spatial_points)
    
    # convert 3D projected points to 2D coordinates in the plane's local coordinate system
    # get two orthogonal vectors in the plane
    u = plane.normal / np.linalg.norm(plane.normal)
    arbitrary = np.array([1, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1, 0])
    v1 = np.cross(u, arbitrary)
    v1 = v1 / np.linalg.norm(v1)
    v2 = np.cross(u, v1)
    
    # project the 3D points onto the 2D plane coordinate system
    points_2d = np.column_stack([
        np.dot(points_projected - plane.point, v1),
        np.dot(points_projected - plane.point, v2)
    ])
    
    # fit circle to 2D points
    circle = Circle.best_fit(Points(points_2d))
    
    # convert 2D circle center back to 3D
    center3d = plane.point + circle.point[0] * v1 + circle.point[1] * v2
    
    return center3d