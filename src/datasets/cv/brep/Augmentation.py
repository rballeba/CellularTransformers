import torch
from torch_geometric.transforms import BaseTransform

from datasets.DataTypes import CellComplexData


class RandomTranslate3D(BaseTransform):
    def __init__(self, max_shift: float = 1.0):
        """
        max_shift: Maximum absolute translation in each axis.
        """
        self.max_shift = max_shift

    def __call__(self, cell_complex_data: CellComplexData):
        """
        points: A torch.Tensor of shape (N, D) where D >= 3 and the first three
                columns are (x, y, z).
        """
        device = cell_complex_data.signals[0].device
        # Generate random shifts in x, y, z
        translation = torch.empty(3).uniform_(-self.max_shift, self.max_shift).to(device)

        # Apply translation to first 3 components
        cell_complex_data.signals[0][..., :3] += translation
        return cell_complex_data


def euler_to_rotation_matrix(roll, pitch, yaw):
    # Compute cosines and sines
    cx = torch.cos(roll)  # cos(gamma)
    sx = torch.sin(roll)  # sin(gamma)
    cy = torch.cos(pitch)  # cos(beta)
    sy = torch.sin(pitch)  # sin(beta)
    cz = torch.cos(yaw)  # cos(alpha)
    sz = torch.sin(yaw)  # sin(alpha)

    # Rotation matrix following the Z-Y-X rotation convention:
    # R = R_z(yaw) * R_y(pitch) * R_x(roll)
    R = torch.tensor([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx]
    ])
    return R


class RandomRotate3D(BaseTransform):
    def __init__(self, max_angle=1.570796):
        """
        max_angle: Maximum absolute angle in radians for each Euler angle.
                   For example, 1.570796 rad ~ 90 degrees.
        """
        self.max_angle = max_angle

    def __call__(self, cell_complex_data: CellComplexData):
        """
        points: A torch.Tensor of shape (N, D) where D >= 3.
        """
        device = cell_complex_data.signals[0].device
        # Sample random Euler angles for roll, pitch, and yaw
        # Uniform distribution in [-max_angle, max_angle]
        angles = torch.empty(3).uniform_(-self.max_angle, self.max_angle)
        roll, pitch, yaw = angles
        # Compute rotation matrix
        R = euler_to_rotation_matrix(roll, pitch, yaw).to(device)
        # Extract just the xyz coordinates
        xyz = cell_complex_data.signals[0][..., :3]
        # Apply rotation
        rotated_xyz = xyz @ R.T  # Matrix multiply (N,3) * (3,3)
        # Replace the coordinates
        cell_complex_data.signals[0][..., :3] = rotated_xyz
        # Rotate face normals
        if 2 in cell_complex_data.signals: # face normals
            face_normals = cell_complex_data.signals[2][..., -3:]
            rotated_face_normals = face_normals @ R.T
            cell_complex_data.signals[2][..., -3:] = rotated_face_normals
        return cell_complex_data
