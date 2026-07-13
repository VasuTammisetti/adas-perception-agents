"""nuScenes ingestion adapter.

Hands downstream modules a synchronized, calibrated FrameBundle so nothing
outside this file ever touches nuScenes internals. In a real vehicle this
layer would sit on automotive Ethernet / CAN; here it reads dataset streams
through the same interface.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from pyquaternion import Quaternion

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud, RadarPointCloud
from nuscenes.utils.geometry_utils import view_points


@dataclass
class FrameBundle:
    """One synchronized multimodal frame. The pipeline's common currency."""
    frame_id: str                 # nuScenes sample token
    timestamp_us: int             # camera timestamp, microseconds
    image: np.ndarray             # (H, W, 3) RGB uint8
    lidar_points: np.ndarray      # (N, 3) x,y,z in lidar sensor frame
    lidar_in_image: np.ndarray    # (M, 3) u,v,depth - lidar projected into image
    radar_points: np.ndarray      # (K, 5) x,y,z,vx_comp,vy_comp in radar frame
    camera_channel: str
    scene_name: str
    scene_description: str        # useful later for drift demos (night/rain tags)


class NuScenesSource:
    """Iterates synchronized frames from a nuScenes split.

    Usage:
        src = NuScenesSource("data/nuscenes")
        bundle = src.get_frame(0)
    """

    def __init__(self, dataroot: str | Path, version: str = "v1.0-mini",
                 camera: str = "CAM_FRONT", radar: str = "RADAR_FRONT"):
        self.dataroot = Path(dataroot)
        self.nusc = NuScenes(version=version, dataroot=str(self.dataroot),
                             verbose=False)
        self.camera = camera
        self.radar = radar
        self.samples = self.nusc.sample

    def __len__(self) -> int:
        return len(self.samples)

    # ------------------------------------------------------------------ API

    def get_frame(self, index: int) -> FrameBundle:
        sample = self.samples[index]
        cam_sd = self.nusc.get("sample_data", sample["data"][self.camera])
        scene = self.nusc.get("scene", sample["scene_token"])

        image = np.array(
            Image.open(self.dataroot / cam_sd["filename"]).convert("RGB"))
        lidar_points = self._load_lidar(sample)
        lidar_in_image = self._project_lidar_to_camera(
            sample, image.shape[1], image.shape[0])
        radar_points = self._load_radar(sample)

        return FrameBundle(
            frame_id=sample["token"],
            timestamp_us=cam_sd["timestamp"],
            image=image,
            lidar_points=lidar_points,
            lidar_in_image=lidar_in_image,
            radar_points=radar_points,
            camera_channel=self.camera,
            scene_name=scene["name"],
            scene_description=scene["description"],
        )

    def iter_scene(self, scene_index: int):
        """Yield all frames of one scene in order (for video-style demos)."""
        scene = self.nusc.scene[scene_index]
        token = scene["first_sample_token"]
        while token:
            sample = self.nusc.get("sample", token)
            idx = self.samples.index(sample)
            yield self.get_frame(idx)
            token = sample["next"]

    # ------------------------------------------------------------- internals

    def _load_lidar(self, sample) -> np.ndarray:
        sd = self.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        pc = LidarPointCloud.from_file(str(self.dataroot / sd["filename"]))
        return pc.points[:3].T.astype(np.float32)  # (N, 3)

    def _load_radar(self, sample) -> np.ndarray:
        if self.radar not in sample["data"]:
            return np.empty((0, 5), dtype=np.float32)
        sd = self.nusc.get("sample_data", sample["data"][self.radar])
        pc = RadarPointCloud.from_file(str(self.dataroot / sd["filename"]))
        # rows: 0-2 xyz, 8-9 compensated velocity (vx, vy)
        pts = pc.points
        return np.stack([pts[0], pts[1], pts[2], pts[8], pts[9]],
                        axis=1).astype(np.float32)

    def _project_lidar_to_camera(self, sample, img_w: int,
                                 img_h: int) -> np.ndarray:
        """Lidar -> ego(t_lidar) -> global -> ego(t_cam) -> camera -> pixels.

        This 4-step transform chain is necessary because lidar and camera
        fire at slightly different times while the ego vehicle moves.
        Returns (M, 3) array of (u, v, depth) for points inside the image.
        """
        cam_sd = self.nusc.get("sample_data", sample["data"][self.camera])
        lid_sd = self.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        pc = LidarPointCloud.from_file(str(self.dataroot / lid_sd["filename"]))

        # 1. lidar sensor frame -> ego frame at lidar timestamp
        cs = self.nusc.get("calibrated_sensor", lid_sd["calibrated_sensor_token"])
        pc.rotate(Quaternion(cs["rotation"]).rotation_matrix)
        pc.translate(np.array(cs["translation"]))

        # 2. ego -> global
        pose = self.nusc.get("ego_pose", lid_sd["ego_pose_token"])
        pc.rotate(Quaternion(pose["rotation"]).rotation_matrix)
        pc.translate(np.array(pose["translation"]))

        # 3. global -> ego frame at camera timestamp
        pose_c = self.nusc.get("ego_pose", cam_sd["ego_pose_token"])
        pc.translate(-np.array(pose_c["translation"]))
        pc.rotate(Quaternion(pose_c["rotation"]).rotation_matrix.T)

        # 4. ego -> camera sensor frame
        cs_c = self.nusc.get("calibrated_sensor",
                             cam_sd["calibrated_sensor_token"])
        pc.translate(-np.array(cs_c["translation"]))
        pc.rotate(Quaternion(cs_c["rotation"]).rotation_matrix.T)

        depths = pc.points[2, :]
        uv = view_points(pc.points[:3, :],
                         np.array(cs_c["camera_intrinsic"]), normalize=True)

        mask = ((depths > 1.0)
                & (uv[0] > 0) & (uv[0] < img_w - 1)
                & (uv[1] > 0) & (uv[1] < img_h - 1))
        return np.stack([uv[0, mask], uv[1, mask], depths[mask]],
                        axis=1).astype(np.float32)
