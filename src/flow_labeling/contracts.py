"""GT-free worker contract. Arrays are always time-major, pixel queries (t,x,y)."""
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any
import numpy as np


@dataclass
class SequenceInput:
    video: np.ndarray
    queries: np.ndarray
    frame_ids: np.ndarray | None = None
    point_ids: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.video = np.asarray(self.video)
        self.queries = np.asarray(self.queries, dtype=np.float64)
        if self.video.ndim != 4 or self.video.shape[-1] != 3 or self.video.dtype != np.uint8:
            raise ValueError('video must be uint8[T,H,W,3]')
        t, h, w, _ = self.video.shape
        if min(t, h, w) < 1 or self.queries.ndim != 2 or self.queries.shape[1] != 3 or len(self.queries) == 0:
            raise ValueError('nonempty video and queries[N,3] required')
        q = self.queries
        if not np.isfinite(q).all() or not np.equal(q[:, 0], np.floor(q[:, 0])).all():
            raise ValueError('queries must be finite with integer frame indices')
        if np.any(q[:, 0] < 0) or np.any(q[:, 0] >= t) or np.any(q[:, 1:] < -.5) or np.any(q[:, 1] > w-.5) or np.any(q[:, 2] > h-.5):
            raise ValueError('query outside video')
        self.frame_ids = np.arange(t) if self.frame_ids is None else np.asarray(self.frame_ids)
        self.point_ids = np.arange(len(q)) if self.point_ids is None else np.asarray(self.point_ids)
        if self.frame_ids.shape != (t,) or self.point_ids.shape != (len(q),):
            raise ValueError('frame/point ID shape mismatch')
        if len(set(self.point_ids.tolist())) != len(q):
            raise ValueError('point IDs must be unique')
        forbidden = {'tracks', 'tracks_XYZ', 'gt_depth', 'gt_poses', 'ground_truth'}
        if forbidden.intersection(self.metadata):
            raise ValueError('ground truth is forbidden in worker metadata')

    def save(self, path: Path):
        np.savez(path, video=self.video, queries=self.queries, frame_ids=self.frame_ids,
                 point_ids=self.point_ids, metadata=np.asarray(json.dumps(self.metadata)))

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data['video'], data['queries'], data['frame_ids'], data['point_ids'],
                       json.loads(str(data['metadata'])))


@dataclass
class GroundTruth:
    tracks: np.ndarray
    visibility: np.ndarray
    intrinsics: np.ndarray | None = None
    valid: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.tracks = np.asarray(self.tracks, dtype=np.float64)
        self.visibility = np.asarray(self.visibility, dtype=bool)
        if self.tracks.ndim != 3 or self.tracks.shape[-1] != 3 or self.visibility.shape != self.tracks.shape[:2]:
            raise ValueError('GT requires tracks[T,N,3] and visibility[T,N]')
        self.valid = np.isfinite(self.tracks).all(-1) if self.valid is None else np.asarray(self.valid, bool)
        if self.valid.shape != self.visibility.shape:
            raise ValueError('valid mask shape mismatch')


@dataclass
class Prediction:
    tracks: np.ndarray
    visibility: np.ndarray | None = None
    coordinate_frame: str = 'camera0'
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.tracks = np.asarray(self.tracks, dtype=np.float64)
        if self.tracks.ndim != 3 or self.tracks.shape[-1] != 3 or not np.isfinite(self.tracks).all():
            raise ValueError('prediction must be finite tracks[T,N,3]')
        if self.visibility is not None:
            self.visibility = np.asarray(self.visibility, bool)
            if self.visibility.shape != self.tracks.shape[:2]:
                raise ValueError('prediction visibility shape mismatch')
        if self.coordinate_frame not in {'camera0', 'camera', 'world'}:
            raise ValueError('unknown coordinate frame')

    def save(self, path: Path):
        arrays = {'tracks': self.tracks, 'coordinate_frame': np.asarray(self.coordinate_frame),
                  'metadata': np.asarray(json.dumps(self.metadata))}
        if self.visibility is not None:
            arrays['visibility'] = self.visibility
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data['tracks'], data['visibility'] if 'visibility' in data else None,
                       str(data['coordinate_frame']), json.loads(str(data['metadata'])))
