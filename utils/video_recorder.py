#!/usr/bin/env python3
"""
MultiCamRecorder — 多相機同步錄影工具。

用法:
    recorder = MultiCamRecorder(cam_names=["camera_0", "camera_1", "camera_2"],
                                output_dir="./raw_input/videos")
    # 每個 frame loop 呼叫一次
    recorder.on_key(key, frames)   # key = cv2.waitKey() & 0xFF
    recorder.tick(frames)          # 寫幀 + 超時檢查
"""

import os
import time
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np


class MultiCamRecorder:
    """按鍵 toggle 錄影，自動在超時後停止。"""

    def __init__(
        self,
        cam_names: List[str],
        output_dir: str,
        fps: float = 30.0,
        max_seconds: float = 60.0,
        toggle_key: int = ord("r"),
        logger: Optional[Callable[..., None]] = None,
    ):
        self._cam_names = cam_names
        self._output_dir = output_dir
        self._fps = fps
        self._max_seconds = max_seconds
        self._toggle_key = toggle_key
        self._log = logger or print

        self._recording = False
        self._start_time: float = 0.0
        self._writers: Dict[str, cv2.VideoWriter] = {}
        self._frame_counts: Dict[str, int] = {}

    # ── public properties ────────────────────────────────────
    @property
    def is_recording(self) -> bool:
        return self._recording

    # ── public API ───────────────────────────────────────────
    def on_key(self, key: int, frames: List[Optional[np.ndarray]]) -> None:
        """處理鍵盤事件；若為 toggle_key 則開始/停止錄影。"""
        if key == self._toggle_key:
            if self._recording:
                self.stop()
            else:
                self.start(frames)

    def tick(self, frames: List[Optional[np.ndarray]]) -> None:
        """每個 frame loop 呼叫：寫入幀 & 檢查超時。"""
        if not self._recording:
            return
        self._write_frames(frames)
        if time.time() - self._start_time >= self._max_seconds:
            self._log(f"Recording reached {self._max_seconds:.0f}s limit.")
            self.stop()

    def start(self, frames: List[Optional[np.ndarray]]) -> None:
        """開始錄影，為每台有畫面的相機建立 VideoWriter。"""
        if self._recording:
            return
        os.makedirs(self._output_dir, exist_ok=True)

        for name, frame in zip(self._cam_names, frames):
            if frame is None:
                self._log(f"[Recorder] {name}: no frame, skipped")
                continue
            h, w = frame.shape[:2]
            path = os.path.join(self._output_dir, f"{name}.mp4")
            writer = cv2.VideoWriter(
                path, cv2.VideoWriter_fourcc(*"mp4v"), self._fps, (w, h)
            )
            if not writer.isOpened():
                self._log(f"[Recorder] Failed to open writer: {path}")
                continue
            self._writers[name] = writer
            self._log(f"[Recorder] {name} → {path}  ({w}×{h})")

        self._frame_counts = {name: 0 for name in self._writers}
        self._recording = True
        self._start_time = time.time()
        self._log("[Recorder] 🔴 Started  (press 'r' to stop)")

    def stop(self) -> None:
        """停止錄影，釋放所有 writer。"""
        if not self._recording:
            return
        for name, writer in self._writers.items():
            writer.release()
            count = self._frame_counts.get(name, 0)
            self._log(f"[Recorder] Saved {name}.mp4  ({count} frames)")
        self._writers.clear()
        elapsed = time.time() - self._start_time
        self._recording = False
        self._log(f"[Recorder] ⬛ Stopped  ({elapsed:.1f}s)")

    # ── internal ─────────────────────────────────────────────
    def _write_frames(self, frames: List[Optional[np.ndarray]]) -> None:
        for name, frame in zip(self._cam_names, frames):
            if name in self._writers and frame is not None:
                self._writers[name].write(frame)
                self._frame_counts[name] = self._frame_counts.get(name, 0) + 1
