#!/usr/bin/env python3
import os
import queue
import re
import sys
import threading
from typing import List, Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from utils.video_recorder import MultiCamRecorder


class MultiCamMonitor(Node):
    def __init__(self):
        super().__init__("multi_cam_monitor")

        self.declare_parameter("topic1", "/camera_0/rgb")
        self.declare_parameter("topic2", "/camera_1/rgb")
        self.declare_parameter("topic3", "/camera_2/rgb")
        self.declare_parameter("queue_size", 5)
        self.declare_parameter("show_mode", "windows")  # "windows" or "grid"
        self.declare_parameter("grid_cols", 3)
        self.declare_parameter("target_width", 640)

        self.topic1 = self.get_parameter("topic1").value
        self.topic2 = self.get_parameter("topic2").value
        self.topic3 = self.get_parameter("topic3").value
        self.queue_size = int(self.get_parameter("queue_size").value)
        self.show_mode = str(self.get_parameter("show_mode").value)
        self.grid_cols = int(self.get_parameter("grid_cols").value)
        self.target_width = int(self.get_parameter("target_width").value)

        self.bridge = CvBridge()

        # buffer
        self._lock = threading.Lock()
        self._img1: Optional[np.ndarray] = None
        self._img2: Optional[np.ndarray] = None
        self._img3: Optional[np.ndarray] = None

        # subscriptions of topics
        self.create_subscription(Image, self.topic1, self._cb1, self.queue_size)
        self.create_subscription(Image, self.topic2, self._cb2, self.queue_size)
        self.create_subscription(Image, self.topic3, self._cb3, self.queue_size)

        self.get_logger().info(
            f"Subscribed:\n 1) {self.topic1}\n 2) {self.topic2}\n 3) {self.topic3}\n"
            f"show_mode={self.show_mode}"
        )

        # 錄影
        topics = [self.topic1, self.topic2, self.topic3]
        cam_names = [self._topic_to_cam_name(t) for t in topics]
        video_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "raw_input", "videos")
        self.recorder = MultiCamRecorder(
            cam_names=cam_names,
            output_dir=video_dir,
            logger=lambda msg: self.get_logger().info(msg),
        )

        # 終端機鍵盤監聽（不依賴 OpenCV 視窗焦點）
        self._key_queue: queue.Queue[int] = queue.Queue()
        self._stdin_thread = threading.Thread(target=self._read_stdin, daemon=True)
        self._stdin_thread.start()

        # 顯示用 timer（30 FPS）
        self.timer = self.create_timer(1.0 / 30.0, self._on_timer)

    @staticmethod
    def _topic_to_cam_name(topic: str) -> str:
        """'/camera_0/rgb' → 'camera_0'"""
        m = re.search(r"(camera_\d+)", topic)
        return m.group(1) if m else topic.strip("/").replace("/", "_")

    # ── 終端機按鍵讀取 ───────────────────────────────────────
    def _read_stdin(self):
        """背景 thread：以 cbreak 模式逐字元讀取終端機輸入。"""
        try:
            import atexit
            import tty
            import termios
            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd)

            # 註冊 atexit：不管怎麼退出都恢復終端機設定
            def _restore_terminal():
                try:
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                except Exception:
                    pass
            atexit.register(_restore_terminal)

            try:
                tty.setcbreak(fd)
                while rclpy.ok():
                    ch = sys.stdin.read(1)
                    if ch:
                        self._key_queue.put(ord(ch))
            finally:
                _restore_terminal()
        except Exception:
            # fallback（非 TTY 環境）：逐行讀取
            self.get_logger().warn("stdin is not a TTY, falling back to line-buffered input")
            for line in sys.stdin:
                for ch in line.strip():
                    self._key_queue.put(ord(ch))

    def _drain_key_queue(self) -> List[int]:
        """非阻塞地取出 queue 中所有按鍵。"""
        keys: List[int] = []
        while not self._key_queue.empty():
            try:
                keys.append(self._key_queue.get_nowait())
            except queue.Empty:
                break
        return keys

    def _msg_to_cv(self, msg: Image) -> Optional[np.ndarray]:
        try:
            # 直接轉成 BGR8，OpenCV 最穩
            return self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().warn(f"cv_bridge convert failed: {e}")
            return None

    def _cb1(self, msg: Image):
        img = self._msg_to_cv(msg)
        if img is None:
            return
        with self._lock:
            self._img1 = img

    def _cb2(self, msg: Image):
        img = self._msg_to_cv(msg)
        if img is None:
            return
        with self._lock:
            self._img2 = img

    def _cb3(self, msg: Image):
        img = self._msg_to_cv(msg)
        if img is None:
            return
        with self._lock:
            self._img3 = img

    def _resize_keep_aspect(self, img: np.ndarray, w: int) -> np.ndarray:
        if img is None:
            return img
        h, ww = img.shape[:2]
        if ww == 0:
            return img
        scale = w / float(ww)
        new_h = int(h * scale)
        return cv2.resize(img, (w, new_h), interpolation=cv2.INTER_AREA)

    def _on_timer(self):
        with self._lock:
            i1 = None if self._img1 is None else self._img1.copy()
            i2 = None if self._img2 is None else self._img2.copy()
            i3 = None if self._img3 is None else self._img3.copy()

        frames: List[Optional[np.ndarray]] = [i1, i2, i3]

        # 錄影：寫幀 + 超時檢查
        self.recorder.tick(frames)

        if self.show_mode == "grid":
            self._show_grid(frames)
        else:
            self._show_windows(i1, i2, i3)

        # 鍵盤處理：合併 OpenCV 視窗 + 終端機兩個來源
        all_keys: List[int] = self._drain_key_queue()
        cv_key = cv2.waitKey(1) & 0xFF
        if cv_key != 255:  # 255 = 沒有按鍵
            all_keys.append(cv_key)

        for k in all_keys:
            if k == 27 or k == ord('q'):  # ESC 或 q 退出
                self.recorder.stop()
                self.get_logger().info("Quit key pressed, shutting down.")
                rclpy.shutdown()
                return
            self.recorder.on_key(k, frames)

    def _show_windows(self, i1, i2, i3):
        if i1 is not None:
            cv2.imshow("cam1", self._resize_keep_aspect(i1, self.target_width))
        if i2 is not None:
            cv2.imshow("cam2", self._resize_keep_aspect(i2, self.target_width))
        if i3 is not None:
            cv2.imshow("cam3", self._resize_keep_aspect(i3, self.target_width))

    def _show_grid(self, imgs):
        # 用黑畫面補空
        resized = []
        for idx, img in enumerate(imgs):
            if img is None:
                blank = np.zeros((int(self.target_width * 0.75), self.target_width, 3), dtype=np.uint8)
                cv2.putText(blank, f"cam{idx+1}: no frame", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                resized.append(blank)
            else:
                resized.append(self._resize_keep_aspect(img, self.target_width))

        max_h = max(im.shape[0] for im in resized)
        padded = []
        for im in resized:
            h, w = im.shape[:2]
            if h < max_h:
                pad = np.zeros((max_h - h, w, 3), dtype=np.uint8)
                im = np.vstack([im, pad])
            padded.append(im)

        cols = max(1, self.grid_cols)
        rows = int(np.ceil(len(padded) / cols))

        # 補齊格子
        while len(padded) < rows * cols:
            padded.append(np.zeros((max_h, self.target_width, 3), dtype=np.uint8))

        row_imgs = []
        for r in range(rows):
            row = np.hstack(padded[r * cols:(r + 1) * cols])
            row_imgs.append(row)
        grid = np.vstack(row_imgs)

        cv2.imshow("multi_cam_grid", grid)


def main():
    rclpy.init()
    node = MultiCamMonitor()

    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        executor.spin()
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
