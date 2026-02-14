#!/usr/bin/env python3
import os
import argparse
import threading

import cv2
import rclpy
from rclpy.executors import MultiThreadedExecutor

from utils.ros_image_topic_receiver import ROSImageTopicReceiver


def str2bool(value):
    if isinstance(value, bool):
        return value
    v = value.lower()
    if v in ("true", "1", "yes", "y"):
        return True
    if v in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def infer_camera_name(topic: str) -> str:
    """
    /camera_1/rgb -> camera_1
    /foo/bar -> foo
    """
    parts = [p for p in topic.split("/") if p]
    if not parts:
        return "camera"
    return parts[0]


class RawCaptureFromTopic:
    def __init__(self, topic: str, chessboard_mode: bool, camera_name: str = None, num_frames: int = 20):
        self.topic = topic
        self.chessboard_mode = chessboard_mode
        self.num_frames = num_frames

        self.camera_name = camera_name or infer_camera_name(topic)
        self.base_dir = os.path.dirname(__file__)

        # ROS receiver
        rclpy.init()
        self.recv = ROSImageTopicReceiver(topic, node_name=f"{self.camera_name}_receiver")

        self.executor = MultiThreadedExecutor(num_threads=2)
        self.executor.add_node(self.recv)
        self.spin_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.spin_thread.start()

    def capture_frames(self):
        if self.chessboard_mode:
            self._capture_chessboard_frames()
        else:
            self._capture_single_frame()

    def _capture_chessboard_frames(self):
        output_dir = os.path.join(self.base_dir, "chessboard_raw", self.camera_name)
        os.makedirs(output_dir, exist_ok=True)

        print(f"Capturing {self.num_frames} frames from topic {self.topic} into {output_dir} ...")

        saved = 0
        i = 0
        while rclpy.ok() and saved < self.num_frames:
            img, stamp = self.recv.wait_next(timeout_sec=2.0)
            if img is None:
                print("Timeout waiting frame...")
                continue

            frame_path = os.path.join(output_dir, f"frame_{i:04d}.png")
            ok = cv2.imwrite(frame_path, img)
            if ok:
                print(f"Saved frame {saved} @ {stamp:.6f}s -> {frame_path}")
                saved += 1
                i += 1
            else:
                print(f"Failed to save {frame_path}")

    def _capture_single_frame(self):
        output_dir = os.path.join(self.base_dir, "aruco_raw", "isaac")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{self.camera_name}.png")

        print(f"Capturing 1 frame from topic {self.topic} into {output_path} ...")

        img, stamp = self.recv.wait_next(timeout_sec=5.0)
        if img is None:
            print("Failed: timeout waiting frame")
            return

        ok = cv2.imwrite(output_path, img)
        if ok:
            print(f"Saved frame @ {stamp:.6f}s -> {output_path}")
        else:
            print(f"Failed to save {output_path}")

    def release(self):
        try:
            self.executor.shutdown()
        except Exception:
            pass
        try:
            self.recv.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Raw Capture Tool (ROS2 topic version)")
    parser.add_argument("topic", type=str, help="ROS2 Image topic, e.g. /camera_1/rgb")
    parser.add_argument("chessboard_mode", type=str2bool, help="True for chessboard (N frames), False for aruco (1 frame)")
    args = parser.parse_args()

    raw = RawCaptureFromTopic(args.topic, args.chessboard_mode)
    try:
        raw.capture_frames()
    finally:
        raw.release()
