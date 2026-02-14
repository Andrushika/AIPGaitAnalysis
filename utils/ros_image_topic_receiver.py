#!/usr/bin/env python3
import threading
from typing import Optional, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class ROSImageTopicReceiver(Node):
    """
    Subscribe ONE ROS2 sensor_msgs/Image topic and keep the latest frame.

    API:
      - get_latest() -> (img, stamp_sec) or (None, None)
      - wait_next(timeout) -> (img, stamp_sec) or (None, None)  # wait for a NEW frame
    """

    def __init__(
        self,
        topic: str,
        node_name: str = "ros_image_topic_receiver",
        queue_size: int = 10,
        encoding: str = "bgr8",
    ):
        super().__init__(node_name)
        self._bridge = CvBridge()
        self._encoding = encoding

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)

        self._latest_img: Optional[np.ndarray] = None
        self._latest_stamp: Optional[float] = None
        self._seq: int = 0  # increase every new frame

        self.create_subscription(Image, topic, self._cb, queue_size)
        self.get_logger().info(f"Subscribed to {topic}")

    def _cb(self, msg: Image):
        try:
            img = self._bridge.imgmsg_to_cv2(msg, desired_encoding=self._encoding)
        except Exception as e:
            self.get_logger().warn(f"cv_bridge failed: {e}")
            return

        stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9

        with self._cv:
            self._latest_img = img
            self._latest_stamp = stamp
            self._seq += 1
            self._cv.notify_all()

    def get_latest(self) -> Tuple[Optional[np.ndarray], Optional[float]]:
        """Non-blocking: return latest frame (may be None)."""
        with self._lock:
            return self._latest_img, self._latest_stamp

    def wait_next(self, timeout_sec: float = 1.0) -> Tuple[Optional[np.ndarray], Optional[float]]:
        """Blocking: wait for a NEW frame since this call started."""
        with self._cv:
            start_seq = self._seq
            ok = self._cv.wait_for(lambda: self._seq != start_seq, timeout=timeout_sec)
            if not ok:
                return None, None
            return self._latest_img, self._latest_stamp
