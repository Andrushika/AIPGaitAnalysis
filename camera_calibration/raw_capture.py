import cv2
import os
import argparse

def str2bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', '1', 'yes'):
        return True
    elif value.lower() in ('false', '0', 'no'):
        return False
    else:
        raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")

class RawCapture:
    def __init__(self, cam_id, chessboard_mode):
        self.cam_id = cam_id
        self.chessboard_mode = chessboard_mode
        self.capture = cv2.VideoCapture(cam_id)
        if not self.capture.isOpened():
            raise ValueError(f"Unable to open camera with ID {cam_id}")

    def capture_frames(self):
        if self.chessboard_mode:
            self._capture_chessboard_frames()
        else:
            self._capture_single_frame()

    def _capture_chessboard_frames(self):
        output_dir = os.path.join(os.path.dirname(__file__), "chessboard_raw", f"camera_{self.cam_id}")
        os.makedirs(output_dir, exist_ok=True)

        print(f"Capturing 20 frames for chessboard mode in {output_dir}...")
        for i in range(20):
            ret, frame = self.capture.read()
            if not ret:
                print(f"Failed to capture frame {i}")
                continue

            frame_path = os.path.join(output_dir, f"frame_{i:04d}.png")
            cv2.imwrite(frame_path, frame)
            print(f"Saved frame {i} to {frame_path}")

    def _capture_single_frame(self):
        output_path = os.path.join(os.path.dirname(__file__), "aruco_raw","reality",f"camera_{self.cam_id}.png")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
        print(f"Capturing a single frame for ArUco mode in {output_path}...")
        ret, frame = self.capture.read()
        if not ret:
            print("Failed to capture frame")
            return

        cv2.imwrite(output_path, frame)
        print(f"Saved frame to {output_path}")

    def release(self):
        self.capture.release()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Raw Capture Tool")
    parser.add_argument("cam_id", type=int, help="Camera ID")
    parser.add_argument("chessboard_mode", type=str2bool, help="Set to True for chessboard mode, False for ArUco mode")
    args = parser.parse_args()

    raw_capture = RawCapture(args.cam_id, args.chessboard_mode)
    try:
        raw_capture.capture_frames()
    finally:
        raw_capture.release()