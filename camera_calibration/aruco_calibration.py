import numpy as np
import cv2
import json
import os
import collections

import argparse
import numpy as np


class CameraInfo:
    def __init__(self):
        self.camera_matrix = np.zeros((3, 3))
        self.extrinsic = np.eye(4, 4)
        self.distortion = np.zeros(5)
        self.rotation_matrix = np.zeros((3, 3))
        self.translation_vector = np.zeros((3, 1))
        self.aruco_type = "DICT_ARUCO_ORIGINAL"
        
    def set_camera_matrix(self, mat):
        self.camera_matrix = mat
        
    def set_extrinsic(self, extrinsic):
        self.extrinsic = extrinsic

    def set_distortion(self, dist):
        self.distortion = dist

    def set_rotation_matrix(self, R):
        self.rotation_matrix = R

    def set_translation_vector(self, V):
        self.translation_vector = V
        
    def set_aruco_type(self, type):
        self.aruco_type = type

    def to_dict(self, img_name, img_path):
        return {
            "img_name": img_name,
            "img_path": img_path,
            "camera_matrix": self.camera_matrix.tolist(),
            "extrinsic_matrix": self.extrinsic.tolist(),
            "distortion": self.distortion.tolist(),
            "rotation_matrix": self.rotation_matrix.tolist(),
            "translation_vector": self.translation_vector.tolist(),
            "aruco_type": self.aruco_type
        }



class ArucoCalibration:
    def __init__(self, camera_ids, dir):
        self.num_cameras = len(camera_ids)
        self.camera_ids = camera_ids
        self.dir = dir
        self._init_aruco()
        self.imgs = {}
        self.info_dicts = collections.defaultdict(CameraInfo)
        

    def _init_aruco(self):
        self.aruco_args = {
            "type": "DICT_5X5_100",
            "length": 1,
            "threshold": 120
        }

        self.ARUCO_DICT = {
            "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
            "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
            "DICT_4X4_250": cv2.aruco.DICT_4X4_250,
            "DICT_4X4_1000": cv2.aruco.DICT_4X4_1000,
            "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
            "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
            "DICT_5X5_250": cv2.aruco.DICT_5X5_250,
            "DICT_5X5_1000": cv2.aruco.DICT_5X5_1000,
            "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
            "DICT_6X6_100": cv2.aruco.DICT_6X6_100,
            "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
            "DICT_6X6_1000": cv2.aruco.DICT_6X6_1000,
            "DICT_7X7_50": cv2.aruco.DICT_7X7_50,
            "DICT_7X7_100": cv2.aruco.DICT_7X7_100,
            "DICT_7X7_250": cv2.aruco.DICT_7X7_250,
            "DICT_7X7_1000": cv2.aruco.DICT_7X7_1000,
            "DICT_ARUCO_ORIGINAL": cv2.aruco.DICT_ARUCO_ORIGINAL,
        }

        self.threshold = self.aruco_args["threshold"]
        self.aruco_corners = self.get_aruco_corners(self.aruco_args["length"])
        

    # def capture_images(self):
    #     for cam_id in self.valid_camera_ids:
    #         ret, frame = self.camera_manager.read_frame(cam_id)
    #         self.imgs[cam_id] = frame


    def stereo_calibrate(self, threshold_list):
        # self.capture_images()
        result_labeled_imgs = []
        # path_prefix = os.path.join(self.calibrate_folder, "images")
        # print(threshold_list)
        success = True
        # print(f"Processing camera {self.valid_camera_ids}...")
        for cam_id in self.camera_ids:

            img_path = os.path.join("aruco_raw", self.dir, f"camera_{cam_id}.png")
            self.imgs[cam_id] = cv2.imread(img_path)
            if self.imgs[cam_id] is None:
                print(f"Failed to load image for camera {cam_id} from {img_path}")
                success = False
                continue

            print(f"Processing camera {cam_id}...")

            intrinsic_path = os.path.join("chessboard_result", self.dir, f"camera_{cam_id}.json")
            if os.path.exists(intrinsic_path):
                with open(intrinsic_path, "r") as f:
                    intrinsic_data = json.load(f)
                self.info_dicts[cam_id].set_camera_matrix(np.array(intrinsic_data["camera_matrix"]))
                # JSON 中 "distortion" 為一個包含一個 list 的 list
                self.info_dicts[cam_id].set_distortion(np.array(intrinsic_data["distortion"][0]))
            else:
                print(f"Intrinsic file not found for camera {cam_id} at {intrinsic_path}")
                success = False
                continue

            # set camera information
            # self.camera[Id].set_img_name(Id)
            # self.camera[Id].set_img_path(os.path.join(path_prefix, camera_name))
            # self.camera[cam_id].set_camera_matrix(read_camera_matrix(os.path.join(f"{self.calibrate_folder}/matrix", f"{cam_id}.pickle")))
            # self.camera[cam_id].set_distortion(read_distortion(os.path.join(f"{self.calibrate_folder}/matrix", f"{cam_id}.pickle")))
            # self.camera[cam_id].set_aruco_type(self.aruco_args["type"])
            self.info_dicts[cam_id].set_aruco_type(self.aruco_args["type"])

            vector_rotation, vector_translation, extrinsic, result_img = self.aruco_detetion(cam_id, threshold_list[cam_id])
            if vector_rotation is not None:

                self.info_dicts[cam_id].set_extrinsic(extrinsic)
                self.info_dicts[cam_id].set_rotation_matrix(cv2.Rodrigues(vector_rotation.reshape(1,3))[0])
                self.info_dicts[cam_id].set_translation_vector(vector_translation)
            
            else:
                print(f"Error: Can't generate extrinsic parameters for camera {cam_id}")
                success = False
            result_labeled_imgs.append(result_img)
            output_path = os.path.join("aruco_result", self.dir, f"camera_{cam_id}.json")
            output_data = self.info_dicts[cam_id].to_dict(f"camera_{cam_id}", img_path)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(output_data, f, indent=4)
            print(f"Saved calibration result for camera {cam_id} to {output_path}")
        return result_labeled_imgs, success
        
    def aruco_detetion(self, camera_id, threshold, target_id=42):
        ori_img = self.imgs[camera_id]
        camera = self.info_dicts[camera_id]
        gray_image = cv2.cvtColor(ori_img, cv2.COLOR_RGB2GRAY)
        ret, binary_image = cv2.threshold(gray_image, threshold, 255, cv2.THRESH_BINARY)

        cv2.imshow("Binary Image", binary_image)
        cv2.waitKey(2000)
        cv2.destroyAllWindows()
        
        arucoDict = cv2.aruco.getPredefinedDictionary(self.ARUCO_DICT[camera.aruco_type])
        arucoParams = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(arucoDict, arucoParams)
            
        (corners, ids, rejected) = detector.detectMarkers(binary_image)

        # Verify that at least one ArUco marker was detected
        if len(corners) > 0:
            # Flatten the ArUco IDs list
            ids = ids.flatten()

            marker_idx = None
            for i, marker_id in enumerate(ids):
                if marker_id == target_id:
                    marker_idx = i
                    break
            
            if marker_idx is None:
                print(f"ArUco marker with ID {target_id} not found")
                binary_image = cv2.cvtColor(binary_image, cv2.COLOR_GRAY2BGR)
                return None, None, None, binary_image

            # Loop over the detected ArUco corners
            # for (markerCorner, markerID) in zip(corners, ids):
            markerCorner = corners[marker_idx]
            markerID = ids[marker_idx]

            corner = self.set_marker_info(markerCorner)
            self.draw_aruco_bbox(ori_img, corner)
            self.draw_aruco_id(ori_img, markerID, corner)
            self.save_aruco_image(camera_id, markerID, ori_img)
            all_corners = markerCorner.reshape((4, 2))
                
        # SolvePnP
            camera.distortion = np.zeros_like(camera.distortion)
            success, vector_rotation, vector_translation = cv2.solvePnP(
                                                                self.aruco_corners, 
                                                                all_corners, 
                                                                camera.camera_matrix, 
                                                                camera.distortion)
            if not success:
                print("Error: Can't generate extrinsic parameters")
                return None, None, None, None
                
            # Rvec, tvec to extrinsic matrix
            extrinsic = np.eye(4,4)
            R = cv2.Rodrigues(vector_rotation.reshape(1,3))
            extrinsic[0:3,0:3] = R[0]
            extrinsic[0:3,3] = vector_translation.reshape(1,3)
            
            return vector_rotation, vector_translation, extrinsic, ori_img
        else:
            print("No Aruco marker detected")
            binary_image = cv2.cvtColor(binary_image, cv2.COLOR_GRAY2BGR)
            return None, None, None, binary_image
                
    def set_marker_info(self, markerCorner):
        (topLeft, topRight, bottomRight, bottomLeft) = markerCorner.reshape((4, 2))
        return {
            'topLeft': topLeft,
            'topRight': topRight,
            'bottomRight': bottomRight,
            'bottomLeft': bottomLeft
        }

    def draw_aruco_bbox(self, ori_image, corner):
        ori_image = cv2.cvtColor(ori_image, cv2.COLOR_RGB2BGR)
        cv2.line(ori_image, corner['topLeft'].astype(int), corner['topRight'].astype(int), (0, 255, 0), 2)
        cv2.line(ori_image, corner['topRight'].astype(int), corner['bottomRight'].astype(int), (0, 255, 0), 2)
        cv2.line(ori_image, corner['bottomRight'].astype(int), corner['bottomLeft'].astype(int), (0, 255, 0), 2)
        cv2.line(ori_image, corner['bottomLeft'].astype(int), corner['topLeft'].astype(int), (0, 255, 0), 2)
         
    def compute_marker_center(self, corner):
        cX = int((corner['topLeft'][0] + corner['bottomRight'][0]) / 2.0)
        cY = int((corner['topLeft'][1] + corner['bottomRight'][1]) / 2.0)
        return cX, cY
    
    def draw_aruco_id(self, ori_image, markerID, corner):
        (cX, cY) = self.compute_marker_center(corner)
        # cv2.circle(ori_image, (cX, cY), 4, (0, 0, 255), -1)
        # cv2.putText(ori_image, f'({cX}, {cY})', (cX, cY - 15), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        # cv2.putText(ori_image, str(markerID), (int(corner['topLeft'][0]), int(corner['topLeft'][1]) - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # DEBUG
        # cX, cY = (int(corner['topRight'][0]), int(corner['topRight'][1]))
        # cv2.circle(ori_image, (cX, cY), 4, (0, 0, 255), -1)
        for i, corner in enumerate([corner['topLeft'], corner['topRight'], corner['bottomRight'], corner['bottomLeft']]):
            cX, cY = (int(corner[0]), int(corner[1]))
            cv2.circle(ori_image, (cX, cY), 4, (0, 0, 255), -1)
            cv2.putText(ori_image, f'({cX}, {cY})', (int(corner[0]), int(corner[1]) + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
    
    def get_aruco_corners(self, side_length, offset=[0, 0, 0]):
        corners = np.zeros((4, 3))
        half = side_length / 2

        # Define the corners based on the side_length and offset
        # left-top
        corners[0] = [offset[0] - half, offset[1], offset[2] + half]
        # right-top
        corners[1] = [offset[0] + half, offset[1], offset[2] + half]
        # right-bottom
        corners[2] = [offset[0] + half, offset[1], offset[2] - half]
        # left-bottom
        corners[3] = [offset[0] - half, offset[1], offset[2] - half]

        return corners
    

    def save_aruco_image(self, camera_id, markerID, ori_image):
        output_path = os.path.join(os.path.dirname(__file__), "aruco_result", 
                                   self.dir, "images", f"{camera_id}_{markerID}.png")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        print(f"Saving image to {output_path}")
        cv2.imwrite(output_path, ori_image)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ArUco Calibration")
    parser.add_argument('dir', type=str, help='原始影像資料夾路徑，前面會自動接上 aruco_raw 或是 chessboard_result，為了區分不同情境的影像，有時用現實世界的資料，有時用 Isaac 模擬的資料')
    args = parser.parse_args()
    calibrator = ArucoCalibration([0, 1, 2], dir=args.dir)
    calibrator.stereo_calibrate({0: 120, 1: 140, 2: 140})