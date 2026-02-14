import numpy as np
import cv2
import json
import collections
import os
import glob
import argparse

class ChessCalibration:
    #chessboard detection
    def __init__(self, row = 5, col = 7, board_size = 0.01, camera_id = None):
        self.row = row
        self.col = col
        self.board_size = board_size
        self.info_dict = None
        self.camera_id = camera_id

    def frame_filter(self, frames):
        # Take one frame every 10 frames if there are more than 10 frames
        if len(frames) >= 10:
            frames = [frames[i] for i in range(0, len(frames), len(frames) // 10)]

        return frames
    
    def numpy_array_to_list(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, list):
            return [self.numpy_array_to_list(item) for item in obj]
        if isinstance(obj, dict):
            return {key: self.numpy_array_to_list(value) for key, value in obj.items()}
        return obj
    
    def _makesure_dir_exists(self, path):
        if not os.path.exists(path):
            os.makedirs(path)
        
    def calibrate(self, frames):

        images = self.frame_filter(frames)
        width, height = images[0].shape[1], images[0].shape[0]
        print(f"Image size: {width}x{height}")
        print(f"Number of images: {len(images)}")

        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK

        #criteria used by checkerboard pattern detector.
        #Change this if the code can't find the checkerboard
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

        #coordinates of squares in the checkerboard world space
        objp = np.zeros((self.row*self.col, 3), np.float32)
        objp[:,:2] = np.mgrid[0:self.row, 0:self.col].T.reshape(-1,2)
        objp = self.board_size * objp

        #Pixel coordinates of checkerboards
        imgpoints = [] # 2d points in image plane.
        objpoints = [] # 3d point in real world space
        img_p = collections.defaultdict(list)
        obj_p = collections.defaultdict(list)

        labeled_frames = []
        
        for idx, frame in enumerate(images):

            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            # cv2.imshow("Frames", gray)
            # cv2.waitKey(0)
            #find the checkerboard
            ret, corners = cv2.findChessboardCorners(gray, (self.row, self.col), flags)
            
            if ret == True:
                #Convolution size used to improve corner detection. Don't make this too large.
                conv_size = (11, 11)
    
                #opencv can attempt to improve the checkerboard coordinates
                corners = cv2.cornerSubPix(gray, corners, conv_size, (-1, -1), criteria)
                oreintation = "LR" if corners[0][0][0] < corners[-1][0][0] else "RL"
                img_p[oreintation].append(corners)
                obj_p[oreintation].append(objp)
                
                cv2.drawChessboardCorners(frame, (self.row,self.col), corners, ret)
                # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                labeled_frames.append(frame)
                # cv2.imshow('img', frame)
                # objpoints.append(objp)
                # imgpoints.append(corners)
            else:
                print("No chessboard found in frame", idx)
        
        if len(img_p["LR"]) == 0 and len(img_p["RL"]) == 0:
            print("No chessboard found")
            self.info_dict = None
            return False, None

        if (len(img_p["LR"]) > len(img_p["RL"])):
            imgpoints = img_p["LR"]
            objpoints = obj_p["LR"]
        else:
            imgpoints = img_p["RL"]
            objpoints = obj_p["RL"]
    
        # Calibrate the camera.
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, (width, height), None, None)
        self.calculate_reprojection_error(objpoints, imgpoints, rvecs, tvecs, mtx, dist)
    
        info_dict = {
            "width" : width,
            "height" : height,
            "camera_matrix" : mtx,
            "distortion" : dist
        }
        self.info_dict = info_dict
        # with open(f"{save_path}.pickle", "wb") as outfile:
        #     pickle.dump(info_dict, outfile)



        save_json_path = os.path.join(os.path.dirname(__file__),"chessboard_result",args.outputDir,f"camera_{self.camera_id}.json")
        self._makesure_dir_exists(os.path.dirname(save_json_path))
        with open(save_json_path, "w") as outfile:
            json.dump(self.numpy_array_to_list(info_dict), outfile, indent=4)

        print(f"Calibration result saved to {save_json_path}")
        return True, labeled_frames

            
    def calculate_reprojection_error(self, objpoints, imgpoints, rvecs, tvecs, mtx, dist):
        mean_error = 0
        total_points = 0
        for i in range(len(objpoints)):
            imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
            error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            total_points += len(objpoints[i])
            mean_error += error
        mean_error /= len(objpoints)
        print("Total error: ", mean_error)
        return mean_error
            
    def get_calibration_result(self):
        return self.info_dict
    



def load_images_from_folder(folder):
    # 嘗試讀取 PNG 和 JPG 檔案
    image_paths = glob.glob(os.path.join(folder, "*.png"))
    if not image_paths:
        image_paths = glob.glob(os.path.join(folder, "*.jpg"))
    frames = []
    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            print("Failed to load image:", path)
        else:
            frames.append(img)
    return frames

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Chessboard Calibration")
    parser.add_argument('camera_id', type=int, help='相機ID (必填)')
    parser.add_argument('--outputDir', type=str, default="reality",
                        help='校正結果輸出資料夾，必定會出現在 chessboard_result 下 (預設: reality)')
    args = parser.parse_args()

    # 設定存放原始棋盤影像的資料夾
    folder = os.path.join(os.path.dirname(__file__),"chessboard_raw",f"camera_{args.camera_id}")
    frames = load_images_from_folder(folder)
    print(f"Loaded {len(frames)} images from {folder}")

    if len(frames) == 0:
        print("沒有讀取到影像，請確認資料夾路徑及檔案格式")
        exit(1)

    # 建立校正物件，請根據你的棋盤規格調整 row, col, board_size
    calibrator = ChessCalibration(row=5, col=7, board_size=0.01, camera_id=args.camera_id)

    success, labeled_frames = calibrator.calibrate(frames)
    if success:
        print("Calibration successful!")
        # 顯示標記後的其中一張圖片
        cv2.imshow("Labeled Frame", labeled_frames[0])
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("Calibration failed!")
