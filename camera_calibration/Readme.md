# Calibration 使用

## 查看可用相機
一開始使用 `get_available_cams` 查看可用相機，之後使用 realsense 的 RGB 對應的 ID。
```
python get_available_cams.py
```

## 使用相機(包含 Unity)擷取校正要用的圖片 - `raw_capture.py`
稍等會需要使用兩種校正，Chessboard 和 Aruco。
raw_capture.py 吃兩個參數，第一個是 `camera_id`，第二個是 `is_chessboard`。
第二個參數用來決定現在要擷取 Chessboard 還是 Aruco 用的圖片，並把對應的檔案存到對應資料夾下。
例如 `ID = 3`，並且要擷取 Chessboard 模式用的圖片：
```
python raw_capture.py 3 true
```

## 從 ROS topic 擷取校正用圖片 `raw_capture_from_topic.py`
吃兩個參數，第一個是 `topic_name`，第二個是 `is_chessboard`。
第二個參數用來決定現在要擷取 Chessboard 還是 Aruco 用的圖片，並把對應的檔案存到對應資料夾下。
例如 `topic_name = /camera_0/rgb`，並且要擷取 Chessboard 模式用的圖片：
```
python raw_capture_from_topic.py /camera_0/rgb true
```

## `chessboard_calibration.py`
Chessboard 校正是每個相機獨立的，收一個參數 `camera_id`：
```
python chessboard_calibration.py 3
```

## `aruco_calibration.py`
`Aruco` 是全部的相機一起做，需要先修改檔案裡面使用的 ID list 和 threshold list 再執行。
```
python aruco_calibration.py
```

