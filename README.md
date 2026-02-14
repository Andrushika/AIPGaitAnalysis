# 基於 ROS 的多相機影像接收
執行後會監聽各相機 `topic` (目前寫死 3 台)，`topic` 名稱為 `/camera_{cam_id}/rgb`。
```
python3 multi_cam_monitor.py
```
若要執行、停止錄影，按下 `r`。錄影結果將會儲存至 `./raw_input/videos/...`