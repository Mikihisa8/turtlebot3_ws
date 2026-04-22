# turtlebot3_ws

## 自作ノード（my_cam）の説明

このワークスペースの自作ノードは `my_cam` パッケージにまとまっています。

### 1) カメラ配信系

- `my_cam_node`
  - 役割: USBカメラ映像をJPEG圧縮して配信
  - Publish: `image_raw/compressed` (`sensor_msgs/CompressedImage`)
  - 実装: `src/my_cam/my_cam/my_cam_node.py`

- `raw_cam_node`
  - 役割: USBカメラ映像を非圧縮で配信（cv_bridge使用）
  - Publish: `image_raw` (`sensor_msgs/Image`)
  - 実装: `src/my_cam/my_cam/raw_cam_node.py`

- `custom_cam_node`
  - 役割: 圧縮画像配信に加えて、YAMLキャリブレーションを読み込み `CameraInfo` を配信
  - Publish: `image_raw/compressed`, `/camera_info`
  - 特徴: `/camera_info` は Transient Local QoS で配信
  - 実装: `src/my_cam/my_cam/custom_cam_node.py`

### 2) 物体検出系

- `yolo_node`
  - 役割: `best_fast.onnx` を使ったYOLO推論
  - Subscribe: `image_raw/compressed`
  - Publish: `/yolo/image_with_boxes`, `/yolo/detections`
  - 実装: `src/my_cam/my_cam/yolo_node.py`

- `yolo_small_node`
  - 役割: `resized.onnx` を使った軽量推論（画像下部ROIで推論）
  - Subscribe: `image_raw/compressed`
  - Publish: `/yolo/image_with_boxes`, `/yolo/detections`
  - 特徴: ROI推論後にY座標オフセットを戻して検出座標を配信
  - 実装: `src/my_cam/my_cam/yolo_small_node.py`

### 3) 位置推定・可視化系

- `object_position_estimator`
  - 役割: 2D検出結果を地面平面(z=0)へ投影し、map座標の物体位置を推定
  - Subscribe: `/yolo/detections`, `/camera_info`
  - Publish: `/detected_object/pose` (`geometry_msgs/PoseStamped`)
  - 依存: `map <- camera_frame` のTFが必要
  - 実装: `src/my_cam/my_cam/object_position_estimator.py`

- `map_plotter_node`
  - 役割: 推定された物体位置を RViz マーカーとして可視化
  - Subscribe: `/detected_object/pose`
  - Publish: `/object_markers` (`visualization_msgs/Marker`)
  - 実装: `src/my_cam/my_cam/map_plotter_node.py`

### 4) LiDARリレー系

- `slam_publish_node`
  - 役割: LiDARの `/scan` を `/relayed_scan` に再配信
  - Subscribe: `/scan`
  - Publish: `/relayed_scan`
  - 特徴: BEST_EFFORT QoS で中継
  - 実装: `src/my_cam/my_cam/slam_publish_node.py`

## 自作ノードの起動例

```bash
cd ~/Desktop/turtlebot3_ws
source /opt/ros/$ROS_DISTRO/setup.bash
source install/setup.bash

# 例1: キャリブレーション付きカメラ配信
ros2 run my_cam custom_cam_node

# 例2: YOLO検出（別ターミナルで）
ros2 run my_cam yolo_node

# 例3: 位置推定とマーカー表示（別ターミナルで）
ros2 run my_cam object_position_estimator
ros2 run my_cam map_plotter_node
```

補足: 利用可能なエントリポイントは `src/my_cam/setup.py` の `console_scripts` を参照してください。

## 対象パッケージ（非自作）

このワークスペースで利用している**自作ノード以外**のROS 2パッケージの導入手順です。

- `turtlebot3`  
  Repository: https://github.com/ROBOTIS-GIT/turtlebot3
- `ld08_driver`  
  Repository: https://github.com/ROBOTIS-GIT/ld08_driver
- `coin_d4_driver`  
  Repository: https://github.com/ROBOTIS-GIT/coin_d4_driver

補足: `my_cam` は自作パッケージのため、本READMEの対象外です。

## 前提

- Ubuntu + ROS 2環境（例: Humble / Jazzy）
- ワークスペース: `~/Desktop/turtlebot3_ws`

## 1. 事前ツールのインストール

```bash
sudo apt update
sudo apt install -y git python3-colcon-common-extensions python3-rosdep
```

`rosdep` を初回利用する場合のみ:

```bash
sudo rosdep init
rosdep update
```

## 2. パッケージの取得

既に `src` 配下に存在する場合はこの手順をスキップできます。

```bash
cd ~/Desktop/turtlebot3_ws/src

# ROS 2 Humbleを使う場合の例
git clone -b humble https://github.com/ROBOTIS-GIT/turtlebot3.git
git clone -b humble https://github.com/ROBOTIS-GIT/ld08_driver.git
git clone -b humble https://github.com/ROBOTIS-GIT/coin_d4_driver.git
```

Jazzyを使う場合は `-b jazzy`、Rolling系は `-b main` を指定してください。

## 3. 依存関係のインストール

```bash
cd ~/Desktop/turtlebot3_ws
source /opt/ros/$ROS_DISTRO/setup.bash
rosdep install --from-paths src --ignore-src -r -y
```

## 4. ビルド

```bash
cd ~/Desktop/turtlebot3_ws
source /opt/ros/$ROS_DISTRO/setup.bash
colcon build --symlink-install
```

## 5. 環境反映

```bash
cd ~/Desktop/turtlebot3_ws
source install/setup.bash
```

必要に応じて TurtleBot3 のモデルを設定してください。

```bash
export TURTLEBOT3_MODEL=burger
```

## 6. 動作確認（例）

```bash
ros2 pkg list | grep -E "turtlebot3|ld08_driver|coin_d4_driver"
```

上記3系統のパッケージが表示されればインストール完了です。

