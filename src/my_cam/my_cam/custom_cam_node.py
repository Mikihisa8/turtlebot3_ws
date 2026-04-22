import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, CameraInfo
from rclpy.qos import qos_profile_sensor_data

# --- 変更点：必要なライブラリ ---
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy
import yaml  # <-- camera_calibration_parsers の代わりに PyYAML を使う
import os
# -----------------------------

import cv2
import numpy as np

class CustomCameraNode(Node):
    def __init__(self):
        super().__init__('custom_camera_node')

        # --- .yaml ファイルのパスを指定 ---
        # (!!! ここはご自身の環境に合わせて修正してください !!!)
        self.camera_info_path = '/home/ishino/.ros/camera_info/narrow_stereo.yaml'
        self.camera_name = 'narrow_stereo' # .yaml ファイル内のカメラ名と一致させる
        
        self.image_width = 640
        self.image_height = 480
        self.fps = 10 # フレームレート

        self.camera_info_msg = None

        # --- QoS ---
        image_qos = qos_profile_sensor_data
        camera_info_qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL
        )

        # --- パブリッシャー ---
        self.image_pub = self.create_publisher(
            CompressedImage, 
            'image_raw/compressed', 
            image_qos
        )
        self.camera_info_pub = self.create_publisher(
            CameraInfo,
            '/camera_info',
            camera_info_qos
        )

        # --- OpenCVカメラのセットアップ ---
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.get_logger().error("カメラ(ID:0)を開けませんでした")
            rclpy.shutdown()
            return
            
        self.get_logger().info("USBカメラを起動しました")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.image_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.image_height)

        # --- キャリブレーションの読み込みと配信 ---
        self.load_and_publish_camera_info()

        # --- 画像配信用タイマー ---
        self.timer = self.create_timer(1.0 / self.fps, self.timer_callback)


    # -------------------- ここからが修正箇所 --------------------
    def load_and_publish_camera_info(self):
        """ .yaml ファイルを PyYAML で手動で読み込み、CameraInfo メッセージを構築して配信する """
        
        if not os.path.exists(self.camera_info_path):
            self.get_logger().error(f"キャリブレーションファイルが見つかりません: {self.camera_info_path}")
            return

        try:
            with open(self.camera_info_path, 'r') as f:
                # YAMLファイルを辞書として読み込む
                calib_data = yaml.safe_load(f)

            # 辞書から CameraInfo メッセージを構築
            cam_info = CameraInfo()
            cam_info.width = calib_data['image_width']
            cam_info.height = calib_data['image_height']
            cam_info.k = calib_data['camera_matrix']['data']
            cam_info.d = calib_data['distortion_coefficients']['data']
            cam_info.r = calib_data['rectification_matrix']['data']
            cam_info.p = calib_data['projection_matrix']['data']
            cam_info.distortion_model = calib_data['distortion_model']
            
            # (重要) .yaml の解像度と OpenCV の設定が一致しているか確認
            if (cam_info.width != self.image_width or cam_info.height != self.image_height):
                self.get_logger().warn(
                    f".yaml内の解像度 ({cam_info.width}x{cam_info.height}) が "
                    f"OpenCVの解像度 ({self.image_width}x{self.image_height}) と異なります。"
                )
                # KとP行列のスケーリングが必要だが、ひとまず警告に留める
                # （※ユーザーが解像度を合わせられると述べているため）

            self.camera_info_msg = cam_info
            
            # Transient Local QoS で一度だけ配信する
            self.camera_info_pub.publish(self.camera_info_msg)
            
            self.get_logger().info(
                f"キャリブレーションファイル '{self.camera_info_path}' を読み込み、"
                f"'/camera_info' トピックに配信しました。"
            )

        except Exception as e:
            self.get_logger().error(f"キャリブレーションファイルの読み込み/解析に失敗しました: {e}")
            self.get_logger().error("PyYAMLがインストールされているか確認してください: pip install pyyaml")

    # -------------------- ここまでが修正箇所 --------------------


    def timer_callback(self):
        """ カメラ画像を取得し、CompressedImage として配信する """
        # (変更なし)
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warning("カメラ画像が取得できません")
            return

        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        ret, buffer = cv2.imencode('.jpg', frame, encode_param)
        if not ret:
            self.get_logger().warning("JPEG圧縮に失敗しました")
            return

        msg = CompressedImage()
        msg.header.stamp = self.get_clock().now().to_msg()
        # (重要) frame_id を設定する
        msg.header.frame_id = self.camera_name # 例: 'narrow_stereo'
        msg.format = "jpeg"
        msg.data = np.array(buffer).tobytes()

        self.image_pub.publish(msg)
        self.get_logger().info("Compressed image published") # ログが多すぎるのでコメントアウト


    def destroy_node(self):
        self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CustomCameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("終了します")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()