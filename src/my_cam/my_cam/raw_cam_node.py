import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image  # CompressedImage から Image に変更
from rclpy.qos import qos_profile_sensor_data
import cv2
import numpy as np
from cv_bridge import CvBridge  # cv_bridge をインポート

class RawCamNode(Node):  # クラス名を変更（推奨）
    def __init__(self):
        super().__init__('raw_cam_node')  # ノード名を変更（推奨）
        
        # パブリッシャーの型を Image に変更
        # トピック名も 'image_raw/compressed' から 'image_raw' に変更（標準的なトピック名）
        self.publisher_ = self.create_publisher(Image, 'image_raw', qos_profile_sensor_data)
        
        self.timer = self.create_timer(0.2, self.timer_callback)  # 5Hz
        self.cap = cv2.VideoCapture(0)  # USBカメラ (ID:0)
        
        if not self.cap.isOpened():
            self.get_logger().error("カメラを開けませんでした")
            rclpy.shutdown()
            return

        self.fps = 10 #フレームレート
        self.get_logger().info("USBカメラを起動しました")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # CvBridge のインスタンスを作成
        self.bridge = CvBridge()

    def timer_callback(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warning("カメラ画像が取得できません")
            return

        # --- 圧縮処理（ここから） ---
        # encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        # ret, buffer = cv2.imencode('.jpg', frame, encode_param)
        # if not ret:
        #     self.get_logger().warning("JPEG圧縮に失敗しました")
        #     return
        # --- 圧縮処理（ここまでを削除） ---

        # --- メッセージ作成（ここから） ---
        # msg = CompressedImage()
        # msg.header.stamp = self.get_clock().now().to_msg()
        # msg.format = "jpeg"
        # msg.data = np.array(buffer).tobytes()
        # --- メッセージ作成（ここまでを削除） ---

        # --- CvBridge を使用して NumPy 配列 (frame) を Image メッセージに変換 ---
        # OpenCV の BGR 画像を 'bgr8' としてエンコード
        msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        
        # タイムスタンプを設定
        msg.header.stamp = self.get_clock().now().to_msg()
        
        # --- ここまでが新しいメッセージ作成処理 ---

        self.publisher_.publish(msg)
        self.get_logger().info("Raw image published")

    def destroy_node(self):
        if self.cap.isOpened():
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = RawCamNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("終了します")
    except Exception as e:
        node.get_logger().error(f"エラーが発生しました: {e}")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()