import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from rclpy.qos import qos_profile_sensor_data
import cv2
import numpy as np

class CompressedCamNode(Node):
    def __init__(self):
        super().__init__('compressed_cam_node')
        self.publisher_ = self.create_publisher(CompressedImage, 'image_raw/compressed', qos_profile_sensor_data)
        self.timer = self.create_timer(0.2, self.timer_callback)  # 5Hz
        self.cap = cv2.VideoCapture(0)  # USBカメラ (ID:0)
        if not self.cap.isOpened():
            self.get_logger().error("カメラを開けませんでした")
            exit(1)
        self.fps = 10 #フレームレート
        self.get_logger().info("USBカメラを起動しました")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    def timer_callback(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warning("カメラ画像が取得できません")
            return

        # JPEGに圧縮
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        ret, buffer = cv2.imencode('.jpg', frame, encode_param)
        if not ret:
            self.get_logger().warning("JPEG圧縮に失敗しました")
            return

        msg = CompressedImage()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.format = "jpeg"
        msg.data = np.array(buffer).tobytes()

        self.publisher_.publish(msg)
        self.get_logger().info("Compressed image published")

    def destroy_node(self):
        self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CompressedCamNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("終了します")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
