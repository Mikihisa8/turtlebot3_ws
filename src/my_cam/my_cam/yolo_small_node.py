import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage
from cv_bridge import CvBridge
import cv2
import numpy as np
from ultralytics import YOLO
import onnxruntime

class YoloDetectorNode(Node):
    def __init__(self):
        super().__init__('yolo_detector_node')
        self.get_logger().info('YOLO Detector Node has been started.')

        # YOLOv10モデルをロード
        self.model = YOLO('resized.onnx')
        self.get_logger().info('YOLOv10 model loaded successfully.')

        self.bridge = CvBridge()

        # カメラ画像トピックへのサブスクライバ
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.subscription = self.create_subscription(
            CompressedImage,
            'image_raw/compressed',
            self.image_callback,
            qos
        )

        # 検出結果を描画した画像トピックへのパブリッシャ
        self.publisher = self.create_publisher(CompressedImage, '/yolo/image_with_boxes', 10)

        # 検出結果データを配信するパブリッシャ
        self.detection_publisher = self.create_publisher(Detection2DArray, '/yolo/detections', 10)

    def image_callback(self, msg):
        
        # CompressedImageからOpenCV画像へデコード
        np_arr = np.frombuffer(msg.data, np.uint8)
        cv_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if cv_image is None:
            self.get_logger().warn('Failed to decode image, skipping frame.')
            return

        # --- ここからが追加処理 [ROI] ---
        # 1. 画像の「下半分」をスライス（クロップ）してROIを作成
        #    (例: 640x480 -> 640x240)
        
        height = cv_image.shape[0] # 例: 480
        width = cv_image.shape[1]  # 例: 640
        
        # クロップ開始Y座標 (画像の中央)
        y_start = height // 2 + 120  # 例: 240
        
        # NumPyスライス [Y_start:Y_end, X_start:X_end]
        roi = cv_image[y_start:height, 0:width] # もしくは cv_image[y_start:, :]
        
        # self.get_logger().info(f'Original shape: {cv_image.shape}, ROI shape: {roi.shape}')
        # --- ここまでが追加処理 [ROI] ---


        # YOLOv10で物体検出を実行
        # (フル画像 `cv_image` ではなく、クロップした `roi` を渡す)
        results = self.model(roi)

        # 検出結果を画像に描画
        # ( `roi` に描画されるため、`annotated_frame` は 640x240 になります)
        annotated_frame = results[0].plot()

        try:
            # (1) 新しいCompressedImageメッセージを作成
            compressed_msg = CompressedImage()
            compressed_msg.header = msg.header
            compressed_msg.format = "jpeg"

            # (2) 描画済みフレーム (640x240) を圧縮
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            result, encoded_image = cv2.imencode('.jpg', annotated_frame, encode_param)
            if not result:
                self.get_logger().error('Failed to encode image to JPEG')
                return

            # (3) 圧縮データをメッセージに格納
            compressed_msg.data = encoded_image.tobytes()

            # (4) CompressedImageメッセージを発行
            self.publisher.publish(compressed_msg)
        except Exception as e:
            self.get_logger().error(f'Failed to publish image: {e}')

        # 検出結果データをDetection2DArrayメッセージとして配信
        detections_msg = Detection2DArray()
        detections_msg.header = msg.header

        for box in results[0].boxes:
            detection = Detection2D()
            
            # --- ここからが追加処理 [OFFSET] ---
            # 2. 座標のオフセットを足し戻す
            #    YOLOのy座標はROI (640x240) 基準なので、
            #    フル画像 (640x480) 基準の座標に戻すために y_start (240) を足す
            
            y_center_roi = float(box.xywh[0][1])
            y_center_full = y_center_roi + y_start # オフセット加算
            
            # --- ここまでが追加処理 [OFFSET] ---

            # バウンディングボックスの中心座標とサイズ
            detection.bbox.center.position.x = float(box.xywh[0][0]) # Xは変更なし
            detection.bbox.center.position.y = y_center_full         # Yはオフセット加算後の値
            detection.bbox.size_x = float(box.xywh[0][2])
            detection.bbox.size_y = float(box.xywh[0][3])

            # クラスIDと信頼度
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = str(self.model.names[int(box.cls[0])])
            hypothesis.hypothesis.score = float(box.conf[0])
            detection.results.append(hypothesis)
            
            detections_msg.detections.append(detection)

        self.detection_publisher.publish(detections_msg)

def main(args=None):
    rclpy.init(args=args)
    yolo_detector_node = YoloDetectorNode()
    rclpy.spin(yolo_detector_node)
    yolo_detector_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()