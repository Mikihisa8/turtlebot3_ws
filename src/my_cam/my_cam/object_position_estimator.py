import rclpy
from rclpy.node import Node
from vision_msgs.msg import Detection2DArray
from sensor_msgs.msg import CameraInfo
from geometry_msgs.msg import PointStamped, PoseStamped
import tf2_ros
from tf2_ros import TransformException
import image_geometry
import numpy as np

from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy

class ObjectPositionEstimator(Node):
    def __init__(self):
        super().__init__('object_position_estimator')
        self.get_logger().info('Object Position Estimator Node has been started.')

        self.camera_model = None
        self.img_width = None
        self.img_height = None

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        camera_info_qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL
        )

        # サブスクライバ
        self.create_subscription(
            CameraInfo,
            '/camera_info',
            self.camera_info_callback,
            camera_info_qos
        )
        self.create_subscription(Detection2DArray, '/yolo/detections', self.detections_callback, 10)

        # パブリッシャ
        self.object_pose_pub = self.create_publisher(PoseStamped, '/detected_object/pose', 10)

    def camera_info_callback(self, msg):
        if not self.camera_model:
            self.camera_model = image_geometry.PinholeCameraModel()
        self.camera_model.fromCameraInfo(msg)
        self.img_width = msg.width
        self.img_height = msg.height
        self.get_logger().info(f'Camera model updated: width={self.img_width} height={self.img_height}')

    def detections_callback(self, msg):
        if self.camera_model is None:
            self.get_logger().warn('version2:Camera model is not available yet.')
            return

        camera_frame = msg.header.frame_id if msg.header.frame_id else 'camera_link'

        try:
            cam_to_map_tf = self.tf_buffer.lookup_transform('map', camera_frame, rclpy.time.Time())
        except TransformException as ex:
            self.get_logger().warn(f'Could not get transform map <- {camera_frame}: {ex}')
            return

        cam_trans = cam_to_map_tf.transform.translation
        cam_rot = cam_to_map_tf.transform.rotation

        from scipy.spatial.transform import Rotation as R
        rot_matrix = R.from_quat([cam_rot.x, cam_rot.y, cam_rot.z, cam_rot.w]).as_matrix()
        cam_pos_map = np.array([cam_trans.x, cam_trans.y, cam_trans.z])

        for detection in msg.detections:
            # bottom-center pixel を使う（必要なら別の点を使う）
            u = detection.bbox.center.position.x
            v = detection.bbox.center.position.y + detection.bbox.size_y / 2.0

            # 画像サイズがわかれば clamp する
            if self.img_width is not None and self.img_height is not None:
                u_clamped = float(min(max(u, 0.0), self.img_width - 1.0))
                v_clamped = float(min(max(v, 0.0), self.img_height - 1.0))
                if (u_clamped != u) or (v_clamped != v):
                    self.get_logger().info(f'Clamped pixel ({u:.1f},{v:.1f}) -> ({u_clamped:.1f},{v_clamped:.1f})')
                u, v = u_clamped, v_clamped

            # camera 座標系でのレイを計算
            try:
                ray_cam = np.array(self.camera_model.projectPixelTo3dRay((u, v)))
            except Exception as e:
                self.get_logger().warn(f'projectPixelTo3dRay failed for ({u},{v}): {e}')
                continue

            ray_map = rot_matrix.dot(ray_cam)

            # 判定用の小さな閾値（数値誤差対策）
            eps = 1e-6
            if ray_map[2] >= -eps:
                # 上向き、もしくはほぼ平行 -> ログを残してスキップ
                self.get_logger().info(f'Skipping detection at pixel ({u:.1f},{v:.1f}) because ray_map.z={ray_map[2]:.6f} (cam_z={cam_pos_map[2]:.3f})')
                continue

            # 地面 z=0 と交差するパラメータ t
            try:
                t = -cam_pos_map[2] / ray_map[2]
            except ZeroDivisionError:
                self.get_logger().warn('Division by zero when computing intersection t')
                continue

            if t <= 0:
                self.get_logger().info(f'Intersection behind camera (t={t:.3f}), skip')
                continue

            point_map = cam_pos_map + t * ray_map

            # デバッグログ（座標と t を表示）
            self.get_logger().info(f'Detection -> pixel({u:.1f},{v:.1f}) ray_z={ray_map[2]:.6f} t={t:.3f} point=({point_map[0]:.3f},{point_map[1]:.3f},{point_map[2]:.3f})')

            pose_msg = PoseStamped()
            pose_msg.header.stamp = self.get_clock().now().to_msg()
            pose_msg.header.frame_id = 'map'
            pose_msg.pose.position.x = float(point_map[0])
            pose_msg.pose.position.y = float(point_map[1])
            pose_msg.pose.position.z = 0.0
            pose_msg.pose.orientation.w = 1.0
            self.object_pose_pub.publish(pose_msg)

def main(args=None):
    rclpy.init(args=args)
    node = ObjectPositionEstimator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()