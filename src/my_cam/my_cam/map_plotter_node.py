import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker

class MapPlotterNode(Node):
    def __init__(self):
        super().__init__('map_plotter_node')
        self.marker_id = 0
        self.create_subscription(PoseStamped, '/detected_object/pose', self.pose_callback, 10)
        self.marker_pub = self.create_publisher(Marker, '/object_markers', 10)

    def pose_callback(self, msg):
        marker = Marker()
        # 明示的に map フレームを使う（object_position_estimator が map フレームで送る想定）
        marker.header.frame_id = '/map'
        marker.header.stamp = msg.header.stamp
        marker.ns = "detected_objects"
        marker.id = self.marker_id
        self.marker_id += 1
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose = msg.pose
        marker.scale.x = 0.2
        marker.scale.y = 0.2
        marker.scale.z = 0.2
        marker.color.a = 1.0
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        self.marker_pub.publish(marker)
        self.get_logger().info(f'Published marker {marker.id} at ({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})')

def main(args=None):
    rclpy.init(args=args)
    node = MapPlotterNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()