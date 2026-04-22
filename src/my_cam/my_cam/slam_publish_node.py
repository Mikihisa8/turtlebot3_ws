import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

# qos_profile_sensor_data に近い設定 (BEST_EFFORT)
# もしPC側がRELIABLEを期待しているなら、ReliabilityPolicy.RELIABLE に変更も検討
qos_profile_relay_pub = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=5, # 少しバッファを持たせる
    durability=DurabilityPolicy.VOLATILE # センサーデータは通常 VOLATILE
)

# Subscriber側のQoSはPublisherに合わせるのが基本
# LiDARドライバはおそらく BEST_EFFORT なので、こちらも BEST_EFFORT
RELIABLE_profile_relay_sub = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
    durability=DurabilityPolicy.VOLATILE
)


class ScanRelay(Node):
    def __init__(self):
        super().__init__('scan_relay_node')
        self.subscription = self.create_subscription(
            LaserScan,
            '/scan', # オリジナルのトピック名
            self.listener_callback,
            qos_profile=qos_profile_relay_sub) # Subscriber側のQoS
        self.publisher = self.create_publisher(
            LaserScan,
            '/relayed_scan', # 新しいトピック名
            qos_profile=qos_profile_relay_pub) # Publisher側のQoS
        self.get_logger().info('Scan relay node started. Subscribing to /scan, Publishing to /relayed_scan')

    def listener_callback(self, msg):
        # メッセージをそのまま再配信
        self.publisher.publish(msg)
        self.get_logger().info('Relaying scan data...', throttle_duration_sec=1.0) # デバッグ用

def main(args=None):
    rclpy.init(args=args)
    scan_relay = ScanRelay()
    rclpy.spin(scan_relay)
    scan_relay.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
