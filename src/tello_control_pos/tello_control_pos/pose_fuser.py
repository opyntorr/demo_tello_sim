#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped, Quaternion, TwistWithCovariance
from nav_msgs.msg import Odometry

_SENSOR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
)

class PoseFuser(Node):
    """
    Fuse OptiTrack position with Tello odometry orientation.

    Publishing is driven by OptiTrack messages so the fused pose keeps
    flowing even if the drone's /odom stream dies. Odometry only
    contributes orientation and twist (identity/zero until the first
    odom message arrives).
    """

    def __init__(self):
        """Create subscribers, publisher and the sensor watchdog."""
        super().__init__('pose_fuser')

        self.declare_parameter('rigid_body_frame', 'drone')
        self.rigid_body_frame = (
            self.get_parameter('rigid_body_frame').get_parameter_value().string_value
        )

        # Suscriptores
        self.opti_sub = self.create_subscription(
            PoseStamped,
            '/drone_pose',
            self.opti_callback,
            _SENSOR_QOS,
        )

        self.odom_sub = self.create_subscription(
            Odometry,
            '/drone1/odom',
            self.odom_callback,
            10
        )

        # Publicador
        self.fused_pub = self.create_publisher(
            Odometry,
            '/odometry/filtered',
            10
        )

        # Estado interno: última orientación/twist de la odometría del Tello
        self.latest_odom_orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        self.latest_odom_twist = TwistWithCovariance()
        self.latest_odom_tof_z = None
        self.first_opti_received = False

        self._last_odom_time = 0.0
        self._last_opti_time = 0.0
        self.watchdog_timer = self.create_timer(1.0, self._watchdog)

        self.get_logger().info(
            "PoseFuser iniciado: posición de OptiTrack + orientación de odometría "
            f"(rigid_body_frame='{self.rigid_body_frame}', publica al ritmo de OptiTrack)"
        )

    def _watchdog(self):
        """Warn when a sensor has not published for too long."""
        now = self.get_clock().now().nanoseconds / 1e9
        if self._last_odom_time > 0.0 and now - self._last_odom_time > 0.5:
            self.get_logger().warn(
                f"[fuser] ADVERTENCIA: sin datos de /drone1/odom en {now - self._last_odom_time:.2f} s "
                "(solo afecta orientación; la posición sigue saliendo de OptiTrack)"
            )
        if self._last_opti_time > 0.0 and now - self._last_opti_time > 1.0:
            self.get_logger().error(
                f"[fuser] OPTITRACK CAÍDO: sin datos en {now - self._last_opti_time:.2f} s — "
                "/odometry/filtered detenido, el dron está SIN posición"
            )

    def opti_callback(self, msg):
        """
        Publish the fused pose for every OptiTrack sample.

        Messages from other rigid bodies (``frame_id`` distinct from the
        ``rigid_body_frame`` parameter) are ignored.
        """
        if msg.header.frame_id != self.rigid_body_frame:
            return
        if not self.first_opti_received:
            self.first_opti_received = True
            self.get_logger().info("¡Primer dato de OptiTrack recibido!")
        now = self.get_clock().now().nanoseconds / 1e9
        self._last_opti_time = now

        # Sanity check: la z de OptiTrack debe parecerse a la altura TOF del Tello.
        # Si difieren mucho, la z de OptiTrack probablemente no es altura (eje mal mapeado).
        if (
            self.latest_odom_tof_z is not None
            and now - self._last_odom_time < 1.0
            and abs(msg.pose.position.z - self.latest_odom_tof_z) > 0.5
        ):
            self.get_logger().warn(
                f"[fuser] z de OptiTrack ({msg.pose.position.z:.2f} m) difiere de la "
                f"altura TOF del Tello ({self.latest_odom_tof_z:.2f} m) — "
                "¿eje z de OptiTrack mal mapeado?",
                throttle_duration_sec=2.0,
            )

        fused_msg = Odometry()
        fused_msg.header.stamp = self.get_clock().now().to_msg()
        fused_msg.header.frame_id = "odom"
        fused_msg.child_frame_id = "base_link"
        fused_msg.pose.pose.position.x = msg.pose.position.x
        fused_msg.pose.pose.position.y = msg.pose.position.y
        fused_msg.pose.pose.position.z = msg.pose.position.z
        fused_msg.pose.pose.orientation = self.latest_odom_orientation
        fused_msg.twist = self.latest_odom_twist
        self.fused_pub.publish(fused_msg)

    def odom_callback(self, msg):
        """Cache orientation and twist from the Tello odometry."""
        self._last_odom_time = self.get_clock().now().nanoseconds / 1e9
        self.latest_odom_orientation = msg.pose.pose.orientation
        self.latest_odom_twist = msg.twist
        self.latest_odom_tof_z = msg.pose.pose.position.z
        self.get_logger().info("Dato de odometría del Tello recibido", throttle_duration_sec=2.0)

def main(args=None):
    rclpy.init(args=args)
    node = PoseFuser()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass

if __name__ == '__main__':
    main()
