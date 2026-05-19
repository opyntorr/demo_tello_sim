#!/usr/bin/env python3
"""
PoseFuser OptiTrack-first:
  - Primario: posicion + orientacion completas desde /drone_pose (OptiTrack)
  - Fallback: si /drone_pose deja de llegar (>timeout), se publica la pose
    de /drone1/odom para no perder el control.
  - Salida: /odometry/filtered (nav_msgs/Odometry)

Correccion de flip de OptiTrack:
  Cuando el rigid body se define con 4 marcadores coplanares (todos en
  horizontal), el solver puede entregar la solucion "volteada" (rotacion de
  180 deg alrededor de un eje horizontal): el eje +Z del cuerpo pasa a apuntar
  hacia abajo. Detectamos esa condicion calculando la componente Z (mundo) del
  eje +Z del cuerpo; si es negativa, premultiplicamos la cuaterna por una
  rotacion de 180 deg alrededor del eje X del cuerpo, lo que restaura +Z hacia
  arriba conservando el yaw.

Tambien se detectan saltos angulares grandes (>flip_jump_thresh_deg) entre
muestras consecutivas: si la version "volteada" se acerca mas a la ultima
orientacion buena, se aplica la correccion.
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped, Quaternion
from nav_msgs.msg import Odometry

_SENSOR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
)


def _quat_tuple(q: Quaternion):
    return (q.x, q.y, q.z, q.w)


def _quat_normalize(qx, qy, qz, qw):
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    return (qx / n, qy / n, qz / n, qw / n)


def _quat_mul(a, b):
    """Hamilton product, both (x,y,z,w)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _world_z_of_body_z(qx, qy, qz, qw):
    """Componente Z (mundo) del eje +Z del cuerpo tras aplicar la cuaterna."""
    return 1.0 - 2.0 * (qx * qx + qy * qy)


def _angular_distance(q1, q2):
    """Angulo (rad) entre dos cuaternas, contemplando que q y -q son iguales."""
    dot = abs(q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3])
    dot = max(-1.0, min(1.0, dot))
    return 2.0 * math.acos(dot)


# Rotacion de 180 deg alrededor del eje X del cuerpo: (1,0,0,0)
_FLIP_X = (1.0, 0.0, 0.0, 0.0)


def _apply_flip_correction(q):
    """Aplica una rotacion de 180 deg alrededor del eje X del cuerpo
    (q_corr = q * R_x(180)). Esto invierte los ejes +Y y +Z del cuerpo,
    dejando +X intacto y devolviendo +Z al hemisferio superior."""
    return _quat_normalize(*_quat_mul(q, _FLIP_X))


class PoseFuserOptitrack(Node):
    def __init__(self):
        super().__init__('pose_fuser_optitrack')

        self.declare_parameter('optitrack_timeout', 0.5)
        self.declare_parameter('publish_rate_hz', 100.0)
        self.declare_parameter('flip_jump_thresh_deg', 90.0)
        self.declare_parameter('flip_zaxis_thresh', 0.0)  # body+Z mundo < este valor => flip

        self.optitrack_timeout = self.get_parameter('optitrack_timeout').get_parameter_value().double_value
        rate = self.get_parameter('publish_rate_hz').get_parameter_value().double_value
        self.jump_thresh = math.radians(
            self.get_parameter('flip_jump_thresh_deg').get_parameter_value().double_value
        )
        self.z_thresh = self.get_parameter('flip_zaxis_thresh').get_parameter_value().double_value

        self.opti_sub = self.create_subscription(PoseStamped, '/drone_pose', self._opti_cb, _SENSOR_QOS)
        self.odom_sub = self.create_subscription(Odometry, '/drone1/odom', self._odom_cb, 10)
        self.fused_pub = self.create_publisher(Odometry, '/odometry/filtered', 10)

        self.latest_opti_pose = None      # geometry_msgs/Pose con orientacion ya corregida
        self.last_opti_time = None
        self.latest_odom = None
        self.last_good_quat = None        # (x,y,z,w) tras correccion

        self.flip_count = 0
        self.warned_fallback = False
        self.warned_no_data = False

        self.timer = self.create_timer(1.0 / max(rate, 1.0), self._publish)

        self.get_logger().info(
            "PoseFuserOptitrack iniciado: OptiTrack como fuente principal (pose+orientacion). "
            "Fallback odom tras %.2fs. Correccion de flip activa (jump>%.0f deg o body+Z < %.2f)."
            % (self.optitrack_timeout, math.degrees(self.jump_thresh), self.z_thresh)
        )

    def _correct_flip(self, raw_q):
        """Devuelve la cuaterna corregida y un flag indicando si se aplico flip."""
        qx, qy, qz, qw = _quat_normalize(*raw_q)
        q = (qx, qy, qz, qw)

        body_z_world = _world_z_of_body_z(qx, qy, qz, qw)
        need_flip = body_z_world < self.z_thresh

        # Tambien chequear salto angular vs ultima muestra buena
        if not need_flip and self.last_good_quat is not None:
            d_raw = _angular_distance(q, self.last_good_quat)
            if d_raw > self.jump_thresh:
                q_alt = _apply_flip_correction(q)
                d_alt = _angular_distance(q_alt, self.last_good_quat)
                if d_alt < d_raw:
                    need_flip = True

        if need_flip:
            q = _apply_flip_correction(q)
            self.flip_count += 1
            self.get_logger().warn(
                "OptiTrack: orientacion invertida detectada — aplicada correccion 180 deg (total=%d)"
                % self.flip_count,
                throttle_duration_sec=1.0,
            )

        self.last_good_quat = q
        return q

    def _opti_cb(self, msg: PoseStamped):
        if self.latest_opti_pose is None:
            self.get_logger().info("Primer dato de OptiTrack recibido.")
        raw_q = _quat_tuple(msg.pose.orientation)
        cx, cy, cz, cw = self._correct_flip(raw_q)
        pose = msg.pose
        pose.orientation.x = cx
        pose.orientation.y = cy
        pose.orientation.z = cz
        pose.orientation.w = cw
        self.latest_opti_pose = pose
        self.last_opti_time = self.get_clock().now()

    def _odom_cb(self, msg: Odometry):
        self.latest_odom = msg

    def _opti_alive(self):
        if self.last_opti_time is None:
            return False
        dt = (self.get_clock().now() - self.last_opti_time).nanoseconds / 1e9
        return dt < self.optitrack_timeout

    def _publish(self):
        now = self.get_clock().now()
        fused = Odometry()
        fused.header.stamp = now.to_msg()
        fused.header.frame_id = "odom"
        fused.child_frame_id = "base_link"

        if self._opti_alive() and self.latest_opti_pose is not None:
            fused.pose.pose = self.latest_opti_pose
            if self.latest_odom is not None:
                fused.twist = self.latest_odom.twist
            if self.warned_fallback:
                self.get_logger().info("OptiTrack restablecido — control vuelve a pose externa.")
                self.warned_fallback = False
        elif self.latest_odom is not None:
            if not self.warned_fallback:
                self.get_logger().warn("OptiTrack en timeout — fallback a /drone1/odom.")
                self.warned_fallback = True
            fused.pose.pose = self.latest_odom.pose.pose
            fused.twist = self.latest_odom.twist
        else:
            if not self.warned_no_data:
                self.get_logger().warn("Sin datos de OptiTrack ni odom — esperando…")
                self.warned_no_data = True
            return

        self.fused_pub.publish(fused)


def main(args=None):
    rclpy.init(args=args)
    node = PoseFuserOptitrack()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
