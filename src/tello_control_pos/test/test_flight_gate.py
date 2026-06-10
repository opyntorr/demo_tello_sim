"""
Contract tests for the flight-state gate and cmd_vel publish throttle.

With ``use_flight_state`` enabled the controller must stay silent until
the driver reports ``flying``, regardless of altitude, and must silence
itself again when the state leaves ``flying``. With ``cmd_pub_rate`` set
the wire rate to the driver is capped while the control loop keeps
running. Defaults preserve the original z-gate-only behavior.
"""
from unittest.mock import Mock

import pytest
from geometry_msgs.msg import Point
from rclpy.duration import Duration
from std_msgs.msg import String

from tello_control_pos.controller import TelloPositionController


@pytest.fixture
def make_node():
    """
    Create fresh controller nodes with a mocked publisher.

    Each call returns a new ``TelloPositionController`` whose
    ``publish()`` method is a ``Mock``. All nodes are destroyed on
    teardown.
    """
    nodes = []

    def factory(**config):
        n = TelloPositionController()
        n.cmd_vel_pub.publish = Mock()
        for key, value in config.items():
            setattr(n, key, value)
        nodes.append(n)
        return n

    yield factory
    for n in nodes:
        n.destroy_node()


def _set_pose(node, x, y, z):
    """Inject the controller's ``current_pose`` for a single test step."""
    p = Point()
    p.x, p.y, p.z = float(x), float(y), float(z)
    node.current_pose = p


def _set_target(node, x, y, z):
    """Inject the controller's target position and arm ``target_received``."""
    node.target_x = float(x)
    node.target_y = float(y)
    node.target_z = float(z)
    node.target_received = True


def _prime_dt(node, seconds_ago=0.1):
    """Force ``last_time`` into the past so the next loop sees a real dt."""
    node.last_time = node.get_clock().now() - Duration(seconds=seconds_ago)


def _state_msg(state):
    """Build a ``std_msgs/String`` flight-state message."""
    msg = String()
    msg.data = state
    return msg


# ---------------------------------------------------------------------------
# Flight-state gate
# ---------------------------------------------------------------------------

def test_gated_until_flying_even_above_takeoff_height(make_node):
    """
    Publish nothing before the driver reports 'flying'.

    Altitude alone must not open the gate: during a real takeoff the
    fused z crosses 0.8 m while the firmware is still busy, and rc
    commands in that window desync the drone.
    """
    node = make_node(use_flight_state=True)
    _set_pose(node, 0.0, 0.0, 1.5)
    _set_target(node, 1.0, 0.0, 2.0)
    _prime_dt(node)
    for state in ('unknown', 'ground', 'taking_off', 'landing'):
        node._flight_state_callback(_state_msg(state))
        node.cmd_vel_pub.publish.reset_mock()
        node.control_loop()
        node.cmd_vel_pub.publish.assert_not_called()


def test_publishes_once_flying(make_node):
    """
    Open the gate when the driver reports 'flying', regardless of altitude.

    The Tello hovers at ~0.7 m after takeoff; if the controller also
    required z > 0.8 the drone would drift without rc for many seconds.
    The driver-confirmed state is authoritative.
    """
    node = make_node(use_flight_state=True)
    _set_pose(node, 0.0, 0.0, 0.6)
    _set_target(node, 1.0, 0.0, 2.0)
    node._flight_state_callback(_state_msg('flying'))
    _prime_dt(node)
    node.control_loop()  # first active tick sets has_taken_off / last_time
    node.control_loop()
    assert node.cmd_vel_pub.publish.called


def test_silences_when_leaving_flying(make_node):
    """
    Send one neutral Twist and deactivate when the state leaves 'flying'.

    The driver flips to 'landing'/'ground' on land or emergency; the
    controller must stop commanding immediately, not on the next /land
    message.
    """
    node = make_node(use_flight_state=True)
    _set_pose(node, 0.0, 0.0, 1.5)
    _set_target(node, 1.0, 0.0, 2.0)
    node._flight_state_callback(_state_msg('flying'))
    node._flight_state_callback(_state_msg('landing'))
    twist = node.cmd_vel_pub.publish.call_args.args[0]
    assert twist.linear.x == 0.0 and twist.linear.y == 0.0 and twist.linear.z == 0.0
    node.cmd_vel_pub.publish.reset_mock()
    node.control_loop()
    node.cmd_vel_pub.publish.assert_not_called()


def test_default_params_keep_z_gate_behavior(make_node):
    """Publish with the legacy z-only gate when use_flight_state is off."""
    node = make_node()
    _set_pose(node, 0.0, 0.0, 1.5)
    _set_target(node, 1.0, 0.0, 2.0)
    _prime_dt(node)
    node.control_loop()
    node.control_loop()
    assert node.cmd_vel_pub.publish.called


def test_stale_pose_sends_neutral(make_node):
    """
    Send neutral rc instead of controlling when odometry goes stale.

    With OptiTrack down the pose freezes; commanding the PID on frozen
    data made the drone descend blindly. Neutral rc lets the Tello hold
    hover with its internal VIO until the pose feed recovers.
    """
    node = make_node()
    _set_pose(node, 0.0, 0.0, 1.5)
    _set_target(node, 1.0, 0.0, 2.0)
    node.has_taken_off = True
    now_s = node.get_clock().now().nanoseconds / 1e9
    node._last_integrated_time = now_s - 1.0
    _prime_dt(node)
    node.control_loop()
    twist = node.cmd_vel_pub.publish.call_args.args[0]
    assert twist.linear.x == 0.0 and twist.linear.y == 0.0 and twist.linear.z == 0.0


def test_ki_z_only_boosts_vertical_axis(make_node):
    """
    Apply the stronger z integral without touching x/y.

    With equal accumulated error on all axes, the commanded z velocity
    must scale with ki_z while x keeps scaling with ki.
    """
    node = make_node()
    node.ki = 0.1
    node.ki_z = 0.5
    node.kp = 0.0
    node.kd = 0.0
    node.has_taken_off = True
    _set_pose(node, 0.0, 0.0, 1.5)
    _set_target(node, 0.5, 0.0, 2.0)
    node.integral_x = 1.0
    node.integral_z = 1.0
    _prime_dt(node)
    node.control_loop()
    twist = node.cmd_vel_pub.publish.call_args.args[0]
    assert abs(twist.linear.z) > abs(twist.linear.x) * 3


def test_integral_frozen_far_from_target(make_node):
    """
    Accumulate integral only inside the integral zone.

    Winding up during a long transit makes the drone arrive carrying a
    residual push that overshoots the target. Far from the target the
    integrator must stay frozen; near it, it must accumulate.
    """
    node = make_node()
    node.has_taken_off = True
    _set_pose(node, 0.0, 0.0, 2.0)
    _set_target(node, 1.5, 0.0, 2.0)  # 1.5 m away: outside the 0.5 m zone
    for _ in range(5):
        _prime_dt(node)
        node.control_loop()
    assert node.integral_x == 0.0
    _set_target(node, 0.3, 0.0, 2.0)  # inside the zone
    for _ in range(5):
        _prime_dt(node)
        node.control_loop()
    assert node.integral_x > 0.0


def test_no_derivative_kick_on_target_change(make_node):
    """
    Keep the command continuous when the target jumps.

    Derivative-on-error slammed the output to saturation for a few
    ticks on every waypoint change. With derivative-on-measurement a
    stationary drone must get a command bounded by the P+I response to
    the new error, never the ±max_vel kick.
    """
    node = make_node()
    node.kd = 1.0  # exaggerate D so a kick would be obvious
    node.has_taken_off = True
    _set_pose(node, 0.0, 0.0, 2.0)
    _set_target(node, 0.1, 0.0, 2.0)
    for _ in range(3):
        _prime_dt(node)
        node.control_loop()
    # Target jumps 1.4 m; the drone has not moved
    _set_target(node, 1.5, 0.0, 2.0)
    _prime_dt(node)
    node.control_loop()
    twist = node.cmd_vel_pub.publish.call_args.args[0]
    expected_pi = node.kp * 1.5 + node.ki * node.integral_x
    assert abs(twist.linear.x) <= expected_pi + 0.05


# ---------------------------------------------------------------------------
# Publish throttle
# ---------------------------------------------------------------------------

def test_cmd_pub_rate_throttles_wire_rate(make_node):
    """
    Cap cmd_vel publication at cmd_pub_rate while the loop keeps running.

    Many back-to-back control_loop ticks (sub-millisecond apart) must
    produce a single publish when the period has not elapsed yet.
    """
    node = make_node(cmd_pub_rate=20.0)
    _set_pose(node, 0.0, 0.0, 1.5)
    _set_target(node, 1.0, 0.0, 2.0)
    node.has_taken_off = True
    _prime_dt(node)
    node.control_loop()
    for _ in range(10):
        _prime_dt(node)
        node.control_loop()
    assert node.cmd_vel_pub.publish.call_count == 1


def test_zero_cmd_pub_rate_publishes_every_tick(make_node):
    """Publish on every loop tick when cmd_pub_rate is 0 (sim default)."""
    node = make_node()
    _set_pose(node, 0.0, 0.0, 1.5)
    _set_target(node, 1.0, 0.0, 2.0)
    node.has_taken_off = True
    for _ in range(5):
        _prime_dt(node)
        node.control_loop()
    assert node.cmd_vel_pub.publish.call_count == 5
