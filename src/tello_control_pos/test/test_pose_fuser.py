"""
Contract tests for the pose fuser.

The fuser must publish a fused pose for every OptiTrack sample even if
no odometry was ever received (OptiTrack drives publishing), must take
position from OptiTrack and orientation from the last odometry message,
and must ignore rigid bodies other than the configured one.
"""
from unittest.mock import Mock

import pytest
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry

from tello_control_pos.pose_fuser import PoseFuser


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def make_node():
    """
    Create fresh fuser nodes with a mocked publisher.

    Each call returns a new ``PoseFuser`` whose ``publish()`` method is
    a ``Mock``. All nodes are destroyed on teardown.
    """
    nodes = []

    def factory():
        n = PoseFuser()
        n.fused_pub.publish = Mock()
        nodes.append(n)
        return n

    yield factory
    for n in nodes:
        n.destroy_node()


def _opti_msg(x, y, z, frame_id='drone'):
    """Build an OptiTrack ``PoseStamped`` sample."""
    msg = PoseStamped()
    msg.header.frame_id = frame_id
    msg.pose.position.x = float(x)
    msg.pose.position.y = float(y)
    msg.pose.position.z = float(z)
    msg.pose.orientation.w = 1.0
    return msg


def _odom_msg(qz, qw):
    """Build a Tello ``Odometry`` sample with the given yaw quaternion."""
    msg = Odometry()
    msg.pose.pose.orientation.z = float(qz)
    msg.pose.pose.orientation.w = float(qw)
    return msg


# ---------------------------------------------------------------------------
# Contracts
# ---------------------------------------------------------------------------

def test_publishes_without_any_odom(make_node):
    """An OptiTrack sample alone must produce a fused pose."""
    node = make_node()
    node.opti_callback(_opti_msg(1.0, 2.0, 1.5))
    assert node.fused_pub.publish.call_count == 1
    fused = node.fused_pub.publish.call_args[0][0]
    assert fused.pose.pose.position.x == pytest.approx(1.0)
    assert fused.pose.pose.position.y == pytest.approx(2.0)
    assert fused.pose.pose.position.z == pytest.approx(1.5)
    # Identity orientation until the first odom arrives.
    assert fused.pose.pose.orientation.w == pytest.approx(1.0)


def test_publishes_per_optitrack_sample_with_dead_odom(make_node):
    """The fused stream must keep flowing if odometry stops entirely."""
    node = make_node()
    node.odom_callback(_odom_msg(0.0, 1.0))
    for i in range(5):
        node.opti_callback(_opti_msg(0.1 * i, 0.0, 1.0))
    assert node.fused_pub.publish.call_count == 5


def test_orientation_comes_from_last_odom(make_node):
    """Fused orientation must be the most recent odometry quaternion."""
    node = make_node()
    node.odom_callback(_odom_msg(0.7071, 0.7071))
    node.opti_callback(_opti_msg(0.0, 0.0, 1.0))
    fused = node.fused_pub.publish.call_args[0][0]
    assert fused.pose.pose.orientation.z == pytest.approx(0.7071)
    assert fused.pose.pose.orientation.w == pytest.approx(0.7071)


def test_ignores_other_rigid_bodies(make_node):
    """Samples whose frame_id is not the drone must be dropped."""
    node = make_node()
    node.opti_callback(_opti_msg(9.0, 9.0, 9.0, frame_id='carrito'))
    assert node.fused_pub.publish.call_count == 0


def test_odom_alone_publishes_nothing(make_node):
    """Odometry without OptiTrack must not produce a fused pose."""
    node = make_node()
    node.odom_callback(_odom_msg(0.0, 1.0))
    assert node.fused_pub.publish.call_count == 0
