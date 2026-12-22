"""
arm_ik_node.py

ROS2 node wrapper around JacobianIKSolver (ik_solver.py). Subscribes to
target end-effector positions and publishes the resulting joint angles.

This node does not change the IK algorithm itself -- it just wires the
existing solve_ik_multistart() into ROS2's pub/sub model.

Topics:
  Subscribes:  ~/target_position   (geometry_msgs/Point, meters, world frame)
  Publishes:   ~/joint_commands    (sensor_msgs/JointState, radians)

Parameters:
  model_path         (string, required) -- absolute path to the MuJoCo XML
  end_effector_site  (string, default "end_effector")
  num_attempts       (int, default 30)  -- multi-start attempts per solve
"""

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from sensor_msgs.msg import JointState

from arm_planning.ik_solver import JacobianIKSolver

JOINT_NAMES = ["base_joint", "shoulder_joint", "elbow_joint"]


class ArmIKNode(Node):
    def __init__(self):
        super().__init__("arm_ik_node")

        self.declare_parameter("model_path", "")
        self.declare_parameter("end_effector_site", "end_effector")
        self.declare_parameter("num_attempts", 30)

        model_path = self.get_parameter("model_path").get_parameter_value().string_value
        if not model_path:
            self.get_logger().error(
                "Parameter 'model_path' is required. "
                "Launch with: --ros-args -p model_path:=/path/to/arm_final_controlled.xml"
            )
            raise RuntimeError("model_path parameter not set")

        end_effector_site = self.get_parameter(
            "end_effector_site").get_parameter_value().string_value
        self.num_attempts = self.get_parameter(
            "num_attempts").get_parameter_value().integer_value

        self.get_logger().info(f"Loading MuJoCo model from {model_path}")
        self.solver = JacobianIKSolver(model_path, end_effector_site)

        self.joint_pub = self.create_publisher(JointState, "joint_commands", 10)
        self.target_sub = self.create_subscription(
            Point, "target_position", self.target_callback, 10
        )

        self.get_logger().info(
            "arm_ik_node ready. Publish a geometry_msgs/Point to "
            "'target_position' to trigger an IK solve."
        )

    def target_callback(self, msg: Point):
        target_pos = np.array([msg.x, msg.y, msg.z])
        self.get_logger().info(f"Received target: {target_pos * 1000} mm")

        qpos, error = self.solver.solve_ik_multistart(
            target_pos, num_attempts=self.num_attempts, verbose=False
        )

        if qpos is None:
            self.get_logger().warn(
                f"IK did not converge for target {target_pos * 1000} mm -- "
                "target may be unreachable."
            )
            return

        self.get_logger().info(
            f"Solved: qpos(deg)={np.degrees(qpos).round(1)}, "
            f"error={error * 1000:.3f}mm"
        )

        joint_state = JointState()
        joint_state.header.stamp = self.get_clock().now().to_msg()
        joint_state.name = JOINT_NAMES
        joint_state.position = [float(q) for q in qpos]
        self.joint_pub.publish(joint_state)


def main(args=None):
    rclpy.init(args=args)
    node = ArmIKNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()