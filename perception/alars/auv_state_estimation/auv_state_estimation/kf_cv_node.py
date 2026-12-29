import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, PolygonStamped, TransformStamped, PoseWithCovarianceStamped
from scipy.stats import chi2
import tf2_ros
from scipy.spatial.transform import Rotation as R

from dji_msgs.msg import Links

class KFCVNode(Node):  
    def __init__(self):
        super().__init__('kf_cv_node')
        self.get_logger().info("Starting KF CV Node")
        self.get_params()

        # publishers and subscribers
        self.sub_obb = self.create_subscription(PolygonStamped, self.topic_projected_polygon, self.z_cb, 10)
        self.sub_head = self.create_subscription(PolygonStamped, self.topic_projected_auv_head, self.head_cb, 10)
        self.pub = self.create_publisher(PoseWithCovarianceStamped, self.topic_estimated_pose, 10)
        #self.pub = self.create_publisher(PoseWithCovarianceStamped, '/estimated_auv_pose', 10)

        
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        self.last_t = None
        self.outlier_threshold = chi2.ppf(self.gating_prob, df=3)  

        self.initialized = False
        self.init_buffer = []

        self.flip = -1
        self.flip_buffer = [-1]

        self.X_state = np.zeros((5, 1))  # [x, y, yaw, vx, vy]
        self.P_cov = np.eye(5) * 10.0
        self.R_meas = np.diag([self.sigma_pos ** 2, self.sigma_pos ** 2, self.sigma_yaw_meas ** 2])


    def head_cb(self, msg: PolygonStamped):
        if not self.initialized:
            return
        head = np.array([msg.polygon.points[0].x, msg.polygon.points[0].y]).T
        head_vec = head - np.array([[self.X_state[0,0], self.X_state[1,0]]])
        yaw_head = np.arctan2(head_vec[0,1], head_vec[0,0])
        yaw_axis_est = self.X_state[2,0]

        d0 = abs(self.wrap(yaw_head - yaw_axis_est))
        d1 = abs(self.wrap(yaw_head - (yaw_axis_est + np.pi)))
        vote = -1 if d0 <= d1 else +1
    
        self.flip_buffer.append(vote)
        if len(self.flip_buffer) > 10:
            self.flip_buffer.pop(0)
    
    def z_cb(self, msg: PolygonStamped):

        self.get_logger().info(f"Received OBB measurement with {len(msg.polygon.points)} points")

        stamp = msg.header.stamp
        frame = msg.header.frame_id

        obb_xy = np.array([[p.x, p.y] for p in msg.polygon.points]) + np.array([[0.01, 0.07]])  # compensate for projection offset, TODO: make this a parameter and tune it
        center = obb_xy.mean(axis=0)

        # PCA axis yaw (mod pi)
        cov = np.cov(obb_xy.T)
        eigvals, eigvecs = np.linalg.eig(cov)
        major = eigvecs[:, np.argmax(eigvals)]
        yaw_axis = self.wrap(np.arctan2(major[1], major[0]))

        t = stamp.sec + stamp.nanosec * 1e-9

        if not self.initialized:  # collect n number of initial measurements with low spread to initialize estimation
            self.init_buffer.append(np.array([center[0], center[1], yaw_axis]))
            if len(self.init_buffer) < self.init_z_needed:
                self.get_logger().info(f"Collecting initial measurement: {len(self.init_buffer)}/{self.init_z_needed}")
                return
            Z = np.stack(self.init_buffer, axis=0)
            self.get_logger().info(f"Z shape: {Z.shape}")
            pos = Z[:, :2]
            yaws = Z[:, 2]

            pos_spread = np.linalg.norm(pos - pos.mean(axis=0), axis=1).max()

            c2 = np.mean(np.cos(2 * yaws))
            s2 = np.mean(np.sin(2 * yaws))
            mean2 = np.arctan2(s2, c2)
            yaw_mean = self.wrap(0.5 * mean2)

            yaws_diff = np.array([min(abs(self.wrap(y - yaw_mean)), abs(self.wrap((y + np.pi) - yaw_mean))) for y in yaws])
            yaw_spread = np.max(np.abs(yaws_diff))

            if pos_spread > self.init_pos_max_spread or yaw_spread > self.init_yaw_max_spread:
                self.init_buffer.pop(0)
                self.get_logger().info(f"Initial measurements too spread out (pos spread={pos_spread:.2f}, yaw spread={yaw_spread:.2f}), discarding oldest and waiting for more")
                return
            self.X_state = np.array([
                                    [pos.mean(axis=0)[0]],
                                    [pos.mean(axis=0)[1]],
                                    [yaw_mean],
                                    [0.0],
                                    [0.0],
                                    ])      
            self.initialized = True
            self.last_t = t
            return

        if self.last_t is None:
            dt = 0.0
        else:
            dt = t - self.last_t
        self.last_t = t
        z = np.array([[center[0]], [center[1]], [yaw_axis]])
        if not self.initialized:
            self.X_state[:3] = z.copy()
            self.X_state[3:] = 0
            self.initialized = True
        else:
            self.predict(dt)
            self.update(z)

        flip_decision = np.sum(self.flip_buffer)
        yaw_out = float(self.X_state[2,0]) + (np.pi if flip_decision > 0 else 0.0)
        q = R.from_euler('z', yaw_out).as_quat()

        self.get_logger().info(f"Publishing estimated pose: x={self.X_state[0,0]:.2f}, y={self.X_state[1,0]:.2f}, yaw={yaw_out:.2f} rad")
        self.publish_pose(stamp, frame, q)
        #self.broadcast_tf(stamp, frame, q)

    def wrap(self, a):
        return (a + np.pi) % (2 * np.pi) - np.pi

    def yaw_residual_mod_pi(self, meas, pred):
        d0 = self.wrap(meas - pred)
        d1 = self.wrap((meas + np.pi) - pred)
        return d0 if abs(d0) < abs(d1) else d1

    def predict(self, dt):
            F = np.array([
                [1, 0, 0, dt, 0],
                [0, 1, 0, 0, dt],
                [0, 0, 1, 0,  0],
                [0, 0, 0, 1,  0],
                [0, 0, 0, 0,  1],
            ])

            Q = np.zeros((5, 5))

            q_block = np.array([
                [dt**4/4, dt**3/2],
                [dt**3/2, dt**2]
            ]) * self.sigma_a**2

            Q[np.ix_([0, 3], [0, 3])] = q_block
            Q[np.ix_([1, 4], [1, 4])] = q_block
            Q[2, 2] = (dt * self.sigma_yaw)**2

            self.X_state = F @ self.X_state
            self.X_state[2, 0] = self.wrap(self.X_state[2, 0])
            self.P_cov = F @ self.P_cov @ F.T + Q

    def update(self, z):
        H = np.array([
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
        ])

        R = self.R_meas + np.diag([self.sigma_pos**2, self.sigma_pos**2, self.sigma_yaw_meas**2])

        diff = z - (H @ self.X_state)
        diff[2, 0] = self.yaw_residual_mod_pi(z[2, 0], self.X_state[2, 0])

        S = H @ self.P_cov @ H.T + R
        d2 = float(diff.T @ np.linalg.inv(S) @ diff)
        if d2 > self.outlier_threshold:
            self.get_logger().info(f"outlier detected with mahalanobis distance squared: {d2:.3f}")
            return

        K = self.P_cov @ H.T @ np.linalg.inv(S)
        self.X_state = self.X_state + K @ diff
        self.X_state[2, 0] = self.wrap(self.X_state[2, 0])
        self.P_cov = (np.eye(5) - K @ H) @ self.P_cov
    
    def publish_pose(self, stamp, frame, q):

        out = PoseWithCovarianceStamped()
        out.header.stamp = stamp
        out.header.frame_id = frame
        out.pose.pose.position.x = self.X_state[0, 0]
        out.pose.pose.position.y = self.X_state[1, 0]
        out.pose.pose.position.z = 0.0
        out.pose.pose.orientation.x = q[0]
        out.pose.pose.orientation.y = q[1]
        out.pose.pose.orientation.z = q[2]
        out.pose.pose.orientation.w = q[3]
        out.pose.covariance[0] = self.P_cov[0, 0]
        out.pose.covariance[7] = self.P_cov[1, 1]
        out.pose.covariance[35] = self.P_cov[2, 2]
        self.get_logger().info(f"Publishing estimated pose: x={self.X_state}")
        self.pub.publish(out)
    
    def broadcast_tf(self, stamp, frame, q):
        # broadcast tf of projected auv position and orientation
        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = frame
        tf_msg.child_frame_id = self.estimated_auv_frame
        tf_msg.transform.translation.x = self.X_state[0, 0]
        tf_msg.transform.translation.y = self.X_state[1, 0]
        tf_msg.transform.translation.z = 0.0
        tf_msg.transform.rotation.x = q[0]
        tf_msg.transform.rotation.y = q[1]
        tf_msg.transform.rotation.z = q[2]
        tf_msg.transform.rotation.w = q[3]
        self.tf_broadcaster.sendTransform(tf_msg)
    
    def get_params(self):
        self.declare_parameters(
            namespace="",
            parameters=[
                ("topics.projected_polygon", "alars_projection/auv_obb"),
                ("topics.projected_auv_head", "alars_projection/auv_head"),
                ("topics.estimated_pose", "rviz/estimated_pose"),
                ("frames.map", Links.MAP), 
                ("frames.estimated_auv", Links.ESTIMATED_AUV),   
                ("gating_prob", 0.99),
                ("motion.sigma_a", 0.5),
                ("motion.sigma_yaw", 0.1),
                ("measurement.sigma_pos", 0.2),
                ("measurement.sigma_yaw", 0.2),
                ("initialization.meas_needed", 3),
                ("initialization.pos_max_spread", 0.5),
                ("initialization.yaw_max_spread", 0.5),
                ])

        self.sigma_a : float = self.get_parameter("motion.sigma_a").get_parameter_value().double_value
        self.sigma_yaw : float = self.get_parameter("motion.sigma_yaw").get_parameter_value().double_value
        self.sigma_pos : float = self.get_parameter("measurement.sigma_pos").get_parameter_value().double_value
        self.sigma_yaw_meas : float = self.get_parameter("measurement.sigma_yaw").get_parameter_value().double_value
        self.initialized = False

        self.topic_projected_polygon : str = self.get_parameter("topics.projected_polygon").get_parameter_value().string_value
        self.topic_projected_auv_head : str = self.get_parameter("topics.projected_auv_head").get_parameter_value().string_value
        self.topic_estimated_pose : str = self.get_parameter("topics.estimated_pose").get_parameter_value().string_value

        # Frames
        map_frame : str = self.get_parameter("frames.map").get_parameter_value().string_value
        estimated_auv_frame : str = self.get_parameter("frames.estimated_auv").get_parameter_value().string_value

        namespace = self.get_namespace().strip("/")
        self.map_frame = f'{namespace}/{map_frame}' 
        self.estimated_auv_frame = f'{namespace}/{estimated_auv_frame}' 

        self.init_pos_max_spread : float = self.get_parameter("initialization.pos_max_spread").get_parameter_value().double_value
        self.init_yaw_max_spread : float = self.get_parameter("initialization.yaw_max_spread").get_parameter_value().double_value
        self.init_z_needed : int = self.get_parameter("initialization.meas_needed").get_parameter_value().integer_value

        self.gating_prob : float = self.get_parameter("gating_prob").get_parameter_value().double_value
        


def main():
    rclpy.init()
    node = KFCVNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()