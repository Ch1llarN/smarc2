from collections import deque

import cv2
import yaml

import rclpy
from rclpy.time import Time
import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo
import tf2_ros
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point
from scipy.spatial.transform import Rotation as R
from geometry_msgs.msg import PolygonStamped, Point32

from dji_msgs.msg import Links, Topics


class ProjectionNode(Node):
    def __init__(self, name = 'projection_node'):
        super().__init__(name)
        self.get_params()

        self.current_cam_pos_map : np.ndarray | None = None
        self.current_R_map_cam : np.ndarray | None = None
        
        # tf
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        # Publishers
        self.ray_pub  = self.create_publisher(Marker, self.topic_rays, 10)
        self.pub_poly  = self.create_publisher(PolygonStamped, self.topic_out_poly, 10)

        # Subscribers
        self.sub_poly = self.create_subscription(PolygonStamped, self.topic_in_poly, self.poly_cb, 10)

        self.timer = self.create_timer(0.1, self.process_q)
        self.q : deque[tuple[PolygonStamped | None, Time | None]] = deque()

    
    def poly_cb(self, msg : PolygonStamped):
        arrival = self.get_clock().now()
        self.q.append((msg, arrival))

    def process_q(self):
        while self.q:
            msg, arrival = self.q[0]
            
            if msg is None or arrival is None: 
                self.get_logger().info("Received None message or timestamp in queue, skipping.")
                self.q.popleft()
                continue

            now : Time = self.get_clock().now()

            stamp : Time = Time.from_msg(msg.header.stamp)
            if stamp.seconds_nanoseconds() == (0, 0):
                self.get_logger().info("Received message with zero timestamp, skipping.")
                self.q.popleft()
                continue


            if self.tf_buffer.can_transform(self.map_frame, self.cam_frame, stamp):
                transform = self.tf_buffer.lookup_transform(self.map_frame, self.cam_frame, stamp)
                self.current_transform = transform
                t = transform.transform.translation
                q = transform.transform.rotation
                self.current_cam_pos_map = np.array([t.x, t.y, t.z]) # Actually the optical frame
                self.current_R_map_cam = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
                R_adjustment = R.from_euler('x', np.deg2rad(-90)).as_matrix() 
                self.current_R_map_cam = self.current_R_map_cam @ R_adjustment
                self.q.popleft()
                self.measurement_callback(msg)
                continue
            else:
                self.get_logger().info(f"Cant transform from {self.cam_frame} to {self.map_frame} at msg time, waiting...")

            wait_time = (now - arrival).nanoseconds * 1e-9
            if wait_time > 0.3:
                self.get_logger().info(f"Dropping msg after waiting {wait_time:.3f}s for TF")
                self.q.popleft()
                continue

            break

    def measurement_callback(self, msg: PolygonStamped):
        self.get_logger().info(f"Processing polygon with {len(msg.polygon.points)} points")
        uv = self.norm_to_pixels(np.array([(p.x, p.y) for p in msg.polygon.points]))
        rays_map = self.back_projection(uv, self.current_R_map_cam)
        rays_map = np.asarray(rays_map)
        if rays_map.ndim == 1:
            rays_map = rays_map.reshape(3, 1)

        dz = rays_map[2, :]
        if np.any(dz > -1e-2):  # if the z component of the norm ray is positive or close to zero, it means the ray is parallel to or pointing away from the water plane
            self.get_logger().info(f"Projection doesn't intersect with water surface")
            return
        
        t_intersect = (self.z_water - self.current_cam_pos_map[2]) / dz # translation along ray to intersect with water
        intersection_points_map = self.current_cam_pos_map[:, None] + rays_map * t_intersect  # intersection points in map frame
        
        self.get_logger().info(f"Projected polygon to water surface at {intersection_points_map.T}")
        self.publish_poly(msg.header.stamp, intersection_points_map.T)
        self.publish_ray_marker(msg.header.stamp, np.mean(intersection_points_map, axis=1))


    def norm_to_pixels(self, pts_norm):

        # convert normalized coordinates [-1, 1] to pixel coordinates [0, width] and [0, height]

        u = (pts_norm[:, 0] + 1.0) * 0.5 * self.width
        v = (pts_norm[:, 1] + 1.0) * 0.5 * self.height
        #self.get_logger(f"Converted normalized points to pixels: {list(zip(u, v))}")
        return np.stack([u, v], axis=1) 

    """def back_projection(self, uv, cam_rot):

        # given pixel coordinates and camera rotation, compute the corresponding ray in the map frame
        self.get_logger().info(f"Back-projecting pixel coordinates {uv} to rays in map frame")
        pts_uv = np.asarray(uv).reshape(-1, 1, 2)
        und = cv2.undistortPoints(pts_uv, self.K, self.D)
        x = und[:, 0, 0]
        y = und[:, 0, 1]
        ray_cam = np.array([x[0], y[0], 1.0])
        ray_map = cam_rot @ ray_cam
        ray = ray_map / np.linalg.norm(ray_map)
        self.get_logger().info(f"Computed ray in map frame: {ray}")
        return ray"""

    def back_projection(self, uv: np.ndarray, R_map_cam: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, dtype=np.float64)
        if uv.ndim == 1:
            uv = uv.reshape(1, 2)
        pts = uv.reshape(-1, 1, 2)
        undist = cv2.undistortPoints(
            pts,
            self.K,
            self.D
        )
        xy = undist.reshape(-1, 2)
        rays_cam = np.column_stack([
            xy[:, 0],
            xy[:, 1],
            np.ones(xy.shape[0])
        ])
        rays_cam = rays_cam / np.linalg.norm(rays_cam, axis=1, keepdims=True)
        rays_map = R_map_cam @ rays_cam.T
        self.get_logger().info(f"Computed rays in map frame: {rays_map}")
        return rays_map

    def publish_ray_marker(self, stamp, intersection_point):
        # publish projected line (ray) for rviz
        marker = Marker()
        marker.header.frame_id = self.cam_frame
        marker.header.stamp = stamp
        marker.ns = self.marker_ns
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.02  
        marker.color.a = 1.0
        marker.color.r = 1.0  
        p0 = Point(x=0.0, y=0.0, z=0.0)
        p1 = Point(x=intersection_point[0], y=intersection_point[1], z=intersection_point[2])
        marker.points.append(p0)
        marker.points.append(p1)
        self.ray_pub.publish(marker)
    
    def publish_poly(self, stamp, points): 
        # Publish head pose and obb corners (may be used for filter)
        obb_marker = PolygonStamped()
        obb_marker.header.frame_id = self.map_frame
        obb_marker.header.stamp = stamp
        for px, py, pz in points:
            point32 = Point32()
            point32.x = px
            point32.y = py
            point32.z = pz
            obb_marker.polygon.points.append(point32)
        self.get_logger().info(f"Publishing projected polygon with {len(points)} points to {self.topic_out_poly}")
        self.pub_poly.publish(obb_marker)
    
    def get_params(self):
        self.declare_parameters(
            namespace="",
            parameters=[
                ("z_water", 0.0),
                ("topics.camera_info", Topics.GIMBAL_CAMERA_INFO_TOPIC),
                ("topics.input_polygon", Topics.ESTIMATED_AUV_OBB_TOPIC),
                ("topics.projected_polygon", Topics.PROJECTED_AUV_OBB_TOPIC),
                ("topics.camera_rays", "rviz/projection_rays"),
                ("frames.map", Links.MAP),                      
                ("frames.camera", Links.GIMBAL_OPTICAL_FRAME), 
                ("camera_info", ""),
                ])

        self.marker_ns = self.get_name() # ns for rviz ray markers

        self.z_water : float = self.get_parameter("z_water").get_parameter_value().double_value

        self.topic_rays : str = self.get_parameter("topics.camera_rays").get_parameter_value().string_value
        self.topic_in_poly : str = self.get_parameter("topics.input_polygon").get_parameter_value().string_value
        self.topic_out_poly : str = self.get_parameter("topics.projected_polygon").get_parameter_value().string_value

        map_frame : str = self.get_parameter("frames.map").get_parameter_value().string_value
        cam_frame : str = self.get_parameter("frames.camera").get_parameter_value().string_value

        namespace = self.get_namespace().strip("/")
        self.map_frame = f'{namespace}/{map_frame}' 
        self.cam_frame = f'{namespace}/{cam_frame}' 

        cam_info_path : str = self.get_parameter("camera_info").get_parameter_value().string_value
        if cam_info_path:
            with open(cam_info_path, "r") as f:
                calib = yaml.safe_load(f.read())
            self.width = calib["image_width"]
            self.height = calib["image_height"]
            self.K = np.array(calib["camera_matrix"]["data"]).reshape(3, 3)
            self.D = np.array(calib["distortion_coefficients"]["data"])
            self.get_logger().info(f"Loaded CameraInfo from yaml: {self.width}x{self.height}")
        else:
            raise RuntimeError("camera_info parameter must be set")


def main():
    rclpy.init()
    node = ProjectionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
