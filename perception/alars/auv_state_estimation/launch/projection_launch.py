from dji_msgs.msg import Topics
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():

    robot_name_arg = DeclareLaunchArgument(
        "robot_name",
        default_value="M350"
    )

    use_sim_time_arg = DeclareLaunchArgument('use_sim_time', default_value='false')

    robot_name = LaunchConfiguration("robot_name")
    use_sim_time = LaunchConfiguration("use_sim_time")

    camera_calibration_file_arg = DeclareLaunchArgument(
        "camera_calibration_file",
        default_value="sim_no_distortion.yaml"
    )

    camera_calibration_file = LaunchConfiguration("camera_calibration_file")

    cam_calib_file = PathJoinSubstitution([
        FindPackageShare("auv_state_estimation"),
        "config",
        camera_calibration_file
    ])
    
    params_file = PathJoinSubstitution([
        FindPackageShare("auv_state_estimation"),
        "config",
        "params.yaml"
    ])

    def project_node(name, topic_in, topic_out):
        return Node(
            package="auv_state_estimation",
            executable="projection",
            namespace=robot_name,
            name=name,
            output="screen",
            parameters=[
                params_file,
                {
                    "use_sim_time": use_sim_time,
                    "camera_info": cam_calib_file,
                    "topics.input_polygon": topic_in,
                    "topics.projected_polygon": topic_out
                }
            ],
        )
    
    def kf_node(name, topic_obb, topic_estimated_pose):
        return Node(
            package="auv_state_estimation",
            executable="kf_cv_node",
            namespace=robot_name,
            name=name,
            output="screen",
            parameters=[
                params_file,
                {
                    "use_sim_time": use_sim_time,
                    "camera_info": cam_calib_file,
                    "topics.projected_polygon": topic_obb,
                    "topics.estimated_pose": topic_estimated_pose
                }
            ],
        )

    return LaunchDescription([
        robot_name_arg,
        use_sim_time_arg,
        camera_calibration_file_arg,
        project_node("projection_auv_obb", Topics.ESTIMATED_AUV_OBB_TOPIC, Topics.PROJECTED_AUV_OBB_TOPIC),
        project_node("projection_auv_head", Topics.ESTIMATED_AUV_HEAD_TOPIC, Topics.PROJECTED_AUV_HEAD_TOPIC),
        project_node("projection_buoy_obb", Topics.ESTIMATED_BUOY_OBB_TOPIC, Topics.PROJECTED_BUOY_OBB_TOPIC),
        kf_node("kf_auv", Topics.PROJECTED_AUV_OBB_TOPIC, Topics.PROJECTED_AUV_POSE_WITH_COV_TOPIC),
    ])

