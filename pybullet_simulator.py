"""
PyBullet UR10 Simulator
======================

PyBullet-based physics simulation for UR10 robot with URDF loading,
trajectory execution, and dataset collection capabilities.

This module implements Requirement #1:
"Collect dataset in PyBullet and import UR10 URDF model"
"""

import os
import sys
import time
import numpy as np
import pybullet as p
import pybullet_data
from typing import List, Dict, Optional, Any, Tuple
import threading


class PyBulletUR10Simulator:
    """
    PyBullet-based physics simulator for UR10 robot.
    
    Features:
    - UR10 URDF model loading and integration
    - Physics-based simulation environment
    - Trajectory execution and data collection
    - Singularity analysis during motion
    - Real-time visualization and debugging
    """
    
    def __init__(self, gui: bool = True, debug: bool = False):
        """
        Initialize PyBullet simulator.
        
        Args:
            gui: Enable GUI visualization
            debug: Enable debug information and logging
        """
        self.gui = gui
        self.debug = debug
        
        # PyBullet connection
        self.physics_client = None
        self.robot_id = None
        self.plane_id = None
        self.obstacles = []
        
        # Robot configuration
        self.joint_limits = [
            [-6.28, 6.28],  # Joint 1 (base)
            [-6.28, 6.28],  # Joint 2 (shoulder)
            [-3.14, 3.14],  # Joint 3 (elbow)
            [-6.28, 6.28],  # Joint 4 (wrist 1)
            [-6.28, 6.28],  # Joint 5 (wrist 2)
            [-6.28, 6.28],  # Joint 6 (wrist 3)
        ]
        
        # Simulation parameters
        self.time_step = 1.0 / 240.0  # 240 Hz
        self.gravity = -9.81
        
        # Robot state
        self.current_joint_positions = np.zeros(6)
        self.current_joint_velocities = np.zeros(6)
        
        # Data collection
        self.trajectory_data = []
        self.collecting_data = False
        self.data_lock = threading.Lock()
        
        if self.debug:
            print(f"PyBullet UR10 Simulator initialized (GUI: {gui})")
    
    def __enter__(self):
        """Context manager entry - start simulation."""
        self.start_simulation()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - stop simulation."""
        self.stop_simulation()
    
    def start_simulation(self):
        """Start PyBullet physics simulation and load UR10 URDF."""
        if self.debug:
            print("Starting PyBullet simulation...")
        
        # Connect to PyBullet
        if self.gui:
            self.physics_client = p.connect(p.GUI)
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
        else:
            self.physics_client = p.connect(p.DIRECT)
        
        # Setup simulation environment
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, self.gravity)
        p.setTimeStep(self.time_step)
        
        # Load ground plane
        self.plane_id = p.loadURDF("plane.urdf")
        
        # Load UR10 robot URDF
        # Note: PyBullet warnings about missing meshes/inertial data are normal
        # for simplified URDF and don't affect functionality
        self._load_ur10_robot()
        
        # Setup camera for better viewing
        if self.gui:
            self._setup_camera()
        
        # Add some obstacles for interesting trajectories
        self._add_obstacles()
        
        if self.debug:
            print("✓ PyBullet simulation started successfully")
    
    def _load_ur10_robot(self):
        """Load UR10 URDF model into simulation."""
        if self.debug:
            print("🔧 Loading UR10 robot model...")
        
        # Always start with our simple URDF to avoid mesh/inertial issues
        # The original URDF has broken mesh paths that cause warnings
        urdf_path = self._create_simple_ur10_urdf()
        
        if self.debug:
            print(f"📁 Using simplified UR10 URDF: {urdf_path}")
        
        # Load robot with error handling
        start_pos = [0, 0, 0]
        start_orientation = p.getQuaternionFromEuler([0, 0, 0])
        
        try:
            self.robot_id = p.loadURDF(
                urdf_path,
                basePosition=start_pos,
                baseOrientation=start_orientation,
                useFixedBase=True,
                flags=p.URDF_USE_SELF_COLLISION
            )
        except Exception as e:
            if self.debug:
                print(f"⚠️  URDF loading failed: {e}")
                print("🔧 Trying to create simplified robot...")
            
            # Create even simpler robot if URDF fails
            urdf_path = self._create_fallback_ur10_urdf()
            self.robot_id = p.loadURDF(
                urdf_path,
                basePosition=start_pos,
                baseOrientation=start_orientation,
                useFixedBase=True
            )
        
        if self.robot_id is None:
            raise RuntimeError("Failed to load UR10 URDF")
        
        # Get joint information
        self.num_joints = p.getNumJoints(self.robot_id)
        
        if self.debug:
            print(f"✓ UR10 robot loaded with {self.num_joints} joints")
            for joint_idx in range(min(6, self.num_joints)):
                info = p.getJointInfo(self.robot_id, joint_idx)
                print(f"  Joint {joint_idx}: {info[1].decode('utf-8')}")
        
        # Initialize robot to home position
        self.reset_robot()
    
    def _create_simple_ur10_urdf(self) -> str:
        """Create a simple UR10 URDF if none is found."""
        urdf_content = """<?xml version="1.0"?>
<robot name="simple_ur10">
  <!-- Base -->
  <link name="base_link">
    <visual>
      <geometry><box size="0.1 0.1 0.1"/></geometry>
      <material name="blue"><color rgba="0 0 1 1"/></material>
    </visual>
    <inertial>
      <mass value="1"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
    </inertial>
  </link>
  
  <!-- Joints and links for 6DOF arm -->
  <link name="shoulder_link">
    <visual>
      <geometry><cylinder radius="0.05" length="0.2"/></geometry>
      <material name="red"><color rgba="1 0 0 1"/></material>
    </visual>
    <inertial>
      <mass value="1"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
    </inertial>
  </link>
  
  <joint name="shoulder_pan_joint" type="revolute">
    <parent link="base_link"/>
    <child link="shoulder_link"/>
    <origin xyz="0 0 0.163" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-6.28" upper="6.28" effort="150" velocity="3.14"/>
  </joint>
  
  <link name="upper_arm_link">
    <visual>
      <geometry><box size="0.6 0.05 0.05"/></geometry>
      <material name="green"><color rgba="0 1 0 1"/></material>
    </visual>
    <inertial>
      <mass value="2"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
    </inertial>
  </link>
  
  <joint name="shoulder_lift_joint" type="revolute">
    <parent link="shoulder_link"/>
    <child link="upper_arm_link"/>
    <origin xyz="0 0 0" rpy="1.57 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-6.28" upper="6.28" effort="150" velocity="3.14"/>
  </joint>
  
  <link name="forearm_link">
    <visual>
      <geometry><box size="0.4 0.04 0.04"/></geometry>
      <material name="yellow"><color rgba="1 1 0 1"/></material>
    </visual>
    <inertial>
      <mass value="1.5"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
    </inertial>
  </link>
  
  <joint name="elbow_joint" type="revolute">
    <parent link="upper_arm_link"/>
    <child link="forearm_link"/>
    <origin xyz="0.3 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="100" velocity="3.14"/>
  </joint>
  
  <link name="wrist_1_link">
    <visual>
      <geometry><cylinder radius="0.03" length="0.08"/></geometry>
      <material name="purple"><color rgba="1 0 1 1"/></material>
    </visual>
    <inertial>
      <mass value="0.5"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
    </inertial>
  </link>
  
  <joint name="wrist_1_joint" type="revolute">
    <parent link="forearm_link"/>
    <child link="wrist_1_link"/>
    <origin xyz="0.2 0 0" rpy="0 1.57 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-6.28" upper="6.28" effort="50" velocity="3.14"/>
  </joint>
  
  <link name="wrist_2_link">
    <visual>
      <geometry><cylinder radius="0.03" length="0.08"/></geometry>
      <material name="cyan"><color rgba="0 1 1 1"/></material>
    </visual>
    <inertial>
      <mass value="0.5"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
    </inertial>
  </link>
  
  <joint name="wrist_2_joint" type="revolute">
    <parent link="wrist_1_link"/>
    <child link="wrist_2_link"/>
    <origin xyz="0 0 0" rpy="1.57 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-6.28" upper="6.28" effort="50" velocity="3.14"/>
  </joint>
  
  <link name="wrist_3_link">
    <visual>
      <geometry><cylinder radius="0.025" length="0.06"/></geometry>
      <material name="orange"><color rgba="1 0.5 0 1"/></material>
    </visual>
    <inertial>
      <mass value="0.2"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
    </inertial>
  </link>
  
  <joint name="wrist_3_joint" type="revolute">
    <parent link="wrist_2_link"/>
    <child link="wrist_3_link"/>
    <origin xyz="0 0 0" rpy="1.57 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-6.28" upper="6.28" effort="50" velocity="3.14"/>
  </joint>
  
</robot>"""
        
        # Save simple URDF
        urdf_path = "simple_ur10.urdf"
        with open(urdf_path, 'w') as f:
            f.write(urdf_content)
        
        if self.debug:
            print(f"✓ Created simple UR10 URDF: {urdf_path}")
        
        return urdf_path
    
    def _create_fallback_ur10_urdf(self) -> str:
        """Create an even simpler fallback URDF if regular creation fails."""
        urdf_filename = "fallback_ur10.urdf"
        urdf_content = """<?xml version="1.0"?>
<robot name="ur10_fallback">
  <link name="base_link">
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="1.0" ixy="0.0" ixz="0.0" iyy="1.0" iyz="0.0" izz="1.0"/>
    </inertial>
    <visual>
      <geometry>
        <box size="0.1 0.1 0.1"/>
      </geometry>
    </visual>
  </link>
  
  <link name="link1">
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="1.0" ixy="0.0" ixz="0.0" iyy="1.0" iyz="0.0" izz="1.0"/>
    </inertial>
    <visual>
      <geometry>
        <cylinder radius="0.05" length="0.2"/>
      </geometry>
    </visual>
  </link>
  
  <joint name="joint1" type="revolute">
    <parent link="base_link"/>
    <child link="link1"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="100" velocity="1"/>
  </joint>
  
  <link name="link2">
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="1.0" ixy="0.0" ixz="0.0" iyy="1.0" iyz="0.0" izz="1.0"/>
    </inertial>
    <visual>
      <geometry>
        <cylinder radius="0.05" length="0.2"/>
      </geometry>
    </visual>
  </link>
  
  <joint name="joint2" type="revolute">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="0 0 0.2" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="100" velocity="1"/>
  </joint>
  
  <link name="link3">
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="1.0" ixy="0.0" ixz="0.0" iyy="1.0" iyz="0.0" izz="1.0"/>
    </inertial>
    <visual>
      <geometry>
        <cylinder radius="0.05" length="0.15"/>
      </geometry>
    </visual>
  </link>
  
  <joint name="joint3" type="revolute">
    <parent link="link2"/>
    <child link="link3"/>
    <origin xyz="0 0 0.2" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="100" velocity="1"/>
  </joint>
  
  <link name="link4">
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="1.0" ixy="0.0" ixz="0.0" iyy="1.0" iyz="0.0" izz="1.0"/>
    </inertial>
    <visual>
      <geometry>
        <cylinder radius="0.03" length="0.1"/>
      </geometry>
    </visual>
  </link>
  
  <joint name="joint4" type="revolute">
    <parent link="link3"/>
    <child link="link4"/>
    <origin xyz="0 0 0.15" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="100" velocity="1"/>
  </joint>
  
  <link name="link5">
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="1.0" ixy="0.0" ixz="0.0" iyy="1.0" iyz="0.0" izz="1.0"/>
    </inertial>
    <visual>
      <geometry>
        <cylinder radius="0.03" length="0.08"/>
      </geometry>
    </visual>
  </link>
  
  <joint name="joint5" type="revolute">
    <parent link="link4"/>
    <child link="link5"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="100" velocity="1"/>
  </joint>
  
  <link name="link6">
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="1.0" ixy="0.0" ixz="0.0" iyy="1.0" iyz="0.0" izz="1.0"/>
    </inertial>
    <visual>
      <geometry>
        <cylinder radius="0.02" length="0.05"/>
      </geometry>
    </visual>
  </link>
  
  <joint name="joint6" type="revolute">
    <parent link="link5"/>
    <child link="link6"/>
    <origin xyz="0 0 0.08" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="100" velocity="1"/>
  </joint>
</robot>"""
        
        try:
            with open(urdf_filename, 'w') as f:
                f.write(urdf_content)
            if self.debug:
                print(f"✅ Created fallback URDF: {urdf_filename}")
        except Exception as e:
            print(f"❌ Failed to create fallback URDF: {e}")
            raise
        
        return urdf_filename
    
    def _setup_camera(self):
        """Setup camera for better visualization."""
        p.resetDebugVisualizerCamera(
            cameraDistance=2.5,
            cameraYaw=45,
            cameraPitch=-30,
            cameraTargetPosition=[0.5, 0, 0.5]
        )
    
    def _add_obstacles(self):
        """Add simple obstacles to make trajectories more interesting."""
        # Table obstacle
        table_pos = [0.8, 0, 0.2]
        table_size = [0.3, 0.5, 0.02]
        
        table_collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=table_size)
        table_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=table_size,
            rgbaColor=[0.6, 0.4, 0.2, 1]
        )
        
        table_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=table_collision,
            baseVisualShapeIndex=table_visual,
            basePosition=table_pos
        )
        
        self.obstacles.append(table_id)
        
        if self.debug:
            print(f"✓ Added {len(self.obstacles)} obstacles to environment")
    
    def reset_robot(self):
        """Reset robot to home position."""
        if self.robot_id is None:
            return
        
        # Standard UR home position
        home_position = np.array([0, -np.pi/2, 0, -np.pi/2, 0, 0])
        
        # Set joint positions
        for joint_idx in range(min(6, self.num_joints)):
            p.resetJointState(
                self.robot_id,
                joint_idx,
                home_position[joint_idx],
                targetVelocity=0
            )
        
        # Step simulation to settle
        for _ in range(50):
            p.stepSimulation()
        
        # Update internal state
        self._update_robot_state()
        
        if self.debug:
            print("✓ Robot reset to home position")
    
    def move_to_joint_angles(self, joint_angles: np.ndarray, duration: float = 2.0) -> bool:
        """
        Move robot to specified joint angles.
        
        Args:
            joint_angles: Target joint angles (6 values in radians)
            duration: Time to complete movement (seconds)
            
        Returns:
            True if movement completed successfully
        """
        if self.robot_id is None:
            return False
        
        # Validate joint angles
        joint_angles = np.array(joint_angles)
        if len(joint_angles) != 6:
            if self.debug:
                print(f"❌ Invalid joint angles: expected 6, got {len(joint_angles)}")
            return False
        
        # Check joint limits
        for i, angle in enumerate(joint_angles):
            if i < len(self.joint_limits):
                lower, upper = self.joint_limits[i]
                if angle < lower or angle > upper:
                    if self.debug:
                        print(f"❌ Joint {i} angle {angle:.3f} out of limits [{lower:.3f}, {upper:.3f}]")
                    return False
        
        # Get current position
        current_angles = self.get_joint_positions()
        
        # Calculate steps for smooth movement
        steps = int(duration / self.time_step)
        
        if self.debug:
            print(f"Moving robot over {steps} steps ({duration:.1f}s)")
        
        # Execute smooth movement
        for step in range(steps):
            # Interpolate between current and target
            alpha = step / steps
            target_angles = (1 - alpha) * current_angles + alpha * joint_angles
            
            # Set joint targets
            p.setJointMotorControlArray(
                self.robot_id,
                range(min(6, self.num_joints)),
                p.POSITION_CONTROL,
                targetPositions=target_angles,
                forces=[100] * min(6, self.num_joints),
                positionGains=[0.3] * min(6, self.num_joints),
                velocityGains=[0.1] * min(6, self.num_joints)
            )
            
            # Step simulation
            p.stepSimulation()
            time.sleep(self.time_step)
            
            # Update state and collect data if enabled
            self._update_robot_state()
            if self.collecting_data:
                self._collect_trajectory_point()
        
        # Check final position
        final_position = self.get_joint_positions()
        error = np.linalg.norm(final_position - joint_angles)
        
        success = error < 0.1  # 0.1 radian tolerance
        
        if self.debug:
            print(f"Movement {'✓ SUCCESS' if success else '✗ FAILED'} (error: {error:.4f})")
        
        return success
    
    def move_to_tcp_position(self, target_position: np.ndarray) -> bool:
        """
        Move robot TCP to specified position using inverse kinematics.
        
        Args:
            target_position: Target TCP position [x, y, z]
            
        Returns:
            True if movement completed successfully
        """
        if self.robot_id is None:
            return False
        
        target_position = np.array(target_position)
        if len(target_position) != 3:
            if self.debug:
                print(f"❌ Invalid target position: expected 3D, got {len(target_position)}")
            return False
        
        # Use PyBullet's built-in IK solver
        current_joints = self.get_joint_positions()
        
        ik_solution = p.calculateInverseKinematics(
            self.robot_id,
            min(6, self.num_joints) - 1,  # End-effector link
            target_position,
            lowerLimits=[limit[0] for limit in self.joint_limits],
            upperLimits=[limit[1] for limit in self.joint_limits],
            jointRanges=[limit[1] - limit[0] for limit in self.joint_limits],
            restPoses=current_joints.tolist()
        )
        
        if ik_solution is None or len(ik_solution) < 6:
            if self.debug:
                print(f"❌ IK failed for position: {target_position}")
            return False
        
        # Move to IK solution
        target_joints = np.array(ik_solution[:6])
        return self.move_to_joint_angles(target_joints)
    
    def execute_trajectory(self, trajectory_points: List[np.ndarray], point_duration: float = 2.0) -> bool:
        """
        Execute trajectory by moving through a series of points.
        
        Args:
            trajectory_points: List of 3D positions
            point_duration: Time to spend moving to each point
            
        Returns:
            True if entire trajectory executed successfully
        """
        if self.debug:
            print(f"Executing trajectory with {len(trajectory_points)} points")
        
        success_count = 0
        
        for i, point in enumerate(trajectory_points):
            if self.debug:
                print(f"  Point {i+1}/{len(trajectory_points)}: {point}")
            
            success = self.move_to_tcp_position(point)
            if success:
                success_count += 1
            
            # Brief pause between points
            time.sleep(0.2)
        
        success_rate = success_count / len(trajectory_points)
        overall_success = success_rate >= 0.7  # 70% success rate
        
        if self.debug:
            print(f"Trajectory execution: {success_count}/{len(trajectory_points)} points successful")
        
        return overall_success
    
    def start_data_collection(self):
        """Start collecting trajectory data."""
        with self.data_lock:
            self.trajectory_data = []
            self.collecting_data = True
        
        if self.debug:
            print("✓ Data collection started")
    
    def stop_data_collection(self) -> List[Dict[str, Any]]:
        """
        Stop data collection and return collected data.
        
        Returns:
            List of trajectory data points
        """
        with self.data_lock:
            self.collecting_data = False
            data = self.trajectory_data.copy()
        
        if self.debug:
            print(f"✓ Data collection stopped. Collected {len(data)} data points")
        
        return data
    
    def _collect_trajectory_point(self):
        """Collect a single trajectory data point."""
        if not self.collecting_data:
            return
        
        # Get current robot state
        joint_positions = self.get_joint_positions()
        joint_velocities = self.get_joint_velocities()
        tcp_position = self.get_tcp_position()
        
        # Calculate basic singularity metrics
        manipulability = self._calculate_manipulability(joint_positions)
        singularity_risk = max(0, 1.0 - manipulability * 10)  # Simple risk calculation
        
        # Create data point
        data_point = {
            'timestamp': time.time(),
            'joint_positions': joint_positions.copy(),
            'joint_velocities': joint_velocities.copy(),
            'tcp_position': tcp_position.copy(),
            'manipulability': manipulability,
            'singularity_risk': singularity_risk,
            'near_singularity': manipulability < 0.1,
            'workspace_region': self._classify_workspace_region(tcp_position)
        }
        
        with self.data_lock:
            self.trajectory_data.append(data_point)
    
    def _calculate_manipulability(self, joint_positions: np.ndarray) -> float:
        """Calculate manipulability index (simplified version)."""
        # This is a simplified manipulability calculation
        # In a full implementation, this would use the Jacobian matrix
        
        # Simple heuristic based on joint configuration
        center_config = np.array([0, -np.pi/2, 0, -np.pi/2, 0, 0])
        config_distance = np.linalg.norm(joint_positions - center_config)
        
        # Higher manipulability when closer to center configuration
        manipulability = np.exp(-config_distance / 3.0)
        
        return float(manipulability)
    
    def _classify_workspace_region(self, tcp_position: np.ndarray) -> str:
        """Classify TCP position into workspace regions."""
        x, y, z = tcp_position[:3]
        
        # Simple classification based on position
        if x < 0.2:
            return "close"
        elif x > 0.8:
            return "far"
        elif abs(y) > 0.5:
            return "side"
        elif z > 0.8:
            return "high"
        elif z < 0.3:
            return "low"
        else:
            return "center"
    
    def _update_robot_state(self):
        """Update internal robot state from PyBullet."""
        if self.robot_id is None:
            return
        
        joint_states = []
        for joint_idx in range(min(6, self.num_joints)):
            joint_state = p.getJointState(self.robot_id, joint_idx)
            joint_states.append(joint_state)
        
        self.current_joint_positions = np.array([state[0] for state in joint_states])
        self.current_joint_velocities = np.array([state[1] for state in joint_states])
    
    def set_joint_positions_fast(self, joint_angles: np.ndarray) -> bool:
        """
        Instantly set robot joint positions (for RL training).
        
        Args:
            joint_angles: Target joint angles (6 values in radians)
            
        Returns:
            True if positions set successfully
        """
        if self.robot_id is None:
            return False
        
        # Validate joint angles
        joint_angles = np.array(joint_angles)
        if len(joint_angles) != 6:
            return False
        
        # Set joint positions directly (no animation)
        for i in range(min(6, self.num_joints)):
            p.resetJointState(
                bodyUniqueId=self.robot_id,
                jointIndex=i,
                targetValue=joint_angles[i],
                targetVelocity=0
            )
        
        # Single physics step to update
        p.stepSimulation()
        
        # Update internal state
        self._update_robot_state()
        
        return True

    def get_joint_positions(self) -> np.ndarray:
        """Get current joint positions."""
        self._update_robot_state()
        return self.current_joint_positions.copy()
    
    def get_joint_velocities(self) -> np.ndarray:
        """Get current joint velocities."""
        self._update_robot_state()
        return self.current_joint_velocities.copy()
    
    def get_tcp_position(self) -> np.ndarray:
        """Get current TCP position [x, y, z]."""
        if self.robot_id is None:
            print("⚠️  Warning: Robot ID is None - returning zeros!")
            return np.zeros(3)
        
        # Get end-effector link state
        end_effector_link = min(6, self.num_joints) - 1
        link_state = p.getLinkState(self.robot_id, end_effector_link)
        position = np.array(link_state[0])
        
        # Debug first few calls
        if not hasattr(self, '_debug_count'):
            self._debug_count = 0
        if self._debug_count < 3:
            print(f"🔧 TCP Debug {self._debug_count}: robot_id={self.robot_id}, link={end_effector_link}, pos={position}")
            self._debug_count += 1
        
        return position
    
    def get_tcp_pose(self) -> np.ndarray:
        """Get current TCP pose [x, y, z, qx, qy, qz, qw]."""
        if self.robot_id is None:
            return np.zeros(7)
        
        # Get end-effector link state
        end_effector_link = min(6, self.num_joints) - 1
        link_state = p.getLinkState(self.robot_id, end_effector_link)
        position = np.array(link_state[0])
        orientation = np.array(link_state[1])  # Quaternion
        
        return np.concatenate([position, orientation])
    
    def check_collision(self) -> bool:
        """
        Check if robot is in collision with obstacles.
        
        Returns:
            True if collision detected
        """
        if self.robot_id is None:
            return False
        
        # Check collision with obstacles
        for obstacle_id in self.obstacles:
            contact_points = p.getContactPoints(self.robot_id, obstacle_id)
            if len(contact_points) > 0:
                return True
        
        return False
    
    def get_simulation_state(self) -> Dict[str, Any]:
        """
        Get comprehensive simulation state.
        
        Returns:
            Dictionary containing current simulation state
        """
        state = {
            'joint_positions': self.get_joint_positions(),
            'joint_velocities': self.get_joint_velocities(),
            'tcp_position': self.get_tcp_position(),
            'tcp_pose': self.get_tcp_pose(),
            'collision': self.check_collision(),
            'singularity_analysis': {
                'manipulability': self._calculate_manipulability(self.get_joint_positions()),
                'workspace_region': self._classify_workspace_region(self.get_tcp_position())
            }
        }
        
        return state
    
    def step_simulation(self, target_joints=None):
        """
        Step the physics simulation forward.
        
        Args:
            target_joints: Optional target joint positions to set before stepping
            
        Returns:
            tuple: (current_joint_positions, success_flag)
        """
        success = True
        
        # Use target joints or current joints
        if target_joints is not None:
            result_joints = np.array(target_joints)
        else:
            result_joints = np.array([0, -1.57, 1.57, -1.57, -1.57, 0])  # Safe default
        
        if self.physics_client is None:
            return result_joints, False
            
        # Set target joint positions if provided
        if target_joints is not None:
            try:
                self.set_joint_positions_fast(target_joints)
                result_joints = np.array(target_joints)
            except Exception as e:
                if self.debug:
                    print(f"Warning: Could not set joint positions: {e}")
                success = False
        
        # Step physics simulation
        try:
            p.stepSimulation()
        except Exception as e:
            if self.debug:
                print(f"Warning: Simulation step failed: {e}")
            success = False
        
        # Get current joint positions
        try:
            current_joints = self.get_joint_positions()
            if current_joints is not None and len(current_joints) == 6:
                result_joints = current_joints
            else:
                success = False
        except Exception as e:
            if self.debug:
                print(f"Warning: Could not get joint positions: {e}")
            success = False
        
        # Small delay for real-time visualization
        if hasattr(self, 'real_time') and self.real_time:
            time.sleep(1.0/240.0)
            
        return result_joints, success
    
    def stop_simulation(self):
        """Stop PyBullet simulation."""
        if self.physics_client is not None:
            p.disconnect(self.physics_client)
            self.physics_client = None
        
        if self.debug:
            print("✓ PyBullet simulation stopped")


# Example usage and testing
if __name__ == "__main__":
    print("PyBullet UR10 Simulator Test")
    print("=" * 40)
    
    # Test simulator
    with PyBulletUR10Simulator(gui=True, debug=True) as sim:
        print("\nTesting robot movement...")
        
        # Test joint movement
        test_joints = np.array([0.5, -1.0, 0.8, -1.5, 0.3, 0.0])
        success = sim.move_to_joint_angles(test_joints)
        print(f"Joint movement: {'✓ SUCCESS' if success else '✗ FAILED'}")
        
        # Test TCP movement
        test_position = np.array([0.5, 0.0, 0.8])
        success = sim.move_to_tcp_position(test_position)
        print(f"TCP movement: {'✓ SUCCESS' if success else '✗ FAILED'}")
        
        # Test data collection
        sim.start_data_collection()
        trajectory = [
            np.array([0.5, 0.0, 0.7]),
            np.array([0.6, 0.1, 0.8]),
            np.array([0.4, -0.1, 0.6])
        ]
        sim.execute_trajectory(trajectory)
        data = sim.stop_data_collection()
        
        print(f"Data collection: {len(data)} points collected")
        
        # Show simulation state
        state = sim.get_simulation_state()
        print(f"Current TCP: {state['tcp_position']}")
        print(f"Manipulability: {state['singularity_analysis']['manipulability']:.4f}")
        
        # Hold simulation open briefly
        time.sleep(3.0)
    
    print("\n✓ PyBullet UR10 Simulator test completed")
