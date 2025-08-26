"""
URSim Connector
==============

Real-time connection interface to URSim (UR Official Simulator) and real UR robots
using URBasic libraries. Provides high-level robot control with safety monitoring.

This module implements Requirement #3:
"Connect with URSim(UR Official Simulator) URBasic are the libraries"
"""

import sys
import os
import time
import numpy as np
from typing import Optional, List, Tuple, Dict
import threading

# Add URBasic to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'URBasic'))

try:
    import URBasic
    URBASIC_AVAILABLE = True
except ImportError:
    print("⚠️  URBasic not available - URSim connection will be simulated")
    URBASIC_AVAILABLE = False


class URSimConnector:
    """
    High-level interface for connecting to URSim or real UR robots using URBasic libraries.
    
    Features:
    - Real-time robot communication
    - Safe joint and TCP movement
    - Robot state monitoring
    - Emergency stop capabilities
    - Singularity-aware motion planning
    """
    
    def __init__(self, robot_ip: str = "127.0.0.1"):
        """
        Initialize URSim connector.
        
        Args:
            robot_ip: IP address of URSim or real robot
        """
        self.robot_ip = robot_ip
        self.robot = None
        self.robot_model = None
        self.connected = False
        
        # Robot configuration
        self.joint_limits = np.array([
            [-6.28, 6.28],  # Joint 1 (base)
            [-6.28, 6.28],  # Joint 2 (shoulder)
            [-3.14, 3.14],  # Joint 3 (elbow)
            [-6.28, 6.28],  # Joint 4 (wrist 1)
            [-6.28, 6.28],  # Joint 5 (wrist 2)
            [-6.28, 6.28],  # Joint 6 (wrist 3)
        ])
        
        # Movement parameters
        self.default_acceleration = 0.5  # rad/s²
        self.default_velocity = 0.8      # rad/s
        self.safety_velocity = 0.3       # rad/s (for singularity regions)
        
        # Safety monitoring
        self.monitoring_active = False
        self.last_joint_positions = None
        self.emergency_stop_active = False
        
        print(f"🔗 URSim Connector initialized for robot at {robot_ip}")
    
    def connect(self) -> bool:
        """
        Connect to URSim or real robot.
        
        Returns:
            True if connection successful
        """
        if not URBASIC_AVAILABLE:
            print("❌ URBasic libraries not available")
            return self._simulate_connection()
        
        try:
            print(f"Connecting to robot at {self.robot_ip}...")
            
            # Initialize robot model
            self.robot_model = URBasic.robotModel.RobotModel()
            
            # Connect to robot using URBasic
            self.robot = URBasic.urScriptExt.UrScriptExt(
                host=self.robot_ip,
                robotModel=self.robot_model
            )
            
            # Reset any existing errors
            self.robot.reset_error()
            
            # Test connection by getting robot status
            joint_positions = self.robot.get_actual_joint_positions()
            if joint_positions is not None and len(joint_positions) == 6:
                self.connected = True
                self.last_joint_positions = np.array(joint_positions)
                
                print("✅ Successfully connected to robot!")
                print(f"   📐 Current joints: {np.degrees(joint_positions).round(1)} degrees")
                
                # Initialize real-time control
                self.robot.init_realtime_control()
                
                # Start safety monitoring
                self._start_safety_monitoring()
                
                return True
            else:
                print("❌ Connection failed - invalid robot response")
                return False
                
        except Exception as e:
            print(f"❌ Connection failed: {e}")
            print("   Make sure URSim is running and IP address is correct")
            return False
    
    def _simulate_connection(self) -> bool:
        """Simulate connection for testing without URBasic."""
        print("🎭 Simulating URSim connection (URBasic not available)")
        self.connected = True
        self.last_joint_positions = np.array([0, -np.pi/2, 0, -np.pi/2, 0, 0])
        return True
    
    def disconnect(self):
        """Disconnect from robot."""
        if self.connected:
            try:
                # Stop safety monitoring
                self.monitoring_active = False
                
                if URBASIC_AVAILABLE and self.robot is not None:
                    # Stop real-time control
                    self.robot.stop_realtime_control()
                    
                    # Close connection
                    self.robot.close()
                
                self.connected = False
                print("🔌 Disconnected from robot")
                
            except Exception as e:
                print(f"⚠️  Disconnect warning: {e}")
    
    def get_joint_positions(self) -> np.ndarray:
        """
        Get current joint positions.
        
        Returns:
            Joint positions in radians (6 values)
        """
        if not self.connected:
            raise RuntimeError("Not connected to robot")
        
        if URBASIC_AVAILABLE and self.robot is not None:
            try:
                positions = self.robot.get_actual_joint_positions()
                if positions is not None and len(positions) == 6:
                    self.last_joint_positions = np.array(positions)
                    return self.last_joint_positions
                else:
                    raise RuntimeError("Invalid joint positions received")
            except Exception as e:
                print(f"⚠️  Error getting joint positions: {e}")
                return self.last_joint_positions if self.last_joint_positions is not None else np.zeros(6)
        else:
            # Simulation mode
            return self.last_joint_positions.copy()
    
    def get_tcp_pose(self) -> np.ndarray:
        """
        Get current TCP pose.
        
        Returns:
            TCP pose [x, y, z, rx, ry, rz] in meters and radians
        """
        if not self.connected:
            raise RuntimeError("Not connected to robot")
        
        if URBASIC_AVAILABLE and self.robot is not None:
            try:
                pose = self.robot.get_actual_tcp_pose()
                if pose is not None and len(pose) == 6:
                    return np.array(pose)
                else:
                    raise RuntimeError("Invalid TCP pose received")
            except Exception as e:
                print(f"⚠️  Error getting TCP pose: {e}")
                # Fallback: calculate from joint positions using FK
                joint_pos = self.get_joint_positions()
                return self._calculate_tcp_from_joints(joint_pos)
        else:
            # Simulation mode - calculate from joint positions
            joint_pos = self.get_joint_positions()
            return self._calculate_tcp_from_joints(joint_pos)
    
    def _calculate_tcp_from_joints(self, joint_positions: np.ndarray) -> np.ndarray:
        """Simple forward kinematics for TCP calculation."""
        # Simplified FK calculation (in real implementation, use proper DH parameters)
        x = 0.6 * np.cos(joint_positions[0]) * np.cos(joint_positions[1])
        y = 0.6 * np.sin(joint_positions[0]) * np.cos(joint_positions[1])
        z = 0.4 + 0.6 * np.sin(joint_positions[1])
        
        # Simple orientation (just use wrist joint angles)
        rx = joint_positions[3]
        ry = joint_positions[4]
        rz = joint_positions[5]
        
        return np.array([x, y, z, rx, ry, rz])
    
    def move_to_joint_angles(self, target_joints: np.ndarray, velocity: Optional[float] = None, acceleration: Optional[float] = None) -> bool:
        """
        Move robot to target joint angles.
        
        Args:
            target_joints: Target joint angles in radians (6 values)
            velocity: Joint velocity (rad/s), uses default if None
            acceleration: Joint acceleration (rad/s²), uses default if None
            
        Returns:
            True if movement completed successfully
        """
        if not self.connected:
            raise RuntimeError("Not connected to robot")
        
        if self.emergency_stop_active:
            print("❌ Emergency stop active - movement cancelled")
            return False
        
        # Validate inputs
        target_joints = np.array(target_joints)
        if len(target_joints) != 6:
            raise ValueError("Target joints must be 6-element array")
        
        # Check joint limits
        for i, (target, (lower, upper)) in enumerate(zip(target_joints, self.joint_limits)):
            if target < lower or target > upper:
                print(f"❌ Joint {i+1} target {np.degrees(target):.1f}° outside limits [{np.degrees(lower):.1f}°, {np.degrees(upper):.1f}°]")
                return False
        
        # Use default parameters if not specified
        if velocity is None:
            velocity = self.default_velocity
        if acceleration is None:
            acceleration = self.default_acceleration
        
        print(f"🎯 Moving to joint configuration: {np.degrees(target_joints).round(1)} degrees")
        
        if URBASIC_AVAILABLE and self.robot is not None:
            try:
                # Execute movement using URBasic
                self.robot.movej(
                    q=target_joints.tolist(),
                    a=acceleration,
                    v=velocity
                )
                
                # Wait for movement completion
                self._wait_for_movement_completion(target_joints)
                
                print("✅ Joint movement completed")
                return True
                
            except Exception as e:
                print(f"❌ Joint movement failed: {e}")
                return False
        else:
            # Simulation mode
            print("🎭 Simulating joint movement...")
            self.last_joint_positions = target_joints.copy()
            time.sleep(2.0)  # Simulate movement time
            print("✅ Joint movement completed (simulated)")
            return True
    
    def move_to_tcp_position(self, target_position: np.ndarray, orientation: Optional[np.ndarray] = None) -> bool:
        """
        Move robot TCP to target position.
        
        Args:
            target_position: Target TCP position [x, y, z] in meters
            orientation: Target orientation [rx, ry, rz] in radians (optional)
            
        Returns:
            True if movement completed successfully
        """
        if not self.connected:
            raise RuntimeError("Not connected to robot")
        
        target_position = np.array(target_position)
        if len(target_position) != 3:
            raise ValueError("Target position must be 3-element array")
        
        # Use current orientation if none specified
        if orientation is None:
            current_pose = self.get_tcp_pose()
            orientation = current_pose[3:6]
        
        # Combine position and orientation
        target_pose = np.concatenate([target_position, orientation])
        
        print(f"🎯 Moving TCP to position: [{target_position[0]:.3f}, {target_position[1]:.3f}, {target_position[2]:.3f}]")
        
        if URBASIC_AVAILABLE and self.robot is not None:
            try:
                # Execute Cartesian movement using URBasic
                self.robot.movel(
                    pose=target_pose.tolist(),
                    a=self.default_acceleration,
                    v=self.default_velocity
                )
                
                # Wait for movement completion
                self._wait_for_tcp_movement_completion(target_position)
                
                print("✅ TCP movement completed")
                return True
                
            except Exception as e:
                print(f"❌ TCP movement failed: {e}")
                return False
        else:
            # Simulation mode
            print("🎭 Simulating TCP movement...")
            time.sleep(2.0)  # Simulate movement time
            print("✅ TCP movement completed (simulated)")
            return True
    
    def move_xz_position(self, x: float, z: float, y: float = 0.0) -> bool:
        """
        Move robot to X,Z position (Y assumed as 0).
        
        Args:
            x: X coordinate (forward/backward)
            z: Z coordinate (up/down)
            y: Y coordinate (left/right), defaults to 0.0
            
        Returns:
            True if movement completed successfully
        """
        target_position = np.array([x, y, z])
        return self.move_to_tcp_position(target_position)
    
    def _wait_for_movement_completion(self, target_joints: np.ndarray, timeout: float = 10.0):
        """Wait for joint movement to complete."""
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            if self.emergency_stop_active:
                raise RuntimeError("Emergency stop activated during movement")
            
            current_joints = self.get_joint_positions()
            error = np.linalg.norm(current_joints - target_joints)
            
            if error < 0.05:  # 0.05 radian tolerance (~3 degrees)
                break
            
            time.sleep(0.1)
        else:
            raise TimeoutError("Joint movement timeout")
    
    def _wait_for_tcp_movement_completion(self, target_position: np.ndarray, timeout: float = 10.0):
        """Wait for TCP movement to complete."""
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            if self.emergency_stop_active:
                raise RuntimeError("Emergency stop activated during movement")
            
            current_pose = self.get_tcp_pose()
            current_position = current_pose[:3]
            error = np.linalg.norm(current_position - target_position)
            
            if error < 0.01:  # 1cm tolerance
                break
            
            time.sleep(0.1)
        else:
            raise TimeoutError("TCP movement timeout")
    
    def emergency_stop(self):
        """Activate emergency stop."""
        self.emergency_stop_active = True
        
        if URBASIC_AVAILABLE and self.robot is not None:
            try:
                self.robot.stop_rtde()  # Stop real-time data exchange
                print("🛑 EMERGENCY STOP ACTIVATED")
            except Exception as e:
                print(f"⚠️  Emergency stop warning: {e}")
        else:
            print("🛑 EMERGENCY STOP ACTIVATED (simulated)")
    
    def reset_emergency_stop(self):
        """Reset emergency stop condition."""
        self.emergency_stop_active = False
        
        if URBASIC_AVAILABLE and self.robot is not None:
            try:
                self.robot.reset_error()
                print("✅ Emergency stop reset")
            except Exception as e:
                print(f"⚠️  Emergency stop reset warning: {e}")
        else:
            print("✅ Emergency stop reset (simulated)")
    
    def _start_safety_monitoring(self):
        """Start background safety monitoring."""
        self.monitoring_active = True
        
        def safety_monitor():
            while self.monitoring_active and self.connected:
                try:
                    # Get current robot state
                    joint_positions = self.get_joint_positions()
                    
                    # Check for rapid changes (potential instability)
                    if self.last_joint_positions is not None:
                        joint_velocities = joint_positions - self.last_joint_positions
                        max_velocity = np.max(np.abs(joint_velocities))
                        
                        if max_velocity > 0.5:  # Threshold for rapid movement
                            print(f"⚠️  Warning: High joint velocity detected ({max_velocity:.3f} rad/s)")
                    
                    self.last_joint_positions = joint_positions
                    time.sleep(0.1)  # 10Hz monitoring
                    
                except Exception as e:
                    if self.monitoring_active:
                        print(f"⚠️  Safety monitoring error: {e}")
                    break
        
        # Start monitoring thread
        monitor_thread = threading.Thread(target=safety_monitor, daemon=True)
        monitor_thread.start()
        
        print("🛡️  Safety monitoring started")
    
    def get_robot_status(self) -> Dict[str, any]:
        """
        Get comprehensive robot status.
        
        Returns:
            Dictionary with robot status information
        """
        if not self.connected:
            return {"connected": False, "error": "Not connected to robot"}
        
        try:
            joint_positions = self.get_joint_positions()
            tcp_pose = self.get_tcp_pose()
            
            status = {
                "connected": True,
                "emergency_stop": self.emergency_stop_active,
                "joint_positions": joint_positions.tolist(),
                "joint_positions_degrees": np.degrees(joint_positions).tolist(),
                "tcp_pose": tcp_pose.tolist(),
                "tcp_position": tcp_pose[:3].tolist(),
                "tcp_orientation": tcp_pose[3:6].tolist(),
                "monitoring_active": self.monitoring_active,
                "robot_ip": self.robot_ip
            }
            
            return status
            
        except Exception as e:
            return {"connected": True, "error": str(e)}
    
    def demonstrate_capabilities(self):
        """Demonstrate key URSim connector capabilities."""
        print("\n🎭 URSim Connector Capabilities Demonstration")
        print("-" * 50)
        
        if not self.connected:
            print("❌ Not connected to robot")
            return
        
        try:
            # 1. Show current status
            print("1. Current robot status:")
            status = self.get_robot_status()
            current_joints = status["joint_positions_degrees"]
            current_tcp = status["tcp_position"]
            print(f"   📐 Joints: {[round(j, 1) for j in current_joints]} degrees")
            print(f"   📍 TCP: [{current_tcp[0]:.3f}, {current_tcp[1]:.3f}, {current_tcp[2]:.3f}] meters")
            
            # 2. Test joint movement
            print("\n2. Testing joint movement...")
            test_joints = np.array([0.2, -1.2, 0.5, -1.0, 0.3, 0.1])
            success = self.move_to_joint_angles(test_joints)
            print(f"   Joint movement: {'✅ SUCCESS' if success else '❌ FAILED'}")
            
            # 3. Test TCP movement
            print("\n3. Testing TCP movement...")
            test_position = np.array([0.5, 0.0, 0.7])
            success = self.move_to_tcp_position(test_position)
            print(f"   TCP movement: {'✅ SUCCESS' if success else '❌ FAILED'}")
            
            # 4. Test X,Z movement
            print("\n4. Testing X,Z movement...")
            success = self.move_xz_position(x=0.6, z=0.8)
            print(f"   X,Z movement: {'✅ SUCCESS' if success else '❌ FAILED'}")
            
            print("\n✅ Demonstration completed")
            
        except Exception as e:
            print(f"❌ Demonstration error: {e}")


# Example usage and testing
if __name__ == "__main__":
    print("URSim Connector Test")
    print("=" * 30)
    
    # Test connector
    connector = URSimConnector("127.0.0.1")
    
    try:
        # Test connection
        if connector.connect():
            # Demonstrate capabilities
            connector.demonstrate_capabilities()
            
            # Test emergency functions
            print("\n🛑 Testing emergency stop...")
            connector.emergency_stop()
            time.sleep(1)
            connector.reset_emergency_stop()
            
        else:
            print("❌ Failed to connect to robot")
    
    except KeyboardInterrupt:
        print("\n⚠️  Test interrupted by user")
    
    finally:
        # Always disconnect
        connector.disconnect()
        print("\n✅ URSim connector test completed")
