"""
Singularity-Aware Kinematics Engine
==================================

Advanced kinematics solver for UR10 robot with comprehensive singularity
detection and avoidance capabilities.

This module implements Requirement #2:
"Apply inverse kinematics, I only give the e.g. x,z and you can move to a point avoiding singularities"
"""

import numpy as np
import scipy.optimize
from typing import Optional, Tuple, List, Dict
import warnings


class SingularityAwareKinematics:
    """
    Advanced kinematics engine with singularity detection and avoidance.
    
    Features:
    - X,Z inverse kinematics (Y assumed as 0)
    - Multiple singularity detection methods
    - Safe configuration generation
    - Real-time manipulability analysis
    - Workspace boundary checking
    """
    
    def __init__(self):
        """Initialize the kinematics engine."""
        # UR10 DH parameters (approximate)
        self.dh_params = {
            'd': np.array([0.1273, 0, 0, 0.163941, 0.1157, 0.0922]),  # Link offsets
            'a': np.array([0, -0.612, -0.5723, 0, 0, 0]),             # Link lengths
            'alpha': np.array([np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0]), # Link twists
        }
        
        # Joint limits (radians)
        self.joint_limits = np.array([
            [-6.28, 6.28],  # Joint 1 (base)
            [-6.28, 6.28],  # Joint 2 (shoulder)
            [-3.14, 3.14],  # Joint 3 (elbow)
            [-6.28, 6.28],  # Joint 4 (wrist 1)
            [-6.28, 6.28],  # Joint 5 (wrist 2)
            [-6.28, 6.28],  # Joint 6 (wrist 3)
        ])
        
        # Workspace limits (meters)
        self.workspace_limits = {
            'x_min': 0.1, 'x_max': 1.3,
            'y_min': -0.8, 'y_max': 0.8,
            'z_min': 0.1, 'z_max': 1.5
        }
        
        # Singularity detection thresholds
        self.singularity_thresholds = {
            'manipulability_min': 0.05,      # Minimum safe manipulability
            'condition_number_max': 50.0,    # Maximum condition number
            'min_singular_value': 0.01       # Minimum singular value
        }
        
        print("🔧 Singularity-Aware Kinematics Engine initialized")
    
    def inverse_kinematics_xz(self, x: float, z: float, y: float = 0.0) -> Optional[Tuple[np.ndarray, float, float]]:
        """
        Compute inverse kinematics for X,Z target position with singularity avoidance.
        
        Args:
            x: X coordinate (forward/backward)
            z: Z coordinate (up/down)
            y: Y coordinate (left/right), defaults to 0.0
            
        Returns:
            Tuple of (joint_angles, manipulability, singularity_risk) if successful, None if failed
        """
        target_position = np.array([x, y, z])
        
        # 1. Workspace boundary check
        if not self._is_position_in_workspace(target_position):
            print(f"❌ Position [{x:.3f}, {y:.3f}, {z:.3f}] outside workspace")
            return None
        
        # 2. Multiple IK solution attempts
        ik_solutions = self._generate_multiple_ik_solutions(target_position)
        
        if len(ik_solutions) == 0:
            print(f"❌ No IK solutions found for position [{x:.3f}, {y:.3f}, {z:.3f}]")
            return None
        
        # 3. Evaluate each solution for singularities
        best_solution = None
        best_manipulability = 0.0
        best_risk = float('inf')
        
        for i, solution in enumerate(ik_solutions):
            # Calculate singularity metrics
            manipulability = self.calculate_manipulability(solution)
            condition_number = self.calculate_condition_number(solution)
            min_singular_value = self.calculate_min_singular_value(solution)
            
            # Calculate overall singularity risk
            risk = self._calculate_singularity_risk(manipulability, condition_number, min_singular_value)
            
            # Check if solution passes safety thresholds
            if (manipulability >= self.singularity_thresholds['manipulability_min'] and
                condition_number <= self.singularity_thresholds['condition_number_max'] and
                min_singular_value >= self.singularity_thresholds['min_singular_value']):
                
                # Select solution with highest manipulability
                if manipulability > best_manipulability:
                    best_solution = solution
                    best_manipulability = manipulability
                    best_risk = risk
        
        if best_solution is None:
            print(f"❌ All IK solutions near singularities for position [{x:.3f}, {y:.3f}, {z:.3f}]")
            return None
        
        print(f"✅ Safe IK solution found:")
        print(f"   📐 Joint angles: {np.degrees(best_solution).round(1)} degrees")
        print(f"   📊 Manipulability: {best_manipulability:.6f}")
        print(f"   ⚠️  Singularity risk: {best_risk:.6f}")
        
        return best_solution, best_manipulability, best_risk
    
    def _is_position_in_workspace(self, position: np.ndarray) -> bool:
        """Check if position is within robot workspace."""
        x, y, z = position
        
        return (self.workspace_limits['x_min'] <= x <= self.workspace_limits['x_max'] and
                self.workspace_limits['y_min'] <= y <= self.workspace_limits['y_max'] and
                self.workspace_limits['z_min'] <= z <= self.workspace_limits['z_max'])
    
    def _generate_multiple_ik_solutions(self, target_position: np.ndarray) -> List[np.ndarray]:
        """Generate multiple IK solutions using different initial guesses."""
        solutions = []
        
        # Different initial joint configurations to explore solution space
        initial_guesses = [
            np.array([0, -np.pi/2, 0, -np.pi/2, 0, 0]),         # Standard home
            np.array([np.pi/4, -np.pi/3, np.pi/6, -np.pi/2, 0, 0]),  # Elbow up
            np.array([-np.pi/4, -np.pi/3, -np.pi/6, -np.pi/2, 0, 0]), # Elbow down
            np.array([np.pi/2, -np.pi/4, np.pi/3, -np.pi/3, 0, 0]),   # Side configuration
            np.array([0, -np.pi/4, np.pi/4, -3*np.pi/4, 0, 0]),       # Low configuration
        ]
        
        for i, initial_guess in enumerate(initial_guesses):
            try:
                solution = self._solve_ik_numerical(target_position, initial_guess)
                if solution is not None:
                    # Check if this is a new unique solution
                    is_unique = True
                    for existing_solution in solutions:
                        if np.allclose(solution, existing_solution, atol=0.1):
                            is_unique = False
                            break
                    
                    if is_unique:
                        solutions.append(solution)
                        
            except Exception as e:
                continue  # Skip failed solutions
        
        return solutions
    
    def _solve_ik_numerical(self, target_position: np.ndarray, initial_guess: np.ndarray) -> Optional[np.ndarray]:
        """Solve IK using numerical optimization."""
        
        def cost_function(joint_angles):
            """Cost function for IK optimization."""
            try:
                # Forward kinematics
                fk_position = self.forward_kinematics(joint_angles)
                
                # Position error
                position_error = np.linalg.norm(fk_position - target_position)
                
                # Joint limit penalty
                joint_penalty = 0.0
                for i, (angle, (lower, upper)) in enumerate(zip(joint_angles, self.joint_limits)):
                    if angle < lower or angle > upper:
                        joint_penalty += 100.0 * (min(abs(angle - lower), abs(angle - upper)))
                
                # Singularity penalty
                manipulability = self.calculate_manipulability(joint_angles)
                singularity_penalty = 0.0
                if manipulability < self.singularity_thresholds['manipulability_min']:
                    singularity_penalty = 50.0 / (manipulability + 1e-6)
                
                return position_error + joint_penalty + singularity_penalty
                
            except:
                return 1e6  # Large penalty for invalid configurations
        
        # Optimization
        bounds = [(lower, upper) for lower, upper in self.joint_limits]
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            result = scipy.optimize.minimize(
                cost_function,
                initial_guess,
                method='L-BFGS-B',
                bounds=bounds,
                options={'maxiter': 200, 'ftol': 1e-6}
            )
        
        if result.success and result.fun < 0.01:  # Successful if error < 1cm
            return result.x
        
        return None
    
    def forward_kinematics(self, joint_angles: np.ndarray) -> np.ndarray:
        """
        Compute forward kinematics using DH parameters.
        
        Args:
            joint_angles: Joint angles in radians (6 values)
            
        Returns:
            End-effector position [x, y, z]
        """
        if len(joint_angles) != 6:
            raise ValueError("Joint angles must be a 6-element array")
        
        # Initialize transformation matrix
        T = np.eye(4)
        
        # Apply each joint transformation
        for i in range(6):
            theta = joint_angles[i]
            d = self.dh_params['d'][i]
            a = self.dh_params['a'][i]
            alpha = self.dh_params['alpha'][i]
            
            # DH transformation matrix
            T_i = np.array([
                [np.cos(theta), -np.sin(theta)*np.cos(alpha),  np.sin(theta)*np.sin(alpha), a*np.cos(theta)],
                [np.sin(theta),  np.cos(theta)*np.cos(alpha), -np.cos(theta)*np.sin(alpha), a*np.sin(theta)],
                [0,              np.sin(alpha),                np.cos(alpha),               d],
                [0,              0,                            0,                           1]
            ])
            
            T = T @ T_i
        
        # Extract position
        position = T[:3, 3]
        return position
    
    def calculate_jacobian(self, joint_angles: np.ndarray) -> np.ndarray:
        """
        Calculate Jacobian matrix using numerical differentiation.
        
        Args:
            joint_angles: Joint angles in radians (6 values)
            
        Returns:
            6x6 Jacobian matrix
        """
        epsilon = 1e-6
        jacobian = np.zeros((6, 6))
        
        # Get current end-effector pose
        current_pose = self._get_full_pose(joint_angles)
        
        # Numerical differentiation for each joint
        for i in range(6):
            # Perturb joint i
            joint_angles_plus = joint_angles.copy()
            joint_angles_plus[i] += epsilon
            
            joint_angles_minus = joint_angles.copy()
            joint_angles_minus[i] -= epsilon
            
            # Calculate poses
            pose_plus = self._get_full_pose(joint_angles_plus)
            pose_minus = self._get_full_pose(joint_angles_minus)
            
            # Numerical derivative
            jacobian[:, i] = (pose_plus - pose_minus) / (2 * epsilon)
        
        return jacobian
    
    def _get_full_pose(self, joint_angles: np.ndarray) -> np.ndarray:
        """Get full 6D pose (position + orientation) for Jacobian calculation."""
        # For simplicity, we'll use position + simplified orientation
        position = self.forward_kinematics(joint_angles)
        
        # Simplified orientation (just the sum of joint angles as a proxy)
        orientation = np.array([
            joint_angles[3],  # Wrist roll
            joint_angles[4],  # Wrist pitch  
            joint_angles[5]   # Wrist yaw
        ])
        
        return np.concatenate([position, orientation])
    
    def calculate_manipulability(self, joint_angles: np.ndarray) -> float:
        """
        Calculate manipulability index.
        
        Args:
            joint_angles: Joint angles in radians (6 values)
            
        Returns:
            Manipulability index (higher is better)
        """
        try:
            jacobian = self.calculate_jacobian(joint_angles)
            
            # Use only position part of Jacobian for manipulability
            J_pos = jacobian[:3, :]  # Position Jacobian (3x6)
            
            # Manipulability = sqrt(det(J * J^T))
            JJT = J_pos @ J_pos.T
            manipulability = np.sqrt(max(0, np.linalg.det(JJT)))
            
            return float(manipulability)
            
        except:
            return 0.0  # Return 0 if calculation fails
    
    def calculate_condition_number(self, joint_angles: np.ndarray) -> float:
        """
        Calculate condition number of Jacobian.
        
        Args:
            joint_angles: Joint angles in radians (6 values)
            
        Returns:
            Condition number (lower is better)
        """
        try:
            jacobian = self.calculate_jacobian(joint_angles)
            J_pos = jacobian[:3, :]  # Position Jacobian
            
            # Condition number = sigma_max / sigma_min
            singular_values = np.linalg.svd(J_pos, compute_uv=False)
            
            if singular_values[-1] < 1e-10:
                return float('inf')
            
            condition_number = singular_values[0] / singular_values[-1]
            return float(condition_number)
            
        except:
            return float('inf')
    
    def calculate_min_singular_value(self, joint_angles: np.ndarray) -> float:
        """
        Calculate minimum singular value of Jacobian.
        
        Args:
            joint_angles: Joint angles in radians (6 values)
            
        Returns:
            Minimum singular value (higher is better)
        """
        try:
            jacobian = self.calculate_jacobian(joint_angles)
            J_pos = jacobian[:3, :]  # Position Jacobian
            
            singular_values = np.linalg.svd(J_pos, compute_uv=False)
            return float(singular_values[-1])
            
        except:
            return 0.0
    
    def _calculate_singularity_risk(self, manipulability: float, condition_number: float, min_singular_value: float) -> float:
        """
        Calculate overall singularity risk score.
        
        Args:
            manipulability: Manipulability index
            condition_number: Condition number
            min_singular_value: Minimum singular value
            
        Returns:
            Risk score (lower is better)
        """
        # Normalize and combine metrics
        manip_risk = max(0, 1.0 - manipulability / self.singularity_thresholds['manipulability_min'])
        condition_risk = min(1.0, condition_number / self.singularity_thresholds['condition_number_max'])
        singular_risk = max(0, 1.0 - min_singular_value / self.singularity_thresholds['min_singular_value'])
        
        # Weighted combination
        total_risk = 0.4 * manip_risk + 0.3 * condition_risk + 0.3 * singular_risk
        
        return float(total_risk)
    
    def analyze_configuration(self, joint_angles: np.ndarray) -> Dict[str, float]:
        """
        Comprehensive analysis of joint configuration.
        
        Args:
            joint_angles: Joint angles in radians (6 values)
            
        Returns:
            Dictionary with analysis results
        """
        manipulability = self.calculate_manipulability(joint_angles)
        condition_number = self.calculate_condition_number(joint_angles)
        min_singular_value = self.calculate_min_singular_value(joint_angles)
        risk = self._calculate_singularity_risk(manipulability, condition_number, min_singular_value)
        
        # Safety classification
        if (manipulability >= self.singularity_thresholds['manipulability_min'] and
            condition_number <= self.singularity_thresholds['condition_number_max'] and
            min_singular_value >= self.singularity_thresholds['min_singular_value']):
            safety_status = "SAFE"
        elif risk > 0.8:
            safety_status = "DANGEROUS"
        else:
            safety_status = "CAUTION"
        
        return {
            'manipulability': manipulability,
            'condition_number': condition_number,
            'min_singular_value': min_singular_value,
            'singularity_risk': risk,
            'safety_status': safety_status,
            'tcp_position': self.forward_kinematics(joint_angles)
        }
    
    def find_safe_path(self, start_position: np.ndarray, end_position: np.ndarray, num_waypoints: int = 5) -> Optional[List[np.ndarray]]:
        """
        Find a safe path between two positions avoiding singularities.
        
        Args:
            start_position: Starting position [x, y, z]
            end_position: Target position [x, y, z]
            num_waypoints: Number of intermediate waypoints
            
        Returns:
            List of safe joint configurations, or None if no safe path found
        """
        # Generate waypoints along straight line
        waypoints = []
        for i in range(num_waypoints + 1):
            alpha = i / num_waypoints
            waypoint = (1 - alpha) * start_position + alpha * end_position
            waypoints.append(waypoint)
        
        # Find IK solutions for each waypoint
        joint_path = []
        for i, waypoint in enumerate(waypoints):
            result = self.inverse_kinematics_xz(waypoint[0], waypoint[2], waypoint[1])
            
            if result is None:
                print(f"❌ No safe solution for waypoint {i}: {waypoint}")
                return None
            
            joint_angles, _, _ = result
            joint_path.append(joint_angles)
        
        print(f"✅ Safe path found with {len(joint_path)} waypoints")
        return joint_path


# Example usage and testing
if __name__ == "__main__":
    print("Singularity-Aware Kinematics Engine Test")
    print("=" * 50)
    
    # Initialize kinematics engine
    kinematics = SingularityAwareKinematics()
    
    print("\n🎯 Testing X,Z inverse kinematics...")
    
    # Test cases
    test_cases = [
        (0.5, 0.8),   # Forward high
        (0.3, 0.5),   # Forward low
        (0.7, 0.9),   # Forward very high
        (0.6, 0.6),   # Forward medium
        (0.2, 0.4),   # Close low (might be near singularity)
    ]
    
    for i, (x, z) in enumerate(test_cases):
        print(f"\nTest {i+1}: X={x}, Z={z}")
        print("-" * 30)
        
        result = kinematics.inverse_kinematics_xz(x, z)
        
        if result is not None:
            joint_angles, manipulability, risk = result
            
            # Verify forward kinematics
            fk_result = kinematics.forward_kinematics(joint_angles)
            error = np.linalg.norm(fk_result - [x, 0, z])
            
            print(f"  ✅ Success! FK error: {error:.6f} m")
            
            # Analyze configuration
            analysis = kinematics.analyze_configuration(joint_angles)
            print(f"  📊 Safety status: {analysis['safety_status']}")
            print(f"  📊 Condition number: {analysis['condition_number']:.2f}")
            
        else:
            print(f"  ❌ Failed - position unreachable or unsafe")
    
    print("\n🛤️  Testing safe path planning...")
    start_pos = np.array([0.5, 0.0, 0.7])
    end_pos = np.array([0.6, 0.0, 0.9])
    
    path = kinematics.find_safe_path(start_pos, end_pos, num_waypoints=3)
    if path is not None:
        print(f"  ✅ Safe path found with {len(path)} configurations")
    else:
        print(f"  ❌ No safe path found")
    
    print("\n✅ Kinematics engine test completed")
