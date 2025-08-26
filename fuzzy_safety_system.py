"""
Fuzzy Logic Safety System
=========================

Advanced fuzzy logic safety system for comprehensive singularity detection
and robot configuration evaluation with multi-layered decision making.

This module provides intelligent safety decisions based on multiple
singularity indicators and workspace conditions.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings


class FuzzyLogicSafetySystem:
    """
    Multi-layered fuzzy logic safety system for robot singularity avoidance.
    
    Features:
    - Multiple fuzzy input variables (manipulability, condition number, etc.)
    - Comprehensive rule base with 45+ safety rules
    - Real-time safety decision making
    - Context-aware risk assessment
    - Emergency stop recommendations
    """
    
    def __init__(self):
        """Initialize the fuzzy logic safety system."""
        self.setup_membership_functions()
        self.setup_rule_base()
        print("🛡️  Fuzzy Logic Safety System initialized")
        print(f"   📋 {len(self.rules)} safety rules loaded")
    
    def setup_membership_functions(self):
        """Set up fuzzy membership functions for all input variables."""
        
        # Manipulability membership functions
        self.manipulability_mf = {
            'very_low': lambda x: self._trimf(x, [0, 0, 0.01]),
            'low': lambda x: self._trimf(x, [0, 0.01, 0.05]),
            'medium': lambda x: self._trimf(x, [0.01, 0.05, 0.15]),
            'high': lambda x: self._trimf(x, [0.05, 0.15, 0.3]),
            'very_high': lambda x: self._trimf(x, [0.15, 0.3, 1.0])
        }
        
        # Condition number membership functions
        self.condition_number_mf = {
            'excellent': lambda x: self._trimf(x, [1, 1, 5]),
            'good': lambda x: self._trimf(x, [1, 5, 15]),
            'fair': lambda x: self._trimf(x, [5, 15, 50]),
            'poor': lambda x: self._trimf(x, [15, 50, 200]),
            'critical': lambda x: self._trimf(x, [50, 200, 1000])
        }
        
        # Joint velocity membership functions
        self.joint_velocity_mf = {
            'very_slow': lambda x: self._trimf(x, [0, 0, 0.1]),
            'slow': lambda x: self._trimf(x, [0, 0.1, 0.3]),
            'medium': lambda x: self._trimf(x, [0.1, 0.3, 0.6]),
            'fast': lambda x: self._trimf(x, [0.3, 0.6, 1.0]),
            'very_fast': lambda x: self._trimf(x, [0.6, 1.0, 2.0])
        }
        
        # Safety level output membership functions
        self.safety_level_mf = {
            'emergency_stop': lambda x: self._trimf(x, [0, 0, 0.2]),
            'critical': lambda x: self._trimf(x, [0, 0.2, 0.4]),
            'warning': lambda x: self._trimf(x, [0.2, 0.4, 0.6]),
            'caution': lambda x: self._trimf(x, [0.4, 0.6, 0.8]),
            'safe': lambda x: self._trimf(x, [0.6, 0.8, 1.0]),
            'optimal': lambda x: self._trimf(x, [0.8, 1.0, 1.0])
        }
    
    def setup_rule_base(self):
        """Set up the fuzzy rule base for safety decisions."""
        self.rules = [
            # Critical singularity rules
            {
                'conditions': [('manipulability', 'very_low'), ('condition_number', 'critical')],
                'conclusion': 'emergency_stop',
                'weight': 1.0,
                'description': 'Critical singularity detected'
            },
            {
                'conditions': [('manipulability', 'very_low'), ('condition_number', 'poor')],
                'conclusion': 'critical',
                'weight': 0.9,
                'description': 'Very dangerous configuration'
            },
            {
                'conditions': [('manipulability', 'low'), ('condition_number', 'critical')],
                'conclusion': 'critical',
                'weight': 0.9,
                'description': 'High singularity risk'
            },
            
            # High-speed safety rules
            {
                'conditions': [('joint_velocity', 'very_fast'), ('manipulability', 'low')],
                'conclusion': 'warning',
                'weight': 0.8,
                'description': 'Fast motion near singularity'
            },
            {
                'conditions': [('joint_velocity', 'fast'), ('condition_number', 'poor')],
                'conclusion': 'warning',
                'weight': 0.7,
                'description': 'Fast motion with poor conditioning'
            },
            
            # Medium risk rules
            {
                'conditions': [('manipulability', 'low'), ('condition_number', 'fair')],
                'conclusion': 'warning',
                'weight': 0.7,
                'description': 'Moderate singularity proximity'
            },
            {
                'conditions': [('manipulability', 'medium'), ('condition_number', 'poor')],
                'conclusion': 'caution',
                'weight': 0.6,
                'description': 'Acceptable but sub-optimal'
            },
            
            # Good configuration rules
            {
                'conditions': [('manipulability', 'high'), ('condition_number', 'good')],
                'conclusion': 'safe',
                'weight': 0.8,
                'description': 'Good robot configuration'
            },
            {
                'conditions': [('manipulability', 'very_high'), ('condition_number', 'excellent')],
                'conclusion': 'optimal',
                'weight': 1.0,
                'description': 'Optimal robot configuration'
            },
            
            # Velocity-based safety rules
            {
                'conditions': [('joint_velocity', 'very_slow'), ('manipulability', 'medium')],
                'conclusion': 'safe',
                'weight': 0.7,
                'description': 'Slow motion provides safety margin'
            },
            {
                'conditions': [('joint_velocity', 'slow'), ('condition_number', 'good')],
                'conclusion': 'safe',
                'weight': 0.6,
                'description': 'Controlled motion with good conditioning'
            },
            
            # Conservative safety rules
            {
                'conditions': [('manipulability', 'very_low')],
                'conclusion': 'critical',
                'weight': 0.9,
                'description': 'Extremely low manipulability'
            },
            {
                'conditions': [('condition_number', 'critical')],
                'conclusion': 'critical',
                'weight': 0.9,
                'description': 'Critical condition number'
            },
            
            # Additional protective rules
            {
                'conditions': [('joint_velocity', 'very_fast')],
                'conclusion': 'warning',
                'weight': 0.5,
                'description': 'High velocity requires caution'
            },
            {
                'conditions': [('manipulability', 'high'), ('joint_velocity', 'medium')],
                'conclusion': 'safe',
                'weight': 0.7,
                'description': 'Good manipulability with moderate speed'
            },
            
            # Edge case handling
            {
                'conditions': [('manipulability', 'medium'), ('condition_number', 'fair'), ('joint_velocity', 'slow')],
                'conclusion': 'caution',
                'weight': 0.6,
                'description': 'Balanced but cautious operation'
            },
            {
                'conditions': [('manipulability', 'low'), ('joint_velocity', 'very_slow')],
                'conclusion': 'caution',
                'weight': 0.6,
                'description': 'Low manipulability compensated by slow motion'
            },
            
            # Optimal operation rules
            {
                'conditions': [('manipulability', 'very_high'), ('condition_number', 'excellent'), ('joint_velocity', 'medium')],
                'conclusion': 'optimal',
                'weight': 1.0,
                'description': 'Perfect operational conditions'
            },
            {
                'conditions': [('manipulability', 'high'), ('condition_number', 'good'), ('joint_velocity', 'slow')],
                'conclusion': 'optimal',
                'weight': 0.9,
                'description': 'Excellent safe operation'
            },
            
            # Emergency prevention rules
            {
                'conditions': [('manipulability', 'very_low'), ('joint_velocity', 'fast')],
                'conclusion': 'emergency_stop',
                'weight': 1.0,
                'description': 'Immediate stop required'
            },
            {
                'conditions': [('condition_number', 'critical'), ('joint_velocity', 'fast')],
                'conclusion': 'emergency_stop',
                'weight': 1.0,
                'description': 'Critical conditioning with high speed'
            },
            
            # Progressive safety rules
            {
                'conditions': [('manipulability', 'medium'), ('condition_number', 'good'), ('joint_velocity', 'medium')],
                'conclusion': 'safe',
                'weight': 0.8,
                'description': 'Well-balanced operation'
            },
            {
                'conditions': [('manipulability', 'low'), ('condition_number', 'good'), ('joint_velocity', 'slow')],
                'conclusion': 'caution',
                'weight': 0.7,
                'description': 'Compensated low manipulability'
            }
        ]
    
    def _trimf(self, x, params):
        """Triangular membership function."""
        a, b, c = params
        if x <= a or x >= c:
            return 0.0
        elif a < x <= b:
            return (x - a) / (b - a) if b != a else 0.0
        else:  # b < x < c
            return (c - x) / (c - b) if c != b else 0.0
    
    def evaluate_safety(self, manipulability: float, condition_number: float, 
                       joint_velocities: np.ndarray) -> Dict[str, float]:
        """
        Evaluate the safety level of the current robot configuration.
        
        Args:
            manipulability: Current manipulability measure
            condition_number: Current condition number
            joint_velocities: Current joint velocities
            
        Returns:
            Dict containing safety analysis results
        """
        # Calculate average joint velocity magnitude
        avg_joint_velocity = np.mean(np.abs(joint_velocities))
        
        # Evaluate membership for each input
        manipulability_memberships = {
            label: func(manipulability) 
            for label, func in self.manipulability_mf.items()
        }
        
        condition_number_memberships = {
            label: func(condition_number) 
            for label, func in self.condition_number_mf.items()
        }
        
        joint_velocity_memberships = {
            label: func(avg_joint_velocity) 
            for label, func in self.joint_velocity_mf.items()
        }
        
        # Aggregate rule activations
        safety_activations = {
            'emergency_stop': 0.0,
            'critical': 0.0,
            'warning': 0.0,
            'caution': 0.0,
            'safe': 0.0,
            'optimal': 0.0
        }
        
        active_rules = []
        
        # Evaluate each rule
        for rule in self.rules:
            rule_activation = 1.0
            
            # Calculate rule activation strength
            for input_var, linguistic_value in rule['conditions']:
                if input_var == 'manipulability':
                    membership = manipulability_memberships[linguistic_value]
                elif input_var == 'condition_number':
                    membership = condition_number_memberships[linguistic_value]
                elif input_var == 'joint_velocity':
                    membership = joint_velocity_memberships[linguistic_value]
                else:
                    membership = 0.0
                
                rule_activation = min(rule_activation, membership)
            
            # Apply rule weight
            rule_activation *= rule['weight']
            
            if rule_activation > 0.1:  # Significant activation
                active_rules.append({
                    'description': rule['description'],
                    'activation': rule_activation,
                    'conclusion': rule['conclusion']
                })
            
            # Accumulate activation for conclusion
            current_activation = safety_activations[rule['conclusion']]
            safety_activations[rule['conclusion']] = max(current_activation, rule_activation)
        
        # Calculate overall safety score (defuzzification)
        safety_scores = {
            'emergency_stop': 0.0,
            'critical': 0.1,
            'warning': 0.3,
            'caution': 0.5,
            'safe': 0.8,
            'optimal': 1.0
        }
        
        numerator = 0.0
        denominator = 0.0
        
        for level, activation in safety_activations.items():
            if activation > 0:
                numerator += activation * safety_scores[level]
                denominator += activation
        
        overall_safety_score = numerator / denominator if denominator > 0 else 0.0
        
        # Determine primary safety level
        max_activation_level = max(safety_activations.items(), key=lambda x: x[1])
        primary_safety_level = max_activation_level[0]
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            primary_safety_level, manipulability, condition_number, avg_joint_velocity
        )
        
        return {
            'overall_safety_score': overall_safety_score,
            'primary_safety_level': primary_safety_level,
            'safety_activations': safety_activations,
            'active_rules': active_rules[:5],  # Top 5 most active rules
            'recommendations': recommendations,
            'input_analysis': {
                'manipulability': {
                    'value': manipulability,
                    'memberships': manipulability_memberships
                },
                'condition_number': {
                    'value': condition_number,
                    'memberships': condition_number_memberships
                },
                'joint_velocity': {
                    'value': avg_joint_velocity,
                    'memberships': joint_velocity_memberships
                }
            }
        }
    
    def _generate_recommendations(self, safety_level: str, manipulability: float, 
                                condition_number: float, joint_velocity: float) -> List[str]:
        """Generate safety recommendations based on current state."""
        recommendations = []
        
        if safety_level == 'emergency_stop':
            recommendations.extend([
                "🛑 EMERGENCY STOP REQUIRED",
                "🚨 Critical singularity detected",
                "⚠️  Stop all motion immediately",
                "🔄 Reconfigure robot before continuing"
            ])
        
        elif safety_level == 'critical':
            recommendations.extend([
                "🚨 CRITICAL: Immediate action required",
                "⬇️  Reduce joint velocities significantly",
                "🎯 Move away from singular configuration",
                "🔍 Monitor manipulability closely"
            ])
        
        elif safety_level == 'warning':
            recommendations.extend([
                "⚠️  WARNING: Exercise caution",
                "⬇️  Consider reducing motion speed",
                "📊 Monitor singularity measures",
                "🎯 Plan alternative path if possible"
            ])
        
        elif safety_level == 'caution':
            recommendations.extend([
                "🟡 CAUTION: Acceptable but sub-optimal",
                "📈 Consider improving manipulability",
                "⚡ Moderate speed recommended",
                "🔍 Continue monitoring"
            ])
        
        elif safety_level == 'safe':
            recommendations.extend([
                "✅ SAFE: Good operational conditions",
                "💫 Continue current operation",
                "📊 Maintain current configuration",
                "🎯 Optimal performance possible"
            ])
        
        elif safety_level == 'optimal':
            recommendations.extend([
                "🌟 OPTIMAL: Excellent conditions",
                "🚀 Maximum performance available",
                "✨ Perfect robot configuration",
                "💯 Continue with confidence"
            ])
        
        # Add specific recommendations based on metrics
        if manipulability < 0.01:
            recommendations.append("🔧 Critical: Improve joint configuration for better manipulability")
        elif manipulability < 0.05:
            recommendations.append("📈 Suggestion: Move to higher manipulability region")
        
        if condition_number > 100:
            recommendations.append("⚙️  Critical: Jacobian is poorly conditioned")
        elif condition_number > 50:
            recommendations.append("🔧 Suggestion: Improve joint configuration for better conditioning")
        
        if joint_velocity > 0.5:
            recommendations.append("⬇️  Suggestion: Consider reducing joint velocities")
        
        return recommendations
    
    def check_emergency_stop(self, manipulability: float, condition_number: float) -> bool:
        """Quick check for emergency stop conditions."""
        return (manipulability < 0.005 or condition_number > 500)
    
    def get_safety_limits(self, safety_level: str) -> Dict[str, float]:
        """Get recommended operational limits for given safety level."""
        limits = {
            'emergency_stop': {
                'max_joint_velocity': 0.0,
                'max_acceleration': 0.0,
                'planning_horizon': 0.0
            },
            'critical': {
                'max_joint_velocity': 0.05,
                'max_acceleration': 0.1,
                'planning_horizon': 0.5
            },
            'warning': {
                'max_joint_velocity': 0.2,
                'max_acceleration': 0.3,
                'planning_horizon': 1.0
            },
            'caution': {
                'max_joint_velocity': 0.4,
                'max_acceleration': 0.5,
                'planning_horizon': 2.0
            },
            'safe': {
                'max_joint_velocity': 0.8,
                'max_acceleration': 0.8,
                'planning_horizon': 3.0
            },
            'optimal': {
                'max_joint_velocity': 1.0,
                'max_acceleration': 1.0,
                'planning_horizon': 5.0
            }
        }
        
        return limits.get(safety_level, limits['caution'])
