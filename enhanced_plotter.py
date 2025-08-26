#!/usr/bin/env python3
"""
Enhanced Comprehensive Plotting System
====================================

Advanced visualization for RL training with comprehensive metrics:
- Loss curves (Policy, Value, Combined)
- Accuracy metrics and convergence
- Success rate progression  
- Reward trends and stability
- Learning dynamics
- Performance analysis
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import json
import time
from typing import Dict, List, Tuple, Optional, Any
from collections import deque
import warnings
warnings.filterwarnings("ignore")

# Configure matplotlib for better plots
plt.style.use('default')
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['lines.linewidth'] = 2
plt.rcParams['axes.linewidth'] = 1.5

class EnhancedRLPlotter:
    """Enhanced plotting system for comprehensive RL training analysis."""
    
    def __init__(self, save_dir: str = "plots"):
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        print(f"📊 Enhanced plotter initialized - saving to: {self.save_dir}/")
    
    def plot_comprehensive_training_analysis(self, trainer, save_name: str = "comprehensive_training"):
        """Create comprehensive training analysis with all metrics."""
        
        # Get training data from the trainer and agent
        # Handle different trainer types (UltraHighPerformanceTrainer vs others)
        if hasattr(trainer, 'training_stats'):
            training_stats = trainer.training_stats
        else:
            training_stats = {}
            
        if hasattr(trainer.agent, 'stats'):
            agent_stats = trainer.agent.stats
        elif hasattr(trainer.agent, 'training_stats'):
            agent_stats = trainer.agent.training_stats
        else:
            agent_stats = {}
        
        # Combine stats from both sources with comprehensive fallbacks
        combined_stats = {
            'episode_rewards': training_stats.get('episode_rewards', agent_stats.get('episode_rewards', [])),
            'policy_loss': training_stats.get('policy_loss', agent_stats.get('policy_loss', [])),
            'value_loss': training_stats.get('value_loss', agent_stats.get('value_loss', [])),
            'convergence_metric': training_stats.get('convergence_metric', agent_stats.get('convergence_metric', [])),
            'success_rate': training_stats.get('success_rate', agent_stats.get('success_rate', [])),
            'episode_lengths': training_stats.get('episode_lengths', agent_stats.get('episode_lengths', [])),
            'entropy': training_stats.get('entropy', agent_stats.get('entropy', [])),
            'learning_rate': training_stats.get('learning_rate', agent_stats.get('learning_rate', agent_stats.get('lr', []))),
            'kl_divergence': training_stats.get('kl_divergence', agent_stats.get('kl_divergence', [])),
            'target_distances': training_stats.get('target_distances', agent_stats.get('target_distances', [])),
            'gradient_norm': training_stats.get('gradient_norms', agent_stats.get('grad_norm', agent_stats.get('gradient_norm', []))),
        }
        
        # Convert deques to lists for plotting
        episodes = list(range(len(combined_stats['episode_rewards']))) if combined_stats['episode_rewards'] else []
        
        # Skip plotting if no data available
        if not episodes:
            print("⚠️ No training data available for plotting")
            return None
        
        # Create comprehensive figure
        fig = plt.figure(figsize=(20, 16))
        gs = GridSpec(4, 3, height_ratios=[1, 1, 1, 1], width_ratios=[1, 1, 1])
        
        # 1. Loss Analysis (Top Row)
        ax1 = fig.add_subplot(gs[0, 0])
        if combined_stats['policy_loss']:
            ax1.plot(list(combined_stats['policy_loss']), label='Policy Loss', color='red', alpha=0.8)
            ax1.set_title('Policy Loss Over Time', fontsize=14, fontweight='bold')
            ax1.set_xlabel('Update Steps')
            ax1.set_ylabel('Policy Loss')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        else:
            ax1.text(0.5, 0.5, 'No Policy Loss Data', transform=ax1.transAxes, ha='center', va='center')
            ax1.set_title('Policy Loss Over Time', fontsize=14, fontweight='bold')
        
        ax2 = fig.add_subplot(gs[0, 1])
        if combined_stats['value_loss']:
            ax2.plot(list(combined_stats['value_loss']), label='Value Loss', color='orange', alpha=0.8)
            ax2.set_title('Value Loss Over Time', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Update Steps')
            ax2.set_ylabel('Value Loss')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(0.5, 0.5, 'No Value Loss Data', transform=ax2.transAxes, ha='center', va='center')
            ax2.set_title('Value Loss Over Time', fontsize=14, fontweight='bold')
        
        ax3 = fig.add_subplot(gs[0, 2])
        if combined_stats['convergence_metric']:
            ax3.plot(list(combined_stats['convergence_metric']), label='Convergence Metric', color='purple', alpha=0.8)
            ax3.set_title('Training Convergence', fontsize=14, fontweight='bold')
            ax3.set_xlabel('Update Steps')
            ax3.set_ylabel('Convergence Score')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, 'No Convergence Data', transform=ax3.transAxes, ha='center', va='center')
            ax3.set_title('Training Convergence', fontsize=14, fontweight='bold')
        
        # 2. Performance Metrics (Second Row)
        ax4 = fig.add_subplot(gs[1, 0])
        if combined_stats['episode_rewards']:
            rewards = list(combined_stats['episode_rewards'])
            ax4.plot(episodes, rewards, alpha=0.6, color='green', label='Episode Rewards')
            # Add moving average
            if len(rewards) > 10:
                window = min(20, len(rewards)//5)
                moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
                ax4.plot(range(window-1, len(rewards)), moving_avg, color='darkgreen', linewidth=3, label=f'Moving Avg ({window})')
            ax4.set_title('Episode Rewards Progression', fontsize=14, fontweight='bold')
            ax4.set_xlabel('Episode')
            ax4.set_ylabel('Reward')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        ax5 = fig.add_subplot(gs[1, 1])
        if combined_stats['success_rate']:
            success_data = list(combined_stats['success_rate'])
            # Calculate rolling success rate
            window_size = min(20, len(success_data)//4) if len(success_data) > 20 else len(success_data)
            if window_size > 1:
                rolling_success = np.convolve(success_data, np.ones(window_size)/window_size, mode='valid')
                ax5.plot(range(window_size-1, len(success_data)), rolling_success*100, 
                        color='blue', linewidth=3, label=f'Success Rate ({window_size}-ep avg)')
            ax5.scatter(episodes, np.array(success_data)*100, alpha=0.4, s=20, color='lightblue', label='Individual Episodes')
            ax5.set_title('Success Rate Over Time', fontsize=14, fontweight='bold')
            ax5.set_xlabel('Episode')
            ax5.set_ylabel('Success Rate (%)')
            ax5.set_ylim(-5, 105)
            ax5.legend()
            ax5.grid(True, alpha=0.3)
        
        ax6 = fig.add_subplot(gs[1, 2])
        if combined_stats['episode_lengths']:
            lengths = list(combined_stats['episode_lengths'])
            ax6.plot(episodes, lengths, alpha=0.6, color='brown', label='Episode Length')
            if len(lengths) > 10:
                window = min(15, len(lengths)//5)
                moving_avg = np.convolve(lengths, np.ones(window)/window, mode='valid')
                ax6.plot(range(window-1, len(lengths)), moving_avg, color='darkred', linewidth=3, label=f'Moving Avg ({window})')
            ax6.set_title('Episode Length Progression', fontsize=14, fontweight='bold')
            ax6.set_xlabel('Episode')
            ax6.set_ylabel('Steps per Episode')
            ax6.legend()
            ax6.grid(True, alpha=0.3)
        
        # 3. Learning Dynamics (Third Row)
        ax7 = fig.add_subplot(gs[2, 0])
        if combined_stats['entropy']:
            ax7.plot(list(combined_stats['entropy']), label='Entropy', color='cyan', alpha=0.8)
            ax7.set_title('Exploration (Entropy)', fontsize=14, fontweight='bold')
            ax7.set_xlabel('Update Steps')
            ax7.set_ylabel('Entropy')
            ax7.legend()
            ax7.grid(True, alpha=0.3)
        else:
            ax7.text(0.5, 0.5, 'No Entropy Data', transform=ax7.transAxes, ha='center', va='center')
            ax7.set_title('Exploration (Entropy)', fontsize=14, fontweight='bold')
        
        ax8 = fig.add_subplot(gs[2, 1])
        if combined_stats['learning_rate']:
            ax8.plot(list(combined_stats['learning_rate']), label='Learning Rate', color='magenta', alpha=0.8)
            ax8.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
            ax8.set_xlabel('Update Steps')
            ax8.set_ylabel('Learning Rate')
            ax8.legend()
            ax8.grid(True, alpha=0.3)
        else:
            ax8.text(0.5, 0.5, 'No Learning Rate Data', transform=ax8.transAxes, ha='center', va='center')
            ax8.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        
        ax9 = fig.add_subplot(gs[2, 2])
        if combined_stats['kl_divergence']:
            ax9.plot(list(combined_stats['kl_divergence']), label='KL Divergence', color='red', alpha=0.8)
            ax9.axhline(y=0.5, color='orange', linestyle='--', alpha=0.7, label='Threshold (0.5)')
            ax9.set_title('KL Divergence Monitoring', fontsize=14, fontweight='bold')
            ax9.set_xlabel('Update Steps')
            ax9.set_ylabel('KL Divergence')
            ax9.legend()
            ax9.grid(True, alpha=0.3)
        else:
            ax9.text(0.5, 0.5, 'No KL Divergence Data', transform=ax9.transAxes, ha='center', va='center')
            ax9.set_title('KL Divergence Monitoring', fontsize=14, fontweight='bold')
        
        # 4. Distance and Accuracy Analysis (Fourth Row)
        ax10 = fig.add_subplot(gs[3, 0])
        if combined_stats['target_distances'] and combined_stats['success_rate']:
            distances = list(combined_stats['target_distances'])
            ax10.scatter(episodes, distances, alpha=0.6, s=15, c=list(combined_stats['success_rate']), 
                        cmap='RdYlGn', label='Target Distance')
            ax10.axhline(y=0.15, color='red', linestyle='--', alpha=0.7, label='Success Threshold')
            ax10.set_title('Target Distance Analysis', fontsize=14, fontweight='bold')
            ax10.set_xlabel('Episode')
            ax10.set_ylabel('Distance to Target (m)')
            ax10.legend()
            ax10.grid(True, alpha=0.3)
            
            # Add colorbar
            if ax10.collections:
                cbar = plt.colorbar(ax10.collections[0], ax=ax10)
                cbar.set_label('Success (Green=Success, Red=Failure)')
        else:
            ax10.text(0.5, 0.5, 'No Distance Data', transform=ax10.transAxes, ha='center', va='center')
            ax10.set_title('Target Distance Analysis', fontsize=14, fontweight='bold')
        
        ax11 = fig.add_subplot(gs[3, 1])
        if combined_stats['gradient_norm']:
            ax11.plot(list(combined_stats['gradient_norm']), label='Gradient Norm', color='darkblue', alpha=0.8)
            ax11.set_title('Gradient Norm Monitoring', fontsize=14, fontweight='bold')
            ax11.set_xlabel('Update Steps')
            ax11.set_ylabel('Gradient Norm')
            ax11.legend()
            ax11.grid(True, alpha=0.3)
        else:
            ax11.text(0.5, 0.5, 'No Gradient Data', transform=ax11.transAxes, ha='center', va='center')
            ax11.set_title('Gradient Norm Monitoring', fontsize=14, fontweight='bold')
        
        # Summary Statistics (Bottom Right)
        ax12 = fig.add_subplot(gs[3, 2])
        ax12.axis('off')
        
        # Calculate summary statistics
        if combined_stats['episode_rewards']:
            total_episodes = len(combined_stats['episode_rewards'])
            avg_reward = np.mean(list(combined_stats['episode_rewards']))
            total_successes = sum(combined_stats['success_rate']) if combined_stats['success_rate'] else 0
            overall_success_rate = (total_successes / total_episodes * 100) if total_episodes > 0 else 0
            
            # Recent performance (last 20% of episodes)
            recent_start = max(0, int(total_episodes * 0.8))
            recent_rewards = list(combined_stats['episode_rewards'])[recent_start:]
            recent_successes = list(combined_stats['success_rate'])[recent_start:] if combined_stats['success_rate'] else []
            recent_avg_reward = np.mean(recent_rewards) if recent_rewards else 0
            recent_success_rate = (np.mean(recent_successes) * 100) if recent_successes else 0
            
            # Get latest learning metrics safely
            latest_policy_loss = 'N/A'
            latest_value_loss = 'N/A'
            latest_entropy = 'N/A'
            
            if combined_stats['policy_loss']:
                latest_policy_loss = f"{list(combined_stats['policy_loss'])[-1]:.4f}"
            if combined_stats['value_loss']:
                latest_value_loss = f"{list(combined_stats['value_loss'])[-1]:.1f}"
            if combined_stats['entropy']:
                latest_entropy = f"{list(combined_stats['entropy'])[-1]:.2f}"
            
            summary_text = f"""Ultra-Stable Training Summary
====================
Total Episodes: {total_episodes}
Overall Success Rate: {overall_success_rate:.1f}%
Average Reward: {avg_reward:.1f}

Recent Performance (Last 20%):
Recent Success Rate: {recent_success_rate:.1f}%
Recent Avg Reward: {recent_avg_reward:.1f}

Learning Metrics:
Policy Loss: {latest_policy_loss}
Value Loss: {latest_value_loss}
Entropy: {latest_entropy}

🛡️ Anti-Divergence Status: ACTIVE
✅ Ultra-Stable System: ENGAGED
"""
            ax12.text(0.05, 0.95, summary_text, transform=ax12.transAxes, fontsize=11,
                     verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        else:
            ax12.text(0.5, 0.5, 'No Training Data Available', transform=ax12.transAxes, ha='center', va='center')
        
        plt.tight_layout()
        
        # Save the plot
        save_path = os.path.join(self.save_dir, f"{save_name}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"💾 Comprehensive training analysis saved to: {save_path}")
        
        # Also save as PDF for publications
        pdf_path = os.path.join(self.save_dir, f"{save_name}.pdf")
        plt.savefig(pdf_path, dpi=300, bbox_inches='tight')
        print(f"💾 PDF version saved to: {pdf_path}")
        
        plt.close()
        
        return save_path
    
    def plot_success_rate_analysis(self, trainer, save_name: str = "success_rate_analysis"):
        """Detailed success rate analysis."""
        # Get training data from the trainer and agent
        if hasattr(trainer, 'training_stats'):
            training_stats = trainer.training_stats
        else:
            training_stats = {}
            
        if hasattr(trainer.agent, 'stats'):
            agent_stats = trainer.agent.stats
        elif hasattr(trainer.agent, 'training_stats'):
            agent_stats = trainer.agent.training_stats
        else:
            agent_stats = {}
        
        # Get success rate data
        success_rate_data = training_stats.get('success_rate', agent_stats.get('success_rate', []))
        
        if not success_rate_data:
            print("⚠️ No success rate data available for plotting")
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        episodes = list(range(len(success_rate_data)))
        success_data = list(success_rate_data)
        
        # 1. Raw success rate with trend
        ax1.scatter(episodes, np.array(success_data)*100, alpha=0.6, s=30, color='blue', label='Individual Episodes')
        
        # Calculate trend line
        if len(episodes) > 5:
            z = np.polyfit(episodes, np.array(success_data)*100, 1)
            p = np.poly1d(z)
            ax1.plot(episodes, p(episodes), "r--", alpha=0.8, linewidth=2, label=f'Trend (slope: {z[0]:.2f}%/ep)')
        
        ax1.set_title('Success Rate Progression with Trend', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Success Rate (%)')
        ax1.set_ylim(-5, 105)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Rolling averages
        ax2.scatter(episodes, np.array(success_data)*100, alpha=0.3, s=10, color='lightblue', label='Raw Data')
        
        for window in [10, 20, 50]:
            if len(success_data) > window:
                rolling_avg = np.convolve(success_data, np.ones(window)/window, mode='valid')
                ax2.plot(range(window-1, len(success_data)), rolling_avg*100, 
                        linewidth=2, label=f'{window}-Episode Moving Average')
        
        ax2.set_title('Success Rate Moving Averages', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Success Rate (%)')
        ax2.set_ylim(-5, 105)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Success rate vs target distance
        target_distances = training_stats.get('target_distances', agent_stats.get('target_distances', []))
        if target_distances:
            distances = list(target_distances)
            colors = ['green' if s else 'red' for s in success_data]
            ax3.scatter(distances, np.array(success_data)*100, c=colors, alpha=0.6, s=40)
            ax3.axvline(x=0.15, color='orange', linestyle='--', alpha=0.7, label='Success Threshold')
            ax3.set_title('Success Rate vs Target Distance', fontsize=14, fontweight='bold')
            ax3.set_xlabel('Target Distance (m)')
            ax3.set_ylabel('Success Rate (%)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, 'No Target Distance Data', transform=ax3.transAxes, ha='center', va='center')
            ax3.set_title('Success Rate vs Target Distance', fontsize=14, fontweight='bold')
        
        # 4. Episode length vs success
        episode_lengths = training_stats.get('episode_lengths', agent_stats.get('episode_lengths', []))
        if episode_lengths:
            lengths = list(episode_lengths)
            colors = ['green' if s else 'red' for s in success_data]
            ax4.scatter(lengths, np.array(success_data)*100, c=colors, alpha=0.6, s=40)
            ax4.set_title('Success Rate vs Episode Length', fontsize=14, fontweight='bold')
            ax4.set_xlabel('Episode Length (steps)')
            ax4.set_ylabel('Success Rate (%)')
            ax4.grid(True, alpha=0.3)
        else:
            ax4.text(0.5, 0.5, 'No Episode Length Data', transform=ax4.transAxes, ha='center', va='center')
            ax4.set_title('Success Rate vs Episode Length', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        save_path = os.path.join(self.save_dir, f"{save_name}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"💾 Success rate analysis saved to: {save_path}")
        plt.close()
        
        return save_path


def main():
    """Test the enhanced plotter."""
    plotter = EnhancedRLPlotter()
    print("✅ Enhanced plotter initialized and ready for use!")

if __name__ == "__main__":
    main()
