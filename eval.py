import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import numpy as np
import os
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments

from dataset.base_dataset_test import BaseDataset_test

from models.evaluator import evaluator
from models.PhysMop import PhysMoP
from models.humanmodel import SMPL, SMPLH

from utils.utils import compute_errors, batch_roteulerSMPL, remove_singlular_batch

import config
import constants

def run_evaluation(evaluator_ode, checkpoint, restart, batch_size, seqlen=16):
    """Run evaluation on the datasets and metrics we report in the paper. """

    logpath = os.path.join(checkpoint.split('checkpoints')[0])
    logpath = os.path.join(logpath, 'eval')
    if not os.path.exists(logpath):
        os.makedirs(logpath)

    # Load SMPL model
    smpl = SMPL(device=device)
    smplh_m = SMPLH(gender='male', device=device)
    smplh_f = SMPLH(gender='female', device=device)

    datasetname = [i for i in config.DATASET_FOLDERS_TEST.keys()]
    evaluation = {}

    for ds in datasetname:
        print('Evaluating: ' + ds)
        filepath = os.path.join(logpath, ds)
        if not os.path.exists(filepath):
            os.makedirs(filepath)

        # Create dataloader for the dataset
        data_loader = DataLoader(dataset=BaseDataset_test(ds, config.DATASET_FOLDERS_TEST, config.hist_length),
                                batch_size=batch_size,
                                shuffle=False,
                                num_workers=8)
        N_dataset = len(BaseDataset_test(ds, config.DATASET_FOLDERS_TEST, config.hist_length))
        N = N_dataset 

        mpjpe_data = np.zeros([N, config.total_length])
        mpjpe_physics = np.zeros([N, config.total_length])
        mpjpe_fusion = np.zeros([N, config.total_length])

        accl_data = []
        accl_physics = []
        accl_fusion = []

        energy_conservation_data_all = []
        momentum_conservation_data_all = []
        energy_conservation_physics_all = []
        momentum_conservation_physics_all = []
        fusion_weights_all = []

        time_idx = [1, 3, 7, 9, 13, 17, 21, 24]

        img_paths_all = []
        process_size = batch_size * seqlen
        with torch.no_grad():
            im = 0
            for step, batch in enumerate(tqdm(data_loader, desc='Eval', total=len(data_loader))):
                # Get ground truth annotations from the batch
                input_batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k,v in batch.items()}
                batch_size_s = input_batch['q'].shape[0]
                process_size_s = batch_size_s * seqlen

                _, eval_metrics = evaluator_ode.forward(input_batch, 'torch')
                error_test_data, error_test_physics, error_test_fusion, error_accel_data, error_accel_physics, error_accel_fusion, _, _, fusion_weights, energy_cons_data, momentum_cons_data, energy_cons_physics, momentum_cons_physics = eval_metrics

                mpjpe_data[step * batch_size :step * batch_size + batch_size_s] = error_test_data
                mpjpe_physics[step * batch_size :step * batch_size + batch_size_s] = error_test_physics
                mpjpe_fusion[step * batch_size :step * batch_size + batch_size_s] = error_test_fusion

                accl_data.append(error_accel_data)
                accl_physics.append(error_accel_physics)
                accl_fusion.append(error_accel_fusion)

                energy_conservation_data_all.append(energy_cons_data)
                momentum_conservation_data_all.append(momentum_cons_data)
                energy_conservation_physics_all.append(energy_cons_physics)
                momentum_conservation_physics_all.append(momentum_cons_physics)
                fusion_weights_all.append(fusion_weights)

        # Aggregate conservation metrics
        energy_conservation_data_all = np.concatenate(energy_conservation_data_all)
        momentum_conservation_data_all = np.concatenate(momentum_conservation_data_all)
        energy_conservation_physics_all = np.concatenate(energy_conservation_physics_all)
        momentum_conservation_physics_all = np.concatenate(momentum_conservation_physics_all)
        fusion_weights_all = np.concatenate(fusion_weights_all)

        # Compute acceleration metrics
        accl_data = np.concatenate(accl_data, axis=0)[config.hist_length:]
        accl_physics = np.concatenate(accl_physics, axis=0)[config.hist_length:]
        accl_fusion = np.concatenate(accl_fusion, axis=0)[config.hist_length:]

        print('=' * 80)
        print('*** EVALUATION RESULTS: %s ***' % ds)
        print('=' * 80)
        print()

        # 1. Position Error (MPJPE) at different time horizons
        print('--- Position Error (MPJPE) Over Time ---')
        print()
        for idx in time_idx:
            print('Time %dms (Frame %d):' % ((idx+1)*40, idx+1))
            mpjpe_d = mpjpe_data.mean(axis=0)[idx+config.hist_length]
            mpjpe_p = mpjpe_physics.mean(axis=0)[idx+config.hist_length]
            mpjpe_f = mpjpe_fusion.mean(axis=0)[idx+config.hist_length]
            print('  Data:    %.1fmm' % mpjpe_d)
            print('  Physics: %.1fmm' % mpjpe_p)
            print('  Fusion:  %.1fmm' % mpjpe_f)

            # Show improvement
            improvement_over_data = ((mpjpe_d - mpjpe_f) / mpjpe_d) * 100
            best = min(mpjpe_d, mpjpe_p, mpjpe_f)
            if abs(mpjpe_f - best) < 0.1:
                print('  ✓ Fusion is BEST (%.1f%% better than data-only)' % improvement_over_data)
            print()

        # 2. Acceleration Error
        print('--- Acceleration Error (Smoothness) ---')
        print('  Data:    %.1f' % np.mean(accl_data))
        print('  Physics: %.1f' % np.mean(accl_physics))
        print('  Fusion:  %.1f' % np.mean(accl_fusion))
        print()

        # 3. Physics Conservation Metrics (NEW!)
        print('--- Physics Conservation Errors ---')
        print()
        print('Energy Conservation Error (lower = better):')
        print('  Data-driven:  %.4f' % np.mean(energy_conservation_data_all))
        print('  Physics-driven: %.4f' % np.mean(energy_conservation_physics_all))
        if np.mean(energy_conservation_physics_all) < np.mean(energy_conservation_data_all):
            improvement = ((np.mean(energy_conservation_data_all) - np.mean(energy_conservation_physics_all)) / np.mean(energy_conservation_data_all)) * 100
            print('  ✓ Physics improves energy conservation by %.1f%%' % improvement)
        print()

        print('Momentum Conservation Error (lower = better):')
        print('  Data-driven:  %.4f' % np.mean(momentum_conservation_data_all))
        print('  Physics-driven: %.4f' % np.mean(momentum_conservation_physics_all))
        if np.mean(momentum_conservation_physics_all) < np.mean(momentum_conservation_data_all):
            improvement = ((np.mean(momentum_conservation_data_all) - np.mean(momentum_conservation_physics_all)) / np.mean(momentum_conservation_data_all)) * 100
            print('  ✓ Physics improves momentum conservation by %.1f%%' % improvement)
        print()

        # 4. Fusion Weight Analysis (NEW!)
        print('--- Fusion Weight Analysis ---')
        print('  Mean weight: %.3f' % np.mean(fusion_weights_all))
        print('  Std weight:  %.3f' % np.std(fusion_weights_all))
        print('  Min weight:  %.3f' % np.min(fusion_weights_all))
        print('  Max weight:  %.3f' % np.max(fusion_weights_all))
        print('  (weight_t=0: full physics, weight_t=1: full data)')
        print()

        # 5. Summary
        print('=' * 80)
        print('SUMMARY')
        print('=' * 80)
        overall_mpjpe_data = mpjpe_data[:, config.hist_length:].mean()
        overall_mpjpe_physics = mpjpe_physics[:, config.hist_length:].mean()
        overall_mpjpe_fusion = mpjpe_fusion[:, config.hist_length:].mean()
        print('Overall MPJPE (prediction frames only):')
        print('  Data:    %.1fmm' % overall_mpjpe_data)
        print('  Physics: %.1fmm' % overall_mpjpe_physics)
        print('  Fusion:  %.1fmm' % overall_mpjpe_fusion)
        if overall_mpjpe_fusion < overall_mpjpe_data:
            improvement = ((overall_mpjpe_data - overall_mpjpe_fusion) / overall_mpjpe_data) * 100
            print('  ✓✓ Fusion improves over data-only by %.1f%%' % improvement)
        print('=' * 80)
        print()

        # Save comprehensive results
        np.savez(os.path.join(filepath, 'results.npz'),
                 mpjpe_data=mpjpe_data,
                 mpjpe_physics=mpjpe_physics,
                 mpjpe_fusion=mpjpe_fusion,
                 accel_data=accl_data,
                 accel_physics=accl_physics,
                 accel_fusion=accl_fusion,
                 energy_conservation_data=energy_conservation_data_all,
                 momentum_conservation_data=momentum_conservation_data_all,
                 energy_conservation_physics=energy_conservation_physics_all,
                 momentum_conservation_physics=momentum_conservation_physics_all,
                 fusion_weights=fusion_weights_all)

        # Generate visualization plots
        print('Generating visualization plots...')
        create_evaluation_plots(filepath, mpjpe_data, mpjpe_physics, mpjpe_fusion,
                               energy_conservation_data_all, momentum_conservation_data_all,
                               energy_conservation_physics_all, momentum_conservation_physics_all,
                               fusion_weights_all, ds)
        print('Plots saved to: %s' % filepath)
        print()

def create_evaluation_plots(save_dir, mpjpe_data, mpjpe_physics, mpjpe_fusion,
                            energy_data, momentum_data, energy_physics, momentum_physics,
                            fusion_weights, dataset_name):
    """
    Create comprehensive visualization plots for evaluation results.
    """
    # Create figure with multiple subplots
    fig = plt.figure(figsize=(16, 10))

    # 1. Temporal Evolution of MPJPE
    ax1 = plt.subplot(2, 3, 1)
    frames = np.arange(config.hist_length, config.total_length)
    mpjpe_data_mean = mpjpe_data.mean(axis=0)[config.hist_length:]
    mpjpe_physics_mean = mpjpe_physics.mean(axis=0)[config.hist_length:]
    mpjpe_fusion_mean = mpjpe_fusion.mean(axis=0)[config.hist_length:]

    ax1.plot(frames, mpjpe_data_mean, 'b-', linewidth=2, label='Data-driven', marker='o', markersize=4)
    ax1.plot(frames, mpjpe_physics_mean, 'r-', linewidth=2, label='Physics', marker='s', markersize=4)
    ax1.plot(frames, mpjpe_fusion_mean, 'g-', linewidth=2, label='Fusion', marker='^', markersize=4)
    ax1.axvline(x=config.hist_length, color='k', linestyle='--', alpha=0.3, label='Prediction start')
    ax1.set_xlabel('Frame', fontsize=11)
    ax1.set_ylabel('MPJPE (mm)', fontsize=11)
    ax1.set_title('Position Error Over Time', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Error Improvement Over Baseline
    ax2 = plt.subplot(2, 3, 2)
    improvement = ((mpjpe_data_mean - mpjpe_fusion_mean) / mpjpe_data_mean) * 100
    ax2.plot(frames, improvement, 'g-', linewidth=2)
    ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax2.fill_between(frames, 0, improvement, where=(improvement >= 0), alpha=0.3, color='g', label='Improvement')
    ax2.fill_between(frames, 0, improvement, where=(improvement < 0), alpha=0.3, color='r', label='Degradation')
    ax2.set_xlabel('Frame', fontsize=11)
    ax2.set_ylabel('Improvement (%)', fontsize=11)
    ax2.set_title('Fusion Improvement over Data-Only', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Energy Conservation Comparison
    ax3 = plt.subplot(2, 3, 3)
    conservation_comparison = [np.mean(energy_data), np.mean(energy_physics)]
    bars = ax3.bar(['Data-driven', 'Physics'], conservation_comparison, color=['blue', 'red'], alpha=0.7)
    ax3.set_ylabel('Energy Conservation Error', fontsize=11)
    ax3.set_title('Energy Conservation Comparison', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)

    # 4. Momentum Conservation Comparison
    ax4 = plt.subplot(2, 3, 4)
    momentum_comparison = [np.mean(momentum_data), np.mean(momentum_physics)]
    bars = ax4.bar(['Data-driven', 'Physics'], momentum_comparison, color=['blue', 'red'], alpha=0.7)
    ax4.set_ylabel('Momentum Conservation Error', fontsize=11)
    ax4.set_title('Momentum Conservation Comparison', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)

    # 5. Fusion Weight Distribution
    ax5 = plt.subplot(2, 3, 5)
    ax5.hist(fusion_weights.flatten(), bins=50, color='purple', alpha=0.7, edgecolor='black')
    ax5.axvline(x=np.mean(fusion_weights), color='r', linestyle='--', linewidth=2, label=f'Mean: {np.mean(fusion_weights):.3f}')
    ax5.set_xlabel('Fusion Weight', fontsize=11)
    ax5.set_ylabel('Frequency', fontsize=11)
    ax5.set_title('Fusion Weight Distribution\n(0=physics, 1=data)', fontsize=12, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')

    # 6. Overall Performance Summary
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')

    # Calculate overall statistics
    overall_mpjpe_data = mpjpe_data[:, config.hist_length:].mean()
    overall_mpjpe_physics = mpjpe_physics[:, config.hist_length:].mean()
    overall_mpjpe_fusion = mpjpe_fusion[:, config.hist_length:].mean()
    improvement_pct = ((overall_mpjpe_data - overall_mpjpe_fusion) / overall_mpjpe_data) * 100
    energy_improvement = ((np.mean(energy_data) - np.mean(energy_physics)) / np.mean(energy_data)) * 100
    momentum_improvement = ((np.mean(momentum_data) - np.mean(momentum_physics)) / np.mean(momentum_data)) * 100

    summary_text = f"""
    EVALUATION SUMMARY
    Dataset: {dataset_name}
    ═══════════════════════════════════

    Overall MPJPE:
      • Data-driven:  {overall_mpjpe_data:.1f} mm
      • Physics:      {overall_mpjpe_physics:.1f} mm
      • Fusion:       {overall_mpjpe_fusion:.1f} mm

    Improvements:
      ✓ Position: {improvement_pct:+.1f}%
      ✓ Energy:   {energy_improvement:+.1f}%
      ✓ Momentum: {momentum_improvement:+.1f}%

    Fusion Weight:
      • Mean: {np.mean(fusion_weights):.3f}
      • Std:  {np.std(fusion_weights):.3f}
    """

    ax6.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
            verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'evaluation_plots.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # Create a second figure for fusion weight evolution over time (if applicable)
    if fusion_weights.ndim > 1 and fusion_weights.shape[1] > 1:
        fig2, ax = plt.subplots(figsize=(12, 6))
        fusion_weights_mean = fusion_weights.mean(axis=0)
        fusion_weights_std = fusion_weights.std(axis=0)
        time_steps = np.arange(len(fusion_weights_mean))

        ax.plot(time_steps, fusion_weights_mean, 'b-', linewidth=2, label='Mean weight')
        ax.fill_between(time_steps, fusion_weights_mean - fusion_weights_std,
                       fusion_weights_mean + fusion_weights_std, alpha=0.3, label='±1 std')
        ax.axhline(y=0.5, color='k', linestyle='--', alpha=0.5, label='Equal weighting')
        ax.set_xlabel('Prediction Timestep', fontsize=12)
        ax.set_ylabel('Fusion Weight', fontsize=12)
        ax.set_title('Fusion Weight Evolution Over Prediction Horizon', fontsize=13, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-0.05, 1.05)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'fusion_weight_evolution.png'), dpi=150, bbox_inches='tight')
        plt.close()

# Define command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', default=None, help='Path to network checkpoint')

if __name__ == '__main__':

    args = parser.parse_args()

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    evaluator_ode = evaluator(checkpoint_path=args.checkpoint)

    # Run evaluation
    run_evaluation(evaluator_ode, args.checkpoint, False, batch_size=224, seqlen=config.total_length)
