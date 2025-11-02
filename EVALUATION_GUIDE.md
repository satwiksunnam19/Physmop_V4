# Enhanced Evaluation Guide for PhysMop with Physics Constraints

This guide explains how to evaluate your physics-enhanced motion prediction model.

## What's New in the Evaluation

Your enhanced evaluation now includes:

### ✅ Fixed Bugs
1. **Line 104 in evaluator.py** - Fixed gt_pose being overwritten with acceleration
2. **Line 110 in evaluator.py** - Fixed return value unpacking mismatch

### ✅ New Metrics

#### 1. **Energy Conservation Error**
- Measures how well predictions maintain constant energy over time
- Formula: `mean(|E(t+1) - E(t)|)` across all timesteps
- **Lower is better** (conservation means E should be constant)
- Computed for both data-driven and physics branches

#### 2. **Momentum Conservation Error**
- Measures how well predictions maintain constant momentum over time
- Formula: `mean(|p(t+1) - p(t)|)` across all timesteps
- **Lower is better** (conservation means p should be constant)
- Computed for both data-driven and physics branches

#### 3. **Fusion Weight Analysis**
- Shows how the model balances physics vs data-driven predictions
- Range: 0 (full physics) to 1 (full data)
- Includes: mean, std, min, max, distribution

### ✅ New Visualizations

The evaluation automatically generates:

1. **evaluation_plots.png** - 6-panel comprehensive visualization:
   - Temporal evolution of MPJPE (all 3 methods)
   - Improvement percentage over time
   - Energy conservation comparison
   - Momentum conservation comparison
   - Fusion weight distribution
   - Overall performance summary

2. **fusion_weight_evolution.png** - Shows how fusion weights change over prediction horizon

---

## How to Run Evaluation

### Basic Usage

```bash
python eval.py --checkpoint path/to/your/checkpoint.pth
```

### What Happens

1. Loads your trained model from checkpoint
2. Evaluates on test datasets (defined in `config.py`)
3. Computes all metrics (MPJPE, acceleration, energy, momentum)
4. Generates visualization plots
5. Saves results to `eval/[DATASET_NAME]/`

### Output Files

```
eval/
└── AMASS/  (or H36M, 3DPW, etc.)
    ├── results.npz              # All numerical results
    ├── evaluation_plots.png     # Main visualization
    └── fusion_weight_evolution.png  # Weight analysis
```

---

## Understanding the Output

### Console Output

You'll see output like this:

```
================================================================================
*** EVALUATION RESULTS: AMASS ***
================================================================================

--- Position Error (MPJPE) Over Time ---

Time 80ms (Frame 2):
  Data:    45.2mm
  Physics: 48.1mm
  Fusion:  44.8mm
  ✓ Fusion is BEST (0.9% better than data-only)

Time 960ms (Frame 24):
  Data:    145.2mm
  Physics: 128.7mm
  Fusion:  118.3mm
  ✓ Fusion is BEST (18.5% better than data-only)

--- Acceleration Error (Smoothness) ---
  Data:    23.4
  Physics: 18.2
  Fusion:  16.7

--- Physics Conservation Errors ---

Energy Conservation Error (lower = better):
  Data-driven:  0.1234
  Physics-driven: 0.0567
  ✓ Physics improves energy conservation by 54.1%

Momentum Conservation Error (lower = better):
  Data-driven:  0.0891
  Physics-driven: 0.0423
  ✓ Physics improves momentum conservation by 52.5%

--- Fusion Weight Analysis ---
  Mean weight: 0.342
  Std weight:  0.128
  Min weight:  0.089
  Max weight:  0.756
  (weight_t=0: full physics, weight_t=1: full data)

================================================================================
SUMMARY
================================================================================
Overall MPJPE (prediction frames only):
  Data:    78.5mm
  Physics: 72.3mm
  Fusion:  68.1mm
  ✓✓ Fusion improves over data-only by 13.2%
================================================================================
```

### What to Look For

#### ✅ Signs Your Physics Enhancements Are Working:

1. **MPJPE**: Fusion should beat data-only, especially at later frames
   - Early frames: Small difference (all methods good)
   - Later frames: Larger gap (physics prevents drift)

2. **Conservation Errors**: Physics should have much lower errors
   - Energy: 30-60% improvement typical
   - Momentum: 30-60% improvement typical

3. **Acceleration**: Fusion should be smoothest (lowest value)

4. **Fusion Weights**: Should show meaningful variation
   - Not always 0 or always 1 (that means fusion isn't learning)
   - Mean around 0.3-0.7 is good (balancing both branches)

#### ❌ Red Flags (Physics Not Helping):

1. Fusion worse than data-only at all time horizons
2. Energy/momentum errors not lower with physics
3. Fusion weights stuck at 0 or 1 (not learning to blend)
4. Higher acceleration error with fusion

---

## Analyzing the Plots

### Plot 1: Temporal Evolution
- **X-axis**: Frame number
- **Y-axis**: MPJPE (mm)
- **Look for**: Fusion line should be lowest, especially at later frames
- **Good sign**: Gap between data and fusion widens over time

### Plot 2: Improvement Percentage
- **X-axis**: Frame number
- **Y-axis**: % improvement of fusion over data-only
- **Look for**: Positive values (green region)
- **Good sign**: Improvement increases at later frames

### Plot 3 & 4: Conservation Comparison
- **Shows**: Bar chart comparing data vs physics
- **Look for**: Physics bar significantly lower than data
- **Good sign**: 30%+ improvement in conservation

### Plot 5: Fusion Weight Distribution
- **Shows**: Histogram of fusion weights
- **Look for**: Spread across range, not concentrated at extremes
- **Good sign**: Mean around 0.3-0.7

### Plot 6: Summary
- **Shows**: Text summary of all key metrics
- **Look for**: Overall improvement percentages

---

## Results Data (results.npz)

The `.npz` file contains all raw data:

```python
import numpy as np

# Load results
data = np.load('eval/AMASS/results.npz')

# Access arrays
mpjpe_data = data['mpjpe_data']  # Shape: [N_samples, total_length]
mpjpe_physics = data['mpjpe_physics']
mpjpe_fusion = data['mpjpe_fusion']
accel_data = data['accel_data']
energy_conservation_data = data['energy_conservation_data']  # NEW!
momentum_conservation_data = data['momentum_conservation_data']  # NEW!
fusion_weights = data['fusion_weights']  # NEW!
```

---

## Troubleshooting

### Error: "too many values to unpack"
- **Cause**: Mismatch in return values
- **Fixed**: This has been corrected in evaluator.py line 110

### Error: "NaN in conservation metrics"
- **Cause**: Division by zero or invalid physics computation
- **Check**: Look at pred_jactuation and pred_C values during forward pass

### Plots look weird
- **Check**: Are there outliers in your predictions?
- **Try**: Look at individual sequences to debug

### Conservation errors are very high
- **Expected**: This is okay early in training
- **Check**: Compare data vs physics - physics should still be better

---

## Comparison with Original Evaluation

### Before (Original):
```
✓ MPJPE at specific time points
✓ Acceleration error
✗ No physics metrics
✗ No temporal plots
✗ No fusion analysis
```

### After (Enhanced):
```
✓ MPJPE at specific time points
✓ MPJPE temporal evolution
✓ Acceleration error
✓ Energy conservation ← NEW!
✓ Momentum conservation ← NEW!
✓ Fusion weight analysis ← NEW!
✓ Comprehensive visualizations ← NEW!
✓ Improvement tracking ← NEW!
```

---

## Tips for Paper/Report

When reporting results, include:

1. **Table**: MPJPE at key time points (80ms, 320ms, 960ms)
2. **Figure**: Temporal evolution plot (Plot 1)
3. **Table**: Conservation errors comparison
4. **Discussion**:
   - How does fusion improve over baselines?
   - Does physics help more at longer horizons? (should say yes!)
   - Are conservation laws better enforced? (should say yes!)
   - What's the fusion strategy? (analyze weights)

---

## Next Steps

After evaluation, you can:

1. **Ablation Studies**: Train variants (data-only, physics-only, fusion)
2. **Hyperparameter Tuning**: Adjust loss weights based on conservation errors
3. **Failure Analysis**: Find sequences where fusion fails
4. **Out-of-Distribution**: Test on different datasets

---

## Questions?

Common questions:

**Q: What if fusion is worse than data-only?**
A: Check if physics constraints are too strong. Try reducing momentum_loss_weight and energy_loss_weight in training.

**Q: What if conservation errors are still high?**
A: This is expected! Real human motion isn't perfectly conserved (ground contact, etc.). The key is that physics should be BETTER than data-only.

**Q: What if fusion weights are always ~0 or ~1?**
A: The fusion network isn't learning. Check fusion_weight_reg_loss_weight - might be too high.

**Q: How do I compare with other methods?**
A: Run eval.py on different checkpoints and compare results.npz files.

---

## Summary

Your enhanced evaluation now provides:
- ✅ Standard metrics (MPJPE, acceleration)
- ✅ Physics-specific metrics (energy, momentum conservation)
- ✅ Temporal analysis (how does error evolve?)
- ✅ Fusion analysis (how does the model blend predictions?)
- ✅ Comprehensive visualizations
- ✅ All results saved for further analysis

This gives you a complete picture of whether your physics enhancements actually help!
