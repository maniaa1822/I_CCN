#!/usr/bin/env python3
"""
Model validation script for hyperelastic neural networks.
Loads trained models and compares predictions against experimental data.
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pickle
import pandas as pd
from pathlib import Path
import argparse

from pytorch_hyperelastic import HyperelasticNN, PhysicsInformedLoss
from mechanics import compute_nominal_stress
from visualization import plot_nominal_stress_vs_stretch

# Set device and default dtype
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_default_dtype(torch.float64)


def load_model(model_path, architecture):
    """Load a trained PyTorch model."""
    model = HyperelasticNN(architecture).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint['norm_factors']


def load_experimental_data(csv_path):
    """Load experimental data from CSV file."""
    if not Path(csv_path).exists():
        return None, None

    data = pd.read_csv(csv_path)
    F11 = data['F11'].values  # Deformation gradient component
    P11 = data['P11'].values  # Nominal stress component
    return F11, P11


def predict_stress_strain(model, norm_factors, stretch_range):
    """Predict stress-strain curve for a given stretch range."""

    # Convert stretch to deformation gradient for uniaxial tension
    F = np.zeros([len(stretch_range), 3, 3])
    F[:, 0, 0] = stretch_range  # λ1
    F[:, 1, 1] = 1.0           # λ2 = 1 (uniaxial)
    F[:, 2, 2] = 1.0/stretch_range  # λ3 = 1/λ1 (incompressible)

    # Compute strain invariants
    FT = np.transpose(F, axes=[0, 2, 1])
    C = np.einsum('...ik,...kj->...ij', FT, F)
    I1 = C.trace(axis1=1, axis2=2)
    I2 = 0.5*(I1**2 - np.trace(np.einsum("...ij,...jk->...ik", C, C), axis1=1, axis2=2))

    # Normalize invariants
    I1norm = (I1 - norm_factors["meanI1"]) / norm_factors["stdI1"]
    I2norm = (I2 - norm_factors["meanI2"]) / norm_factors["stdI2"]

    # Prepare inputs
    inputs = np.array([I1norm, I2norm]).transpose()
    inputs_tensor = torch.from_numpy(inputs).to(device)

    # Predict using model
    with torch.no_grad():
        y_pred = model(inputs_tensor)

    # Convert back to stress using physics-informed approach
    y_pred_np = y_pred.cpu().numpy()

    # Compute stress (simplified for uniaxial tension)
    # This uses the same physics as in the training loss
    impose_convexity = True  # Assuming convexity was used
    if impose_convexity:
        d1 = y_pred_np[:, 1]**2 * norm_factors["stdPsi"] / norm_factors["stdI1"]
        d2 = y_pred_np[:, 2]**2 * norm_factors["stdPsi"] / norm_factors["stdI2"]
    else:
        d1 = y_pred_np[:, 1] * norm_factors["stdPsi"] / norm_factors["stdI1"]
        d2 = y_pred_np[:, 2] * norm_factors["stdPsi"] / norm_factors["stdI2"]

    # For uniaxial tension: P11 = F11 * S11, where S11 = 2*(d1 + d2*(I1-λ3²))
    # Simplified nominal stress calculation
    P11_pred = 2 * stretch_range * (d1 + d2 * (I1 - 1.0/stretch_range**2))

    return P11_pred


def validate_single_model(model_dir, dataset_name, architecture=[2, 4, 3]):
    """Validate a single trained model against experimental data."""

    # Model files
    model_path = model_dir / f"{dataset_name}_{model_dir.name}.pth"

    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return None

    # Load model
    print(f"Loading model: {model_path}")
    model, norm_factors = load_model(model_path, architecture)

    # Load experimental data
    csv_path = f"{dataset_name}20.csv"  # e.g., UT20.csv, ET20.csv, PS20.csv
    F11_exp, P11_exp = load_experimental_data(csv_path)

    if F11_exp is None:
        print(f"Experimental data not found: {csv_path}")
        return None

    # Generate predictions over the experimental range
    stretch_min, stretch_max = F11_exp.min(), F11_exp.max()
    stretch_range = np.linspace(stretch_min, stretch_max, 100)

    try:
        P11_pred = predict_stress_strain(model, norm_factors, stretch_range)

        # Plot comparison
        plt.figure(figsize=(10, 6))
        plt.plot(F11_exp, P11_exp, 'ro', markersize=8, label=f'{dataset_name} Experimental (Treloar)')
        plt.plot(stretch_range, P11_pred, 'b-', linewidth=2, label=f'{dataset_name} NN Prediction')

        plt.xlabel('Stretch λ₁₁', fontsize=12)
        plt.ylabel('Nominal Stress P₁₁ [MPa]', fontsize=12)
        plt.title(f'{dataset_name} Test: Model vs Experimental Data', fontsize=14)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # Save plot
        output_path = model_dir / f"validation_{dataset_name}.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Validation plot saved: {output_path}")

        plt.show()

        # Compute error metrics
        # Interpolate predictions at experimental points
        P11_pred_interp = np.interp(F11_exp, stretch_range, P11_pred)
        mse = np.mean((P11_exp - P11_pred_interp)**2)
        mae = np.mean(np.abs(P11_exp - P11_pred_interp))
        r2 = 1 - np.sum((P11_exp - P11_pred_interp)**2) / np.sum((P11_exp - np.mean(P11_exp))**2)

        print(f"Validation metrics for {dataset_name}:")
        print(f"  MSE: {mse:.6f}")
        print(f"  MAE: {mae:.6f}")
        print(f"  R²:  {r2:.6f}")

        return {
            'dataset': dataset_name,
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'stretch_exp': F11_exp,
            'stress_exp': P11_exp,
            'stretch_pred': stretch_range,
            'stress_pred': P11_pred
        }

    except Exception as e:
        print(f"Error predicting for {dataset_name}: {e}")
        return None


def validate_all_models(session_dir):
    """Validate all models in a training session."""

    session_path = Path("savednet") / session_dir
    if not session_path.exists():
        print(f"Session directory not found: {session_path}")
        return

    print(f"Validating models in: {session_path}")

    datasets = ['UT', 'ET', 'PS', 'treloar_all']
    results = {}

    for dataset in datasets:
        print(f"\n--- Validating {dataset} ---")
        result = validate_single_model(session_path, dataset)
        if result:
            results[dataset] = result

    # Create summary plot
    if results:
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()

        for i, (dataset, result) in enumerate(results.items()):
            if i < 4:  # Only plot first 4 datasets
                ax = axes[i]
                ax.plot(result['stretch_exp'], result['stress_exp'], 'ro',
                       markersize=6, label='Experimental')
                ax.plot(result['stretch_pred'], result['stress_pred'], 'b-',
                       linewidth=2, label='NN Prediction')
                ax.set_xlabel('Stretch λ₁₁')
                ax.set_ylabel('Nominal Stress P₁₁ [MPa]')
                ax.set_title(f'{dataset} (R² = {result["r2"]:.3f})')
                ax.legend()
                ax.grid(True, alpha=0.3)

        plt.tight_layout()
        summary_path = session_path / "validation_summary.png"
        plt.savefig(summary_path, dpi=300, bbox_inches='tight')
        print(f"\nSummary plot saved: {summary_path}")
        plt.show()

    return results


def main():
    parser = argparse.ArgumentParser(description='Validate hyperelastic neural network models')
    parser.add_argument('--session', type=str, help='Training session directory (e.g., 29092025_132415)')
    parser.add_argument('--dataset', type=str, choices=['UT', 'ET', 'PS', 'treloar_all'],
                       help='Specific dataset to validate')

    args = parser.parse_args()

    # Get latest session if not specified
    if not args.session:
        savednet_path = Path("savednet")
        if savednet_path.exists():
            sessions = [d.name for d in savednet_path.iterdir() if d.is_dir()]
            if sessions:
                args.session = sorted(sessions)[-1]  # Latest session
                print(f"Using latest session: {args.session}")
            else:
                print("No training sessions found in savednet/")
                return
        else:
            print("savednet/ directory not found")
            return

    if args.dataset:
        # Validate specific dataset
        session_path = Path("savednet") / args.session
        validate_single_model(session_path, args.dataset)
    else:
        # Validate all datasets
        validate_all_models(args.session)


if __name__ == "__main__":
    main()