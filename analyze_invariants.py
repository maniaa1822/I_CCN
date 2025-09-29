#!/usr/bin/env python3
"""
Analyze strain invariant computation to check for information loss.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

def load_and_analyze_dataset(dataset_name):
    """Load dataset and analyze invariant computation."""

    print(f"\n=== Analyzing {dataset_name} ===")

    # Load .npy data
    with open(f'training_data/{dataset_name}.npy', 'rb') as f:
        X, Y = np.load(f, allow_pickle=True)

    print(f"Raw data shape: X={X.shape}, Y={Y.shape}")

    # Extract stretch ratios and stresses
    stretch_ratios = X[:, 0]
    nominal_stresses = Y[:, 0]

    print(f"Stretch range: [{stretch_ratios.min():.3f}, {stretch_ratios.max():.3f}]")
    print(f"Stress range: [{nominal_stresses.min():.3f}, {nominal_stresses.max():.3f}]")

    # Reconstruct deformation gradient for different test types
    ndata = X.shape[0]
    F = np.zeros([ndata, 3, 3])

    if dataset_name == 'UT':  # Uniaxial Tension
        F[:, 0, 0] = stretch_ratios    # λ₁
        F[:, 1, 1] = 1.0/np.sqrt(stretch_ratios)  # λ₂ = λ₃ = 1/√λ₁ (incompressible)
        F[:, 2, 2] = 1.0/np.sqrt(stretch_ratios)
        test_type = "Uniaxial Tension: λ₁=λ, λ₂=λ₃=1/√λ"

    elif dataset_name == 'ET':  # Equibiaxial Tension
        F[:, 0, 0] = stretch_ratios    # λ₁ = λ₂
        F[:, 1, 1] = stretch_ratios    # λ₂ = λ₁
        F[:, 2, 2] = 1.0/(stretch_ratios**2)  # λ₃ = 1/λ₁² (incompressible)
        test_type = "Equibiaxial Tension: λ₁=λ₂=λ, λ₃=1/λ²"

    elif dataset_name == 'PS':  # Pure Shear
        F[:, 0, 0] = stretch_ratios    # λ₁
        F[:, 1, 1] = 1.0/stretch_ratios  # λ₂ = 1/λ₁
        F[:, 2, 2] = 1.0               # λ₃ = 1
        test_type = "Pure Shear: λ₁=λ, λ₂=1/λ, λ₃=1"

    elif dataset_name == 'treloar_all':
        # treloar_all contains mixed test types but no labels - using UT for all
        F[:, 0, 0] = stretch_ratios
        F[:, 1, 1] = 1.0/np.sqrt(stretch_ratios)
        F[:, 2, 2] = 1.0/np.sqrt(stretch_ratios)
        test_type = "treloar_all: Using UT deformation for mixed data (INCORRECT for ET/PS portions!)"

    else:  # Default case
        F[:, 0, 0] = stretch_ratios
        F[:, 1, 1] = 1.0/np.sqrt(stretch_ratios)
        F[:, 2, 2] = 1.0/np.sqrt(stretch_ratios)
        test_type = "Unknown dataset: Using UT deformation as default"

    print(f"Test type: {test_type}")

    # Compute strain invariants
    FT = np.transpose(F, axes=[0, 2, 1])
    C = np.einsum('...ik,...kj->...ij', FT, F)  # Right Cauchy-Green tensor
    I1 = C.trace(axis1=1, axis2=2)
    I2 = 0.5*(I1**2 - np.trace(np.einsum("...ij,...jk->...ik", C, C), axis1=1, axis2=2))

    # Check incompressibility
    det_F = np.linalg.det(F)
    print(f"det(F) range: [{det_F.min():.6f}, {det_F.max():.6f}] (should be ~1.0)")

    # Theoretical invariants for verification
    if dataset_name == 'UT':
        I1_theory = stretch_ratios**2 + 2.0/stretch_ratios
        I2_theory = 2.0*stretch_ratios + 1.0/stretch_ratios**2
    elif dataset_name == 'ET':
        I1_theory = 2.0*stretch_ratios**2 + 1.0/stretch_ratios**4
        I2_theory = stretch_ratios**4 + 2.0/stretch_ratios**2
    elif dataset_name == 'PS':
        I1_theory = stretch_ratios**2 + 1.0/stretch_ratios**2 + 1.0
        I2_theory = stretch_ratios**2 + 1.0/stretch_ratios**2 + 1.0

    print(f"I1 range: [{I1.min():.3f}, {I1.max():.3f}]")
    print(f"I2 range: [{I2.min():.3f}, {I2.max():.3f}]")

    if dataset_name in ['UT', 'ET', 'PS']:
        print(f"I1 theory range: [{I1_theory.min():.3f}, {I1_theory.max():.3f}]")
        print(f"I2 theory range: [{I2_theory.min():.3f}, {I2_theory.max():.3f}]")
        print(f"I1 error: {np.abs(I1 - I1_theory).max():.6f}")
        print(f"I2 error: {np.abs(I2 - I2_theory).max():.6f}")

    # Check for uniqueness: different stretches should give different invariants
    unique_I1 = len(np.unique(np.round(I1, 6)))
    unique_I2 = len(np.unique(np.round(I2, 6)))
    print(f"Unique I1 values: {unique_I1}/{len(I1)}")
    print(f"Unique I2 values: {unique_I2}/{len(I2)}")

    return {
        'dataset': dataset_name,
        'stretch': stretch_ratios,
        'stress': nominal_stresses,
        'I1': I1,
        'I2': I2,
        'I1_theory': I1_theory if dataset_name in ['UT', 'ET', 'PS'] else None,
        'I2_theory': I2_theory if dataset_name in ['UT', 'ET', 'PS'] else None,
        'det_F': det_F,
        'test_type': test_type
    }

def compare_current_vs_correct():
    """Compare current implementation vs correct deformation states."""

    print("\n" + "="*60)
    print("COMPARING CURRENT IMPLEMENTATION VS CORRECT FORMULATIONS")
    print("="*60)

    datasets = ['UT', 'ET', 'PS']
    results = {}

    for dataset in datasets:
        print(f"\n--- {dataset} Dataset ---")

        # Current (potentially incorrect) implementation
        print("Current implementation:")
        result_current = load_and_analyze_dataset(f"{dataset}_current")

        # Correct implementation
        print("\nCorrect implementation:")
        result_correct = load_and_analyze_dataset(dataset)

        results[dataset] = {
            'current': result_current,
            'correct': result_correct
        }

    return results

def plot_invariant_analysis(results):
    """Plot invariant analysis results."""

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    datasets = ['UT', 'ET', 'PS']

    for i, dataset in enumerate(datasets):
        # Plot I1 vs stretch
        ax1 = axes[0, i]
        if 'current' in results[dataset]:
            current = results[dataset]['current']
            correct = results[dataset]['correct']

            ax1.plot(current['stretch'], current['I1'], 'r--', label='Current (incorrect)')
            ax1.plot(correct['stretch'], correct['I1'], 'b-', label='Correct')
            if correct['I1_theory'] is not None:
                ax1.plot(correct['stretch'], correct['I1_theory'], 'k:', label='Theory')
        else:
            result = results[dataset]
            ax1.plot(result['stretch'], result['I1'], 'b-', label='Computed')
            if result['I1_theory'] is not None:
                ax1.plot(result['stretch'], result['I1_theory'], 'k:', label='Theory')

        ax1.set_xlabel('Stretch λ')
        ax1.set_ylabel('I₁')
        ax1.set_title(f'{dataset}: First Invariant')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot I2 vs stretch
        ax2 = axes[1, i]
        if 'current' in results[dataset]:
            ax2.plot(current['stretch'], current['I2'], 'r--', label='Current (incorrect)')
            ax2.plot(correct['stretch'], correct['I2'], 'b-', label='Correct')
            if correct['I2_theory'] is not None:
                ax2.plot(correct['stretch'], correct['I2_theory'], 'k:', label='Theory')
        else:
            ax2.plot(result['stretch'], result['I2'], 'b-', label='Computed')
            if result['I2_theory'] is not None:
                ax2.plot(result['stretch'], result['I2_theory'], 'k:', label='Theory')

        ax2.set_xlabel('Stretch λ')
        ax2.set_ylabel('I₂')
        ax2.set_title(f'{dataset}: Second Invariant')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('invariant_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main analysis function."""

    print("STRAIN INVARIANT ANALYSIS")
    print("="*50)

    # Analyze each dataset with current implementation
    datasets = ['UT', 'ET', 'PS', 'treloar_all']
    results = {}

    for dataset in datasets:
        try:
            result = load_and_analyze_dataset(dataset)
            results[dataset] = result
        except Exception as e:
            print(f"Error analyzing {dataset}: {e}")

    # Create invariant plots
    if results:
        plot_invariant_analysis(results)

    # Check invariant space coverage
    print(f"\n{'='*50}")
    print("INVARIANT SPACE ANALYSIS")
    print(f"{'='*50}")

    if len(results) >= 3:
        # Combine all invariants
        all_I1 = np.concatenate([results[ds]['I1'] for ds in ['UT', 'ET', 'PS'] if ds in results])
        all_I2 = np.concatenate([results[ds]['I2'] for ds in ['UT', 'ET', 'PS'] if ds in results])

        print(f"Combined I1 range: [{all_I1.min():.3f}, {all_I1.max():.3f}]")
        print(f"Combined I2 range: [{all_I2.min():.3f}, {all_I2.max():.3f}]")

        # Plot I1-I2 space
        plt.figure(figsize=(10, 8))
        colors = ['red', 'blue', 'green']
        for i, dataset in enumerate(['UT', 'ET', 'PS']):
            if dataset in results:
                plt.scatter(results[dataset]['I1'], results[dataset]['I2'],
                           label=dataset, alpha=0.7, s=50, c=colors[i])

        plt.xlabel('First Invariant I₁')
        plt.ylabel('Second Invariant I₂')
        plt.title('Strain Invariant Space Coverage')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('invariant_space.png', dpi=300, bbox_inches='tight')
        plt.show()

if __name__ == "__main__":
    main()