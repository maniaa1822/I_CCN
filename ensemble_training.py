#!/usr/bin/env python3
"""
Ensemble training script for hyperelastic neural networks.
Runs multiple training sessions with different random seeds to assess variability.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import json
import os
import datetime
import argparse
from pathlib import Path
import pandas as pd
import logging
from collections import defaultdict

# Import functions from the main training script
from pytorch_hyperelastic import (
    train_single_model, save_model_artifacts, generate_validation_plot,
    set_random_seed, logger
)

def parse_arguments():
    """Parse command line arguments for ensemble training."""
    parser = argparse.ArgumentParser(description='Ensemble training for hyperelastic neural networks')
    parser.add_argument('--datasets', nargs='+',
                       choices=['UT', 'ET', 'PS'],
                       default=['UT', 'ET', 'PS'],
                       help='Datasets to train on (default: UT ET PS)')
    parser.add_argument('--n_runs', type=int, default=5,
                       help='Number of training runs per dataset (default: 5)')
    parser.add_argument('--epochs', type=int, default=1000,
                       help='Number of training epochs (default: 1000)')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--scheduler', action='store_true',
                       help='Use learning rate scheduler')
    parser.add_argument('--base_seed', type=int, default=42,
                       help='Base random seed (default: 42)')
    return parser.parse_args()

def analyze_ensemble_results(all_results, dataset_name):
    """Analyze results across multiple runs."""

    # Extract metrics from all runs
    final_losses = []
    stress_losses = []
    symmetry_losses = []
    convexity_losses = []
    r2_scores = []
    mse_scores = []
    mae_scores = []

    valid_runs = []

    for i, result in enumerate(all_results):
        if result is not None:
            history = result['history']
            metrics = result['validation_metrics']

            final_losses.append(history['loss'][-1])
            stress_losses.append(history['loss_sigma'][-1])
            symmetry_losses.append(history['symmetry'][-1])
            convexity_losses.append(history['convexity'][-1])

            # Only include validation metrics if they're valid
            if metrics['r2'] != -float('inf'):
                r2_scores.append(metrics['r2'])
                mse_scores.append(metrics['mse'])
                mae_scores.append(metrics['mae'])
                valid_runs.append(i)

    # Convert to numpy arrays for easier statistics
    final_losses = np.array(final_losses)
    stress_losses = np.array(stress_losses)
    symmetry_losses = np.array(symmetry_losses)
    convexity_losses = np.array(convexity_losses)
    r2_scores = np.array(r2_scores)
    mse_scores = np.array(mse_scores)
    mae_scores = np.array(mae_scores)

    # Compute statistics
    stats = {
        'n_runs': len(all_results),
        'n_successful': len(final_losses),
        'final_loss': {
            'mean': float(np.mean(final_losses)),
            'std': float(np.std(final_losses)),
            'min': float(np.min(final_losses)),
            'max': float(np.max(final_losses))
        },
        'stress_loss': {
            'mean': float(np.mean(stress_losses)),
            'std': float(np.std(stress_losses)),
            'min': float(np.min(stress_losses)),
            'max': float(np.max(stress_losses))
        },
        'symmetry_loss': {
            'mean': float(np.mean(symmetry_losses)),
            'std': float(np.std(symmetry_losses)),
            'min': float(np.min(symmetry_losses)),
            'max': float(np.max(symmetry_losses))
        },
        'convexity_loss': {
            'mean': float(np.mean(convexity_losses)),
            'std': float(np.std(convexity_losses)),
            'min': float(np.min(convexity_losses)),
            'max': float(np.max(convexity_losses))
        }
    }

    # Add validation statistics if available
    if len(r2_scores) > 0:
        stats['validation'] = {
            'r2': {
                'mean': float(np.mean(r2_scores)),
                'std': float(np.std(r2_scores)),
                'min': float(np.min(r2_scores)),
                'max': float(np.max(r2_scores))
            },
            'mse': {
                'mean': float(np.mean(mse_scores)),
                'std': float(np.std(mse_scores)),
                'min': float(np.min(mse_scores)),
                'max': float(np.max(mse_scores))
            },
            'mae': {
                'mean': float(np.mean(mae_scores)),
                'std': float(np.std(mae_scores)),
                'min': float(np.min(mae_scores)),
                'max': float(np.max(mae_scores))
            },
            'n_valid': len(r2_scores)
        }

    # Find best model (highest R² or lowest loss if no validation)
    if len(r2_scores) > 0:
        best_idx = valid_runs[np.argmax(r2_scores)]
        selection_criterion = f"Best R² = {np.max(r2_scores):.4f}"
    else:
        best_idx = np.argmin(final_losses)
        selection_criterion = f"Lowest loss = {np.min(final_losses):.4f}"

    stats['best_model'] = {
        'run_index': int(best_idx),
        'seed': int(all_results[best_idx]['seed']),
        'selection_criterion': selection_criterion
    }

    return stats, best_idx

def create_ensemble_plots(all_results, dataset_name, output_dir):
    """Create ensemble analysis plots."""

    # Extract loss histories
    loss_histories = []
    for result in all_results:
        if result is not None:
            loss_histories.append(result['history']['loss'])

    if not loss_histories:
        logger.warning(f"No valid results for plotting {dataset_name}")
        return

    # Plot 1: Loss evolution for all runs
    plt.figure(figsize=(12, 8))

    # Plot individual runs
    for i, history in enumerate(loss_histories):
        plt.subplot(2, 2, 1)
        plt.plot(history, alpha=0.7, linewidth=1, label=f'Run {i}')

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'{dataset_name}: Loss Evolution (All Runs)')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    # Plot 2: Final loss distribution
    final_losses = [history[-1] for history in loss_histories]
    plt.subplot(2, 2, 2)
    plt.hist(final_losses, bins=min(10, len(final_losses)), alpha=0.7, edgecolor='black')
    plt.xlabel('Final Loss')
    plt.ylabel('Frequency')
    plt.title(f'{dataset_name}: Final Loss Distribution')
    plt.grid(True, alpha=0.3)

    # Plot 3: Loss statistics (mean ± std)
    plt.subplot(2, 2, 3)
    max_epochs = max(len(h) for h in loss_histories)

    # Pad histories to same length for statistics
    padded_histories = []
    for history in loss_histories:
        padded = np.full(max_epochs, np.nan)
        padded[:len(history)] = history
        padded_histories.append(padded)

    padded_histories = np.array(padded_histories)

    # Compute mean and std (ignoring NaN values)
    mean_loss = np.nanmean(padded_histories, axis=0)
    std_loss = np.nanstd(padded_histories, axis=0)
    epochs = np.arange(max_epochs)

    plt.plot(epochs, mean_loss, 'b-', linewidth=2, label='Mean')
    plt.fill_between(epochs, mean_loss - std_loss, mean_loss + std_loss,
                     alpha=0.3, color='blue', label='±1 std')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'{dataset_name}: Loss Statistics')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot 4: Validation metrics (if available)
    plt.subplot(2, 2, 4)
    r2_scores = []
    for result in all_results:
        if result is not None and 'validation_metrics' in result:
            r2 = result['validation_metrics']['r2']
            if r2 != -float('inf'):
                r2_scores.append(r2)

    if r2_scores:
        plt.hist(r2_scores, bins=min(10, len(r2_scores)), alpha=0.7, edgecolor='black')
        plt.xlabel('R² Score')
        plt.ylabel('Frequency')
        plt.title(f'{dataset_name}: R² Distribution')
        plt.grid(True, alpha=0.3)
    else:
        plt.text(0.5, 0.5, 'No validation data available',
                ha='center', va='center', transform=plt.gca().transAxes)
        plt.title(f'{dataset_name}: Validation Metrics')

    plt.tight_layout()
    plot_path = f"{output_dir}/{dataset_name}_ensemble_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    logger.info(f"Ensemble analysis plot saved: {plot_path}")

def run_ensemble_training(args):
    """Run ensemble training for multiple datasets."""

    # Create output directory
    timestamp = datetime.datetime.now().strftime("%d%m%Y_%H%M%S")
    output_dir = f"savednet/ensemble_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)

    logger.info("=== Starting Ensemble Training ===")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Datasets: {args.datasets}")
    logger.info(f"Runs per dataset: {args.n_runs}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Learning rate: {args.lr}")
    logger.info(f"Base seed: {args.base_seed}")

    ensemble_results = {}

    for dataset_name in args.datasets:
        logger.info(f"\n=== Ensemble Training for {dataset_name} ===")

        # Create dataset-specific directory
        dataset_dir = f"{output_dir}/{dataset_name}_runs"
        os.makedirs(dataset_dir, exist_ok=True)

        all_results = []

        for run_idx in range(args.n_runs):
            seed = args.base_seed + run_idx
            logger.info(f"\nRun {run_idx + 1}/{args.n_runs} - Seed: {seed}")

            try:
                # Train model
                result = train_single_model(dataset_name, seed, args, dataset_dir)

                # Save artifacts for this run
                run_dir = f"{dataset_dir}/run_{run_idx}"
                os.makedirs(run_dir, exist_ok=True)
                save_model_artifacts(result, run_dir, args)
                generate_validation_plot(result, run_dir, dataset_name)

                all_results.append(result)

                # Log run results
                history = result['history']
                metrics = result['validation_metrics']
                logger.info(f"  Final Loss: {history['loss'][-1]:.6f}")
                logger.info(f"  R² Score: {metrics['r2']:.6f}")

            except Exception as e:
                logger.error(f"  Run {run_idx + 1} failed: {e}")
                all_results.append(None)

        # Analyze ensemble results
        stats, best_idx = analyze_ensemble_results(all_results, dataset_name)

        # Save ensemble statistics
        stats_path = f"{output_dir}/{dataset_name}_ensemble_stats.json"
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)

        # Copy best model to main directory
        if all_results[best_idx] is not None:
            best_result = all_results[best_idx]
            best_run_dir = f"{dataset_dir}/run_{best_idx}"

            # Copy best model files
            import shutil
            best_model_src = f"{best_run_dir}/{best_result['model_name']}.pth"
            best_model_dst = f"{output_dir}/{dataset_name}_best_model.pth"
            if os.path.exists(best_model_src):
                shutil.copy2(best_model_src, best_model_dst)

            best_plot_src = f"{best_run_dir}/validation_{dataset_name}.png"
            best_plot_dst = f"{output_dir}/{dataset_name}_best_validation.png"
            if os.path.exists(best_plot_src):
                shutil.copy2(best_plot_src, best_plot_dst)

        # Create ensemble analysis plots
        create_ensemble_plots(all_results, dataset_name, output_dir)

        # Store results for summary
        ensemble_results[dataset_name] = {
            'stats': stats,
            'results': all_results
        }

        # Log summary
        logger.info(f"\n=== {dataset_name} Ensemble Summary ===")
        logger.info(f"Successful runs: {stats['n_successful']}/{stats['n_runs']}")
        logger.info(f"Final loss: {stats['final_loss']['mean']:.4f} ± {stats['final_loss']['std']:.4f}")
        if 'validation' in stats:
            logger.info(f"R² score: {stats['validation']['r2']['mean']:.4f} ± {stats['validation']['r2']['std']:.4f}")
        logger.info(f"Best model: {stats['best_model']['selection_criterion']}")

    # Create overall summary
    create_ensemble_summary(ensemble_results, output_dir)

    logger.info("\n=== Ensemble Training Complete ===")
    logger.info(f"Results saved in: {output_dir}")

    return ensemble_results

def create_ensemble_summary(ensemble_results, output_dir):
    """Create overall ensemble summary."""

    # Create summary plot comparing all datasets
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    dataset_names = list(ensemble_results.keys())

    # Plot 1: Final loss comparison
    ax = axes[0, 0]
    means = []
    stds = []
    for dataset in dataset_names:
        stats = ensemble_results[dataset]['stats']
        means.append(stats['final_loss']['mean'])
        stds.append(stats['final_loss']['std'])

    x_pos = np.arange(len(dataset_names))
    bars = ax.bar(x_pos, means, yerr=stds, capsize=5, alpha=0.7)
    ax.set_xlabel('Dataset')
    ax.set_ylabel('Final Loss')
    ax.set_title('Final Loss Comparison')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(dataset_names)
    ax.grid(True, alpha=0.3)

    # Plot 2: R² comparison (if available)
    ax = axes[0, 1]
    r2_means = []
    r2_stds = []
    valid_datasets = []

    for dataset in dataset_names:
        stats = ensemble_results[dataset]['stats']
        if 'validation' in stats:
            r2_means.append(stats['validation']['r2']['mean'])
            r2_stds.append(stats['validation']['r2']['std'])
            valid_datasets.append(dataset)

    if valid_datasets:
        x_pos = np.arange(len(valid_datasets))
        bars = ax.bar(x_pos, r2_means, yerr=r2_stds, capsize=5, alpha=0.7)
        ax.set_xlabel('Dataset')
        ax.set_ylabel('R² Score')
        ax.set_title('R² Score Comparison')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(valid_datasets)
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No validation data available',
               ha='center', va='center', transform=ax.transAxes)
        ax.set_title('R² Score Comparison')

    # Plot 3: Success rate
    ax = axes[1, 0]
    success_rates = []
    for dataset in dataset_names:
        stats = ensemble_results[dataset]['stats']
        rate = stats['n_successful'] / stats['n_runs']
        success_rates.append(rate)

    x_pos = np.arange(len(dataset_names))
    bars = ax.bar(x_pos, success_rates, alpha=0.7)
    ax.set_xlabel('Dataset')
    ax.set_ylabel('Success Rate')
    ax.set_title('Training Success Rate')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(dataset_names)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    # Plot 4: Variability (coefficient of variation)
    ax = axes[1, 1]
    cvs = []
    for dataset in dataset_names:
        stats = ensemble_results[dataset]['stats']
        cv = stats['final_loss']['std'] / stats['final_loss']['mean']
        cvs.append(cv)

    x_pos = np.arange(len(dataset_names))
    bars = ax.bar(x_pos, cvs, alpha=0.7)
    ax.set_xlabel('Dataset')
    ax.set_ylabel('Coefficient of Variation')
    ax.set_title('Training Variability')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(dataset_names)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    summary_path = f"{output_dir}/ensemble_summary.png"
    plt.savefig(summary_path, dpi=300, bbox_inches='tight')
    plt.close()

    logger.info(f"Ensemble summary plot saved: {summary_path}")

    # Save summary statistics
    summary_stats = {}
    for dataset, results in ensemble_results.items():
        summary_stats[dataset] = results['stats']

    summary_path = f"{output_dir}/ensemble_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary_stats, f, indent=2)

    logger.info(f"Ensemble summary saved: {summary_path}")

def main():
    """Main ensemble training function."""
    args = parse_arguments()
    results = run_ensemble_training(args)
    return results

if __name__ == "__main__":
    main()