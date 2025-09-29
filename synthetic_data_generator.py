#!/usr/bin/env python3
"""
Synthetic data generator for hyperelastic materials.
Fits known models to experimental data and generates synthetic training points.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution
import pandas as pd
import pickle
from pathlib import Path


class HyperelasticModels:
    """Collection of analytical hyperelastic constitutive models."""

    @staticmethod
    def neo_hookean_energy(I1, I2, params):
        """Neo-Hookean: W = C1(I1-3)"""
        C1 = params[0]
        return C1 * (I1 - 3.0)

    @staticmethod
    def neo_hookean_stress(I1, I2, params, test_type='UT'):
        """Neo-Hookean nominal stress for different test types."""
        C1 = params[0]

        if test_type == 'UT':
            # P11 = 2*C1*(λ - 1/λ²) for uniaxial tension
            lambda1 = np.sqrt((I1 + np.sqrt(I1**2 - 12)) / 6)  # Approximate λ from I1
            return 2 * C1 * (lambda1 - 1/lambda1**2)
        elif test_type == 'ET':
            # P11 = 2*C1*λ*(λ² - 1/λ⁴) for equibiaxial
            lambda1 = np.sqrt(I1/3 + np.sqrt((I1/3)**2 - 1))  # Approximate λ from I1
            return 2 * C1 * lambda1 * (lambda1**2 - 1/lambda1**4)
        elif test_type == 'PS':
            # P11 = 2*C1*(λ - 1/λ) for pure shear
            lambda1 = np.sqrt(I1/3 + np.sqrt((I1/3)**2 - 4/3))  # Approximate λ from I1
            return 2 * C1 * (lambda1 - 1/lambda1)

    @staticmethod
    def mooney_rivlin_energy(I1, I2, params):
        """Mooney-Rivlin: W = C1(I1-3) + C2(I2-3)"""
        C1, C2 = params
        return C1 * (I1 - 3.0) + C2 * (I2 - 3.0)

    @staticmethod
    def mooney_rivlin_stress(I1, I2, params, test_type='UT'):
        """Mooney-Rivlin nominal stress for different test types."""
        C1, C2 = params

        if test_type == 'UT':
            # Solve for λ from I1, I2 (approximate)
            # For UT: I1 = λ² + 2/λ, I2 = 2λ + 1/λ²
            lambda1_guess = np.sqrt(I1/3)
            lambda1 = np.maximum(lambda1_guess, 1.01)  # Avoid λ=1 singularity
            P11 = 2 * (C1 + C2/lambda1) * (lambda1 - 1/lambda1**2)
            return P11
        elif test_type == 'ET':
            lambda1_guess = np.sqrt(I1/3)
            lambda1 = np.maximum(lambda1_guess, 1.01)
            P11 = 2 * lambda1 * (C1 + C2/lambda1**2) * (lambda1**2 - 1/lambda1**4)
            return P11
        elif test_type == 'PS':
            lambda1_guess = np.sqrt((I1 + 1)/2)
            lambda1 = np.maximum(lambda1_guess, 1.01)
            P11 = 2 * (C1 + C2*lambda1) * (lambda1 - 1/lambda1)
            return P11

    @staticmethod
    def yeoh_energy(I1, I2, params):
        """Yeoh: W = C1(I1-3) + C2(I1-3)² + C3(I1-3)³"""
        C1, C2, C3 = params
        I1_bar = I1 - 3.0
        return C1 * I1_bar + C2 * I1_bar**2 + C3 * I1_bar**3


class SyntheticDataGenerator:
    """Generate synthetic training data from fitted hyperelastic models."""

    def __init__(self):
        self.models = {
            'neo_hookean': {
                'energy': HyperelasticModels.neo_hookean_energy,
                'stress': HyperelasticModels.neo_hookean_stress,
                'param_count': 1,
                'param_bounds': [(0.01, 10.0)]
            },
            'mooney_rivlin': {
                'energy': HyperelasticModels.mooney_rivlin_energy,
                'stress': HyperelasticModels.mooney_rivlin_stress,
                'param_count': 2,
                'param_bounds': [(0.01, 10.0), (0.01, 10.0)]
            }
        }
        self.fitted_models = {}

    def load_experimental_data(self, dataset_name):
        """Load experimental data and compute invariants."""
        # Load .npy data
        with open(f'training_data/{dataset_name}.npy', 'rb') as f:
            X, Y = np.load(f, allow_pickle=True)

        stretch = X[:, 0]
        stress = Y[:, 0]

        # Compute correct deformation gradients and invariants
        ndata = len(stretch)
        F = np.zeros([ndata, 3, 3])

        if dataset_name == 'UT':
            F[:, 0, 0] = stretch
            F[:, 1, 1] = 1.0/np.sqrt(stretch)
            F[:, 2, 2] = 1.0/np.sqrt(stretch)
        elif dataset_name == 'ET':
            F[:, 0, 0] = stretch
            F[:, 1, 1] = stretch
            F[:, 2, 2] = 1.0/(stretch**2)
        elif dataset_name == 'PS':
            F[:, 0, 0] = stretch
            F[:, 1, 1] = 1.0/stretch
            F[:, 2, 2] = 1.0

        # Compute invariants
        FT = np.transpose(F, axes=[0, 2, 1])
        C = np.einsum('...ik,...kj->...ij', FT, F)
        I1 = C.trace(axis1=1, axis2=2)
        I2 = 0.5*(I1**2 - np.trace(np.einsum("...ij,...jk->...ik", C, C), axis1=1, axis2=2))

        return {
            'stretch': stretch,
            'stress': stress,
            'I1': I1,
            'I2': I2,
            'test_type': dataset_name
        }

    def fit_model_to_data(self, data, model_name):
        """Fit a hyperelastic model to experimental data."""
        model = self.models[model_name]
        test_type = data['test_type']

        def objective(params):
            """Minimize stress prediction error."""
            stress_pred = model['stress'](data['I1'], data['I2'], params, test_type)
            mse = np.mean((stress_pred - data['stress'])**2)
            return mse

        # Use differential evolution for global optimization
        result = differential_evolution(
            objective,
            bounds=model['param_bounds'],
            seed=42,
            maxiter=1000,
            tol=1e-6
        )

        if not result.success:
            print(f"Warning: Optimization failed for {model_name} on {test_type}")

        fitted_params = result.x
        final_mse = result.fun

        # Compute R²
        stress_pred = model['stress'](data['I1'], data['I2'], fitted_params, test_type)
        ss_res = np.sum((data['stress'] - stress_pred)**2)
        ss_tot = np.sum((data['stress'] - np.mean(data['stress']))**2)
        r2 = 1 - (ss_res / ss_tot)

        fit_results = {
            'params': fitted_params,
            'mse': final_mse,
            'r2': r2,
            'model_name': model_name,
            'test_type': test_type
        }

        print(f"{model_name} fit to {test_type}: MSE={final_mse:.6f}, R²={r2:.4f}, params={fitted_params}")

        return fit_results

    def generate_synthetic_data(self, dataset_name, model_name, n_points=200, stretch_range=None):
        """Generate synthetic training data using fitted model."""

        # Load experimental data for fitting if not already done
        key = f"{model_name}_{dataset_name}"
        if key not in self.fitted_models:
            exp_data = self.load_experimental_data(dataset_name)
            fit_result = self.fit_model_to_data(exp_data, model_name)
            self.fitted_models[key] = fit_result

        fit_result = self.fitted_models[key]
        params = fit_result['params']
        model = self.models[model_name]

        # Define stretch range
        if stretch_range is None:
            exp_data = self.load_experimental_data(dataset_name)
            stretch_min, stretch_max = exp_data['stretch'].min(), exp_data['stretch'].max()
            # Extend range slightly for better generalization
            stretch_range = (max(1.01, stretch_min * 0.95), stretch_max * 1.05)

        # Generate stretch values
        stretch_synthetic = np.linspace(stretch_range[0], stretch_range[1], n_points)

        # Compute invariants for synthetic stretches
        ndata = len(stretch_synthetic)
        F = np.zeros([ndata, 3, 3])

        if dataset_name == 'UT':
            F[:, 0, 0] = stretch_synthetic
            F[:, 1, 1] = 1.0/np.sqrt(stretch_synthetic)
            F[:, 2, 2] = 1.0/np.sqrt(stretch_synthetic)
        elif dataset_name == 'ET':
            F[:, 0, 0] = stretch_synthetic
            F[:, 1, 1] = stretch_synthetic
            F[:, 2, 2] = 1.0/(stretch_synthetic**2)
        elif dataset_name == 'PS':
            F[:, 0, 0] = stretch_synthetic
            F[:, 1, 1] = 1.0/stretch_synthetic
            F[:, 2, 2] = 1.0

        FT = np.transpose(F, axes=[0, 2, 1])
        C = np.einsum('...ik,...kj->...ij', FT, F)
        I1_synthetic = C.trace(axis1=1, axis2=2)
        I2_synthetic = 0.5*(I1_synthetic**2 - np.trace(np.einsum("...ij,...jk->...ik", C, C), axis1=1, axis2=2))

        # Generate synthetic stress and energy
        stress_synthetic = model['stress'](I1_synthetic, I2_synthetic, params, dataset_name)
        energy_synthetic = model['energy'](I1_synthetic, I2_synthetic, params)

        return {
            'stretch': stretch_synthetic,
            'stress': stress_synthetic,
            'energy': energy_synthetic,
            'I1': I1_synthetic,
            'I2': I2_synthetic,
            'model_params': params,
            'fit_quality': {'mse': fit_result['mse'], 'r2': fit_result['r2']},
            'test_type': dataset_name
        }

    def plot_model_fits(self, datasets=['UT', 'ET', 'PS'], models=['neo_hookean', 'mooney_rivlin']):
        """Plot model fits against experimental data."""

        fig, axes = plt.subplots(len(datasets), len(models), figsize=(5*len(models), 4*len(datasets)))
        if len(datasets) == 1:
            axes = axes.reshape(1, -1)
        if len(models) == 1:
            axes = axes.reshape(-1, 1)

        for i, dataset in enumerate(datasets):
            exp_data = self.load_experimental_data(dataset)

            for j, model_name in enumerate(models):
                ax = axes[i, j]

                # Plot experimental data
                ax.scatter(exp_data['stretch'], exp_data['stress'],
                          color='red', s=50, alpha=0.7, label='Experimental')

                # Generate and plot model prediction
                synthetic_data = self.generate_synthetic_data(dataset, model_name, n_points=100)
                ax.plot(synthetic_data['stretch'], synthetic_data['stress'],
                       'b-', linewidth=2, label=f'{model_name.replace("_", "-").title()}')

                # Formatting
                ax.set_xlabel('Stretch λ')
                ax.set_ylabel('Nominal Stress P₁₁ [MPa]')
                ax.set_title(f'{dataset}: {model_name.replace("_", "-").title()} Fit (R²={synthetic_data["fit_quality"]["r2"]:.3f})')
                ax.grid(True, alpha=0.3)
                ax.legend()

        plt.tight_layout()
        plt.savefig('model_fits_comparison.png', dpi=300, bbox_inches='tight')
        print("Model fit comparison saved to: model_fits_comparison.png")
        plt.show()

    def save_synthetic_datasets(self, output_dir='training_data_synthetic'):
        """Save synthetic datasets in the same format as experimental data."""

        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        datasets = ['UT', 'ET', 'PS']
        models = ['neo_hookean', 'mooney_rivlin']

        for dataset in datasets:
            for model_name in models:
                # Generate synthetic data
                synthetic_data = self.generate_synthetic_data(dataset, model_name, n_points=200)

                # Format as X, Y arrays like experimental data
                X_synthetic = synthetic_data['stretch'].reshape(-1, 1)
                Y_synthetic = synthetic_data['stress'].reshape(-1, 1)

                # Save as .npy file
                filename = f"{dataset}_{model_name}_synthetic.npy"
                filepath = output_path / filename

                with open(filepath, 'wb') as f:
                    np.save(f, [X_synthetic, Y_synthetic], allow_pickle=True)

                print(f"Saved {filepath}: {len(X_synthetic)} synthetic points")

                # Also save metadata
                metadata = {
                    'dataset': dataset,
                    'model': model_name,
                    'params': synthetic_data['model_params'],
                    'fit_quality': synthetic_data['fit_quality'],
                    'n_points': len(X_synthetic)
                }

                metadata_file = output_path / f"{dataset}_{model_name}_metadata.pkl"
                with open(metadata_file, 'wb') as f:
                    pickle.dump(metadata, f)


def main():
    """Main function to generate synthetic datasets."""

    print("=== SYNTHETIC DATA GENERATION FOR HYPERELASTIC NEURAL NETWORKS ===")

    generator = SyntheticDataGenerator()

    # Fit models to all experimental datasets
    datasets = ['UT', 'ET', 'PS']
    models = ['neo_hookean', 'mooney_rivlin']

    print("\n1. Fitting classical models to experimental data...")
    for dataset in datasets:
        exp_data = generator.load_experimental_data(dataset)
        print(f"\n{dataset} dataset: {len(exp_data['stretch'])} experimental points")

        for model_name in models:
            generator.fit_model_to_data(exp_data, model_name)

    print("\n2. Generating synthetic datasets...")
    generator.save_synthetic_datasets()

    print("\n3. Creating comparison plots...")
    generator.plot_model_fits()

    print("\n4. Usage example:")
    print("# Generate 500 synthetic UT points using Mooney-Rivlin model")
    print("synthetic_data = generator.generate_synthetic_data('UT', 'mooney_rivlin', n_points=500)")
    print("# Use synthetic_data['I1'], synthetic_data['I2'] for neural network training")


if __name__ == "__main__":
    main()