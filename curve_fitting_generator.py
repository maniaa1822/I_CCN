#!/usr/bin/env python3
"""
Model-free curve fitting for hyperelastic data generation.
Uses splines, polynomials, and other interpolation methods to fit experimental curves
and generate dense synthetic training data without assuming specific constitutive models.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline, PchipInterpolator, Akima1DInterpolator
from scipy.optimize import curve_fit
import pickle
from pathlib import Path


class CurveFittingGenerator:
    """Generate synthetic data using pure curve fitting methods."""

    def __init__(self):
        self.fitted_curves = {}
        self.methods = {
            'spline': self._fit_spline,
            'pchip': self._fit_pchip,
            'akima': self._fit_akima,
            'polynomial': self._fit_polynomial,
            'exponential': self._fit_exponential,
            'power_law': self._fit_power_law
        }

    def load_experimental_data(self, dataset_name):
        """Load experimental stress-strain data."""
        with open(f'training_data/{dataset_name}.npy', 'rb') as f:
            X, Y = np.load(f, allow_pickle=True)

        stretch = X[:, 0]
        stress = Y[:, 0]

        # Remove any duplicate points and sort
        unique_indices = np.unique(stretch, return_index=True)[1]
        stretch = stretch[unique_indices]
        stress = stress[unique_indices]

        # Sort by stretch
        sort_indices = np.argsort(stretch)
        stretch = stretch[sort_indices]
        stress = stress[sort_indices]

        print(f"{dataset_name}: {len(stretch)} points, stretch=[{stretch.min():.3f}, {stretch.max():.3f}]")

        return {
            'stretch': stretch,
            'stress': stress,
            'dataset': dataset_name
        }

    def _fit_spline(self, stretch, stress, **kwargs):
        """Fit univariate spline with automatic smoothing."""
        # Try different smoothing factors
        smoothing_factors = [None, 0.1, 0.5, 1.0, 2.0]
        best_spline = None
        best_score = np.inf

        for s in smoothing_factors:
            try:
                spline = UnivariateSpline(stretch, stress, s=s, k=3)
                # Evaluate fit quality (penalize oscillations)
                dense_x = np.linspace(stretch.min(), stretch.max(), 100)
                dense_y = spline(dense_x)

                # Check for negative values (physically unrealistic)
                if np.any(dense_y < -0.01):  # Allow small numerical errors
                    continue

                # Simple scoring: residual + oscillation penalty
                residual = np.mean((spline(stretch) - stress)**2)

                # Penalize excessive curvature (oscillations)
                second_deriv = spline.derivative(n=2)(dense_x)
                oscillation_penalty = np.mean(np.abs(second_deriv))

                score = residual + 0.01 * oscillation_penalty

                if score < best_score:
                    best_score = score
                    best_spline = spline

            except Exception:
                continue

        if best_spline is None:
            # Fallback to simple spline
            best_spline = UnivariateSpline(stretch, stress, s=1.0, k=3)

        return {
            'interpolator': best_spline,
            'method': 'spline',
            'score': best_score
        }

    def _fit_pchip(self, stretch, stress, **kwargs):
        """Fit PCHIP (Piecewise Cubic Hermite Interpolating Polynomial)."""
        interpolator = PchipInterpolator(stretch, stress)

        # Evaluate fit quality
        residual = np.mean((interpolator(stretch) - stress)**2)

        return {
            'interpolator': interpolator,
            'method': 'pchip',
            'score': residual
        }

    def _fit_akima(self, stretch, stress, **kwargs):
        """Fit Akima spline interpolation."""
        if len(stretch) < 5:
            # Akima needs at least 5 points
            return self._fit_pchip(stretch, stress)

        interpolator = Akima1DInterpolator(stretch, stress)
        residual = np.mean((interpolator(stretch) - stress)**2)

        return {
            'interpolator': interpolator,
            'method': 'akima',
            'score': residual
        }

    def _fit_polynomial(self, stretch, stress, **kwargs):
        """Fit polynomial of optimal degree."""
        max_degree = min(len(stretch) - 1, 8)  # Reasonable upper limit
        best_poly = None
        best_score = np.inf

        for degree in range(2, max_degree + 1):
            try:
                # Fit polynomial
                coeffs = np.polyfit(stretch, stress, degree)
                poly = np.poly1d(coeffs)

                # Evaluate on training points
                pred_stress = poly(stretch)

                # Check for negative values
                dense_x = np.linspace(stretch.min(), stretch.max(), 100)
                dense_y = poly(dense_x)
                if np.any(dense_y < -0.01):
                    continue

                # Calculate score with complexity penalty
                residual = np.mean((pred_stress - stress)**2)
                complexity_penalty = degree * 0.01  # Prefer simpler models
                score = residual + complexity_penalty

                if score < best_score:
                    best_score = score
                    best_poly = poly
                    best_degree = degree

            except Exception:
                continue

        if best_poly is None:
            # Fallback to quadratic
            coeffs = np.polyfit(stretch, stress, 2)
            best_poly = np.poly1d(coeffs)
            best_degree = 2

        return {
            'interpolator': best_poly,
            'method': f'polynomial_deg_{best_degree}',
            'score': best_score
        }

    def _fit_exponential(self, stretch, stress, **kwargs):
        """Fit exponential model: σ = a * (exp(b*(λ-1)) - 1)."""

        def exp_model(lam, a, b):
            return a * (np.exp(b * (lam - 1)) - 1)

        try:
            # Initial parameter guess
            p0 = [stress.max(), 1.0]
            bounds = ([0.01, 0.01], [stress.max() * 10, 10.0])

            popt, _ = curve_fit(exp_model, stretch, stress, p0=p0, bounds=bounds, maxfev=2000)

            # Create interpolator function
            def interpolator(x):
                return exp_model(x, *popt)

            residual = np.mean((exp_model(stretch, *popt) - stress)**2)

            return {
                'interpolator': interpolator,
                'method': f'exponential_a={popt[0]:.3f}_b={popt[1]:.3f}',
                'score': residual,
                'params': popt
            }

        except Exception:
            # Fallback to polynomial
            return self._fit_polynomial(stretch, stress)

    def _fit_power_law(self, stretch, stress, **kwargs):
        """Fit power law model: σ = a * (λ^b - λ^(-c))."""

        def power_model(lam, a, b, c):
            return a * (lam**b - lam**(-c))

        try:
            # Initial parameter guess
            p0 = [1.0, 2.0, 1.0]
            bounds = ([0.01, 0.1, 0.1], [10.0, 10.0, 10.0])

            popt, _ = curve_fit(power_model, stretch, stress, p0=p0, bounds=bounds, maxfev=2000)

            def interpolator(x):
                return power_model(x, *popt)

            residual = np.mean((power_model(stretch, *popt) - stress)**2)

            return {
                'interpolator': interpolator,
                'method': f'power_law_a={popt[0]:.3f}_b={popt[1]:.3f}_c={popt[2]:.3f}',
                'score': residual,
                'params': popt
            }

        except Exception:
            return self._fit_polynomial(stretch, stress)

    def fit_dataset(self, dataset_name, methods=['spline', 'pchip', 'polynomial', 'exponential']):
        """Fit multiple curve fitting methods to a dataset and select the best."""

        data = self.load_experimental_data(dataset_name)
        stretch, stress = data['stretch'], data['stress']

        print(f"\nFitting curves to {dataset_name} dataset...")

        fits = {}
        for method in methods:
            if method in self.methods:
                try:
                    result = self.methods[method](stretch, stress)
                    fits[method] = result
                    print(f"  {method}: score = {result['score']:.6f}")
                except Exception as e:
                    print(f"  {method}: failed ({e})")
                    continue

        # Select best method based on score
        if fits:
            best_method = min(fits.keys(), key=lambda k: fits[k]['score'])
            best_fit = fits[best_method]
            print(f"  → Best method: {best_method} (score = {best_fit['score']:.6f})")
        else:
            # Emergency fallback
            print("  → All methods failed, using linear interpolation")
            from scipy.interpolate import interp1d
            best_fit = {
                'interpolator': interp1d(stretch, stress, kind='linear', fill_value='extrapolate'),
                'method': 'linear_fallback',
                'score': np.inf
            }

        # Store the fit
        self.fitted_curves[dataset_name] = {
            'best_fit': best_fit,
            'all_fits': fits,
            'data': data
        }

        return best_fit

    def generate_synthetic_data(self, dataset_name, n_points=200, extrapolation_factor=1.05):
        """Generate synthetic data from fitted curve."""

        if dataset_name not in self.fitted_curves:
            self.fit_dataset(dataset_name)

        fit_result = self.fitted_curves[dataset_name]
        interpolator = fit_result['best_fit']['interpolator']
        original_data = fit_result['data']

        # Define extended range
        stretch_min = original_data['stretch'].min()
        stretch_max = original_data['stretch'].max()

        # Slight extrapolation for better generalization
        extended_min = max(1.01, stretch_min / extrapolation_factor)
        extended_max = stretch_max * extrapolation_factor

        # Generate synthetic stretches
        stretch_synthetic = np.linspace(extended_min, extended_max, n_points)

        # Generate synthetic stresses
        stress_synthetic = interpolator(stretch_synthetic)

        # Ensure physical realism (no negative stresses for extension)
        stress_synthetic = np.maximum(stress_synthetic, 0.0)

        # Compute invariants using correct deformation gradients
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

        return {
            'stretch': stretch_synthetic,
            'stress': stress_synthetic,
            'I1': I1_synthetic,
            'I2': I2_synthetic,
            'method': fit_result['best_fit']['method'],
            'fit_score': fit_result['best_fit']['score'],
            'dataset': dataset_name,
            'n_points': n_points
        }

    def plot_curve_fits(self, datasets=['UT', 'ET', 'PS']):
        """Plot all curve fits against experimental data."""

        n_datasets = len(datasets)
        fig, axes = plt.subplots(1, n_datasets, figsize=(5*n_datasets, 5))
        if n_datasets == 1:
            axes = [axes]

        for i, dataset in enumerate(datasets):
            ax = axes[i]

            # Fit if not already done
            if dataset not in self.fitted_curves:
                self.fit_dataset(dataset)

            # Get original data
            original_data = self.fitted_curves[dataset]['data']
            best_fit = self.fitted_curves[dataset]['best_fit']

            # Plot experimental data
            ax.scatter(original_data['stretch'], original_data['stress'],
                      color='red', s=60, alpha=0.8, label='Experimental', zorder=3)

            # Generate and plot fitted curve
            synthetic_data = self.generate_synthetic_data(dataset, n_points=150)
            ax.plot(synthetic_data['stretch'], synthetic_data['stress'],
                   'b-', linewidth=2, label=f'Fitted Curve ({best_fit["method"]})', zorder=2)

            # Formatting
            ax.set_xlabel('Stretch λ')
            ax.set_ylabel('Nominal Stress P₁₁ [MPa]')
            ax.set_title(f'{dataset}: Curve Fit (Score={best_fit["score"]:.4f})')
            ax.grid(True, alpha=0.3, zorder=1)
            ax.legend()

            # Highlight extrapolated regions
            exp_min, exp_max = original_data['stretch'].min(), original_data['stretch'].max()
            ax.axvline(x=exp_min, color='gray', linestyle='--', alpha=0.5)
            ax.axvline(x=exp_max, color='gray', linestyle='--', alpha=0.5)

        plt.tight_layout()
        plt.savefig('curve_fits_comparison.png', dpi=300, bbox_inches='tight')
        print("Curve fit comparison saved to: curve_fits_comparison.png")
        plt.show()

    def save_synthetic_datasets(self, output_dir='training_data_curves'):
        """Save synthetic datasets from curve fitting."""

        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        datasets = ['UT', 'ET', 'PS']

        for dataset in datasets:
            # Generate synthetic data with different densities
            densities = [100, 200, 500]

            for n_points in densities:
                synthetic_data = self.generate_synthetic_data(dataset, n_points=n_points)

                # Format as X, Y arrays
                X_synthetic = synthetic_data['stretch'].reshape(-1, 1)
                Y_synthetic = synthetic_data['stress'].reshape(-1, 1)

                # Save as .npy file
                filename = f"{dataset}_curve_fit_{n_points}pts.npy"
                filepath = output_path / filename

                with open(filepath, 'wb') as f:
                    np.save(f, [X_synthetic, Y_synthetic], allow_pickle=True)

                print(f"Saved {filepath}: {n_points} synthetic points")

                # Save metadata
                metadata = {
                    'dataset': dataset,
                    'method': synthetic_data['method'],
                    'fit_score': synthetic_data['fit_score'],
                    'n_points': n_points,
                    'stretch_range': [synthetic_data['stretch'].min(), synthetic_data['stretch'].max()]
                }

                metadata_file = output_path / f"{dataset}_curve_fit_{n_points}pts_metadata.pkl"
                with open(metadata_file, 'wb') as f:
                    pickle.dump(metadata, f)

    def compare_methods(self, dataset_name):
        """Compare all fitting methods for a single dataset."""

        # Fit all methods
        all_methods = list(self.methods.keys())
        self.fit_dataset(dataset_name, methods=all_methods)

        fits = self.fitted_curves[dataset_name]['all_fits']
        data = self.fitted_curves[dataset_name]['data']

        # Create comparison plot
        n_methods = len(fits)
        fig, axes = plt.subplots(2, (n_methods + 1) // 2, figsize=(15, 10))
        axes = axes.flatten()

        for i, (method, fit_result) in enumerate(fits.items()):
            ax = axes[i]

            # Plot experimental data
            ax.scatter(data['stretch'], data['stress'], color='red', s=50, alpha=0.7, label='Experimental')

            # Plot fitted curve
            stretch_dense = np.linspace(data['stretch'].min(), data['stretch'].max(), 100)
            stress_pred = fit_result['interpolator'](stretch_dense)
            ax.plot(stretch_dense, stress_pred, 'b-', linewidth=2, label=method)

            ax.set_title(f'{method} (Score: {fit_result["score"]:.4f})')
            ax.set_xlabel('Stretch λ')
            ax.set_ylabel('Stress [MPa]')
            ax.legend()
            ax.grid(True, alpha=0.3)

        # Hide unused subplots
        for i in range(len(fits), len(axes)):
            axes[i].set_visible(False)

        plt.suptitle(f'{dataset_name}: Curve Fitting Method Comparison')
        plt.tight_layout()
        plt.savefig(f'{dataset_name}_method_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()


def main():
    """Main function to demonstrate curve fitting approach."""

    print("=== MODEL-FREE CURVE FITTING FOR SYNTHETIC DATA GENERATION ===")

    generator = CurveFittingGenerator()

    # Fit curves to all datasets
    datasets = ['UT', 'ET', 'PS']

    print("\n1. Fitting curves to experimental data...")
    for dataset in datasets:
        generator.fit_dataset(dataset)

    print("\n2. Generating synthetic datasets...")
    generator.save_synthetic_datasets()

    print("\n3. Creating comparison plots...")
    generator.plot_curve_fits()

    print("\n4. Method comparison for UT dataset...")
    generator.compare_methods('UT')

    print("\n5. Usage example:")
    print("synthetic_data = generator.generate_synthetic_data('UT', n_points=500)")
    print("# Use synthetic_data['I1'], synthetic_data['I2'] for neural network training")


if __name__ == "__main__":
    main()