# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a neural network-based hyperelastic material characterization project implementing Invariant-based Constitutive Neural Networks (ICNNs) for rubber-like materials. The project trains neural networks to predict material behavior from experimental data and enforces physical constraints like convexity and symmetry.

## Architecture

### Core Components

**Neural Network Implementations:**
- `nnmat.ipynb`: TensorFlow/Keras implementation with Jupyter notebook interface
- `pytorch_hyperelastic.py`: PyTorch implementation with similar functionality

**Physics and Mechanics:**
- `mechanics.py`: Computes nominal stress from NN outputs for different test types (UT, ET, PS)
- Physics-informed loss functions enforce material stability constraints

**Visualization:**
- `visualization.py`: Comprehensive plotting functions for stress-strain curves, energy landscapes, and model validation

### Data Structure

**Training Data:**
- `*.npy` files: Processed tensor data for different test types
  - `UT.npy`: Uniaxial tension
  - `ET.npy`: Equibiaxial tension
  - `PS.npy`: Pure shear
  - `treloar_all.npy`: Combined dataset
- `*20.csv` files: Treloar's experimental reference data (F11=deformation, P11=stress)

**Model Outputs:**
- `savednet/` directory: Contains trained models, weights, normalization factors, and hyperparameters

## Key Features

**Physics-Informed Training:**
- Enforces convexity through Leading Principal Minors constraints
- Symmetry constraints on the Hessian matrix
- Multi-fidelity data weighting (high-fidelity vs low-fidelity)

**Neural Network Architecture:**
- Input: Normalized strain invariants I1, I2
- Output: Energy Ψ and its derivatives ∂Ψ/∂I1, ∂Ψ/∂I2
- Activation functions: Sigmoid for hidden layers, linear for output

## Development Commands

### Environment Setup
```bash
# Install dependencies with uv
uv sync

# Activate environment (optional - uv run handles this automatically)
source .venv/bin/activate
```

### Running Training
```bash
# PyTorch implementation (main training script)
uv run python pytorch_hyperelastic.py

# Reference notebook (requires additional TensorFlow dependencies)
# jupyter notebook nnmat.ipynb
```

### Dependencies
Core dependencies (managed via pyproject.toml):
- PyTorch >= 2.0.0
- NumPy >= 1.24.0
- Matplotlib >= 3.6.0
- Pandas >= 1.5.0
- scikit-learn >= 1.2.0

The notebook (`nnmat.ipynb`) is kept for reference but the main development focus is on the PyTorch implementation.

### Model Validation
Models are validated against Treloar's experimental data using:
- Stress-strain curve comparisons
- Energy landscape visualization
- Physics constraint verification (convexity, symmetry)

## Important Notes

**Data Processing:**
- All invariants and energy values are normalized using mean/std from training data
- Normalization factors are saved with each model for consistent inference

**Model Saving:**
- Models saved with timestamp-based naming
- Includes architecture, weights, normalization factors, and training history
- Hyperparameters saved in separate text files

**Test Types:**
- UT: Uniaxial tension (λ₂ = λ₃ = 1/√λ₁)
- ET: Equibiaxial tension (λ₁ = λ₂, λ₃ = 1/λ₁²)
- PS: Pure shear (λ₂ = 1/λ₁, λ₃ = 1)

The physics-informed approach ensures trained models satisfy fundamental material stability requirements while accurately capturing experimental behavior.