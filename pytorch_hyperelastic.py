import numpy as np
import numpy._core as np_core
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.serialization import add_safe_globals
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
plt.switch_backend('agg')
import pickle
plt.rcParams.update(plt.rcParamsDefault)
import datetime
import os
import logging
import argparse
from visualization import (
    plot_nominal_stress_vs_stretch,
    plot_training_stress_vs_stretch,
    plot_outputs_vs_invariants,
    plot_energia_vs_stretch,
    plot_nominal_vs_stretch
)
from mechanics import compute_nominal_stress
import pandas as pd

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f'Using device: {device}')

# Set default dtype to float64
torch.set_default_dtype(torch.float64)
logger.info('Set default PyTorch dtype to float64')

# Allow loading checkpoints saved before PyTorch 2.6 safe-unpickling change
add_safe_globals([np.dtype, np_core.multiarray.scalar])


class HyperelasticNN(nn.Module):
    """Neural network for hyperelastic material modeling."""
    
    def __init__(self, layer_sizes):
        super(HyperelasticNN, self).__init__()
        layers = []
        for i in range(len(layer_sizes) - 2):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))
            layers.append(nn.Sigmoid())
        # Output layer (linear activation)
        layers.append(nn.Linear(layer_sizes[-2], layer_sizes[-1]))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class PhysicsInformedLoss:
    """Physics-informed loss for hyperelastic materials."""
    
    def __init__(self, F, C, C_inv, I1, sigma_gt, norm_factors, 
                 impose_convexity=True, n_hf=0, a1=1.0, a2=5.0, a3=0.001, a_hf=10):
        self.F = torch.from_numpy(F).to(device)
        self.C = torch.from_numpy(C).to(device)
        self.C_inv = torch.from_numpy(C_inv).to(device)
        self.I1 = torch.from_numpy(I1).to(device)
        self.P_gt = torch.from_numpy(sigma_gt).to(device)
        
        self.impose_convexity = impose_convexity
        self.n_hf = n_hf
        self.a1 = a1
        self.a2 = a2
        self.a3 = a3
        self.a_hf = a_hf
        
        self.stdPsi = norm_factors["stdPsi"]
        self.stdI1 = norm_factors["stdI1"]
        self.stdI2 = norm_factors["stdI2"]
        
        self.ndata = F.shape[0]
    
    def compute_nominal_stress(self, y_pred, indices):
        """Compute nominal stress from NN outputs for selected samples."""
        idx = indices.long()
        F_batch = self.F[idx]
        C_batch = self.C[idx]
        C_inv_batch = self.C_inv[idx]
        I1_batch = self.I1[idx]

        if self.impose_convexity:
            d1 = y_pred[:, 1]**2 * self.stdPsi / self.stdI1
            d2 = y_pred[:, 2]**2 * self.stdPsi / self.stdI2
        else:
            d1 = y_pred[:, 1] * self.stdPsi / self.stdI1
            d2 = y_pred[:, 2] * self.stdPsi / self.stdI2

        p = -(2*d1 + 2*d2*(I1_batch - C_batch[:, 2, 2])) * C_batch[:, 2, 2]

        I1_matrix = I1_batch.unsqueeze(1).unsqueeze(2) * torch.eye(3, device=device).unsqueeze(0)

        P_list = []
        for i in range(idx.shape[0]):
            S_voigt = (2*d1[i]*torch.eye(3, device=device) + 
                      2*d2[i]*(I1_matrix[i] - C_batch[i]) + 
                      p[i]*C_inv_batch[i])
            P_tensor = torch.mm(F_batch[i], S_voigt)
            P_list.append(P_tensor)

        return torch.stack(P_list)
    
    def compute_gradients(self, model, inputs):
        """Compute first derivatives using autograd."""
        inputs_grad = inputs.clone().requires_grad_(True)
        outputs = model(inputs_grad)
        Psi = outputs[:, 0]
        
        # Compute gradients
        grad_outputs = torch.ones_like(Psi)
        grads = torch.autograd.grad(Psi, inputs_grad, grad_outputs=grad_outputs, 
                                   create_graph=True)[0]
        
        return grads[:, 0], grads[:, 1]  # dPsi/dI1, dPsi/dI2
    
    def compute_hessian(self, model, inputs):
        """Compute second derivatives (Hessian)."""
        inputs_grad = inputs.clone().requires_grad_(True)
        outputs = model(inputs_grad)
        
        if self.impose_convexity:
            dPsi1 = outputs[:, 1]**2 / self.stdI1
            dPsi2 = outputs[:, 2]**2 / self.stdI2
        else:
            dPsi1 = outputs[:, 1] / self.stdI1
            dPsi2 = outputs[:, 2] / self.stdI2
        
        # Compute second derivatives
        grad_dPsi1 = []
        grad_dPsi2 = []
        
        for i in range(2):  # For each input dimension
            grad_outputs = torch.zeros_like(inputs_grad)
            grad_outputs[:, i] = 1.0
            
            g1 = torch.autograd.grad(dPsi1.sum(), inputs_grad, 
                                    grad_outputs=None, create_graph=True)[0][:, i]
            g2 = torch.autograd.grad(dPsi2.sum(), inputs_grad, 
                                    grad_outputs=None, create_graph=True)[0][:, i]
            
            grad_dPsi1.append(g1 / (self.stdI1 if i == 0 else self.stdI2))
            grad_dPsi2.append(g2 / (self.stdI1 if i == 0 else self.stdI2))
        
        grad_dPsi1 = torch.stack(grad_dPsi1, dim=1)
        grad_dPsi2 = torch.stack(grad_dPsi2, dim=1)
        
        return grad_dPsi1, grad_dPsi2
    
    def __call__(self, model, inputs, y_pred, y_true, indices):
        """Compute total loss for a specific batch."""
        idx = indices.long()

        # Stress loss (nominal stress vs nominal data)
        P_pred = self.compute_nominal_stress(y_pred, idx)
        P_gt_batch = self.P_gt[idx]

        hf_mask = (idx < self.n_hf)
        lf_mask = ~hf_mask

        loss_sigma_hf = torch.tensor(0.0, device=device)
        loss_sigma_lf = torch.tensor(0.0, device=device)

        if hf_mask.any():
            P_pred_hf = P_pred[hf_mask]
            P_gt_hf = P_gt_batch[hf_mask]
            loss_sigma_hf += torch.sum((P_pred_hf[:, 0, 0] - P_gt_hf[:, 0, 0])**2)
            loss_sigma_hf += torch.sum((P_pred_hf[:, 1, 1] - P_gt_hf[:, 1, 1])**2)
            loss_sigma_hf += torch.sum((P_pred_hf[:, 2, 2] - P_gt_hf[:, 2, 2])**2)

        if lf_mask.any():
            P_pred_lf = P_pred[lf_mask]
            P_gt_lf = P_gt_batch[lf_mask]
            loss_sigma_lf += torch.sum((P_pred_lf[:, 0, 0] - P_gt_lf[:, 0, 0])**2)
            loss_sigma_lf += torch.sum((P_pred_lf[:, 1, 1] - P_gt_lf[:, 1, 1])**2)
            loss_sigma_lf += torch.sum((P_pred_lf[:, 2, 2] - P_gt_lf[:, 2, 2])**2)

        # Energy consistency loss
        dPsinorm_dI1norm, dPsinorm_dI2norm = self.compute_gradients(model, inputs)

        # Convert autograd gradients back to physical units
        dPsi_dI1_auto = dPsinorm_dI1norm * (self.stdPsi / self.stdI1)
        dPsi_dI2_auto = dPsinorm_dI2norm * (self.stdPsi / self.stdI2)

        # Network predictions already scaled to physical units
        dPsi_dI1_pred = dPsi_dI1_auto.new_empty(dPsi_dI1_auto.shape)
        dPsi_dI2_pred = dPsi_dI2_auto.new_empty(dPsi_dI2_auto.shape)
        if self.impose_convexity:
            dPsi_dI1_pred[:] = y_pred[:, 1]**2 * self.stdPsi / self.stdI1
            dPsi_dI2_pred[:] = y_pred[:, 2]**2 * self.stdPsi / self.stdI2
        else:
            dPsi_dI1_pred[:] = y_pred[:, 1] * self.stdPsi / self.stdI1
            dPsi_dI2_pred[:] = y_pred[:, 2] * self.stdPsi / self.stdI2

        loss_Psi_hf = torch.tensor(0.0, device=device)
        loss_Psi_lf = torch.tensor(0.0, device=device)

        if hf_mask.any():
            y_pred_hf = y_pred[hf_mask]
            y_true_hf = y_true[hf_mask]
            loss_Psi_hf += torch.sum((y_pred_hf[:, 0] - y_true_hf[:, 0])**2)
            if self.impose_convexity:
                loss_Psi_hf += torch.sum((dPsi_dI1_pred[hf_mask] - dPsi_dI1_auto[hf_mask])**2)
                loss_Psi_hf += torch.sum((dPsi_dI2_pred[hf_mask] - dPsi_dI2_auto[hf_mask])**2)
            else:
                loss_Psi_hf += torch.sum((dPsi_dI1_pred[hf_mask] - dPsi_dI1_auto[hf_mask])**2)
                loss_Psi_hf += torch.sum((dPsi_dI2_pred[hf_mask] - dPsi_dI2_auto[hf_mask])**2)

        if lf_mask.any():
            y_pred_lf = y_pred[lf_mask]
            y_true_lf = y_true[lf_mask]
            loss_Psi_lf += torch.sum((y_pred_lf[:, 0] - y_true_lf[:, 0])**2)
            if self.impose_convexity:
                loss_Psi_lf += torch.sum((dPsi_dI1_pred[lf_mask] - dPsi_dI1_auto[lf_mask])**2)
                loss_Psi_lf += torch.sum((dPsi_dI2_pred[lf_mask] - dPsi_dI2_auto[lf_mask])**2)
            else:
                loss_Psi_lf += torch.sum((dPsi_dI1_pred[lf_mask] - dPsi_dI1_auto[lf_mask])**2)
                loss_Psi_lf += torch.sum((dPsi_dI2_pred[lf_mask] - dPsi_dI2_auto[lf_mask])**2)

        # Physics constraints
        if self.impose_convexity:
            grad_dPsi1_norm, grad_dPsi2_norm = self.compute_hessian(model, inputs)

            # Convert Hessian entries to physical units
            grad_dPsi1 = grad_dPsi1_norm * (self.stdPsi / self.stdI1) / torch.tensor([self.stdI1, self.stdI2], device=device)
            grad_dPsi2 = grad_dPsi2_norm * (self.stdPsi / self.stdI2) / torch.tensor([self.stdI1, self.stdI2], device=device)

            # Symmetry loss
            loss_symm = torch.sum(torch.abs(grad_dPsi1[:, 1] - grad_dPsi2[:, 0]))

            # Convexity loss (Leading Principal Minors)
            dI1dI1 = grad_dPsi1[:, 0]
            dI1dI2 = grad_dPsi1[:, 1]
            dI2dI2 = grad_dPsi2[:, 1]

            LPM1 = dI1dI1
            LPM2 = dI1dI1 * dI2dI2 - dI1dI2 * dI1dI2

            zeros = torch.zeros_like(LPM1)
            loss_conv = torch.sum(torch.max(-LPM1, zeros))
            loss_conv += torch.sum(torch.max(-LPM2, zeros))
        else:
            loss_symm = torch.tensor(0.0, device=device)
            loss_conv = torch.tensor(0.0, device=device)

        # Total loss
        loss_hf = self.a2 * loss_sigma_hf + self.a1 * loss_Psi_hf
        loss_lf = self.a2 * loss_sigma_lf + self.a1 * loss_Psi_lf
        total_loss = self.a_hf * loss_hf + loss_lf

        if self.impose_convexity:
            total_loss += self.a3 * (loss_symm + loss_conv)

        return total_loss, loss_sigma_hf + loss_sigma_lf, loss_symm, loss_conv


# ===========================
# Training Functions
# ===========================

def set_random_seed(seed):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_training_dataset(dataset_name):
    """Load (X, Y) arrays from known training data locations."""
    candidate_paths = []

    # Allow explicit path
    if os.path.isfile(dataset_name):
        candidate_paths.append(dataset_name)
    else:
        candidate_dirs = ['training_data', 'training_data_curves', 'training_data_synthetic']
        for directory in candidate_dirs:
            candidate_paths.append(os.path.join(directory, f'{dataset_name}.npy'))

    for path in candidate_paths:
        if os.path.isfile(path):
            logger.info(f"Loading dataset '{dataset_name}' from {path}")
            with open(path, 'rb') as f:
                return np.load(f, allow_pickle=True)

    searched = ', '.join(candidate_paths)
    raise FileNotFoundError(f"Could not find dataset '{dataset_name}'. Looked in: {searched}")


def infer_test_type(dataset_name):
    """Infer mechanical test type (UT/ET/PS) from dataset name."""
    if not dataset_name:
        return None

    normalized = dataset_name.upper().replace('\\', '/').split('/')
    tokens = []
    for part in normalized:
        tokens.extend(part.split('_'))

    valid_tests = {'UT', 'ET', 'PS'}
    for token in tokens:
        if token in valid_tests:
            return token

    # Fallback to prefix/suffix check
    for test in valid_tests:
        if dataset_name.upper().startswith(test) or dataset_name.upper().endswith(test):
            return test

    return None

def train_single_model(dataset_name, seed, args, output_dir):
    """
    Train a single model on a dataset with given random seed.

    Returns:
        dict: Training results including model, history, metrics
    """
    set_random_seed(seed)

    if dataset_name == 'treloar_all':
        raise ValueError("'treloar_all' mixes multiple test types without labels. Provide UT/ET/PS-specific datasets instead.")

    # Model configuration
    NN = [2, 8, 3]
    model_name = f"{dataset_name}_{seed}"
    impose_convexity = True
    learning_rate = args.lr
    if args.resume_path:
        learning_rate *= args.lr_scale
        logger.info(f"Resume requested: scaling learning rate to {learning_rate:.2e}")
    n_epoch = args.epochs

    # Physics parameters
    n_offx = n_offy = n_equi = n_strx = n_stry = 0
    n_hf = n_offx + n_offy + n_equi + n_strx + n_stry
    a1, a2, a3, a_hf = 1.0, 5.0, 0.001, 10

    logger.info(f"Training {model_name} with seed {seed}")
    logger.info(f"Hyperparameters: NN={NN}, LR={learning_rate}, epochs={n_epoch}")

    # Load dataset
    X, Y = load_training_dataset(dataset_name)

    logger.info(f"Dataset shape: X={X.shape}, Y={Y.shape}")

    # Preprocessing - Construct deformation gradient based on test type
    ndata = X.shape[0]
    F = np.zeros([ndata, 3, 3])

    if X.shape[1] == 1:
        stretch = X[:, 0]

        # Determine test type and set appropriate deformation gradient
        test_type = infer_test_type(dataset_name)

        if test_type == 'UT':
            # Uniaxial Tension: λ₁=λ, λ₂=λ₃=1/√λ (incompressible)
            F[:, 0, 0] = stretch
            F[:, 1, 1] = 1.0/np.sqrt(stretch)
            F[:, 2, 2] = 1.0/np.sqrt(stretch)
            logger.info("Using Uniaxial Tension deformation: λ₁=λ, λ₂=λ₃=1/√λ")

        elif test_type == 'ET':
            # Equibiaxial Tension: λ₁=λ₂=λ, λ₃=1/λ² (incompressible)
            F[:, 0, 0] = stretch
            F[:, 1, 1] = stretch
            F[:, 2, 2] = 1.0/(stretch**2)
            logger.info("Using Equibiaxial Tension deformation: λ₁=λ₂=λ, λ₃=1/λ²")

        elif test_type == 'PS':
            # Pure Shear: λ₁=λ, λ₂=1/λ, λ₃=1 (incompressible)
            F[:, 0, 0] = stretch
            F[:, 1, 1] = 1.0/stretch
            F[:, 2, 2] = 1.0
            logger.info("Using Pure Shear deformation: λ₁=λ, λ₂=1/λ, λ₃=1")

        else:
            # Default to Uniaxial Tension for unknown datasets
            F[:, 0, 0] = stretch
            F[:, 1, 1] = 1.0/np.sqrt(stretch)
            F[:, 2, 2] = 1.0/np.sqrt(stretch)
            logger.warning(f"Could not infer test type from '{dataset_name}', defaulting to Uniaxial Tension")

        # Verify incompressibility
        det_F = np.linalg.det(F)
        logger.info(f"det(F) range: [{det_F.min():.6f}, {det_F.max():.6f}] (should be ~1.0)")

    FT = np.transpose(F, axes=[0, 2, 1])

    P_gt = np.zeros_like(F)
    if Y.shape[1] == 1:
        P_gt[:, 0, 0] = Y[:, 0]

    F_inv = np.linalg.inv(F)
    F_inv_T = np.linalg.inv(np.transpose(F, [0, 2, 1]))
    S = np.einsum('...ik,...kl->...il', F_inv, P_gt)
    b = C = np.einsum('...ik,...kj->...ij', FT, F)
    C_inv = np.linalg.inv(C)
    I1 = C.trace(axis1=1, axis2=2)
    I2 = 1/2*(I1**2 - np.trace(np.einsum("...ij,...jk->...ik", C, C), axis1=1, axis2=2))

    Psi_gt = np.zeros(ndata)
    for i in range(1, ndata):
        if C[i, 0, 0] != 1 or C[i, 1, 1] != 1:
            # Trapezoidal integration in terms of nominal stress and stretch
            P_avg = 0.5 * (P_gt[i, 0, 0] + P_gt[i-1, 0, 0])
            lambda_avg = 0.5 * (stretch[i] + stretch[i-1])
            delta_lambda = stretch[i] - stretch[i-1]
            Psi_gt[i] = Psi_gt[i-1] + P_avg * delta_lambda / lambda_avg

    meanPsi, stdPsi = np.mean(Psi_gt), np.std(Psi_gt)
    meanI1, stdI1 = np.mean(I1), np.std(I1)
    meanI2, stdI2 = np.mean(I2), np.std(I2)

    norm_factors = {"meanPsi": meanPsi, "stdPsi": stdPsi,
                    "meanI1": meanI1, "stdI1": stdI1,
                    "meanI2": meanI2, "stdI2": stdI2}

    # Normalize data
    Psinorm = (Psi_gt - meanPsi)/stdPsi
    I1norm = (I1 - meanI1)/stdI1
    I2norm = (I2 - meanI2)/stdI2

    # Prepare PyTorch tensors
    inputs = np.array([I1norm, I2norm]).transpose()
    Y_train = np.zeros((ndata, 3))
    Y_train[:, 0] = Psinorm

    inputs_tensor = torch.from_numpy(inputs).to(device)
    Y_train_tensor = torch.from_numpy(Y_train).to(device)
    indices_tensor = torch.arange(ndata, device=device)

    # Create DataLoader
    batch_size = min(128, ndata)
    dataset = TensorDataset(inputs_tensor, Y_train_tensor, indices_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Create model
    model = HyperelasticNN(NN).to(device)
    if args.resume_path:
        try:
            checkpoint = torch.load(args.resume_path, map_location=device, weights_only=False)
            state_dict = checkpoint.get('model_state_dict', checkpoint)
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            logger.info(f"Loaded pretrained weights from {args.resume_path}")
            if missing:
                logger.warning(f"Missing keys when loading state_dict: {missing}")
            if unexpected:
                logger.warning(f"Unexpected keys when loading state_dict: {unexpected}")
        except Exception as load_err:
            logger.error(f"Failed to load checkpoint from {args.resume_path}: {load_err}")
    total_params = sum(p.numel() for p in model.parameters())
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Create learning rate scheduler
    scheduler = None
    if args.scheduler:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=100, min_lr=1e-6
        )

    # Create loss function
    loss_fn = PhysicsInformedLoss(F, C, C_inv, I1, P_gt, norm_factors,
                                  impose_convexity, n_hf, a1, a2, a3, a_hf)

    # Training loop
    history = {'loss': [], 'loss_sigma': [], 'symmetry': [], 'convexity': []}
    model.train()

    for epoch in range(n_epoch):
        epoch_loss = 0.0
        epoch_sigma_loss = 0.0
        epoch_symm_loss = 0.0
        epoch_conv_loss = 0.0

        for batch_inputs, batch_targets, batch_indices in dataloader:
            optimizer.zero_grad()

            y_pred = model(batch_inputs)
            total_loss, sigma_loss, symm_loss, conv_loss = loss_fn(model, batch_inputs,
                                                                    y_pred, batch_targets, batch_indices)

            total_loss.backward()
            optimizer.step()

            epoch_loss += total_loss.item()
            epoch_sigma_loss += sigma_loss.item()
            epoch_symm_loss += symm_loss.item()
            epoch_conv_loss += conv_loss.item()

        # Average losses over batches
        num_batches = len(dataloader)
        epoch_loss /= num_batches
        epoch_sigma_loss /= num_batches
        epoch_symm_loss /= num_batches
        epoch_conv_loss /= num_batches

        history['loss'].append(epoch_loss)
        history['loss_sigma'].append(epoch_sigma_loss)
        history['symmetry'].append(epoch_symm_loss)
        history['convexity'].append(epoch_conv_loss)

        # Log progress each epoch so long runs remain traceable
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f'Epoch [{epoch+1}/{n_epoch}] - Total: {epoch_loss:.6f}, '
                    f'Stress: {epoch_sigma_loss:.6f}, Symm: {epoch_symm_loss:.6f}, '
                    f'Conv: {epoch_conv_loss:.6f}, LR: {current_lr:.2e}')

        # Update learning rate scheduler
        if scheduler is not None:
            scheduler.step(epoch_loss)

    # Evaluate model
    validation_metrics = evaluate_model(model, dataset_name, norm_factors,
                                       impose_convexity, meanI1, stdI1, meanI2, stdI2, stdPsi)

    return {
        'model': model,
        'history': history,
        'norm_factors': norm_factors,
        'validation_metrics': validation_metrics,
        'model_name': model_name,
        'total_params': total_params,
        'seed': seed
    }

def evaluate_model(model, dataset_name, norm_factors, impose_convexity, meanI1, stdI1, meanI2, stdI2, stdPsi):
    """Evaluate model against experimental data."""
    try:
        test_type = infer_test_type(dataset_name)

        # Load experimental data (fall back to canonical test type CSV)
        csv_candidates = []
        if dataset_name:
            csv_candidates.append(f"{dataset_name}20.csv")
            csv_candidates.append(os.path.join('training_data', f"{dataset_name}20.csv"))
        if test_type and test_type != dataset_name:
            csv_candidates.append(f"{test_type}20.csv")
            csv_candidates.append(os.path.join('training_data', f"{test_type}20.csv"))

        exp_data = None
        for csv_file in csv_candidates:
            if csv_file and os.path.isfile(csv_file):
                exp_data = pd.read_csv(csv_file)
                logger.info(f"Loaded experimental CSV for evaluation: {csv_file}")
                break

        if exp_data is None:
            logger.warning(f"Skipping evaluation for {dataset_name}: no matching experimental CSV found.")
            return {'mse': float('inf'), 'mae': float('inf'), 'r2': -float('inf')}

        F11_exp = exp_data['F11'].values
        P11_exp = exp_data['P11'].values

        # Generate predictions
        stretch_range = np.linspace(F11_exp.min(), F11_exp.max(), 100)

        # Convert stretch to deformation gradient for inferred test type
        resolved_test = test_type or 'UT'
        F_pred = np.zeros([len(stretch_range), 3, 3])
        if resolved_test == 'ET':
            F_pred[:, 0, 0] = stretch_range
            F_pred[:, 1, 1] = stretch_range
            F_pred[:, 2, 2] = 1.0/(stretch_range**2)
        elif resolved_test == 'PS':
            F_pred[:, 0, 0] = stretch_range
            F_pred[:, 1, 1] = 1.0/stretch_range
            F_pred[:, 2, 2] = 1.0
        else:
            F_pred[:, 0, 0] = stretch_range
            F_pred[:, 1, 1] = 1.0/np.sqrt(stretch_range)
            F_pred[:, 2, 2] = 1.0/np.sqrt(stretch_range)

        # Compute strain invariants
        FT_pred = np.transpose(F_pred, axes=[0, 2, 1])
        C_pred = np.einsum('...ik,...kj->...ij', FT_pred, F_pred)
        I1_pred = C_pred.trace(axis1=1, axis2=2)
        I2_pred = 0.5*(I1_pred**2 - np.trace(np.einsum("...ij,...jk->...ik", C_pred, C_pred), axis1=1, axis2=2))

        # Normalize invariants
        I1norm_pred = (I1_pred - meanI1) / stdI1
        I2norm_pred = (I2_pred - meanI2) / stdI2

        # Predict using model
        inputs_pred = np.array([I1norm_pred, I2norm_pred]).transpose()
        inputs_pred_tensor = torch.from_numpy(inputs_pred).to(device)

        model.eval()
        with torch.no_grad():
            y_pred_val = model(inputs_pred_tensor)

        y_pred_np = y_pred_val.cpu().numpy()

        # Compute stress quantities from NN outputs
        if impose_convexity:
            d1 = y_pred_np[:, 1]**2 * stdPsi / stdI1
            d2 = y_pred_np[:, 2]**2 * stdPsi / stdI2
        else:
            d1 = y_pred_np[:, 1] * stdPsi / stdI1
            d2 = y_pred_np[:, 2] * stdPsi / stdI2

        C_inv_pred = np.linalg.inv(C_pred)
        p_term = -(2*d1 + 2*d2*(I1_pred - C_pred[:, 2, 2])) * C_pred[:, 2, 2]

        P11_pred = np.zeros_like(stretch_range)
        eye3 = np.eye(3)
        for i in range(len(stretch_range)):
            S_voigt = (2*d1[i] * eye3 +
                       2*d2[i] * (I1_pred[i] * eye3 - C_pred[i]) +
                       p_term[i] * C_inv_pred[i])
            sigma = F_pred[i] @ S_voigt @ F_pred[i].T
            P_tensor = sigma @ np.linalg.inv(F_pred[i].T)
            P11_pred[i] = P_tensor[0, 0]

        # Compute error metrics
        P11_pred_interp = np.interp(F11_exp, stretch_range, P11_pred)
        mse = np.mean((P11_exp - P11_pred_interp)**2)
        mae = np.mean(np.abs(P11_exp - P11_pred_interp))
        r2 = 1 - np.sum((P11_exp - P11_pred_interp)**2) / np.sum((P11_exp - np.mean(P11_exp))**2)

        return {
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'stretch_exp': F11_exp,
            'stress_exp': P11_exp,
            'stretch_pred': stretch_range,
            'stress_pred': P11_pred
        }

    except Exception as e:
        logger.warning(f"Could not evaluate model for {dataset_name}: {e}")
        return {'mse': float('inf'), 'mae': float('inf'), 'r2': -float('inf')}

def save_model_artifacts(result, output_dir, args):
    """Save model, history, and artifacts."""
    model_name = result['model_name']

    # Save model
    model_fname = f"{output_dir}/{model_name}.pth"
    torch.save({
        'model_state_dict': result['model'].state_dict(),
        'norm_factors': result['norm_factors'],
        'architecture': [2, 4, 3],
        'validation_metrics': result['validation_metrics']
    }, model_fname)

    # Save history
    history_fname = f"{output_dir}/{model_name}_history.pkl"
    with open(history_fname, 'wb') as f:
        pickle.dump(result['history'], f)

    return model_fname, history_fname

def generate_validation_plot(result, output_dir, dataset_name):
    """Generate validation plot comparing model predictions vs experimental data."""
    try:
        validation_metrics = result['validation_metrics']

        if 'stretch_exp' not in validation_metrics:
            logger.warning(f"No validation data available for {dataset_name}")
            return

        # Create validation plot
        validation_plot_path = f"{output_dir}/validation_{dataset_name}.png"
        plt.figure(figsize=(10, 6))

        plt.plot(validation_metrics['stretch_exp'], validation_metrics['stress_exp'],
                'ro', markersize=8, label=f'{dataset_name} Experimental (Treloar)', alpha=0.8)
        plt.plot(validation_metrics['stretch_pred'], validation_metrics['stress_pred'],
                'b-', linewidth=2, label=f'{dataset_name} NN Prediction')

        plt.xlabel('Stretch λ₁₁', fontsize=12)
        plt.ylabel('Nominal Stress P₁₁ [MPa]', fontsize=12)
        plt.title(f'{dataset_name} Test: Neural Network vs Experimental Data', fontsize=14)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(validation_plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Validation plot saved: {validation_plot_path}")

    except Exception as e:
        logger.warning(f"Could not generate validation plot for {dataset_name}: {e}")

# ===========================
# Main Training Script
# ===========================

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train hyperelastic neural networks')
    parser.add_argument('--datasets', nargs='+',
                       default=['UT', 'ET', 'PS'],
                       help='Datasets to train on (accepts synthetic names like UT_curve_fit_200pts)')
    parser.add_argument('--epochs', type=int, default=10000,
                       help='Number of training epochs (default: 1000)')
    parser.add_argument('--lr', type=float, default=0.01,
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--scheduler', action='store_true',
                       help='Use learning rate scheduler')
    parser.add_argument('--resume-path', type=str, default=None,
                        help='Optional path to a saved model (.pth) to initialize weights for fine-tuning')
    parser.add_argument('--lr-scale', type=float, default=1.0,
                        help='Scale factor applied to --lr when loading pretrained weights (default: 1.0)')
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_arguments()

    timestamp = datetime.datetime.now().strftime("%d%m%Y_%H%M%S")
    results = {}

    cartella = 'savednet/' + timestamp
    if not os.path.exists("savednet"):
        os.makedirs("savednet")
        logger.info("Created 'savednet' directory")
    if not os.path.exists(cartella):
        os.makedirs(cartella)
        logger.info(f"Created output directory: {cartella}")

    logger.info("=== Starting Hyperelastic Neural Network Training ===")
    logger.info(f"Training session: {timestamp}")
    logger.info(f"Selected datasets: {args.datasets}")
    logger.info(f"Training epochs: {args.epochs}")
    logger.info(f"Learning rate: {args.lr}")

    # Train models using the new function
    for dataset_name in args.datasets:
        # Use a fixed seed for single model training
        seed = 42

        # Train the model
        result = train_single_model(dataset_name, seed, args, cartella)

        # Save model artifacts
        model_fname, history_fname = save_model_artifacts(result, cartella, args)

        # Generate validation plot
        generate_validation_plot(result, cartella, dataset_name)

        # Log final results
        history = result['history']
        logger.info('=== Training Summary ===')
        logger.info(f'Final Total Loss: {history["loss"][-1]:.6f}')
        logger.info(f'Final Stress Loss: {history["loss_sigma"][-1]:.6f}')
        logger.info(f'Final Symmetry Loss: {history["symmetry"][-1]:.6f}')
        logger.info(f'Final Convexity Loss: {history["convexity"][-1]:.6f}')

        metrics = result['validation_metrics']
        logger.info(f"Validation metrics - MSE: {metrics['mse']:.6f}, MAE: {metrics['mae']:.6f}, R²: {metrics['r2']:.6f}")

        logger.info(f"=== Completed training for {dataset_name} ===\n")

    logger.info("=== ALL TRAINING COMPLETE ===")
    logger.info(f"Results saved in: {cartella}")
    logger.info(f"Log file: training.log")
