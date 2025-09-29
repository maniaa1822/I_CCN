import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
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
        self.sigma_gt = torch.from_numpy(sigma_gt).to(device)
        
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
    
    def compute_stress(self, y_pred):
        """Compute Cauchy stress from NN outputs."""
        if self.impose_convexity:
            d1 = y_pred[:, 1]**2 * self.stdPsi / self.stdI1
            d2 = y_pred[:, 2]**2 * self.stdPsi / self.stdI2
        else:
            d1 = y_pred[:, 1] * self.stdPsi / self.stdI1
            d2 = y_pred[:, 2] * self.stdPsi / self.stdI2
        
        p = -(2*d1 + 2*d2*(self.I1 - self.C[:, 2, 2])) * self.C[:, 2, 2]
        
        I1_matrix = self.I1.unsqueeze(1).unsqueeze(2) * torch.eye(3, device=device).unsqueeze(0)
        
        sigma_list = []
        for i in range(self.ndata):
            S_voigt = (2*d1[i]*torch.eye(3, device=device) + 
                      2*d2[i]*(I1_matrix[i] - self.C[i]) + 
                      p[i]*self.C_inv[i])
            sigma = torch.mm(self.F[i], torch.mm(S_voigt, self.F[i].t()))
            sigma_list.append(sigma)
        
        return torch.stack(sigma_list)
    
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
    
    def __call__(self, model, inputs, y_pred, y_true):
        """Compute total loss."""
        # Stress loss
        sigma_pred = self.compute_stress(y_pred)
        
        loss_sigma_hf = torch.sum((sigma_pred[:self.n_hf, 0, 0] - self.sigma_gt[:self.n_hf, 0, 0])**2)
        loss_sigma_hf += torch.sum((sigma_pred[:self.n_hf, 1, 1] - self.sigma_gt[:self.n_hf, 1, 1])**2)
        loss_sigma_hf += torch.sum((sigma_pred[:self.n_hf, 2, 2] - self.sigma_gt[:self.n_hf, 2, 2])**2)
        
        loss_sigma_lf = torch.sum((sigma_pred[self.n_hf:, 0, 0] - self.sigma_gt[self.n_hf:, 0, 0])**2)
        loss_sigma_lf += torch.sum((sigma_pred[self.n_hf:, 1, 1] - self.sigma_gt[self.n_hf:, 1, 1])**2)
        loss_sigma_lf += torch.sum((sigma_pred[self.n_hf:, 2, 2] - self.sigma_gt[self.n_hf:, 2, 2])**2)
        
        # Energy consistency loss
        dPsidI1_auto, dPsidI2_auto = self.compute_gradients(model, inputs)
        
        loss_Psi_hf = torch.sum((y_pred[:self.n_hf, 0] - y_true[:self.n_hf, 0])**2)
        loss_Psi_lf = torch.sum((y_pred[self.n_hf:, 0] - y_true[self.n_hf:, 0])**2)
        
        if self.impose_convexity:
            loss_Psi_hf += torch.sum((y_pred[:self.n_hf, 1]**2 - dPsidI1_auto[:self.n_hf])**2)
            loss_Psi_hf += torch.sum((y_pred[:self.n_hf, 2]**2 - dPsidI2_auto[:self.n_hf])**2)
            loss_Psi_lf += torch.sum((y_pred[self.n_hf:, 1]**2 - dPsidI1_auto[self.n_hf:])**2)
            loss_Psi_lf += torch.sum((y_pred[self.n_hf:, 2]**2 - dPsidI2_auto[self.n_hf:])**2)
        else:
            loss_Psi_hf += torch.sum((y_pred[:self.n_hf, 1] - dPsidI1_auto[:self.n_hf])**2)
            loss_Psi_hf += torch.sum((y_pred[:self.n_hf, 2] - dPsidI2_auto[:self.n_hf])**2)
            loss_Psi_lf += torch.sum((y_pred[self.n_hf:, 1] - dPsidI1_auto[self.n_hf:])**2)
            loss_Psi_lf += torch.sum((y_pred[self.n_hf:, 2] - dPsidI2_auto[self.n_hf:])**2)
        
        # Physics constraints
        if self.impose_convexity:
            grad_dPsi1, grad_dPsi2 = self.compute_hessian(model, inputs)
            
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
# Main Training Script
# ===========================

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train hyperelastic neural networks')
    parser.add_argument('--datasets', nargs='+',
                       choices=['UT', 'ET', 'PS', 'treloar_all'],
                       default=['UT', 'ET', 'PS', 'treloar_all'],
                       help='Datasets to train on (default: all)')
    parser.add_argument('--epochs', type=int, default=10000,
                       help='Number of training epochs (default: 1000)')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--scheduler', action='store_true',
                       help='Use learning rate scheduler')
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

    for dataset_name in args.datasets:

        NN = [2, 4, 3]
        model_name = dataset_name + '_' + timestamp

        logger.info(f"\n--- Training {model_name} ---")
        impose_convexity = True
        learning_rate = args.lr
        n_epoch = args.epochs

        n_offx = 0
        n_offy = 0
        n_equi = 0
        n_strx = 0
        n_stry = 0
        n_hf = n_offx + n_offy + n_equi + n_strx + n_stry

        a1 = 1.0
        a2 = 5.0
        a3 = 0.001
        a_hf = 10

        logger.info(f"Hyperparameters: NN={NN}, LR={learning_rate}, epochs={n_epoch}")
        logger.info(f"Loss weights: a1={a1}, a2={a2}, a3={a3}, a_hf={a_hf}")
        logger.info(f"Convexity constraint: {impose_convexity}")

        # Load dataset
        logger.info(f"Loading dataset: {dataset_name}")
        with open('training_data/' + dataset_name + '.npy', 'rb') as f:
            X, Y = np.load(f, allow_pickle=True)

        logger.info(f"Dataset shape: X={X.shape}, Y={Y.shape}")
        
        # Preprocessing
        ndata = X.shape[0]
        F = np.zeros([ndata, 3, 3])
        
        if X.shape[1] == 1:
            F[:, 0, 0] = X[:, 0]
            F[:, 1, 1] = 1.0
            F[:, 2, 2] = 1/X[:, 0]
        
        FT = np.transpose(F, axes=[0, 2, 1])
        
        sigma_gt = np.zeros_like(F)
        if Y.shape[1] == 1:
            sigma_gt[:, 0, 0] = Y[:, 0]
        
        F_inv = np.linalg.inv(F)
        F_inv_T = np.linalg.inv(np.transpose(F, [0, 2, 1]))
        S = np.einsum('...ik,...kl,...lj->...ij', F_inv, sigma_gt, F_inv_T)
        b = C = np.einsum('...ik,...kj->...ij', FT, F)
        C_inv = np.linalg.inv(C)
        I1 = C.trace(axis1=1, axis2=2)
        I2 = 1/2*(I1**2 - np.trace(np.einsum("...ij,...jk->...ik", C, C), axis1=1, axis2=2))
        
        Psi_gt = np.zeros(ndata)
        for i in range(ndata):
            if C[i, 0, 0] != 1 or C[i, 1, 1] != 1:
                Psi_gt[i] = Psi_gt[i-1]
                Psi_gt[i] += 0.5*0.5*(S[i, 0, 0] + S[i-1, 0, 0])*(C[i, 0, 0] - C[i-1, 0, 0])
                Psi_gt[i] += 0.5*0.5*(S[i, 1, 1] + S[i-1, 1, 1])*(C[i, 1, 1] - C[i-1, 1, 1])
        
        meanPsi, stdPsi = np.mean(Psi_gt), np.std(Psi_gt)
        meanI1, stdI1 = np.mean(I1), np.std(I1)
        meanI2, stdI2 = np.mean(I2), np.std(I2)

        logger.info(f"Normalization factors: Ψ={meanPsi:.4f}±{stdPsi:.4f}, I1={meanI1:.4f}±{stdI1:.4f}, I2={meanI2:.4f}±{stdI2:.4f}")

        norm_factors = {"meanPsi": meanPsi, "stdPsi": stdPsi,
                        "meanI1": meanI1, "stdI1": stdI1,
                        "meanI2": meanI2, "stdI2": stdI2}

        with open(cartella + "/" + model_name + "_factors.pkl", "wb") as f:
            pickle.dump(norm_factors, f)

        Psinorm = (Psi_gt - meanPsi)/stdPsi
        I1norm = (I1 - meanI1)/stdI1
        I2norm = (I2 - meanI2)/stdI2

        # Prepare PyTorch tensors
        inputs = np.array([I1norm, I2norm]).transpose()
        Y_train = np.zeros((ndata, 3))
        Y_train[:, 0] = Psinorm

        inputs_tensor = torch.from_numpy(inputs).to(device)
        Y_train_tensor = torch.from_numpy(Y_train).to(device)

        logger.info(f"Created PyTorch tensors: inputs={inputs_tensor.shape}, targets={Y_train_tensor.shape}")

        # Create DataLoader for batch processing
        batch_size = min(128, ndata)  # Use batch size of 128 or full dataset if smaller
        dataset = TensorDataset(inputs_tensor, Y_train_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        logger.info(f"Created DataLoader with batch_size={batch_size}")

        # Create model
        model = HyperelasticNN(NN).to(device)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Created model with {total_params} total parameters ({trainable_params} trainable)")

        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        # Create learning rate scheduler
        scheduler = None
        if args.scheduler:
            # Use ReduceLROnPlateau: reduces LR when loss plateaus
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=100, min_lr=1e-6
            )
            logger.info("Created learning rate scheduler (ReduceLROnPlateau)")

        # Create loss function
        loss_fn = PhysicsInformedLoss(F, C, C_inv, I1, sigma_gt, norm_factors,
                                      impose_convexity, n_hf, a1, a2, a3, a_hf)

        logger.info("Initialized physics-informed loss function")
        
        # Training loop
        history = {'loss': [], 'loss_sigma': [], 'symmetry': [], 'convexity': []}

        logger.info(f"Starting training for {n_epoch} epochs...")
        model.train()

        for epoch in range(n_epoch):
            epoch_loss = 0.0
            epoch_sigma_loss = 0.0
            epoch_symm_loss = 0.0
            epoch_conv_loss = 0.0

            for batch_inputs, batch_targets in dataloader:
                optimizer.zero_grad()

                y_pred = model(batch_inputs)
                total_loss, sigma_loss, symm_loss, conv_loss = loss_fn(model, batch_inputs,
                                                                        y_pred, batch_targets)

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

            if (epoch + 1) % 100 == 0:
                current_lr = optimizer.param_groups[0]['lr']
                logger.info(f'Epoch [{epoch+1}/{n_epoch}] - Total: {epoch_loss:.6f}, '
                           f'Stress: {epoch_sigma_loss:.6f}, Symm: {epoch_symm_loss:.6f}, '
                           f'Conv: {epoch_conv_loss:.6f}, LR: {current_lr:.2e}')

            # Update learning rate scheduler
            if scheduler is not None:
                scheduler.step(epoch_loss)

        logger.info('=== Training Summary ===')
        logger.info(f'Final Total Loss: {history["loss"][-1]:.6f}')
        logger.info(f'Final Stress Loss: {history["loss_sigma"][-1]:.6f}')
        logger.info(f'Final Symmetry Loss: {history["symmetry"][-1]:.6f}')
        logger.info(f'Final Convexity Loss: {history["convexity"][-1]:.6f}')
        
        # Save model
        if impose_convexity:
            model_fname = cartella + "/" + model_name + '.pth'
            history_fname = cartella + "/" + model_name + '_history.pkl'
        else:
            model_fname = cartella + "/" + model_name + '_nonconv.pth'
            history_fname = cartella + "/" + model_name + '_nonconv_history.pkl'

        logger.info(f"Saving model to: {model_fname}")
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'norm_factors': norm_factors,
            'architecture': NN
        }, model_fname)

        logger.info(f"Saving training history to: {history_fname}")
        with open(history_fname, 'wb') as f:
            pickle.dump(history, f)

        # Plot training loss
        loss_plot_path = cartella + "/loss_plot_" + dataset_name + ".png"
        logger.info(f"Generating loss plot: {loss_plot_path}")
        plt.figure(figsize=(8, 5))
        plt.plot(history['loss'], label='Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss ' + dataset_name)
        plt.legend()
        plt.grid(True)
        plt.savefig(loss_plot_path, dpi=150)
        plt.close()

        # Generate validation plot: Model predictions vs experimental data
        logger.info(f"Generating validation plot for {dataset_name}")
        csv_file = f"{dataset_name}20.csv"

        try:
            # Load experimental data
            exp_data = pd.read_csv(csv_file)
            F11_exp = exp_data['F11'].values  # Stretch
            P11_exp = exp_data['P11'].values  # Nominal stress

            # Generate predictions over experimental range
            stretch_range = np.linspace(F11_exp.min(), F11_exp.max(), 100)

            # Convert stretch to deformation gradient (uniaxial tension)
            F_pred = np.zeros([len(stretch_range), 3, 3])
            F_pred[:, 0, 0] = stretch_range
            F_pred[:, 1, 1] = 1.0
            F_pred[:, 2, 2] = 1.0/stretch_range

            # Compute strain invariants
            FT_pred = np.transpose(F_pred, axes=[0, 2, 1])
            C_pred = np.einsum('...ik,...kj->...ij', FT_pred, F_pred)
            I1_pred = C_pred.trace(axis1=1, axis2=2)
            I2_pred = 0.5*(I1_pred**2 - np.trace(np.einsum("...ij,...jk->...ik", C_pred, C_pred), axis1=1, axis2=2))

            # Normalize invariants
            I1norm_pred = (I1_pred - meanI1) / stdI1
            I2norm_pred = (I2_pred - meanI2) / stdI2

            # Prepare inputs and predict
            inputs_pred = np.array([I1norm_pred, I2norm_pred]).transpose()
            inputs_pred_tensor = torch.from_numpy(inputs_pred).to(device)

            model.eval()
            with torch.no_grad():
                y_pred_val = model(inputs_pred_tensor)

            y_pred_np = y_pred_val.cpu().numpy()

            # Compute nominal stress from NN outputs
            if impose_convexity:
                d1 = y_pred_np[:, 1]**2 * stdPsi / stdI1
                d2 = y_pred_np[:, 2]**2 * stdPsi / stdI2
            else:
                d1 = y_pred_np[:, 1] * stdPsi / stdI1
                d2 = y_pred_np[:, 2] * stdPsi / stdI2

            # Simplified nominal stress for uniaxial tension
            P11_pred = 2 * stretch_range * (d1 + d2 * (I1_pred - 1.0/stretch_range**2))

            # Create validation plot
            validation_plot_path = cartella + f"/validation_{dataset_name}.png"
            plt.figure(figsize=(10, 6))
            plt.plot(F11_exp, P11_exp, 'ro', markersize=8, label=f'{dataset_name} Experimental (Treloar)', alpha=0.8)
            plt.plot(stretch_range, P11_pred, 'b-', linewidth=2, label=f'{dataset_name} NN Prediction')

            plt.xlabel('Stretch λ₁₁', fontsize=12)
            plt.ylabel('Nominal Stress P₁₁ [MPa]', fontsize=12)
            plt.title(f'{dataset_name} Test: Neural Network vs Experimental Data', fontsize=14)
            plt.legend(fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(validation_plot_path, dpi=300, bbox_inches='tight')
            plt.close()

            # Compute error metrics
            P11_pred_interp = np.interp(F11_exp, stretch_range, P11_pred)
            mse = np.mean((P11_exp - P11_pred_interp)**2)
            mae = np.mean(np.abs(P11_exp - P11_pred_interp))
            r2 = 1 - np.sum((P11_exp - P11_pred_interp)**2) / np.sum((P11_exp - np.mean(P11_exp))**2)

            logger.info(f"Validation metrics - MSE: {mse:.6f}, MAE: {mae:.6f}, R²: {r2:.6f}")
            logger.info(f"Validation plot saved: {validation_plot_path}")

        except Exception as e:
            logger.warning(f"Could not generate validation plot for {dataset_name}: {e}")

        # Save hyperparameters
        iperparam_file = cartella + "/" + model_name + "_hyperparameters.txt"
        logger.info(f"Saving hyperparameters to: {iperparam_file}")
        with open(iperparam_file, 'w') as f:
            f.write(f"Dataset: {dataset_name}\n")
            f.write(f"Timestamp: {timestamp}\n")
            f.write(f"NN architecture: {NN}\n")
            f.write(f"Impose convexity: {impose_convexity}\n")
            f.write(f"Learning rate: {learning_rate}\n")
            f.write(f"Epochs: {n_epoch}\n")
            f.write(f"Device: {device}\n")
            f.write(f"Total parameters: {total_params}\n")
            f.write(f"Final losses - Total: {history['loss'][-1]:.6f}, "
                    f"Stress: {history['loss_sigma'][-1]:.6f}, "
                    f"Symmetry: {history['symmetry'][-1]:.6f}, "
                    f"Convexity: {history['convexity'][-1]:.6f}\n")

        logger.info(f"=== Completed training for {dataset_name} ===\n")

    logger.info("=== ALL TRAINING COMPLETE ===")
    logger.info(f"Results saved in: {cartella}")
    logger.info(f"Log file: training.log")
