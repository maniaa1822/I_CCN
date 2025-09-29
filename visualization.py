# visualization.py

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec


# -------------------------------
# 1. Stress nominale vs stretch
# -------------------------------
def plot_nominal_stress_vs_stretch(dataset_name, stretch, sigma_gt, sigma_pred,
                                   save_path=None, show=False):
    """
    Confronta PK1_11 (stress nominale) vs stretch per un dataset.

    Parameters
    ----------
    dataset_name : str
        Nome del dataset (es. 'UT', 'ET', 'PS')
    stretch : array
        λ (deformazione uniaxiale)
    sigma_gt : array
        Stress nominale reale (σ_11) estratto dai dati
    sigma_pred : array
        Stress nominale predetto dal modello
    save_path : str, optional
        Path file .png per salvare il grafico
    show : bool, default=False
        Se True mostra il grafico a schermo
    """
    plt.figure(figsize=(8, 5))
    plt.plot(stretch, sigma_gt, 'o', label="Dati reali")
    plt.plot(stretch, sigma_pred, '-', label="NN Pred")
    plt.xlabel("Stretch λ")
    plt.ylabel("PK1_11 (Nominal Stress) [MPa]")
    plt.title(f"PK1_11 vs Stretch - {dataset_name}")
    plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300)
    if show:
        plt.show()
    plt.close()


# ---------------------------------------
# 2. Stress vs stretch sui dati di train
# ---------------------------------------
def plot_training_stress_vs_stretch(results, save_path=None, show=False):
    """
    Mostra stress/energia vs stretch sui dati di training per più dataset.

    Parameters
    ----------
    results : dict
        Dizionario {dataset_name: {"stretch":..., "Psi_gt":..., "Psi_pred":...}}
    save_path : str, optional
        Path file .png per salvare il grafico
    show : bool, default=False
        Se True mostra il grafico a schermo
    """
    plt.figure(figsize=(8, 6))
    for dataset_name, data in results.items():
        stretch = data["stretch"]
        psi_gt = data["Psi_gt"]
        psi_pred = data["Psi_pred"]

        plt.plot(stretch, psi_gt, 'o', label=f"{dataset_name} dati")
        plt.plot(stretch, psi_pred, '-', label=f"{dataset_name} pred")

    plt.xlabel("Stretch λ")
    plt.ylabel("Energy / Stress (normalized)")
    plt.title("Training data vs NN prediction")
    plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300)
    if show:
        plt.show()
    plt.close()


# -------------------------------------------------------
# 3. Curve di livello (Ψ, dΨ/dI1, dΨ/dI2) sugli invarianti
# -------------------------------------------------------
def plot_outputs_vs_invariants(model, norm_factors, save_path_prefix,
                               I1_range=(2, 10), I2_range=(0, 20), n_points=100,
                               show=False):
    """
    Disegna curve di livello dei tre output della rete (Ψ, dΨ/dI1, dΨ/dI2)
    rispetto agli invarianti I1, I2.

    Parameters
    ----------
    model : keras.Model
        Rete neurale addestrata
    norm_factors : dict
        Dizionario con mean/std di Psi, I1, I2
    save_path_prefix : str
        Prefisso del path (salva 3 immagini png con suffisso _psi, _psi1, _psi2)
    I1_range : tuple
        Range asse x (I1)
    I2_range : tuple
        Range asse y (I2)
    n_points : int
        Risoluzione griglia
    show : bool, default=False
        Se True mostra i grafici a schermo
    """
    meanI1, stdI1 = norm_factors["meanI1"], norm_factors["stdI1"]
    meanI2, stdI2 = norm_factors["meanI2"], norm_factors["stdI2"]
    meanPsi, stdPsi = norm_factors["meanPsi"], norm_factors["stdPsi"]

    I1_vals = np.linspace(*I1_range, n_points)
    I2_vals = np.linspace(*I2_range, n_points)
    I1_grid, I2_grid = np.meshgrid(I1_vals, I2_vals)

    # Normalizza input
    inputs = np.column_stack([
        (I1_grid.ravel() - meanI1) / stdI1,
        (I2_grid.ravel() - meanI2) / stdI2
    ])

    outputs = model.predict(inputs, verbose=0)
    Psi_pred = outputs[:, 0] * stdPsi + meanPsi
    Psi1_pred = outputs[:, 1]
    Psi2_pred = outputs[:, 2]

    Psi_pred = Psi_pred.reshape(I1_grid.shape)
    Psi1_pred = Psi1_pred.reshape(I1_grid.shape)
    Psi2_pred = Psi2_pred.reshape(I1_grid.shape)

    # --- Ψ ---
    plt.figure(figsize=(6, 5))
    cs = plt.contourf(I1_grid, I2_grid, Psi_pred, levels=20, cmap="viridis")
    plt.colorbar(cs, label="Ψ")
    plt.xlabel("I1")
    plt.ylabel("I2")
    plt.title("Free energy Ψ vs invariants")
    if save_path_prefix:
        plt.savefig(save_path_prefix + "_psi.png", dpi=300)
    if show:
        plt.show()
    plt.close()

    # --- dΨ/dI1 ---
    plt.figure(figsize=(6, 5))
    cs = plt.contourf(I1_grid, I2_grid, Psi1_pred, levels=20, cmap="plasma")
    plt.colorbar(cs, label="∂Ψ/∂I1")
    plt.xlabel("I1")
    plt.ylabel("I2")
    plt.title("dΨ/dI1 vs invariants")
    if save_path_prefix:
        plt.savefig(save_path_prefix + "_psi1.png", dpi=300)
    if show:
        plt.show()
    plt.close()

    # --- dΨ/dI2 ---
    plt.figure(figsize=(6, 5))
    cs = plt.contourf(I1_grid, I2_grid, Psi2_pred, levels=20, cmap="inferno")
    plt.colorbar(cs, label="∂Ψ/∂I2")
    plt.xlabel("I1")
    plt.ylabel("I2")
    plt.title("dΨ/dI2 vs invariants")
    if save_path_prefix:
        plt.savefig(save_path_prefix + "_psi2.png", dpi=300)
    if show:
        plt.show()
    plt.close()


# -------------------------------------------------------
# 4. Energia vs stretch (multi-subplot)
# -------------------------------------------------------
def plot_energia_vs_stretch(results, save_path=None, show=False):
    """
    Crea un grafico con layout 2x3:
      - prima riga: UT, ET, PS
      - seconda riga: treloar_all su tutta la riga

    Parameters
    ----------
    results : dict
        Dizionario con chiavi 'UT', 'ET', 'PS', 'treloar_all'.
    save_path : str, optional
        Path completo per salvare il grafico
    show : bool, default=False
        Se True mostra il grafico a schermo
    """
    fig = plt.figure(figsize=(15, 8))
    gs = GridSpec(2, 3, figure=fig)

    ax_ut = fig.add_subplot(gs[0, 0])
    ax_et = fig.add_subplot(gs[0, 1])
    ax_ps = fig.add_subplot(gs[0, 2])
    ax_all = fig.add_subplot(gs[1, :])

    def _plot_dataset(ax, data, title, ylabel=False):
        ax.plot(data["stretch"], data["Psi_gt"], label="Ψ ground truth")
        ax.plot(data["stretch"], data["Psi_pred"], label="Ψ rete")
        ax.set_title(title)
        ax.set_xlabel("Stretch λ")
        if ylabel:
            ax.set_ylabel("Energia Ψ")
        ax.grid(True)
        ax.legend()

    if "UT" in results: _plot_dataset(ax_ut, results["UT"], "UT", ylabel=True)
    if "ET" in results: _plot_dataset(ax_et, results["ET"], "ET")
    if "PS" in results: _plot_dataset(ax_ps, results["PS"], "PS")
    if "treloar_all" in results: _plot_dataset(ax_all, results["treloar_all"], "Treloar all", ylabel=True)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    if show:
        plt.show()
    plt.close()


# -------------------------------------------------------
# 5. Stress nominale vs stretch (multi-subplot)
# -------------------------------------------------------
def plot_nominal_vs_stretch(results, save_path=None, show=False):
    """
    Crea un grafico con layout 1x3:
      - UT, ET, PS

    Parameters
    ----------
    results : dict
        Dizionario con chiavi 'UT', 'ET', 'PS'.
    save_path : str, optional
        Path completo per salvare il grafico
    show : bool, default=False
        Se True mostra il grafico a schermo
    """
    fig = plt.figure(figsize=(15, 5))
    gs = GridSpec(1, 3, figure=fig)

    ax_ut = fig.add_subplot(gs[0, 0])
    ax_et = fig.add_subplot(gs[0, 1])
    ax_ps = fig.add_subplot(gs[0, 2])

    def _plot_dataset(ax, data, title, ylabel=False):
        ax.plot(data["stretch"], data["Nominal stress"], color='black', label="Neural network")
        ax.plot(data["F11"], data["P11"], 'o', label="Treloar's data")
        ax.set_title(title)
        ax.set_xlabel("Stretch λ")
        if ylabel:
            ax.set_ylabel("Nominal stress P11 [MPa]")
        ax.grid(True)
        ax.legend()

    if "UT" in results: _plot_dataset(ax_ut, results["UT"], "UT", ylabel=True)
    if "ET" in results: _plot_dataset(ax_et, results["ET"], "ET")
    if "PS" in results: _plot_dataset(ax_ps, results["PS"], "PS")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    if show:
        plt.show()
    plt.close()




# # Grafico stress nominale vs stretch
# save_path = cartella + f"/stress_vs_stretch_{dataset_name}.png"
# plot_nominal_stress_vs_stretch(dataset_name, stretch, sigma_gt, sigma_pred, save_path)

# # Grafico globale (su tutti i dataset)
# plot_training_stress_vs_stretch(results, cartella + "/training_stress_all.png")

# # Curve di livello outputs vs invarianti
# plot_outputs_vs_invariants(model, norm_factors, cartella + f"/{dataset_name}_outputs")


def plot_nominal_stress_subplots(results, save_path=None, show=True):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

    datasets = ["UT", "ET", "PS"]

    for ax, name in zip(axes, datasets):
        stretch = results[name]["stretch"]
        sigma_gt = results[name]["P11"]                # dati reali
        sigma_pred = results[name]["Nominal stress"]   # predizione NN

        ax.plot(stretch, sigma_gt, 'o', label="Dati reali")
        ax.plot(stretch, sigma_pred, '-', label="NN Pred")
        ax.set_title(name)
        ax.set_xlabel("Stretch λ")
        ax.grid(True)
        if name == "UT":  # solo al primo subplot metti l'etichetta Y
            ax.set_ylabel("Nominal stress P11")
        ax.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    if show:
        plt.show()
    else:
        plt.close()


def plot_strain_energy_sections(model, dataset_name, norm_factors, save_path_prefix=False,
                                I1_range=(2, 10), I2_range=(0, 20),
                                n_points=200,
                                I1_fixed=[3, 5, 7, 9],
                                I2_fixed=[0, 5, 10, 15],
                                show=False):
    """
    Plotta Ψ(I1) per vari valori fissati di I2
    e Ψ(I2) per vari valori fissati di I1.

    Parameters
    ----------
    model : keras.Model
        Rete neurale addestrata
    norm_factors : dict
        Dizionario con mean/std di Psi, I1, I2
    save_path_prefix : str or None
        Prefisso del path per salvare i grafici
    I1_range, I2_range : tuple
        Range dei due invarianti
    n_points : int
        Risoluzione griglia 1D
    I1_fixed, I2_fixed : list
        Valori da tenere fissi per le sezioni
    show : bool
        Se True mostra i grafici
    """

    meanI1, stdI1 = norm_factors["meanI1"], norm_factors["stdI1"]
    meanI2, stdI2 = norm_factors["meanI2"], norm_factors["stdI2"]
    meanPsi, stdPsi = norm_factors["meanPsi"], norm_factors["stdPsi"]

    # --- Sezioni Ψ(I1) a I2 fissato ---
    I1_vals = np.linspace(*I1_range, n_points)
    plt.figure(figsize=(6, 5))
    for I2 in I2_fixed:
        inputs = np.column_stack([
            (I1_vals - meanI1) / stdI1,
            np.full_like(I1_vals, (I2 - meanI2) / stdI2)
        ])
        outputs = model.predict(inputs, verbose=0)
        Psi_pred = outputs[:, 0] * stdPsi + meanPsi
        plt.plot(I1_vals, Psi_pred, label=f"I2={I2}")
    plt.xlabel("I1")
    plt.ylabel("Ψ_pred")
    plt.title(f"Ψ vs I1 per diversi valori di I2 ({dataset_name})")
    # plt.tight()
    plt.legend()
    if save_path_prefix:
        plt.savefig(save_path_prefix + dataset_name +"_Psi_vs_I1.png", dpi=300)
    if show:
        plt.show()
    plt.close()

    # --- Sezioni Ψ(I2) a I1 fissato ---
    I2_vals = np.linspace(*I2_range, n_points)
    plt.figure(figsize=(6, 5))
    for I1 in I1_fixed:
        inputs = np.column_stack([
            np.full_like(I2_vals, (I1 - meanI1) / stdI1),
            (I2_vals - meanI2) / stdI2
        ])
        outputs = model.predict(inputs, verbose=0)
        Psi_pred = outputs[:, 0] * stdPsi + meanPsi
        plt.plot(I2_vals, Psi_pred, label=f"I1={I1}")
    plt.xlabel("I2")
    plt.ylabel("Ψ_pred")
    plt.title(f"Ψ vs I2 per diversi valori di I1 ({dataset_name})")
    # plt.tight()
    plt.legend()
    if save_path_prefix:
        plt.savefig(save_path_prefix + dataset_name + "_Psi_vs_I2.png", dpi=300)
    if show:
        plt.show()
    plt.close()

def plot_strain_energy_vs_lambda(model, norm_factors, save_path_prefix=None,
                                lambda_range=(1.0, 1.5), n_points=200,
                                I2_fixed=[0, 5, 10, 15],
                                show=False):
    """
    Plotta Ψ vs λ (stretch) per diversi valori fissati di I2.
    I1 viene calcolato in funzione di λ per un deformation semplice.
    """

    meanI1, stdI1 = norm_factors["meanI1"], norm_factors["stdI1"]
    meanI2, stdI2 = norm_factors["meanI2"], norm_factors["stdI2"]
    meanPsi, stdPsi = norm_factors["meanPsi"], norm_factors["stdPsi"]

    lambdas = np.linspace(*lambda_range, n_points)

    plt.figure(figsize=(6,5))
    for I2 in I2_fixed:
        # Calcolo I1 in funzione di λ (esempio uniaxial stretch)
        I1_vals = lambdas**2 + 2/lambdas  # I1 per uniaxial tension
        I2_vals = np.full_like(I1_vals, I2)

        # Normalizza e predici
        inputs = np.column_stack([(I1_vals - meanI1)/stdI1, (I2_vals - meanI2)/stdI2])
        outputs = model.predict(inputs, verbose=0)
        Psi_pred = outputs[:,0]*stdPsi + meanPsi

        plt.plot(lambdas, Psi_pred, label=f"I2={I2}")

    plt.xlabel("Stretch λ")
    plt.ylabel("Ψ")
    plt.title("Strain energy Ψ vs stretch λ")
    plt.legend()
    if save_path_prefix:
        plt.savefig(save_path_prefix + "_Psi_vs_lambda.png", dpi=300)
    if show:
        plt.show()
    plt.close()
