import numpy as np

def compute_nominal_stress(model, stretch, norm_factors, dataset_name):
    
    if dataset_name == 'treloar_all':
        # restituisce un tensore nullo della stessa forma di stretch
        return np.zeros_like(stretch)

    # Altrimenti gestiamo UT, ET, PS
    λ = stretch
    if dataset_name == "UT":
        λ2 = 1/np.sqrt(λ)
        I1 = λ**2 + 2*λ2**2
        I2 = λ**(-2) + 2*λ
        P11_formula = lambda Psi1, Psi2: 2*Psi1*λ - 2*Psi2*λ**(-2)
    elif dataset_name == "ET":
        λ3 = λ**(-2)
        I1 = 2*λ**2 + λ3**2
        I2 = λ**4 + 2/λ**2
        P11_formula = lambda Psi1, Psi2: 2*Psi1*λ + 2*Psi2*(λ**3 - λ**(-3))
    elif dataset_name == "PS":
        λ2 = λ**(-1)
        I1 = λ**2 + λ2**2 + 1
        I2 = I1
        P11_formula = lambda Psi1, Psi2: 2*Psi1*λ - 2*Psi2*λ**(-3)

    # Normalizzazione invarianti
    I1n = (I1 - norm_factors["meanI1"]) / norm_factors["stdI1"]
    I2n = (I2 - norm_factors["meanI2"]) / norm_factors["stdI2"]

    inputs = np.column_stack([I1n, I2n])
    outputs = model.predict(inputs, verbose=0)
    Psi1, Psi2 = outputs[:,1], outputs[:,2]
    P11 = P11_formula(Psi1, Psi2)
    return P11
