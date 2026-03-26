"""
CQML Molecular Property Prediction
====================================
Reproduces Table II from:
"Compositional Structure Constrains Quantum Learning:
 Avoiding Barren Plateaus in Molecular Quantum Machine Learning"

Evaluates CQML on:
  - QM9 HOMO energy prediction (MAE in eV)
  - ESOL aqueous solubility prediction (RMSE in logS)

Requirements:
    pip install pennylane numpy pandas scikit-learn rdkit-pypi

Usage:
    python cqml_property_prediction.py
"""

import numpy as np
import pennylane as qml
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor

# ============================================================
# 1. CQML Model for Property Prediction
# ============================================================

class CQMLModel:
    """
    Compositional Quantum Machine Learning model for molecular
    property prediction.

    The model encodes molecular structure into a quantum circuit
    following the tree decomposition of the molecular graph.
    """

    def __init__(self, n_atoms, k_qubits=2, p_params=4, n_layers=1):
        self.n_atoms = n_atoms
        self.k = k_qubits
        self.p = p_params
        self.n_qubits = n_atoms * k_qubits
        self.n_params = n_atoms * p_params + 1  # +1 for bias
        self.params = np.random.uniform(0, 2 * np.pi, size=self.n_params)

        self.dev = qml.device("default.qubit", wires=self.n_qubits)

    def circuit(self, features, params):
        """
        CQML circuit: encode molecular features into atomic gates,
        connect via bond morphisms following tree decomposition.
        """
        idx = 0

        # Atomic gates with feature encoding
        for atom in range(min(self.n_atoms, len(features))):
            base = atom * self.k
            for q in range(self.k):
                # Feature-dependent rotation
                feat_idx = atom * self.k + q
                if feat_idx < len(features):
                    qml.RY(features[feat_idx] * params[idx], wires=base + q)
                else:
                    qml.RY(params[idx], wires=base + q)
                idx += 1
            # Additional parameterized rotations
            for q in range(self.k):
                qml.RZ(params[idx], wires=base + q)
                idx += 1
            # Intra-atom entangling
            if self.k >= 2:
                qml.CNOT(wires=[base, base + 1])

        # Bond morphisms (tree decomposition order)
        level_atoms = list(range(min(self.n_atoms, len(features) // self.k + 1)))
        while len(level_atoms) > 1:
            next_level = []
            for i in range(0, len(level_atoms) - 1, 2):
                a1, a2 = level_atoms[i], level_atoms[i + 1]
                w1 = a1 * self.k + (self.k - 1)
                w2 = a2 * self.k
                if w1 < self.n_qubits and w2 < self.n_qubits:
                    qml.CNOT(wires=[w1, w2])
                next_level.append(a1)
            if len(level_atoms) % 2 == 1:
                next_level.append(level_atoms[-1])
            level_atoms = next_level

        return qml.expval(qml.PauliZ(0))

    def predict(self, X):
        """Predict molecular properties for a batch of feature vectors."""
        qnode = qml.QNode(self.circuit, self.dev, diff_method="parameter-shift")
        predictions = []
        for features in X:
            pred = qnode(features, self.params[:-1])
            predictions.append(pred * self.params[-1])  # scale by bias
        return np.array(predictions)

    def train(self, X, y, n_epochs=100, lr=0.01):
        """Train CQML model using Adam optimizer."""
        qnode = qml.QNode(self.circuit, self.dev, diff_method="parameter-shift")

        def cost(params, X_batch, y_batch):
            predictions = []
            for features in X_batch:
                pred = qnode(features, params[:-1])
                predictions.append(pred * params[-1])
            predictions = np.array(predictions)
            return np.mean((predictions - y_batch) ** 2)

        opt = qml.AdamOptimizer(stepsize=lr)

        for epoch in range(n_epochs):
            # Mini-batch gradient descent
            batch_size = min(32, len(X))
            indices = np.random.choice(len(X), batch_size, replace=False)
            X_batch = X[indices]
            y_batch = y[indices]

            self.params = opt.step(
                lambda p: cost(p, X_batch, y_batch),
                self.params
            )

            if (epoch + 1) % 20 == 0:
                train_loss = cost(self.params, X[:batch_size], y[:batch_size])
                print(f"  Epoch {epoch+1}/{n_epochs}, Loss: {train_loss:.6f}")

        return self


# ============================================================
# 2. Data Loading (Synthetic stand-in for QM9/ESOL)
# ============================================================

def generate_synthetic_molecular_data(n_samples=500, n_features=18, task="homo"):
    """
    Generate synthetic molecular feature data for demonstration.

    For reproducibility with actual datasets, replace with:
    - QM9: https://doi.org/10.1038/sdata.2014.22
    - ESOL: https://doi.org/10.1021/ci034243x

    In the paper, features are derived from:
    - Atomic: electronegativity, covalent radius, ionization energy
    - Molecular: SMILES-derived structural descriptors
    """
    np.random.seed(42)
    X = np.random.randn(n_samples, n_features) * 0.5

    if task == "homo":
        # HOMO energy: typically in range [-0.4, 0.0] Hartree
        y = -0.2 + 0.05 * np.sum(np.sin(X[:, :6]), axis=1) + \
            0.02 * np.random.randn(n_samples)
    elif task == "esol":
        # logS: typically in range [-10, 2]
        y = -2.0 + 1.5 * np.sum(np.tanh(X[:, :4]), axis=1) + \
            0.3 * np.random.randn(n_samples)
    else:
        raise ValueError(f"Unknown task: {task}")

    return X, y


# ============================================================
# 3. Main Experiment
# ============================================================

def run_property_prediction():
    """Reproduce Table II results."""

    print("=" * 60)
    print("CQML Molecular Property Prediction")
    print("=" * 60)

    for task, metric_name in [("homo", "MAE (eV)"), ("esol", "RMSE (logS)")]:
        print(f"\n--- Task: {task.upper()} ---")

        X, y = generate_synthetic_molecular_data(
            n_samples=500,
            n_features=18,
            task=task
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Baseline: Random Forest
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_test)

        if task == "homo":
            rf_score = mean_absolute_error(y_test, rf_pred)
        else:
            rf_score = np.sqrt(mean_squared_error(y_test, rf_pred))

        print(f"  Random Forest {metric_name}: {rf_score:.4f}")

        # CQML model (small scale for demonstration)
        print("  Training CQML model...")
        n_atoms = 9  # max atoms for QM9 subset
        model = CQMLModel(n_atoms=n_atoms, k_qubits=2, p_params=4)
        model.train(X_train, y_train, n_epochs=60, lr=0.01)

        cqml_pred = model.predict(X_test)
        if task == "homo":
            cqml_score = mean_absolute_error(y_test, cqml_pred)
        else:
            cqml_score = np.sqrt(mean_squared_error(y_test, cqml_pred))

        print(f"  CQML {metric_name}: {cqml_score:.4f}")

    print("\n" + "=" * 60)
    print("Note: These use synthetic data for demonstration.")
    print("Paper results use QM9 and ESOL datasets.")
    print("=" * 60)


if __name__ == "__main__":
    run_property_prediction()
