import pandas as pd
import numpy as np
from scipy.optimize import differential_evolution
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt


def curve(t, theta, M, X):
    x = (
        t * np.cos(theta)
        - np.exp(M * np.abs(t)) * np.sin(0.3 * t) * np.sin(theta)
        + X
    )
    y = (
        42
        + t * np.sin(theta)
        + np.exp(M * np.abs(t)) * np.sin(0.3 * t) * np.cos(theta)
    )
    return x, y


def main():
    # ===========================
    # Read the CSV file
    # ===========================
    data = pd.read_csv("xy_data.csv")
    x_actual = data["x"].values
    y_actual = data["y"].values
    pts_actual = np.column_stack([x_actual, y_actual])

    N_DENSE = 4000  # resolution of the candidate curve used for distance checks

    def objective(params):
        theta, M, X, t_min, t_max = params
        if t_max <= t_min:
            return 1e9
        t_dense = np.linspace(t_min, t_max, N_DENSE)
        xp, yp = curve(t_dense, theta, M, X)
        tree = cKDTree(np.column_stack([xp, yp]))
        dists, _ = tree.query(pts_actual)
        return np.mean(dists)

    # ===========================
    # Parameter Bounds
    # ===========================
    bounds = [
        (np.radians(0.1), np.radians(60)),   # theta
        (-0.05, 0.05),                       # M
        (0, 100),                            # X
        (-20, 20),                           # t_min
        (20, 80),                            # t_max
    ]

    # ===========================
    # Optimization
    # ===========================
    result = differential_evolution(
        objective,
        bounds,
        seed=42,
        maxiter=300,
        popsize=25,
        tol=1e-10,
        polish=True,
        workers=1,   # <-- changed from -1 to 1 (safer on Windows, avoids multiprocessing issues)
    )

    theta, M, X, t_min, t_max = result.x
    mean_error = objective(result.x)

    print("\nOptimization Finished\n")
    print(f"Theta (degrees): {np.degrees(theta):.4f}")
    print(f"M: {M:.6f}")
    print(f"X: {X:.6f}")
    print(f"t_min: {t_min:.4f}")
    print(f"t_max: {t_max:.4f}")
    print(f"\nMean nearest-point error: {mean_error:.6f}")
    print("PASS: error < 0.5" if mean_error < 0.5 else "FAIL: error >= 0.5")

    # ===========================
    # Generate Predicted Curve for plotting
    # ===========================
    t = np.linspace(t_min, t_max, N_DENSE)
    x_pred, y_pred = curve(t, theta, M, X)

    # ===========================
    # Plot
    # ===========================
    plt.figure(figsize=(10, 6))
    plt.scatter(x_actual, y_actual, s=10, color="blue", label="Actual Data")
    plt.plot(x_pred, y_pred, color="red", linewidth=2, label="Predicted Curve")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Actual Data vs Optimized Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig("result.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()