import numpy as np
import matplotlib.pyplot as plt
import pymc as pm
import arviz as az

def hdi(x, prob=0.95):
    x = np.sort(x)
    m = int(np.floor(prob * len(x)))
    i = np.argmin(x[m:] - x[:-m])
    return x[i], x[i + m]

if __name__ == "__main__":
    n = np.array([100, 120, 150, 90, 200, 110, 130])
    k = np.array([10, 15, 20, 5, 25, 12, 18])

    # a) Modelul în PyMC și eșantionarea a posteriori
    with pm.Model() as model:
        p = pm.Beta("p", alpha=2, beta=2, shape=7)
        pm.Binomial("K", n=n, p=p, observed=k)

        p_mean = pm.Deterministic("p_mean", pm.math.mean(p))
        p_w = pm.Deterministic("p_w", pm.math.sum(n * p) / n.sum())

        idata = pm.sample(2000, tune=1000, chains=4, random_seed=42)

    # b) Sumar, medii, HDI 95% și grafice pentru p_i și p_mean
    summary = az.summary(idata, var_names=["p", "p_mean", "p_w"], ci_prob=0.95)
    print(summary)

    p_samples = idata.posterior["p"].values.reshape(-1, 7)
    p_mean_samples = idata.posterior["p_mean"].values.ravel()
    p_w_samples = idata.posterior["p_w"].values.ravel()

    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    axes = axes.ravel()
    for i in range(7):
        lo, hi = hdi(p_samples[:, i])
        axes[i].hist(p_samples[:, i], bins=30, density=True, alpha=0.7, edgecolor="black")
        axes[i].axvline(p_samples[:, i].mean(), color="red", label=f"medie={p_samples[:, i].mean():.3f}")
        axes[i].axvspan(lo, hi, color="orange", alpha=0.25, label="HDI 95%")
        axes[i].set_title(f"p_{i+1} (HDI: [{lo:.3f}, {hi:.3f}])")
        axes[i].legend(fontsize=8)

    lo, hi = hdi(p_mean_samples)
    axes[7].hist(p_mean_samples, bins=30, density=True, alpha=0.7, color="green", edgecolor="black")
    axes[7].axvline(p_mean_samples.mean(), color="red", label=f"medie={p_mean_samples.mean():.3f}")
    axes[7].axvspan(lo, hi, color="orange", alpha=0.25, label="HDI 95%")
    axes[7].set_title(f"p_mean (HDI: [{lo:.3f}, {hi:.3f}])")
    axes[7].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("ex1_posterior.png", dpi=150, bbox_inches="tight")
    plt.show()

    # c) Comparație cu frecvențele observate și P(ziua 4 are cea mai mică rată)
    print("\nParametru | k/n    | Media post | Analitic | HDI 95%")
    for i in range(7):
        lo, hi = hdi(p_samples[:, i])
        print(f"   p_{i+1}    | {k[i]/n[i]:.4f} |   {p_samples[:, i].mean():.4f}   |  {(k[i]+2)/(n[i]+4):.4f}  | [{lo:.4f}, {hi:.4f}]")

    lo_m, hi_m = hdi(p_mean_samples)
    lo_w, hi_w = hdi(p_w_samples)
    print(f"  p_mean  | {np.mean(k/n):.4f} |   {p_mean_samples.mean():.4f}   |    -     | [{lo_m:.4f}, {hi_m:.4f}]")
    print(f"   p_w    | {k.sum()/n.sum():.4f} |   {p_w_samples.mean():.4f}   |    -     | [{lo_w:.4f}, {hi_w:.4f}]")

    prob_zi4_min = np.mean(np.argmin(p_samples, axis=1) == 3)
    print(f"\nP(p_4 este minimă | date) = {prob_zi4_min:.4f}")

    # d) Distribuția a posteriori a ratei ponderate p_w vs p_mean
    plt.figure(figsize=(8, 4))
    plt.hist(p_mean_samples, bins=35, density=True, alpha=0.5, label=f"p_mean (medie={p_mean_samples.mean():.4f})")
    plt.hist(p_w_samples, bins=35, density=True, alpha=0.5, label=f"p_w (medie={p_w_samples.mean():.4f})")
    plt.xlabel("Rata de conversie")
    plt.ylabel("Densitate")
    plt.title("Distribuția a posteriori: p_w vs p_mean")
    plt.legend()
    plt.savefig("ex1_pw.png", dpi=150, bbox_inches="tight")
    plt.show()

    # e) Predicție a posteriori pentru 150 de vizitatori noi (cu rata din ziua 7)
    with model:
        pm.Binomial("k_new", n=150, p=p[6])
        ppc = pm.sample_posterior_predictive(idata, var_names=["k_new"], random_seed=42)

    k_new = ppc.posterior_predictive["k_new"].values.ravel()
    print(f"P(K_new >= 20 | date) = {np.mean(k_new >= 20):.4f}")

    plt.figure(figsize=(8, 4))
    plt.hist(k_new, bins=range(k_new.min(), k_new.max() + 2), density=True, edgecolor="black")
    plt.axvline(20, color="red", linestyle="--", label="20 achiziții")
    plt.xlabel("Număr de achiziții")
    plt.ylabel("Probabilitate")
    plt.legend()
    plt.savefig("ex1_predictiv.png", dpi=150, bbox_inches="tight")
    plt.show()