import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pymc as pm
import arviz as az
from scipy.stats import gaussian_kde

def format_ora(minut):
    minut = int(minut)
    return f"{4 + minut // 60:02d}:{minut % 60:02d}"

def mod_continuu(x):
    kde = gaussian_kde(x)
    grila = np.linspace(x.min(), x.max(), 500)
    return grila[np.argmax(kde(grila))]

if __name__ == "__main__":
    df = pd.read_csv("traffic.csv")
    y_obs = df.iloc[:, -1].values
    t = np.arange(len(y_obs))

    # a) Graficul datelor observate + modelul în PyMC
    plt.figure(figsize=(12, 4))
    plt.plot(t, y_obs, linewidth=0.8)
    plt.xlabel("Minute de la ora 04:00")
    plt.ylabel("Mașini / minut")
    plt.title("Datele de trafic observate")
    plt.savefig("ex2_date.png", dpi=150, bbox_inches="tight")
    plt.show()

    alpha_prior = 1.0 / y_obs.mean()  # prior slab informativ cu media egală cu media datelor

    with pm.Model() as model:
        tau_1 = pm.DiscreteUniform("tau_1", lower=155, upper=205)  # 180 ± 25
        tau_2 = pm.DiscreteUniform("tau_2", lower=215, upper=265)  # 240 ± 25
        tau_3 = pm.DiscreteUniform("tau_3", lower=695, upper=745)  # 720 ± 25
        tau_4 = pm.DiscreteUniform("tau_4", lower=875, upper=925)  # 900 ± 25

        lam = pm.Exponential("lam", lam=alpha_prior, shape=5)

        lam_t = pm.math.switch(
            t < tau_1, lam[0],
            pm.math.switch(
                t < tau_2, lam[1],
                pm.math.switch(
                    t < tau_3, lam[2],
                    pm.math.switch(t < tau_4, lam[3], lam[4])
                )
            )
        )

        pm.Poisson("y", mu=lam_t, observed=y_obs)
        idata = pm.sample(2000, tune=1500, chains=4, random_seed=42)

    # Diagnostic de convergență (r_hat, ess)
    print(az.summary(idata, var_names=["tau_1", "tau_2", "tau_3", "tau_4", "lam"], ci_prob=0.95))

    # b) Modurile pentru tau (în ore și minute) și statistici pentru lambda
    print("\nModurile momentelor de schimbare:")
    for nume in ["tau_1", "tau_2", "tau_3", "tau_4"]:
        s = idata.posterior[nume].values.ravel().astype(int)
        mod_t = np.bincount(s).argmax()
        print(f"  {nume}: minutul {mod_t} ({format_ora(mod_t)})")

    lam_s = idata.posterior["lam"].values.reshape(-1, 5)
    print("\nParametru |  Mod   | Media  | HDI 95%")
    for j in range(5):
        hdi = az.hdi(lam_s[:, j], prob=0.95)
        print(f" lambda_{j+1} | {mod_continuu(lam_s[:, j]):6.2f} | {lam_s[:, j].mean():6.2f} | [{hdi[0]:.2f}, {hdi[1]:.2f}]")

    # c) Probabilitatea ca toate 4 schimbările să aibă sensul anticipat
    sens = (
        (lam_s[:, 1] > lam_s[:, 0]) &
        (lam_s[:, 2] < lam_s[:, 1]) &
        (lam_s[:, 3] > lam_s[:, 2]) &
        (lam_s[:, 4] < lam_s[:, 3])
    )
    print(f"\nP(toate 4 schimbările au sensul anticipat | date) = {np.mean(sens):.4f}")

    # d) Evoluția mediei a posteriori lambda(t) și banda HDI 95%
    t1 = idata.posterior["tau_1"].values.ravel()[:, None]
    t2 = idata.posterior["tau_2"].values.ravel()[:, None]
    t3 = idata.posterior["tau_3"].values.ravel()[:, None]
    t4 = idata.posterior["tau_4"].values.ravel()[:, None]

    lam_t_s = np.where(
        t < t1, lam_s[:, 0:1],
        np.where(
            t < t2, lam_s[:, 1:2],
            np.where(
                t < t3, lam_s[:, 2:3],
                np.where(t < t4, lam_s[:, 3:4], lam_s[:, 4:5])
            )
        )
    )

    lam_mean = lam_t_s.mean(axis=0)
    lam_hdi = np.array([az.hdi(lam_t_s[:, i], prob=0.95) for i in range(len(t))])

    plt.figure(figsize=(12, 4.5))
    plt.plot(t, y_obs, color="gray", alpha=0.5, linewidth=0.8, label="Date observate")
    plt.plot(t, lam_mean, color="red", linewidth=2, label="Media a posteriori $\\lambda(t)$")
    plt.fill_between(t, lam_hdi[:, 0], lam_hdi[:, 1], color="red", alpha=0.25, label="HDI 95%")
    plt.xlabel("Minute de la ora 04:00")
    plt.ylabel("Mașini / minut")
    plt.legend()
    plt.savefig("ex2_lambda_t.png", dpi=150, bbox_inches="tight")
    plt.show()

    # e) Eșantioane predictive a posteriori și comparație cu datele observate
    with model:
        ppc = pm.sample_posterior_predictive(idata, random_seed=42)

    y_ppc = ppc.posterior_predictive["y"].values.reshape(-1, len(t))
    low, high = np.percentile(y_ppc, [2.5, 97.5], axis=0)
    print(f"Observații în intervalul predictiv 95%: {np.mean((y_obs >= low) & (y_obs <= high))*100:.1f}%")
    print(f"Dispersie observată (Var/Mean): {y_obs.var()/y_obs.mean():.2f}")
    print(f"Dispersie simulată  (Var/Mean): {np.mean(y_ppc.var(axis=1)/y_ppc.mean(axis=1)):.2f}")

    plt.figure(figsize=(12, 4.5))
    plt.fill_between(t, low, high, color="skyblue", alpha=0.5, label="Interval predictiv 95%")
    plt.plot(t, y_obs, color="black", alpha=0.7, linewidth=0.7, label="Date observate")
    plt.xlabel("Minute de la ora 04:00")
    plt.ylabel("Mașini / minut")
    plt.legend()
    plt.savefig("ex2_ppc_serie.png", dpi=150, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(8, 4))
    plt.hist(y_obs, bins=30, density=True, alpha=0.6, label="Date observate")
    plt.hist(y_ppc.ravel(), bins=30, density=True, alpha=0.5, label="Date simulate (PPC)")
    plt.xlabel("Mașini / minut")
    plt.ylabel("Densitate")
    plt.title("Comparația distribuției observate cu cea predictivă a posteriori")
    plt.legend()
    plt.savefig("ex2_ppc_dist.png", dpi=150, bbox_inches="tight")
    plt.show()