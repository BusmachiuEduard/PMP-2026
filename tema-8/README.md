# Tema 8 - Inferență Bayesiană cu PyMC

## Exercițiul 1 - Estimarea ratelor zilnice de conversie

Modelul Beta-Binomial cu priorii independenți $p_i \sim \text{Beta}(2, 2)$ a permis estimarea distribuțiilor a posteriori pentru fiecare zi și cuantificarea incertitudinii prin intervale HDI de 95%.

* **Influența priorului:** Mediile a posteriori sunt ușor mai mari decât frecvențele observate $k_i / n_i$ și coincid cu rezultatele analitice din conjugarea Beta-Binomială. Priorul $\text{Beta}(2, 2)$ (centrat în $0.5$) trage ușor estimările în sus, efectul fiind mai vizibil în zilele cu mai puțini vizitatori.
* **Comparația zilelor:** Deși ziua 4 are cea mai mică frecvență observată, probabilitatea a posteriori ca ea să fie cea mai slabă rată reală nu este de 100%, deoarece intervalele de credibilitate ale zilelor se suprapun parțial.
* **Rata medie $p_{\text{mean}}$ vs. rata ponderată $p_w$:** $p_{\text{mean}}$ tratează toate zilele în mod egal, în timp ce $p_w$ oferă pondere mai mare zilelor cu trafic ridicat. Deoarece zilele cu mulți vizitatori au avut rate de conversie mai bune, $p_w$ este ușor mai mare decât $p_{\text{mean}}$.
* **Predicția a posteriori:** Distribuția predictivă pentru 150 de vizitatori noi integrează atât incertitudinea asupra ratei din ziua 7, cât și variabilitatea aleatoare a noilor achiziții, oferind o estimare realistă a probabilității de a atinge pragul de 20 de achiziții.

![Distribuții a posteriori Ex 1](ex1_posterior.png)
![Comparație p_w și p_mean](ex1_pw.png)
![Distribuție predictivă Ex 1](ex1_predictiv.png)

---

## Exercițiul 2 - Detectarea schimbărilor în intensitatea traficului

Modelul Poisson cu cinci regimuri constante și patru puncte de schimbare $\tau_1, \dots, \tau_4$ a permis identificarea intervalelor orare în care intensitatea traficului se modifică.

* **Alegerea priorilor:** Ferestrele uniforme discrete disjuncte pentru $\tau_k$ garantează ordinea cronologică a schimbărilor, iar priorii exponențiali slab informativi pentru ratele $\lambda_j > 0$ lasă datele să determine liber nivelurile de trafic, fără a impune din start sensul schimbărilor.
* **Regimurile și sensul schimbărilor:** Estimările a posteriori confirmă structura anticipată a traficului zilnic (creșteri dimineața și după-amiaza, urmate de scăderi), iar banda HDI punctuală pentru $\lambda(t)$ arată o incertitudine redusă în interiorul regimurilor și mai mare în jurul momentelor de tranziție.
* **Verificarea predictivă a posteriori (PPC):** Compararea datelor simulate cu cele observate arată că modelul surprinde bine nivelul mediu al traficului pe cele cinci intervale. Eventualele diferențe de variabilitate față de datele reale se explică prin faptul că distribuția Poisson impune egalitatea dintre medie și varianță ($\text{Var} = \text{Medie}$) și presupune treceri bruște în trepte, nu tranziții graduale.

![Datele de trafic observate](ex2_date.png)
![Evoluția lui lambda(t)](ex2_lambda_t.png)
![PPC serie temporală](ex2_ppc_serie.png)
![PPC distribuție](ex2_ppc_dist.png)