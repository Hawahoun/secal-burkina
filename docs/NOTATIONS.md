# Notations et formules

Ce document reprend les notations et les formules du chapitre 3 du mémoire (version 1.2). Pour chaque formule, il indique son origine et la fonction du code qui l'implémente.

## Notations

| Symbole | Signification |
| --- | --- |
| $i \in \{1,\dots,45\}$ | province (découpage antérieur à 2025) |
| $t$, $t+1$ | cycle du Cadre Harmonisé (mars ou novembre), cycle suivant |
| $s_{i,t}$ | part de la population en phase 3 à 5 (`part_phase35`, `part35`) |
| $\mathbb{1}(A)$ | fonction indicatrice (ou caractéristique) : 1 si $A$ est vraie, 0 sinon |
| $\varepsilon = 10^{-5}$ | tolérance d'arrondi (`cible.tolerance`) |
| $Y_{i,t}$ | statut de crise (`crise`, `crise_ref`) |
| $Z_{i,t}$ | cible : entrée en crise au cycle suivant (`entree_suivant`) |
| $x_{i,t}$, $p = 17$ | vecteur des variables explicatives (`config.features()`) |
| $\hat p_{i,t}$, $q_{i,t}$ | score du modèle, probabilité recalibrée (`p`, `p_cal`) |
| $n, n_1, n_0$ | effectifs total, des entrées en crise, des observations sans entrée |
| $\sigma(u) = 1/(1+e^{-u})$, $\mathrm{logit}(u) = \ln\frac{u}{1-u}$ | fonction logistique et sa réciproque |
| $\beta_0, \beta, C$ | régression logistique : constante, coefficients, régularisation |
| $B, T_b$ | forêt aléatoire : nombre d'arbres, $b$-ième arbre |
| $M, f_m, \eta, F_0$ | XGBoost : nombre d'arbres, $m$-ième arbre, taux d'apprentissage, score initial |
| $\tau, \theta$ | seuil d'alerte, poids des crises manquées |
| $TP_\tau, FP_\tau, FN_\tau$ | vrais positifs, fausses alertes, crises manquées au seuil $\tau$ |
| $P_k, R_k$ | précision et rappel au $k$-ième seuil |
| $\varphi_0, \varphi_j$ | valeur de base et contribution SHAP de la variable $j$ |
| $F$, $S \subseteq F$ | ensemble des variables, coalition |

## Formules

| N° | Formule | Origine | Code |
| --- | --- | --- | --- |
| (1) | $Y_{i,t} = \mathbb{1}(s_{i,t} \ge 0{,}20 - \varepsilon)$ | Seuil du manuel du CH (20 % en phase 3+) | `build_panel.construire_panel` |
| (2) | $Z_{i,t} = Y_{i,t+1}$ si $Y_{i,t}=0$, non définie si $Y_{i,t}=1$ | Cible d'entrée en crise (Andrée et al., 2020) | `modeling.preparer` |
| (3) | $\Delta p^c_{i,t} = \bar P^c_i(m_t)/\bar P^c_i(m_t-12) - 1$, avec $\bar P^c_i(m) = \frac13\sum_{k=1}^{3} p^c_{i,m-k}$ | Variation sur un an à saison comparable | `build_panel.ajouter_prix` |
| (4) | $a_{i,t} = \sum_{d\in J} r_{i,d} / \sum_{d\in J} \bar r_{i,d}$ | Anomalie par rapport à la normale (suivi de campagne) | `ingest.pluie`, `ingest.ndvi` |
| (5) | $\hat p_{i,t} = P(Z_{i,t}=1 \mid x_{i,t})$ | Classification probabiliste (Hastie et al., 2009) | `modeling.run` |
| (6) | $\hat p_{i,t} = 1/(1+e^{-(\beta_0+\beta^\top x_{i,t})})$ | Régression logistique | `modeling.make("logit")` |
| (7) | $(\hat\beta_0,\hat\beta) = \arg\min \tfrac12\lVert\beta\rVert^2 - C\sum w_{Z}[Z\ln\hat p + (1-Z)\ln(1-\hat p)]$, $w_z = n/(2n_z)$ | Vraisemblance pénalisée L2, classes pondérées | `LogisticRegression(class_weight="balanced")` |
| (8) | $\hat p_{i,t} = \frac1B\sum_{b=1}^{B} T_b(x_{i,t})$ | Forêt aléatoire (Breiman, 2001) | `modeling.make("rf")` |
| (9) | $\hat p_{i,t} = \sigma(F_0 + \eta\sum_{m=1}^{M} f_m(x_{i,t}))$ | Boosting de gradient (Friedman, 2001), XGBoost | `modeling.make("xgb")` |
| (10) | $\mathcal L = \sum \ell(Z,\hat p) + \sum_m \Omega(f_m)$, $\Omega(f) = \gamma T_f + \tfrac12\lambda\sum_l w_{f,l}^2$ | Chen et Guestrin (2016) | `XGBClassifier` (γ = 0, λ = 1) |
| (11) | $\tau^* = \arg\min_\tau \theta\,FN_\tau/n_1 + (1-\theta)\,FP_\tau/n_0$ | Perte de Sarlin (2013) | `modeling.best_tau` |
| (12) | $q(u) = 1/(1+e^{-(a+b\,\mathrm{logit}(u))})$ | Recalibrage de Platt (1999) | `modeling.Platt` |
| (13) | $\mathrm{PR\text{-}AUC} = \sum_k (R_k - R_{k-1}) P_k$ | Précision moyenne (scikit-learn) | `average_precision_score` |
| (14) | $BS = \frac1n\sum (q_{i,t} - Z_{i,t})^2$ | Score de Brier (1950) | `brier_score_loss` |
| (15) | $\hat p_{i,t} = \varphi_0 + \sum_{j=1}^{17}\varphi_j$ | Exactitude locale de SHAP (Lundberg et Lee, 2017) | `evaluate` (TreeSHAP) |
| (16) | $\varphi_j = \sum_{S\subseteq F\setminus\{j\}} \frac{\lvert S\rvert!\,(p-\lvert S\rvert-1)!}{p!}[v(S\cup\{j\}) - v(S)]$ | Valeur de Shapley (1953) | `shap.TreeExplainer` |

Les intervalles de confiance sont les percentiles 2,5 et 97,5 de 2 000 échantillons bootstrap de provinces tirées avec remise (`stats.boot`, `stats.ci`).
