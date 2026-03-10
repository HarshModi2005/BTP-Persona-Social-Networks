# Semantic Network Epidemic Model (S-NEM)
## Final Approach for Information Virality Modeling

---

## Overview

This document presents a novel epidemic model for information diffusion that uses **semantic embeddings** to model heterogeneous transmission. Unlike classical SIR models with uniform $\beta$, we leverage user persona vectors to compute **personalized transmission and recovery rates**.

---

## 1. Model Architecture

### 1.1 Inputs

| Input | Symbol | Source |
|-------|--------|--------|
| Social Network | $G = (V, E)$ | `fandom_reply_network.json` |
| User Embeddings | $\vec{u}_i \in \mathbb{R}^{384}$ | Persona v2 weighted SBERT |
| Content Vector | $\vec{m} \in \mathbb{R}^{384}$ | SBERT encoding of meme/post |

### 1.2 Persona v2 Embeddings

We use **weighted aggregation** instead of simple mean-pooling:

$$\vec{u}_i = \frac{\sum_j W_j \cdot \vec{c}_j}{\sum_j W_j}$$

Where:
$$W_j = \underbrace{w_{cons}}_{\text{consistency}} \cdot \underbrace{w_{emo}}_{\text{emotion}} \cdot \underbrace{w_{time}}_{\text{recency}} \cdot \underbrace{w_{score}}_{\text{engagement}}$$

---

## 2. Core Equations

### 2.1 Semantic Transmission Rate

$$\boxed{\beta_{ij} = \beta_0 \cdot \psi(\vec{u}_i, \vec{m}) \cdot \phi(\vec{u}_i, \vec{u}_j)}$$

**Topic Resonance** (susceptibility):
$$\psi(\vec{u}_i, \vec{m}) = \sigma\big(\alpha \cdot \cos(\vec{u}_i, \vec{m}) - \theta\big)$$

**Homophily** (social reinforcement):
$$\phi(\vec{u}_i, \vec{u}_j) = 1 + \lambda \cdot \max(0, \cos(\vec{u}_i, \vec{u}_j))$$

### 2.2 Semantic Recovery Rate

$$\boxed{\gamma_i = \gamma_0 \cdot (1 - \kappa \cdot \cos(\vec{u}_i, \vec{m}))}$$

Users aligned with content stay "infected" longer.

### 2.3 Network Dynamics

$$\frac{dS_i}{dt} = -S_i \sum_j A_{ij} \beta_{ij} I_j$$

$$\frac{dI_i}{dt} = S_i \sum_j A_{ij} \beta_{ij} I_j - \gamma_i I_i$$

$$\frac{dR_i}{dt} = \gamma_i I_i$$

---

## 3. Key Theoretical Results

### 3.1 Basic Reproduction Number

$$R_0 = \rho\big(\Gamma^{-1} B\big)$$

Where $\rho(\cdot)$ = spectral radius, $B_{ij} = A_{ij} \cdot \beta_{ij}$, $\Gamma = \text{diag}(\gamma_i)$.

**Content goes viral iff $R_0 > 1$.**

### 3.2 Semantic Epidemic Threshold

On scale-free networks:
$$\beta_c^{\text{semantic}} = \frac{\beta_c^{\text{classical}}}{\mathbb{E}[\psi(\vec{u}, \vec{m})]}$$

> **Key insight**: Low topic resonance can prevent virality even in highly connected networks.

### 3.3 Semantic Herd Immunity

$$p_c = 1 - \frac{1}{R_0}$$

Users with $\cos(\vec{u}_i, \vec{m}) < \theta$ are effectively immune.

---

## 4. Model Parameters

| Parameter | Symbol | Typical Range | Meaning |
|-----------|--------|---------------|---------|
| Base transmission | $\beta_0$ | 0.05–0.2 | Default infection probability |
| Resonance steepness | $\alpha$ | 3–10 | How sharply topic alignment matters |
| Topic threshold | $\theta$ | 0.2–0.5 | Minimum relevance for susceptibility |
| Homophily strength | $\lambda$ | 0.1–0.5 | Social reinforcement weight |
| Base recovery | $\gamma_0$ | 0.1–0.3 | Default "forgetting" rate |
| Semantic stickiness | $\kappa$ | 0.3–0.7 | How much resonance extends engagement |

---

## 5. Measurable Quantities

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| Topic Susceptibility | $\xi_i = \cos(\vec{u}_i, \vec{m})$ | User's affinity with content |
| Polarization Index | $\mathcal{P} = \text{Var}[\xi]$ | Echo chamber potential |
| Super-Spreader Score | $SS_i = k_i \cdot \psi_i / \gamma_i$ | Degree × resonance × stickiness |
| Cluster Coherence | $C_k = \text{mean}_{i,j \in k}[\cos(\vec{u}_i, \vec{u}_j)]$ | Will meme stay in community? |

---

## 6. Simulation Methods

### 6.1 Monte Carlo (Stochastic)

```python
for step in range(max_steps):
    for j in infected:
        for i in neighbors(j):
            if susceptible[i] and random() < beta[i,j]:
                infect(i)
    for i in infected:
        if random() < gamma[i]:
            recover(i)
```

### 6.2 ODE Solver (Deterministic)

```python
from scipy.integrate import solve_ivp

def dsdt(t, y, B, Gamma):
    S, I, R = y[:N], y[N:2*N], y[2*N:]
    dS = -S * (B @ I)
    dI = S * (B @ I) - Gamma @ I
    dR = Gamma @ I
    return np.concatenate([dS, dI, dR])

sol = solve_ivp(dsdt, [0, T], y0, args=(B, Gamma))
```

---

## 7. Comparison to Classical Models

| Aspect | Classical IC/LT | S-NEM |
|--------|-----------------|-------|
| Transmission rate | Uniform $\beta$ | Personalized $\beta_{ij}$ |
| Recovery rate | Uniform $\gamma$ | Personalized $\gamma_i$ |
| Content awareness | ❌ None | ✅ Meme vector $\vec{m}$ |
| Homophily | Implicit in edges | Explicit in $\phi$ |
| Topic resonance | ❌ None | ✅ $\psi(\vec{u}_i, \vec{m})$ |
| Theoretical analysis | ✅ Well-studied | ✅ Spectral $R_0$ |

---

## 8. Extensions

| Extension | Modification |
|-----------|--------------|
| **SEIR** | Add Exposed state: $S \to E \to I \to R$ |
| **SIS** | Allow re-infection: $R \to S$ with rate $\eta$ |
| **Competing memes** | Multiple strains with cross-immunity |
| **Temporal decay** | $\beta_{ij}(t) = \beta_{ij}(0) \cdot e^{-\delta t}$ |

---

## References

1. Pastor-Satorras & Vespignani (2001). *Epidemic spreading in scale-free networks.* PRL.
2. Newman (2002). *Spread of epidemic disease on networks.* PRE.
3. Kiss, Miller & Simon (2017). *Mathematics of epidemics on networks.* Springer.

---

> **Contribution**: First epidemic model with semantic embedding-modulated transmission rates, enabling content-aware virality prediction on social networks.
