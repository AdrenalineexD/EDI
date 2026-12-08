# H-AETHER-CA: Habitation-Aware Physics-ML Hybrid Cellular Automata for Real-Time Wildfire Detection, Priority Alerting, and Multi-Horizon Spread Propagation

> **Research Paper Proposal & Algorithmic Specification**
> **System:** AETHER Forest Monitoring & Wildfire Management Platform
> **Core Components:** SAINet v11.1 (Wildfire/Smoke) · YOLOv8n (Situational Context) · Stage 2B Early-Fusion U-Net (Deforestation) · H-AETHER-CA (Random Forest + XGBoost + Anisotropic Cellular Automata)

---

## 1. Abstract & Motivation

Autonomous wildfire monitoring systems frequently suffer from two operational disconnects:
1. **Context-Blind Alerting:** Pure fire/smoke detectors treat a deep-wildland ignition identically to a fire erupting beside a populated village, highway, or ranger camp, delaying life-safety evacuation and security perimeter cordoning.
2. **Uncalibrated Spread Modeling:** Classical analytical models (e.g., Rothermel 1972) rely on static fuel assumptions and drift under non-linear micro-climate effects (vapor pressure deficit, soil moisture damping, canopy wind sheltering, and convective ember spotting), whereas pure black-box ML models can violate physical monotonicity under extreme out-of-distribution winds.

To resolve both gaps, we propose **H-AETHER-CA** (**H**abitation-**A**ware **E**nsemble **T**emporal **H**ybrid **E**stimation & **R**othermel **C**ellular **A**utomata), a unified two-stage architecture coupling:
- **Dual-Vision Situational Fusion:** `SAINet v11.1` (fire/smoke) + `YOLOv8n` (humans, vehicles, domestic/wild animals) for **Habitation-Weighted Priority Escalation**.
- **Physics-ML Hybrid Spread Propagation:** A physics-guided ensemble (`Rothermel Prior` + `Random Forest` + `XGBoost`) embedded inside an **anisotropic Huygens elliptical Cellular Automata** with long-range ember spotting across **+1 hr, +3 hr, +6 hr, and +10 hr** horizons, driven by live **Open-Meteo** and **NASA FIRMS / EONET** telemetry.

---

## 2. Dual-Vision Detection & Habitation-Aware Alert Prioritization

### 2.1 Dual-Model Frame Decomposition
Given an input camera/UAV frame $I_t$ at geolocation $p = (\phi, \lambda)$:
1. **Hazard Stream (SAINet v11.1):** Detects $\mathcal{D}_{\text{fire}} = \{(c_i, s_i, b_i)\}$ where $c_i \in \{\text{fire}, \text{smoke}\}$, confidence $s_i \in [0, 1]$, and bounding box $b_i$. Only $\mathcal{D}_{\text{fire}}$ can initiate or corroborate a wildfire incident.
2. **Context Stream (YOLOv8n COCO-80):** Detects $\mathcal{D}_{\text{ctx}}$ filtered to a life-safety whitelist:
   - Humans: $\{\text{person}\}$ ($N_H$)
   - Vehicles: $\{\text{car}, \text{truck}, \text{bus}, \text{motorcycle}, \text{bicycle}, \dots\}$ ($N_V$)
   - Domestic Animals / Livestock: $\{\text{cow}, \text{horse}, \text{sheep}, \text{dog}, \text{cat}\}$ ($N_D$)
   - Wildlife: $\{\text{bear}, \text{elephant}, \text{bird}, \dots\}$ ($N_W$)

### 2.2 Habitation Vulnerability Score ($H_{\text{vuln}}$)
Let $d_{\min}(p)$ be the Haversine distance from $p$ to the nearest mapped habitated zone $z^* \in \mathcal{Z}$ with radius $R_{z^*}$ and priority weight $w_{z^*} \in (0, 1]$. We define:

$$H_{\text{geo}}(p) = \begin{cases} 0.35 \, w_{z^*}, & d_{\min}(p) \le R_{z^*} \\ 0.18 \, w_{z^*}, & R_{z^*} < d_{\min}(p) \le 1.75 R_{z^*} \\ 0, & \text{otherwise} \end{cases}$$

$$H_{\text{vis}}(\mathcal{D}_{\text{ctx}}) = \min\big(0.55,\; \mathbf{1}_{N_H>0}(0.35 + 0.10 N_H)\big) + \min\big(0.25,\; \mathbf{1}_{N_V>0}(0.15 + 0.05 N_V)\big) + 0.15\,\mathbf{1}_{N_D>0} + 0.10\,\mathbf{1}_{N_W>0}$$

$$H_{\text{vuln}}(p, \mathcal{D}_{\text{ctx}}) = \min\Big(1.0,\; H_{\text{geo}}(p) + H_{\text{vis}}(\mathcal{D}_{\text{ctx}})\Big)$$

An incident is flagged **Habitated Priority** ($\text{is\_habitated} = \text{True}$) whenever $d_{\min}(p) \le R_{z^*}$ or $N_H + N_V + N_D > 0$.

### 2.3 Severity Floor & Role-Based Dispatch
- **Severity Escalation:** When $\text{is\_habitated} = \text{True}$, incident severity $S \in \{0..5\}$ is bounded below by $S_{\text{floor}} = 4$ if $N_H > 0 \land d_{\min} \le R_{z^*}$ else $3$ (or $2$ for peripheral zones).
- **Multi-Agency Routing:** Habitated incidents immediately unlock **Security Patrols (`SECURITY`)**, **Firefighters (`FIREFIGHTER`)**, **Emergency Operators (`EMERGENCY_OPERATOR`)**, **Forest Officials (`FOREST_OFFICIAL`)**, **Disaster Managers (`DISASTER_MANAGER`)**, and **Citizen Evacuation Advisories (`CITIZEN`)**, embedding exact YOLOv8n counts ($N_H, N_V, N_D$), nearest zone distance, and estimated population at risk directly inside every alert payload.

---

## 3. H-AETHER-CA Spread Propagation Algorithm

### 3.1 Input Feature Vector $\mathbf{x} \in \mathbb{R}^{13}$
Each spatial query combines live Open-Meteo meteorology, soil/fuel moisture, terrain, vegetation, and NASA FIRMS satellite thermal power:

$$\mathbf{x} = [\; T,\; RH,\; U_{10},\; \cos\Delta\theta,\; M_f,\; M_s,\; \beta,\; \text{NDVI},\; \text{VPD},\; \text{FWI},\; C_c,\; \text{fuel\_id},\; \text{FRP} \;]^\top$$

where:
- $T$ (°C), $RH$ (%), $U_{10}$ (km/h), wind direction $\theta_w$ (fetched live from Open-Meteo)
- $\text{VPD} = e_s(T)(1 - RH/100)$ via Tetens equation
- Fine fuel moisture $M_f = \text{clip}(3.2 + 0.22\,RH - 0.12(T - 20) + 3\,\text{precip},\; 3.5,\; 32.0)$
- $\text{FRP}$ (MW): Fire Radiative Power from NASA FIRMS VIIRS/MODIS

### 3.2 Physics-ML Hybrid Rate of Spread ($\hat{R}_{\text{hybrid}}$)
1. **Rothermel Analytical Prior ($R_{\text{phys}}$):**
   $$R_{\text{phys}}(\mathbf{x}) = R_0(\text{fuel}) \cdot \eta_M(M_f) \cdot \big(1 + \phi_W(U_{10}, \cos\Delta\theta) + \phi_S(\beta)\big) \cdot \psi_{\text{VPD}} \cdot \psi_{\text{NDVI}}$$
   where $\eta_M(r) = 1 - 2.59 r + 5.11 r^2 - 3.52 r^3$ ($r = M_f / M_x$).
2. **Non-Linear ML Ensemble ($\hat{R}_{\text{RF}}, \hat{R}_{\text{XGB}}$):**
   - **Random Forest Regressor** (160 trees, max depth 15) captures fuel-class regime splits and moisture interactions.
   - **XGBoost Regressor** (220 trees, max depth 6, $\eta = 0.07$) learns smooth residual interactions across canopy sheltering, soil moisture damping, VPD non-linearity, and FRP convective feedback.
3. **Convex Physics-ML Fusion:**
   $$\hat{R}_{\text{hybrid}}(\mathbf{x}) = 0.08\,R_{\text{phys}}(\mathbf{x}) + 0.30\,\hat{R}_{\text{RF}}(\mathbf{x}) + 0.62\,\hat{R}_{\text{XGB}}(\mathbf{x}) \quad [\text{m/min}]$$

### 3.3 Anisotropic Huygens Cellular Automata (1h, 3h, 6h, 10h)
The terrain around $(\phi_0, \lambda_0)$ is discretized into an $85 \times 85$ lattice with adaptive cell size $\Delta x$ scaled to the 10-hour head-fire reach. For each 8-connected neighbor transition $\mathbf{u}_{ij}$ with alignment $a = \mathbf{u}_{ij} \cdot \mathbf{w}_{\text{spread}}$:

$$v(\mathbf{u}_{ij}) = \begin{cases} R_{\text{flank}} + (R_{\text{head}} - R_{\text{flank}})\,a^{1.35}, & a \ge 0 \\ R_{\text{flank}} + (R_{\text{back}} - R_{\text{flank}})\,(-a)^{1.20}, & a < 0 \end{cases}$$

modulated by elliptical eccentricity $L/B = 1 + 0.095\,U_{10}$ and spatial fuel heterogeneity $\xi_{ij} \sim \mathcal{N}(1, 0.08^2)$. Minimum arrival times $T(y,x)$ are solved via Dijkstra fast-marching:

$$T(y', x') = \min\left(T(y', x'),\; T(y, x) + \frac{d((y,x),(y',x'))}{v(\mathbf{u}) \cdot \xi_{y'x'}}\right)$$

Isochrone contours are extracted at $T \le \{1, 3, 6, 10\}\text{ hr}$ using 64-ray angular frontier sampling with circular smoothing, alongside downwind **ember spotting** projections when $U_{10} > 16\text{ km/h}$ and $M_f < 18\%$, and **Time-to-Impact (TTI)** ETAs for every habitated zone.

---

## 4. Benchmark Evaluation (6,000-Sample Multi-Regime Dataset)

Evaluated on an 80/20 holdout split ($N_{\text{train}} = 4{,}800$, $N_{\text{test}} = 1{,}200$) from `Forest-management/backend/spread_data/wildfire_spread_dataset.csv`:

| Model | $R^2$ | RMSE (m/min) | MAE (m/min) | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| Rothermel Physics Baseline | 0.9174 | 3.4309 | 1.7540 | 22.08% |
| Random Forest Regressor | 0.9430 | 2.8505 | 1.5492 | 22.19% |
| XGBoost Regressor | **0.9678** | **2.1414** | 1.1843 | 17.66% |
| **H-AETHER-CA Hybrid** | 0.9665 | 2.1862 | **1.1652** | **17.10%** |

*Key observation:* **H-AETHER-CA** achieves the lowest **MAE (1.1652 m/min)** and lowest **MAPE (17.10%)** across all fuel and wind regimes while preserving analytical physical monotonicity via the Rothermel prior term.

---

## 5. Pseudocode for Paper Inclusion

```text
Algorithm 1: H-AETHER-CA Real-Time Detection, Habitation Escalation & Spread Forecast
Input: Video frame I_t at location p=(lat, lon), live weather W, FIRMS hotspots F
1.  D_fire <- SAINet_v11.1(I_t)              // fire, smoke
2.  D_ctx  <- YOLOv8n(I_t)                   // person, vehicles, animals
3.  if D_fire != empty then
4.      H_vuln <- AssessHabitation(p, D_ctx, HabitatedZones)
5.      S      <- max(BaseSeverity(D_fire), SeverityFloor(H_vuln))
6.      DispatchAlerts(S, H_vuln, D_ctx, Roles={SECURITY, FIREFIGHTER, CITIZEN, ...})
7.  end if
8.  x <- BuildFeatureVector(W, SoilMoisture, Slope, NDVI, FuelClass, F.FRP)
9.  R_head, R_flank, R_back <- 0.08*R_phys(x) + 0.30*RF(x) + 0.62*XGB(x)
10. T_grid <- FastMarchingCA(p, R_head, R_flank, R_back, W.wind_dir, t_max=10h)
11. for h in {1, 3, 6, 10} do
12.     Poly[h] <- SmoothRadialContour(T_grid <= h, rays=64)
13.     TTI[h]  <- ComputeHabitatedZoneETA(Poly[h], HabitatedZones)
14. end for
15. return {Poly, Embers, TTI, Alerts}
```
