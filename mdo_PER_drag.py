import aerosandbox as asb
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, minimize_scalar
import Complete_Solver as CS
import turbulent_solver as turb


# ============================================================
# OPTIMIZATION PROBLEM
# ============================================================
#
# Operating point:
#   Re = 5e5
#   Mach = 0.03
#   CL = 0.5
#
# Parameterization:
#   Kulfan / CST
#
# Design variables:
#   8 lower-surface Kulfan coefficients
#   8 upper-surface Kulfan coefficients
#   1 leading-edge weight
#   1 angle of attack
#
# Energy model:
#   Phi*_TE = Phi_TE + B_TE
#   B_TE ≈ 0 at low Mach number
#
#   A = 1 - Phi*_TE / (FD_TE Vinf)
#
# Defect drag approximation:
#   FD ≈ M + P
#   M = rho_e Ue^2 theta
#   P ≈ -p_Ge delta*
#   delta* = H theta
#
# Skin friction:
#   laminar   -> Blasius approximation
#   turbulent -> turbulent correlation
#
# Objective:
#   minimize J = (1-beta) D* - beta A*
#
# with:
#   D* = CD / CD_ref
#   A* = A / A_ref
#
# Constraints:
#   CL = 0.5
#   NeuralFoil confidence >= 0.90
#   thickness at x/c = 0.30 >= 0.10
#   maximum thickness <= 0.18
#   positive local thickness
#   wiggliness <= 1.25 x NACA0012 wiggliness
#   FD_TE > 0
#
# Optimizer:
#   SciPy Powell
#   continuation in beta + multi-start correction of dominated solutions
#
# ============================================================


# ============================================================
# PARAMETERS
# ============================================================

CL_TARGET, RE, MACH = 0.5, 500e3, 0.03
MODEL_SIZE = "xxxlarge"

RHO_INF, P_INF, GAMMA = 1.225, 101325.0, 1.4
V_INF, NU = MACH * 340.3, 1.5e-5

MIN_THICKNESS, MAX_THICKNESS, THICKNESS_X = 0.10, 0.18, 0.30
CONF_MIN, N_BL = 0.90, 32

reference_airfoil = asb.KulfanAirfoil("naca0012")


# ============================================================
# DESIGN VARIABLES
# ============================================================

def make_airfoil(x):
    return asb.KulfanAirfoil(
        lower_weights=x[:8], upper_weights=x[8:16],
        leading_edge_weight=x[16], TE_thickness=0
    )


bounds = [(-0.25, 0.15)] * 8 + [(-0.15, 0.25)] * 8 + [(-0.5, 0.5), (-5, 15)]


# ============================================================
# BASIC FUNCTIONS
# ============================================================

def scalar(x):
    return float(np.asarray(x).reshape(-1)[0])


def group_outputs(aero):
    data = {}
    for key, value in aero.items():
        parts = key.rsplit("_", 1)
        name = parts[0] if len(parts) > 1 and parts[1].isdigit() else key
        data.setdefault(name, []).append(value)
    return data


def wiggliness(airfoil):
    return np.sum(np.diff(np.diff(airfoil.lower_weights))**2) + np.sum(np.diff(np.diff(airfoil.upper_weights))**2)


def Hk(H, Me):
    return (H - 0.29 * Me**2) / (1 + 0.113 * Me**2)


def Theta_K(theta, hk, Me):
    return theta / (1 - (0.92 * Me**2 / (7.09 + Me**2)) * np.tanh(1.49 * hk - 0.9))


# ============================================================
# SKIN FRICTION
# ============================================================

def local_cf(H, Me, Ue, theta, x, laminar):
    hk = Hk(H, Me)

    if laminar:
        Re_x = max(Ue * max(x, 1e-5) / NU, 1.0)
        return 0.664 / np.sqrt(Re_x)

    theta_k = Theta_K(theta, hk, Me)
    Re_theta = max(Ue * theta_k / NU, 100.0)

    return max(float(turb.Cf(hk, Re_theta)[0]), 0.0)


# ============================================================
# SURFACE GEOMETRY
# ============================================================

def surface_geometry(airfoil):
    xy = np.asarray(airfoil.to_airfoil(n_coordinates_per_side=200).coordinates)
    le = np.argmin(xy[:, 0])
    upper, lower = xy[:le + 1][::-1], xy[le:]
    x_nf = np.linspace(0, 1, N_BL)

    def compute(side):
        order = np.argsort(side[:, 0])
        x, y = side[order, 0], side[order, 1]
        y_nf = np.interp(x_nf, x, y)
        dydx = np.gradient(y_nf, x_nf)
        return np.sqrt(1 + dydx**2), np.arctan(dydx)

    ds_upper, angle_upper = compute(upper)
    ds_lower, angle_lower = compute(lower)

    return ds_upper, ds_lower, angle_upper, angle_lower


# ============================================================
# VISCOUS DISSIPATION
# ============================================================

def compute_phi(airfoil, aero):
    data = group_outputs(aero)
    x_nf = np.linspace(0, 1, N_BL)

    top_xtr, bot_xtr = scalar(data["Top_Xtr"][0]), scalar(data["Bot_Xtr"][0])
    ds_upper, ds_lower, _, _ = surface_geometry(airfoil)

    phi_upper, phi_lower = np.zeros(N_BL), np.zeros(N_BL)

    for side, xtr, ds_dx, phi in [
        ("upper", top_xtr, ds_upper, phi_upper),
        ("lower", bot_xtr, ds_lower, phi_lower)
    ]:
        for i, x in enumerate(x_nf):
            H = scalar(data[f"{side}_bl_H"][i])
            theta = scalar(data[f"{side}_bl_theta"][i])
            ue = abs(scalar(data[f"{side}_bl_ue/vinf"][i]))

            Ue = max(V_INF * ue, 1e-5)
            Me = MACH * ue

            ratio = (2 + (GAMMA - 1) * MACH**2) / (2 + (GAMMA - 1) * Me**2)
            rho_e = RHO_INF * ratio**(1 / (GAMMA - 1))

            Cf = local_cf(H, Me, Ue, theta, x, laminar=(x < xtr))
            phi[i] = 0.5 * rho_e * Ue**3 * Cf * ds_dx[i]

    phi_upper[0], phi_lower[0] = phi_upper[1], phi_lower[1]

    Phi_TE = np.trapezoid(phi_upper, x=x_nf) + np.trapezoid(phi_lower, x=x_nf)

    return Phi_TE, phi_upper, phi_lower


# ============================================================
# DEFECT DRAG
# ============================================================

def compute_defect_drag(airfoil, aero):
    data = group_outputs(aero)
    _, _, angle_upper, angle_lower = surface_geometry(airfoil)

    FD_upper, FD_lower = np.zeros(N_BL), np.zeros(N_BL)

    for side, angles, FD in [
        ("upper", angle_upper, FD_upper),
        ("lower", angle_lower, FD_lower)
    ]:
        for i in range(N_BL):
            H = scalar(data[f"{side}_bl_H"][i])
            theta = scalar(data[f"{side}_bl_theta"][i])
            ue = abs(scalar(data[f"{side}_bl_ue/vinf"][i]))

            Ue = max(V_INF * ue, 1e-5)
            Me = MACH * ue

            ratio = (2 + (GAMMA - 1) * MACH**2) / (2 + (GAMMA - 1) * Me**2)
            rho_e = RHO_INF * ratio**(1 / (GAMMA - 1))
            p_e = P_INF * ratio**(GAMMA / (GAMMA - 1))

            M_defect = rho_e * Ue**2 * theta
            P_defect = -(p_e - P_INF) * H * theta

            FD[i] = (M_defect + P_defect) * np.cos(angles[i])

    FD_total = FD_upper + FD_lower

    return FD_total[-1], FD_total


# ============================================================
# PRESSURE DISTRIBUTION
# ============================================================

def pressure_distribution(aero):
    data = group_outputs(aero)
    x_nf = np.linspace(0, 1, N_BL)

    ue_upper = np.array([abs(scalar(data["upper_bl_ue/vinf"][i])) for i in range(N_BL)])
    ue_lower = np.array([abs(scalar(data["lower_bl_ue/vinf"][i])) for i in range(N_BL)])

    # Low-Mach Bernoulli approximation
    Cp_upper = 1 - ue_upper**2
    Cp_lower = 1 - ue_lower**2

    return x_nf, Cp_upper, Cp_lower


# ============================================================
# EVALUATION
# ============================================================

def evaluate(x):
    airfoil = make_airfoil(x)
    alpha = x[17]

    aero = airfoil.get_aero_from_neuralfoil(
        alpha=alpha, Re=RE, mach=MACH, model_size=MODEL_SIZE
    )

    CL, CD = scalar(aero["CL"]), scalar(aero["CD"])
    confidence = scalar(aero["analysis_confidence"])

    Phi_TE, phi_upper, phi_lower = compute_phi(airfoil, aero)
    Phi_star_TE = Phi_TE                     # B_TE ≈ 0

    FD_TE, FD_distribution = compute_defect_drag(airfoil, aero)
    A = -1e6 if FD_TE <= 0 else 1 - Phi_star_TE / (FD_TE * V_INF)

    x_cp, Cp_upper, Cp_lower = pressure_distribution(aero)

    return {
        "airfoil": airfoil, "aero": aero, "alpha": alpha,
        "CL": CL, "CD": CD, "confidence": confidence,
        "Phi_TE": Phi_TE, "Phi_star_TE": Phi_star_TE,
        "FD_TE": FD_TE, "A": A,
        "phi_upper": phi_upper, "phi_lower": phi_lower,
        "FD_distribution": FD_distribution,
        "x_cp": x_cp, "Cp_upper": Cp_upper, "Cp_lower": Cp_lower
    }


def evaluate_PO(x):
    airfoil = make_airfoil(x)
    alpha = x[17]

    aero = airfoil.get_aero_from_neuralfoil(
        alpha=alpha, Re=RE, mach=MACH, model_size=MODEL_SIZE
    )
    
    aero_dict = CS.analyze_dictionary(aero)
    
    airfoil_index = CS.index_finder(airfoil)
    airfoil_angles = CS.get_angle_from_geometry(airfoil)
    upper_sensor_angle, lower_sensor_angle = CS.sensor_angle(airfoil_angles, airfoil_index) 
    
    
    
    CL, CD = scalar(aero["CL"]), scalar(aero["CD"])
    confidence = scalar(aero["analysis_confidence"])

    Phi_TE, phi_upper, phi_lower = compute_phi(airfoil, aero)
    Phi_star_TE = Phi_TE                     # B_TE ≈ 0

    FD_TE, FD_distribution = compute_defect_drag(airfoil, aero)
    A = CS.fast_anergy_computation (aero_dict, upper_sensor_angle, lower_sensor_angle, 0.3, 0.53, 45800, 720, 1.4, 300)

    f = 1/(CD*1E4)
    
    A = -1e6 if FD_TE <= 0 else 1-A*f

    x_cp, Cp_upper, Cp_lower = pressure_distribution(aero)

    return {
        "airfoil": airfoil, "aero": aero, "alpha": alpha,
        "CL": CL, "CD": CD, "confidence": confidence,
        "Phi_TE": Phi_TE, "Phi_star_TE": Phi_star_TE,
        "FD_TE": FD_TE, "A": A,
        "phi_upper": phi_upper, "phi_lower": phi_lower,
        "FD_distribution": FD_distribution,
        "x_cp": x_cp, "Cp_upper": Cp_upper, "Cp_lower": Cp_lower
    }


# ============================================================
# REFERENCE NACA0012
# ============================================================

x0 = np.concatenate([
    np.asarray(reference_airfoil.lower_weights, dtype=float),
    np.asarray(reference_airfoil.upper_weights, dtype=float),
    [float(reference_airfoil.leading_edge_weight), 3.0]
])


def CL_error(alpha):
    x = x0.copy()
    x[-1] = float(alpha)

    aero = make_airfoil(x).get_aero_from_neuralfoil(
        alpha=float(alpha), Re=RE, mach=MACH, model_size=MODEL_SIZE
    )

    return (scalar(aero["CL"]) - CL_TARGET)**2


x0[-1] = minimize_scalar(CL_error, bounds=(-5, 15), method="bounded").x

print("\nCalculating reference...")
reference = evaluate(x0)

reference_PO = evaluate_PO(x0)

CD_REF, A_REF = reference["CD"], reference["A"]

A_REF_PO = reference_PO["A"]

print(
    f"REFERENCE | alpha={reference['alpha']:.4f} | CL={reference['CL']:.6f} | "
    f"CD={reference['CD']:.8f} | FD_TE={reference['FD_TE']:.6f} | "
    f"Phi*_TE={reference['Phi_star_TE']:.6f} | A={reference['A']:.6f} | APO={reference_PO['A']:.6f} "
)


# ============================================================
# CONSTRAINTS
# ============================================================

def constraint_penalty(result):
    penalty = 1e6 * (result["CL"] - CL_TARGET)**2

    if result["confidence"] < CONF_MIN:
        penalty += 5e4 * (CONF_MIN - result["confidence"])**2

    wiggle = wiggliness(result["airfoil"])
    wiggle_max = 1.25 * wiggliness(reference_airfoil)

    if wiggle > wiggle_max:
        penalty += 5e4 * (wiggle - wiggle_max)**2

    t30 = scalar(result["airfoil"].local_thickness(x_over_c=THICKNESS_X))
    if t30 < MIN_THICKNESS:
        penalty += 5e4 * (MIN_THICKNESS - t30)**2

    thicknesses = np.asarray(
        result["airfoil"].local_thickness(x_over_c=np.linspace(0.02, 0.98, 40)),
        dtype=float
    )

    penalty += 5e4 * np.sum(np.minimum(thicknesses, 0)**2)
    penalty += 5e4 * np.sum(np.maximum(thicknesses - MAX_THICKNESS, 0)**2)

    if result["FD_TE"] <= 0:
        penalty += 1e8

    return penalty


# ============================================================
# OBJECTIVE
# ============================================================

def objective(x, beta):
    try:
        r = evaluate(x)
        D_star, A_star = r["CD"] / CD_REF, r["A"] / A_REF
        return (1 - beta) * D_star - beta * A_star + constraint_penalty(r)

    except Exception as error:
        print("Evaluation failed:", error)
        return 1e12

def objective_po (x,beta):
    try:
        r = evaluate_PO(x)
        D_star, A_PO = r["CD"] / CD_REF, r["A"] / A_REF_PO
        return (1 - beta) * D_star - beta * A_PO + constraint_penalty(r)

    except Exception as error:
        print("Evaluation failed:", error)
        return 1e12


def run_optimization(beta, x_start):
    solution = minimize(
        objective, x_start, args=(float(beta),),
        method="Powell", bounds=bounds,
        options={"maxiter": 80, "disp": False}
    )

    r = evaluate(solution.x)
    r["x"] = solution.x.copy()
    r["beta"] = float(beta)
    r["J"] = objective(solution.x, beta)

    return r

def run_optimization_po(beta, x_start):
    solution = minimize(
        objective_po, x_start, args=(float(beta),),
        method="Powell", bounds=bounds,
        options={"maxiter": 80, "disp": False}
    )

    r = evaluate(solution.x)
    r["x"] = solution.x.copy()
    r["beta"] = float(beta)
    r["J"] = objective(solution.x, beta)

    return r


# ============================================================
# OPTIMIZATION
# ============================================================

betas = np.linspace(0, 1, 11)
results = []

# Initial sweep with continuation
x_start = x0.copy()

for beta in betas:
    print(f"\n--- beta = {beta:.1f} ---")

    r = run_optimization_po(beta, x_start)
    results.append(r)
    x_start = r["x"].copy()

    print(
        f"CL={r['CL']:.6f} | CD={r['CD']:.8f} | FD_TE={r['FD_TE']:.6f} | "
        f"Phi*_TE={r['Phi_star_TE']:.6f} | A={r['A']:.6f} | J={r['J']:.6f}"
    )


# ============================================================
# MULTI-START CORRECTION
# ============================================================

def is_dominated(i, values):
    r = values[i]

    for j, other in enumerate(values):
        if i == j:
            continue

        if (
            other["CD"] <= r["CD"]
            and other["A"] >= r["A"]
            and (other["CD"] < r["CD"] or other["A"] > r["A"])
        ):
            return True

    return False


# Powell is sensitive to initialization.
# Re-run dominated points from neighbouring solutions and keep
# the best solution for that beta.
for i in range(len(results)):

    if not is_dominated(i, results):
        continue

    beta = results[i]["beta"]

    starts = [results[i]["x"], x0.copy()]

    if i > 0:
        starts.append(results[i - 1]["x"])

    if i < len(results) - 1:
        starts.append(results[i + 1]["x"])

    candidates = [results[i]]

    print(f"\nMulti-start correction for beta={beta:.1f}")

    for start in starts:
        candidate = run_optimization_po(beta, start)
        candidates.append(candidate)

    results[i] = min(candidates, key=lambda r: r["J"])

    r = results[i]

    print(
        f"best -> CD={r['CD']:.8f} | A={r['A']:.6f} | "
        f"Phi*_TE={r['Phi_star_TE']:.6f} | J={r['J']:.6f}"
    )


# ============================================================
# RESULTS
# ============================================================

print("\nSUMMARY")
print("=======")

for r in results:
    print(
        f"beta={r['beta']:.1f} | CL={r['CL']:.6f} | CD={r['CD']:.8f} | "
        f"FD_TE={r['FD_TE']:.6f} | Phi*_TE={r['Phi_star_TE']:.6f} | A={r['A']:.6f}"
    )


# Pareto-optimal solutions
pareto = [
    r for i, r in enumerate(results)
    if not is_dominated(i, results)
]

pareto = sorted(pareto, key=lambda r: r["CD"])

x_nf = np.linspace(0, 1, N_BL)


# ============================================================
# PRESSURE DISTRIBUTION
# ============================================================

# Representative solutions along the Pareto front
targets = [0.0, 0.2, 0.5, 1.0]

selected = []
for beta in targets:
    r = min(pareto, key=lambda p: abs(p["beta"] - beta))
    if r not in selected:
        selected.append(r)


plt.figure(figsize=(9, 6))

for r in selected:
    plt.plot(r["x_cp"], r["Cp_upper"], label=fr"Upper, $\beta={r['beta']:.1f}$")
    plt.plot(r["x_cp"], r["Cp_lower"], "--", label=fr"Lower, $\beta={r['beta']:.1f}$")

plt.plot(reference["x_cp"], reference["Cp_upper"], color="black", alpha=0.4, label="NACA0012 upper")
plt.plot(reference["x_cp"], reference["Cp_lower"], color="black", alpha=0.4, linestyle="--",label="NACA0012 lower")

plt.gca().invert_yaxis()
plt.xlabel(r"$x/c$")
plt.ylabel(r"$C_p$")
plt.title("Pressure distribution")
plt.grid(True)
plt.legend(ncol=2)
plt.tight_layout()
plt.show()


# ============================================================
# VISCOUS DISSIPATION
# ============================================================

plt.figure(figsize=(9, 6))

for r in selected:
    plt.plot(
        x_nf,
        r["phi_upper"] + r["phi_lower"],
        label=fr"$\beta={r['beta']:.1f}$"
    )

plt.xlabel(r"$x/c$")
plt.ylabel(r"$d\Phi/dx$")
plt.title("Viscous-dissipation distribution")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# DEFECT DRAG
# ============================================================

plt.figure(figsize=(9, 6))

for r in selected:
    plt.plot(
        x_nf,
        r["FD_distribution"],
        label=fr"$\beta={r['beta']:.1f}$"
    )

plt.xlabel(r"$x/c$")
plt.ylabel(r"$F_D$")
plt.title("Defect-drag distribution")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# PARETO FRONT & REPRESENTATIVE GEOMETRIES
# ============================================================

CDs = np.array([r["CD"] for r in results])
As = np.array([r["A"] for r in results])

pareto_CD = np.array([r["CD"] for r in pareto])
pareto_A = np.array([r["A"] for r in pareto])

fig, ax = plt.subplots(figsize=(13, 8))

# All optimized solutions
plt.scatter(
    CDs, As,
    marker="x",
    alpha=0.5,
    label="Optimized solutions"
)

# Pareto front
plt.plot(
    pareto_CD, pareto_A,
    "o-",
    linewidth=1.8,
    markersize=6,
    label="Pareto front"
)

# Representative Pareto solutions only
geometry_betas = [0.0, 0.2, 0.5, 0.7, 1.0]

geometries = []

for beta in geometry_betas:
    r = min(pareto, key=lambda p: abs(p["beta"] - beta))

    if r not in geometries:
        geometries.append(r)


# Manual inset positions for readability
positions = [
    [0.03, 0.04, 0.20, 0.12],   # beta 0.0
    [0.05, 0.42, 0.20, 0.12],   # beta 0.2
    [0.35, 0.52, 0.20, 0.12],   # beta 0.5
    [0.73, 0.79, 0.20, 0.12],   # beta 0.7
    [0.70, 0.27, 0.20, 0.12]    # beta 1.0
]

VERTICAL_SCALE = 3.0

for r, pos in zip(geometries, positions):

    inset = ax.inset_axes(pos)

    # Reference airfoil
    inset.plot(
        reference_airfoil.x(),
        VERTICAL_SCALE * np.asarray(reference_airfoil.y()),
        "--",
        alpha=0.45
    )

    # Optimized airfoil
    inset.plot(
        r["airfoil"].x(),
        VERTICAL_SCALE * np.asarray(r["airfoil"].y())
    )

    inset.set_xlim(0, 1)
    inset.set_ylim(-0.22, 0.22)

    inset.set_xticks([])
    inset.set_yticks([])

    inset.set_title(
        fr"$\beta={r['beta']:.1f}$",
        fontsize=9
    )


ax.set_xlabel(r"$C_D$")
ax.set_ylabel(r"$A$")
ax.set_title("Drag / recoverable-energy Pareto front")

ax.grid(True)
ax.legend()

plt.tight_layout()
plt.show()