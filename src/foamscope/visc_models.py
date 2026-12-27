"""
visc_models.py -- viscosity of blood as a function of hematocrit and shear rate.

Models:

- Quemada, with hematocrit-dependent coefficients, as tabulated by Hund,
  Kameneva and Antaki (2017), "A quasi-mechanistic mathematical representation
  for blood viscosity", Fluids 2, 10, Table 2:

      mu = mu_pl * (1 - K*hct/2)^-2
      K  = (k0 + k_inf*sqrt(g/g_c)) / (1 + sqrt(g/g_c))

  with k0, k_inf and g_c functions of hematocrit. The Cokelet version gives all
  three as exp(cubic in hct). The Das version replaces k0 by a0 + 2/(a1 + hct);
  it rises with hematocrit at every shear rate, while the Cokelet version falls
  with hematocrit between about 0.26 and 0.38 at some shear rates.

- MKM5, the 5-parameter modified Krieger model (Hund et al. 2017):

      mu   = mu_pl * (1 - hct/hct*)^-n
      n    = a + b*exp(-c*hct) + n_st      (n_st only above the threshold hct_st)
      n_st = beta * (1 + (lam*g)^nu_g)^-nu

- MKM9 (Hund et al. 2017): MKM5 with beta = b1*hct + b2 and
  nu = n1*hct^2 + n2*hct + n3.

- The single-phase fits compiled by Cho and Kensey (1991), Biorheology 28.

- A high-shear (asymptotic) viscosity as a cubic in hematocrit, for a
  quasi-Newtonian model: a constant viscosity that depends on hematocrit only.

blood_density gives the density from hematocrit. case_viscosity gives the
viscosity settings of a case (for derivedParameters.py).

Each model's coefficients are a named parameter set (a dict) below; a set is
chosen with the `variant` (Quemada) or `params` (MKM5, MKM9) argument, by name or as a
dict. Hematocrit is a fraction (0.45, not 45). Viscosities are in mPa s.
"""

import numpy as np

from .units import kinematic_viscosity


MU_PLASMA_MPA_S = 1.23      # nominal plasma viscosity (Hund et al. 2017)
RHO_PLASMA_KG_M3 = 1025.0   # typical plasma density
RHO_CELLS_KG_M3 = 1100.0    # typical red-cell density


def _check_fraction(hct):
    if np.any(hct > 1.0):
        raise ValueError(f"hematocrit must be a fraction, not a percentage; got {hct}")


# --- Quemada -------------------------------------------------------------------------------------------------------

COKELET_K0 = (3.874, -10.41, 13.80, -6.738)
K_INF = (1.3435, -2.803, 2.711, -0.6479)
GAMMA_C = (-6.1508, 27.923, -25.60, 3.697)          # 1/s
DAS_K0 = (0.275363, 0.100158)

# Fitted parameter sets (Das form). The data of Brooks, Goodwin and Seaman (1970) are at 25 C, with hematocrit H_n
# (hematocrit x 0.96); their plasma viscosity is not reported and is estimated as 1.45 mPa s from the data
# (models/hemorheology.ipynb).
QUEMADA_SCHENKEL2020 = {   # Schenkel and Halliday (2020), arXiv 2004.12380, Table 1: fitted to Brooks, mu_p 1.23 mPa s;
                           # defined up to the packing limit (a0 < 2 a1 / (1 + a1))
    "k0_form": "das", "k0": (0.06108, 0.04777), "k_inf": (1.803, -3.68, 2.608, -0.001667),
    "gamma_c": (-7.021, 34.45, -39.94, 14.09),
}
QUEMADA_BROOKS_REFIT = {   # Refit by the package author to all of the points of Brooks et al. (1970), in log10(viscosity),
                           # mu_p 1.45 mPa s; not taken from a published paper. Use with the blood's own plasma
                           # viscosity. Undefined from hct 0.69 (zero shear) to 0.93 (high shear).
    "k0_form": "das", "k0": (0.355529, 0.0952074), "k_inf": (1.48847, -3.48745, 3.35818, -0.488494),
    "gamma_c": (-10.0091, 61.3094, -101.933, 53.7325),
}

# Parameter sets. k0_form: "cokelet" for k0 = exp(cubic), "das" for k0 = a0 + 2/(a1 + hct).
QUEMADA_SETS = {
    "das":          {"k0_form": "das",     "k0": DAS_K0,     "k_inf": K_INF, "gamma_c": GAMMA_C},
    "cokelet":      {"k0_form": "cokelet", "k0": COKELET_K0, "k_inf": K_INF, "gamma_c": GAMMA_C},
    "schenkel2020": QUEMADA_SCHENKEL2020,
    "brooks_refit": QUEMADA_BROOKS_REFIT,
}


def _cubic(coef, x):
    return coef[0] + coef[1] * x + coef[2] * x**2 + coef[3] * x**3


def quemada(hct, gamma_dot, variant="das", mu_plasma=MU_PLASMA_MPA_S):
    """Quemada viscosity in mPa s.

    hct       : hematocrit as a fraction
    gamma_dot : shear rate, 1/s
    variant   : a key of QUEMADA_SETS ("das" or "cokelet"), or a parameter set (dict)
    Returns NaN where the model is undefined (K*hct/2 >= 1). Accepts scalars
    or NumPy arrays.
    """
    hct = np.asarray(hct, dtype=float)
    gamma_dot = np.asarray(gamma_dot, dtype=float)
    _check_fraction(hct)

    if isinstance(variant, str):
        if variant not in QUEMADA_SETS:
            raise ValueError(f"variant must be one of {sorted(QUEMADA_SETS)}; got {variant!r}")
        params = QUEMADA_SETS[variant]
    else:
        params = variant

    if params["k0_form"] == "das":
        k0 = params["k0"][0] + 2.0 / (params["k0"][1] + hct)
    elif params["k0_form"] == "cokelet":
        k0 = np.exp(_cubic(params["k0"], hct))
    else:
        raise ValueError(f"k0_form must be 'das' or 'cokelet'; got {params['k0_form']!r}")
    k_inf = np.exp(_cubic(params["k_inf"], hct))
    gamma_c = np.exp(_cubic(params["gamma_c"], hct))

    s = np.sqrt(gamma_dot / gamma_c)
    K = (k0 + k_inf * s) / (1.0 + s)
    packing = 1.0 - 0.5 * K * hct
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = mu_plasma * packing ** -2.0
    return np.where(packing > 0.0, mu, np.nan)


# --- MKM5 ----------------------------------------------------------------------------------------------------------

# Parameter sets. All but MKM5_CHIEN37_FIT are fits to the data of Brooks, Goodwin and Seaman (1970), measured at 25 C.
# hct_star: critical hematocrit; hct_st: threshold below which there is no shear thinning.
MKM5_HUND2017 = {   # Hund et al. (2017), Table 3. Hund et al. used hct_st = 0.20; 0.0 is the value used in this project.
    "a": 0.0, "b": 8.71, "c": 2.87, "beta": 8.23, "lam": 108.0, "nu": 0.134, "nu_g": 2,
    "hct_star": 0.99, "hct_st": 0.0,
}
MKM5_OWEN2020 = {   # Schenkel and Halliday's (2020) refit, as printed in Owen et al. (2020, 2021), Table 1
    "a": 0.0, "b": 8.78084, "c": 2.82354, "beta": 16.27775, "lam": 1252.64407, "nu": 0.14275, "nu_g": 2,
    "hct_star": 0.95, "hct_st": 0.20,
}
MKM5_SCHENKEL2020 = {   # Schenkel and Halliday (2020), arXiv 2004.12380, Table 1: fitted to Brooks, mu_p 1.23 mPa s.
                        # beta and lam differ from the Owen et al. printing (16.28, 1253); hct_star and hct_st are not in
                        # the table and are taken from MKM5_OWEN2020.
    "a": 0.0, "b": 8.781, "c": 2.824, "beta": 16.44, "lam": 1296.0, "nu": 0.1427, "nu_g": 2,
    "hct_star": 0.95, "hct_st": 0.20,
}
MKM5_HAEMOFOAM = {   # Schenkel and Halliday's own code, haemoFoam (github.com/TS-CUBED/haemoFoam, main, checked 2026-10-22):
                     # tutorial_cases/carotid_transient_coarse_tet/constant/transportProperties, Krieger5Coeffs, with
                     # mu_p 1.23 mPa s. Krieger5/Krieger5.C applies the shear-thinning term at every hematocrit (no
                     # threshold), and Hcrit is 0.98: probably the critical hematocrit the published constants were fitted
                     # with (Owen et al. use 0.95). Against Brooks (25 C): 33 % RMS, 2.2 cP RMS; too high at high shear.
    "a": 0.0, "b": 8.781, "c": 2.824, "beta": 16.1, "lam": 1206.0, "nu": 0.1427, "nu_g": 2,
    "hct_star": 0.98, "hct_st": 0.0,
}
MKM5_BROOKS_REFIT = {   # This project: fitted to all of Brooks's points (25 C) in log10(viscosity), mu_p 1.45 mPa s
                        # (estimated), hct_st 0.20, a 0. Use with the blood's own plasma viscosity, T = None.
    "a": 0.0, "b": 4.20516, "c": 1.89526, "beta": 4.61706, "lam": 6.07412, "nu": 0.166459, "nu_g": 2,
    "hct_star": 0.99, "hct_st": 0.20,
}
MKM5_CHIEN37_FIT = {    # This project: fitted at 37 C to Chien et al. (1966) Fig. 1 (hct 20-65 %), Fig. 4 (51.7 %) and
                        # Cho and Kensey (1991) (assumed 45 %) in log10(viscosity), mu_p 1.12 mPa s (Chien), hct_st 0, a 0.
                        # Use with mu_plasma = 1.12, T = None.
    "a": 0.0, "b": 7.1534, "c": 3.60829, "beta": 6.30222, "lam": 15.9699, "nu": 0.124432, "nu_g": 2,
    "hct_star": 0.99, "hct_st": 0.0,
}
MKM5_SETS = {"hund2017": MKM5_HUND2017, "owen2020": MKM5_OWEN2020, "schenkel2020": MKM5_SCHENKEL2020,
             "haemofoam": MKM5_HAEMOFOAM, "brooks_refit": MKM5_BROOKS_REFIT, "chien37_fit": MKM5_CHIEN37_FIT}


def temp_correction(T, b_t=5.95, T_ref=25.0):
    """Factor on the plasma viscosity for temperature T (degrees C), relative to T_ref (Hund et al. 2017)."""
    return ((T + 273.15) / (T_ref + 273.15)) ** (-b_t)


def mkm5(hct, gamma_dot, T, mu_plasma=MU_PLASMA_MPA_S, ramp=None, params="hund2017"):
    """Apparent blood viscosity in mPa s (MKM5, Hund et al. 2017).

    hct       : hematocrit as a fraction (0.45, not 45)
    gamma_dot : shear rate in 1/s
    T         : temperature in degrees C; the plasma viscosity is scaled from 25 C
                with temp_correction. None: no correction.
    mu_plasma : plasma viscosity, mPa s
    ramp      : None (default) for the published model, where the shear-thinning
                term switches on abruptly at hct_st. Or a pair
                (hct_low, hct_high), e.g. (0.15, 0.25): the term then rises
                smoothly from 0 at hct_low to its full value at hct_high, which
                removes the step in viscosity at hct_st. This is a modification
                of the published model.
    params    : a key of MKM5_SETS, or a parameter set (dict)
    Returns NaN at and above hct_star, where the viscosity is infinite.
    Accepts scalars or NumPy arrays.
    """
    hct = np.asarray(hct, dtype=float)
    gamma_dot = np.asarray(gamma_dot, dtype=float)
    _check_fraction(hct)
    p = MKM5_SETS[params] if isinstance(params, str) else params

    n_inf = p["a"] + p["b"] * np.exp(-p["c"] * hct)
    n_st = p["beta"] * (1.0 + (p["lam"] * gamma_dot) ** p["nu_g"]) ** (-p["nu"])

    # Fraction of the shear-thinning term that applies, 0 to 1
    if ramp is None:
        weight = np.where(hct > p["hct_st"], 1.0, 0.0)  # shear thinning only above hct_st
    else:
        hct_low, hct_high = ramp
        s = np.clip((hct - hct_low) / (hct_high - hct_low), 0.0, 1.0)
        weight = s * s * (3.0 - 2.0 * s)                # smooth step: zero slope at both ends
    n = n_inf + weight * n_st

    correction = 1.0 if T is None else temp_correction(T)
    with np.errstate(divide="ignore", invalid="ignore"):   # hct >= hct_star is masked below
        mu = mu_plasma * correction * (1.0 - hct / p["hct_star"]) ** (-n)
    valid = hct < p["hct_star"]                         # mu is infinite at hct_star itself
    return np.where(valid, mu, np.nan)


# --- MKM9 ----------------------------------------------------------------------------------------------------------

# Parameter sets. MKM5 with a hematocrit-dependent shear-thinning term: beta = b1*hct + b2, nu = n1*hct^2 + n2*hct + n3.
MKM9_HUND2017 = {   # Hund et al. (2017), Table 3; fitted to Brooks et al. (1970), 25 C, with mu_p = 1.23 mPa s
    "a": 0.686, "b": 11.8, "c": 8.60, "lam": 136.0, "b1": -9.11, "b2": 13.0, "n1": 0.180, "n2": -0.170, "n3": 0.124,
    "nu_g": 2, "hct_star": 0.99, "hct_st": 0.20,
}
MKM9_BROOKS_REFIT = {   # This project: fitted to all of Brooks's points (25 C) in log10(viscosity), mu_p 1.45 mPa s
                        # (estimated), hct_st 0.20, a fitted. Use with the blood's own plasma viscosity, T = None.
    "a": 1.21321, "b": 4.08688, "c": 5.4792, "lam": 2.89273, "b1": -5.05093, "b2": 6.54665, "n1": 0.805255,
    "n2": -0.824114, "n3": 0.363381, "nu_g": 2, "hct_star": 0.99, "hct_st": 0.20,
}
MKM9_SETS = {"hund2017": MKM9_HUND2017, "brooks_refit": MKM9_BROOKS_REFIT}


def mkm9(hct, gamma_dot, T, mu_plasma=MU_PLASMA_MPA_S, params="hund2017"):
    """Apparent blood viscosity in mPa s (MKM9, Hund et al. 2017).

    As mkm5, with beta = b1*hct + b2 and nu = n1*hct^2 + n2*hct + n3.
    hct       : hematocrit as a fraction (0.45, not 45)
    gamma_dot : shear rate in 1/s
    T         : temperature in degrees C; the plasma viscosity is scaled from 25 C
                with temp_correction. None: no correction.
    mu_plasma : plasma viscosity, mPa s
    params    : a key of MKM9_SETS, or a parameter set (dict)
    Returns NaN at and above hct_star. Accepts scalars or NumPy arrays.
    """
    hct = np.asarray(hct, dtype=float)
    gamma_dot = np.asarray(gamma_dot, dtype=float)
    _check_fraction(hct)
    p = MKM9_SETS[params] if isinstance(params, str) else params

    beta = p["b1"] * hct + p["b2"]
    nu = p["n1"] * hct ** 2 + p["n2"] * hct + p["n3"]
    n_st = beta * (1.0 + (p["lam"] * gamma_dot) ** p["nu_g"]) ** (-nu)
    n = p["a"] + p["b"] * np.exp(-p["c"] * hct) + np.where(hct > p["hct_st"], 1.0, 0.0) * n_st

    correction = 1.0 if T is None else temp_correction(T)
    with np.errstate(divide="ignore", invalid="ignore"):   # hct >= hct_star is masked below
        mu = mu_plasma * correction * (1.0 - hct / p["hct_star"]) ** (-n)
    return np.where(hct < p["hct_star"], mu, np.nan)


# --- Cho and Kensey (1991) -----------------------------------------------------------------------------------------
# Single-phase fits compiled by Cho and Kensey (1991), Biorheology 28, p. 243; viscosity in mPa s, shear rate g in 1/s.

_POISE = 100.0                                          # poise -> mPa s
CHO_KENSEY_MU0, CHO_KENSEY_MU_INF = 0.56 * _POISE, 0.0345 * _POISE


def powell_eyring(g, lam=5.383):
    x = lam * g
    return CHO_KENSEY_MU_INF + (CHO_KENSEY_MU0 - CHO_KENSEY_MU_INF) * np.arcsinh(x) / x


def modified_powell_eyring(g, lam=2.415, m=1.089):
    x = lam * g
    return CHO_KENSEY_MU_INF + (CHO_KENSEY_MU0 - CHO_KENSEY_MU_INF) * np.log1p(x) / x ** m


def cross(g, lam=1.007, m=1.028, mu0=CHO_KENSEY_MU0, mu_inf=CHO_KENSEY_MU_INF):
    return mu_inf + (mu0 - mu_inf) / (1.0 + (lam * g) ** m)


def simplified_cross(g):
    """Steffan et al."""
    return cross(g, lam=8.0, m=1.0, mu0=1.30 * _POISE, mu_inf=0.05 * _POISE)


def modified_cross(g, lam=3.736, m=2.406, a=0.254):
    return CHO_KENSEY_MU_INF + (CHO_KENSEY_MU0 - CHO_KENSEY_MU_INF) / (1.0 + (lam * g) ** m) ** a


def carreau(g, lam=3.313, n=0.3568):
    return CHO_KENSEY_MU_INF + (CHO_KENSEY_MU0 - CHO_KENSEY_MU_INF) * (1.0 + (lam * g) ** 2) ** ((n - 1.0) / 2.0)


def carreau_yasuda(g, lam=1.902, n=0.22, a=1.25):
    return CHO_KENSEY_MU_INF + (CHO_KENSEY_MU0 - CHO_KENSEY_MU_INF) * (1.0 + (lam * g) ** a) ** ((n - 1.0) / a)


def casson(g, k0=0.05 * 0.1, k1=0.04 * 0.1):
    """Nakamura and Sawada. k0: yield stress, Pa (0.05 dyne/cm^2); k1: Casson viscosity, Pa s (0.04 poise)."""
    return 1e3 * (np.sqrt(k0) + np.sqrt(k1 * g)) ** 2 / g


def power_law(g, m=0.42, n=0.61):
    """Liepsch and Moravec. m in poise s^(n-1)."""
    return m * _POISE * g ** (n - 1.0)


def power_law_davies(g):
    """Davies et al.: power law up to 226.5 1/s, constant 0.04 poise above."""
    return np.where(g <= 226.5, 0.35 * _POISE * g ** (0.60 - 1.0), 0.04 * _POISE)


# --- High-shear viscosity (quasi-Newtonian) ------------------------------------------------------------------------

HIGH_SHEAR_CUBIC = (1.4175, 5.878, -15.98, 31.964)     # mPa s; coefficients of 1, hct, hct^2, hct^3 (Guyton, 37 C)


def high_shear_viscosity(hct, coef=HIGH_SHEAR_CUBIC):
    """High-shear (asymptotic) viscosity of blood at 37 C in mPa s, a cubic in hematocrit:

        mu_inf = 31.964 hct^3 - 15.98 hct^2 + 5.878 hct + 1.4175

    From Guyton, Textbook of Medical Physiology. A quasi-Newtonian model uses it as a constant viscosity that depends
    on hematocrit only. Use it at physiological hematocrit only: the constant term is a fitting coefficient, not the
    plasma viscosity. There is no temperature correction: the fit is for 37 C. Accepts scalars or NumPy arrays.
    """
    hct = np.asarray(hct, dtype=float)
    _check_fraction(hct)
    return _cubic(coef, hct)


# --- Density -------------------------------------------------------------------------------------------------------

def blood_density(hct, rho_plasma=RHO_PLASMA_KG_M3, rho_cells=RHO_CELLS_KG_M3):
    """Density of blood in kg/m^3, the volume-weighted mean of plasma and red cells:

        rho = rho_plasma + hct * (rho_cells - rho_plasma)      (1025 + 75 hct with the default densities)

    hct is a fraction. Returns a float for a scalar hct.
    """
    _check_fraction(np.asarray(hct, dtype=float))
    return rho_plasma + hct * (rho_cells - rho_plasma)


# --- OpenFOAM and geometry helpers ---------------------------------------------------------------------------------

def couette_wall_shear_rate(omega, Ri, Ro):
    """Shear rate at the inner (rotating) wall of a Couette gap, 1/s.
    Newtonian: 2*omega*Ro^2 / (Ro^2 - Ri^2)."""
    return 2.0 * omega * Ro**2 / (Ro**2 - Ri**2)


def strain_rate_function_table(mu, rho, gamma_min=1e-3, gamma_max=1e5, per_decade=20):
    """Kinematic viscosity table for OpenFOAM's strainRateFunction model, from any viscosity function.

    mu         : function of shear rate (1/s, a NumPy array) that returns the dynamic viscosity in mPa s,
                 e.g. lambda g: mkm5(0.45, g, T=37)
    rho        : density, kg/m^3
    gamma_min, gamma_max : shear-rate range of the table, 1/s
    per_decade : points per decade of shear rate
    Returns a one-line OpenFOAM list "((g1 nu1) (g2 nu2) ...)" of shear rate (1/s) and kinematic viscosity
    (m^2/s), log-spaced. OpenFOAM interpolates linearly between points and clamps outside the range: below
    gamma_min the viscosity stays at its value at gamma_min, and above gamma_max at its value at gamma_max.
    Raises ValueError if mu returns NaN anywhere in the range.
    """
    decades = np.log10(gamma_max) - np.log10(gamma_min)
    gamma = np.logspace(np.log10(gamma_min), np.log10(gamma_max), int(round(decades * per_decade)) + 1)
    nu = mu(gamma) * 1e-3 / rho
    if np.any(np.isnan(nu)):
        raise ValueError(f"the viscosity is undefined (NaN) at shear rate {gamma[np.isnan(nu)][0]:.6g} 1/s")
    return "(" + " ".join(f"({g:.6g} {n:.6g})" for g, n in zip(gamma, nu)) + ")"


def openfoam_nu_table(hct, rho, gamma_min=1e-3, gamma_max=1e5, per_decade=20, **quemada_kw):
    """strain_rate_function_table for the Quemada viscosity at hematocrit hct; quemada_kw are passed to quemada.

    Clamping outside the range is harmless here because the Quemada viscosity is finite as the shear rate tends
    to 0.
    """
    return strain_rate_function_table(lambda g: quemada(hct, g, **quemada_kw), rho, gamma_min, gamma_max, per_decade)


VISCOSITY_MODELS = ("newtonian", "quemada_newtonian", "quemada")


def case_viscosity(model, omega, Ri, Ro, rho, mu_mPa_s=None, hct=None, quemada_set="das", temperature_C=25.0,
                   density_tolerance=0.1):
    """Viscosity settings of a case whose inner wall rotates, for a case template's derivedParameters.py.

    model         : "newtonian": constant viscosity mu_mPa_s.
                    "quemada_newtonian": constant viscosity, the Quemada viscosity (quemada_set) at hct and the
                    shear rate gamma_ref.
                    "quemada": shear-thinning Quemada viscosity at hct, as a strainRateFunction table.
    omega         : speed of the inner wall, rad/s
    Ri, Ro        : inner and outer radius, m
    rho           : density, kg/m^3
    temperature_C : the plasma viscosity MU_PLASMA_MPA_S (at 25 C) is scaled by temp_correction; 25 = no correction
    density_tolerance : the Quemada models raise ValueError if rho differs from blood_density(hct) by more than
                    this (kg/m^3), so that the density follows the hematocrit. None: no check
    Returns (gamma_ref, nu, nu_table):
      gamma_ref : couette_wall_shear_rate(omega, Ri, Ro), 1/s
      nu        : kinematic viscosity, m^2/s. For "quemada" it is the value at gamma_ref, as a reference value
                  (e.g. for a Taylor number)
      nu_table  : the strainRateFunction table (openfoam_nu_table) for "quemada", otherwise ""
    """
    gamma_ref = couette_wall_shear_rate(omega, Ri, Ro)
    if model == "newtonian":
        return gamma_ref, kinematic_viscosity(mu_mPa_s, rho), ""
    if model not in VISCOSITY_MODELS:
        raise ValueError(f"unknown viscosity_model {model!r}; use {', '.join(VISCOSITY_MODELS)}")
    if density_tolerance is not None and abs(rho - blood_density(hct)) > density_tolerance:
        raise ValueError(f"density {rho:g} kg/m^3 is not blood_density(hct={hct:g}) = {blood_density(hct):g} kg/m^3; "
                         "set the density to that value")
    mu_plasma = MU_PLASMA_MPA_S * temp_correction(temperature_C)
    nu = kinematic_viscosity(float(quemada(hct, gamma_ref, quemada_set, mu_plasma=mu_plasma)), rho)
    table = openfoam_nu_table(hct, rho, variant=quemada_set, mu_plasma=mu_plasma) if model == "quemada" else ""
    return gamma_ref, nu, table
