import math

import pytest

from foamscope import units, visc_models as vm


def test_blood_density():
    assert vm.blood_density(0.0) == 1025.0
    assert vm.blood_density(0.45) == pytest.approx(1058.75)
    assert vm.blood_density(0.40, rho_plasma=1020.0, rho_cells=1100.0) == pytest.approx(1052.0)
    with pytest.raises(ValueError, match="fraction"):
        vm.blood_density(45)


def _block(model, omega, Ri, Ro, rho, mu_mPa_s, hct, quemada_set, temperature_C):
    """The viscosity block of the derivedParameters.py files that case_viscosity replaces."""
    gamma_ref = vm.couette_wall_shear_rate(omega, Ri, Ro)
    nu_table = ""
    if model == "newtonian":
        nu = units.kinematic_viscosity(mu_mPa_s, rho)
    else:
        mu_plasma = vm.MU_PLASMA_MPA_S * vm.temp_correction(temperature_C)
        nu = units.kinematic_viscosity(float(vm.quemada(hct, gamma_ref, quemada_set, mu_plasma=mu_plasma)), rho)
        if model == "quemada":
            nu_table = vm.openfoam_nu_table(hct, rho, variant=quemada_set, mu_plasma=mu_plasma)
    return gamma_ref, nu, nu_table


@pytest.mark.parametrize("model", vm.VISCOSITY_MODELS)
def test_case_viscosity_matches_the_old_block(model):
    args = (model, units.rpm_to_rad_s(892), 5.725e-3, 6.35e-3, 1055.0, 3.5, 0.40, "schenkel2020", 37.0)
    assert vm.case_viscosity(*args) == _block(*args)


def test_case_viscosity_values():
    omega, Ri, Ro = units.rpm_to_rad_s(100), 5.725e-3, 6.35e-3
    gamma_ref, nu, table = vm.case_viscosity("newtonian", omega, Ri, Ro, 1050.0, mu_mPa_s=3.5)
    assert gamma_ref == pytest.approx(2 * omega * Ro**2 / (Ro**2 - Ri**2))
    assert nu == pytest.approx(3.5e-3 / 1050.0)
    assert table == ""
    _, nu_q, table_q = vm.case_viscosity("quemada", omega, Ri, Ro, 1058.75, hct=0.45)
    assert table_q.startswith("((0.001 ")
    assert math.isfinite(nu_q) and nu_q > 0.0


def test_case_viscosity_checks_the_density():
    omega, Ri, Ro = units.rpm_to_rad_s(600), 5.725e-3, 6.35e-3
    with pytest.raises(ValueError, match=r"density 1050 kg/m\^3 is not blood_density\(hct=0.45\) = 1058.75"):
        vm.case_viscosity("quemada", omega, Ri, Ro, 1050.0, hct=0.45)
    vm.case_viscosity("quemada", omega, Ri, Ro, 1050.0, hct=0.45, density_tolerance=None)
    vm.case_viscosity("newtonian", omega, Ri, Ro, 1050.0, mu_mPa_s=3.5, hct=0.45)     # no check


def test_case_viscosity_unknown_model():
    with pytest.raises(ValueError, match="unknown viscosity_model 'carreau'"):
        vm.case_viscosity("carreau", 1.0, 1.0, 2.0, 1000.0)
