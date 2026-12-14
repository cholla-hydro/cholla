import math
import pytest

from utils import (
    SimTester,
    converge_error_test,
    ErrVecReqs,
)


def _cpaw_launch_args(polarization: float, vx: float) -> dict[str, float | str]:
    # Constant for all tests
    N = 32
    length = 1.5
    gamma = 5.0 / 3.0
    tOut = 1.0
    pitch = math.asin(2.0 / 3.0)
    yaw = math.asin(2.0 / math.sqrt(5.0))

    # Domain settings
    x_len, y_len, z_len = (2.0 * length, length, length)
    nx, ny, nz = (2 * N, N, N)

    return {
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "tout": tOut,
        "outstep": tOut,
        "init": "Circularly_Polarized_Alfven_Wave",
        "xmin": 0.0,
        "ymin": 0.0,
        "zmin": 0.0,
        "xlen": x_len,
        "ylen": y_len,
        "zlen": z_len,
        "xl_bcnd": 1,
        "xu_bcnd": 1,
        "yl_bcnd": 1,
        "yu_bcnd": 1,
        "zl_bcnd": 1,
        "zu_bcnd": 1,
        "polarization": polarization,
        "vx": vx,
        "gamma": gamma,
        "pitch": pitch,
        "yaw": yaw,
    }


@pytest.mark.parametrize("polarization", [1.0, -1.0])
@pytest.mark.bpreset_mhd
def test_moving_cpaw(polarization: float, simtester: SimTester):
    # Get expected rslts. L1ErrorVec mag supposedly based on results published within
    # Gardiner & Stone 2008
    match simtester.binary_props["reconstruct_kind"]:
        case "PCM":
            expected_step_count = 82
            err_req = ErrVecReqs(6.5e-2, 4.6e-2)
        case "PLMC":
            expected_step_count = 84
            err_req = ErrVecReqs(5.0e-3, 5.0e-3)
        case "PPMC":
            expected_step_count = 84
            err_req = ErrVecReqs(4.0e-3, 3.0e-3)
        case "PLMP":
            expected_step_count = None
            err_req = ErrVecReqs(5.0e-3, 5.0e-3)
        case "PPMC":
            expected_step_count = None
            err_req = ErrVecReqs(4.0e-3, 3.0e-3)
        case _:
            raise RuntimeError("unexpected reconstruction method")

    rslt = simtester.exec_single_sim(
        nproc=1,
        param_file=None,
        override_params=_cpaw_launch_args(polarization=polarization, vx=0.0),
    )

    converge_error_test(
        rslt.path / "1.h5.0",
        rslt.path / "0.h5.0",
        err_msg="",
        max_L1_errvec_mag=err_req.max_L1_errvec_mag,
        max_Linf_errvec_comp=err_req.max_Linf_errvec_comp,
        expected_step_count=expected_step_count,
        is_initial_final=True,
    )


@pytest.mark.parametrize("polarization", [1.0, -1.0])
@pytest.mark.bpreset_mhd
def test_standing_cpaw(polarization: float, simtester: SimTester):
    # Get expected rslts. L1ErrorVec mag supposedly based on results published within
    # Gardiner & Stone 2008
    match simtester.binary_props["reconstruct_kind"]:
        case "PCM":
            expected_step_count = 130
            err_req = ErrVecReqs(1.8e-2, 1.7e-2)
        case "PLMC":
            expected_step_count = 130
            err_req = ErrVecReqs(2.0e-3, 2.0e-3)
        case "PPMC":
            expected_step_count = 130
            err_req = ErrVecReqs(1.3e-3, 1.3e-3)
        case "PLMP":
            expected_step_count = None
            err_req = ErrVecReqs(2.0e-3, 2.0e-3)
        case "PPMC":
            expected_step_count = None
            err_req = ErrVecReqs(1.3e-3, 1.3e-3)
        case _:
            raise RuntimeError("unexpected reconstruction method")

    rslt = simtester.exec_single_sim(
        nproc=1,
        param_file=None,
        override_params=_cpaw_launch_args(
            polarization=polarization, vx=-1 * polarization
        ),
    )

    converge_error_test(
        rslt.path / "1.h5.0",
        rslt.path / "0.h5.0",
        err_msg="",
        max_L1_errvec_mag=err_req.max_L1_errvec_mag,
        max_Linf_errvec_comp=err_req.max_Linf_errvec_comp,
        expected_step_count=expected_step_count,
        is_initial_final=True,
    )
