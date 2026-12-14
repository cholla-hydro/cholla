import math
import dataclasses
from enum import auto, Enum

import numpy as np
import pytest

from utils import SimTester, converge_error_test, ErrVecReqs, systest_inputfile_dir


_ROOT = systest_inputfile_dir() / "legacy_cpp_inputs"


class LinWaveKind(Enum):
    FastMagnetosonic = auto()
    SlowMagnetosonic = auto()
    Alfven = auto()
    MHDContact = auto()

    def __str__(self) -> str:
        return self.name


@dataclasses.dataclass
class _LinWaveEigenVec:
    rho: float
    momentum_xyz: tuple[float, float, float]
    magnetic_xyz: tuple[float, float, float]
    E: float  # <- total energy
    wave_speed: float
    default_bulk_velocity_x: float

    @classmethod
    def from_kind(cls, kind: LinWaveKind, leftward: bool | None = None):
        # todo: consider making the wave propogate rightward by default
        leftward = True if leftward is None else leftward

        match kind:
            case LinWaveKind.FastMagnetosonic:
                prefix = 1.0 / (2 * math.sqrt(5))
                if leftward:
                    momentum_xyz = (prefix * -4.0, prefix * 2.0, 0.0)
                else:
                    momentum_xyz = (prefix * 4.0, prefix * -2, 0.0)
                return _LinWaveEigenVec(
                    rho=prefix * 2,
                    momentum_xyz=momentum_xyz,
                    magnetic_xyz=(0.0, prefix * 4, 0.0),
                    E=prefix * 9.0,
                    wave_speed=2.0,
                    default_bulk_velocity_x=0.0,
                )
            case LinWaveKind.SlowMagnetosonic:
                prefix = 1.0 / (2 * math.sqrt(5))
                if leftward:
                    momentum_xyz = (prefix * -2, prefix * -4, 0.0)
                else:
                    momentum_xyz = (prefix * 2, prefix * 4, 0.0)
                return _LinWaveEigenVec(
                    rho=prefix * 4,
                    momentum_xyz=momentum_xyz,
                    magnetic_xyz=(0.0, prefix * -2.0, 0.0),
                    E=prefix * 3.0,
                    wave_speed=0.5,
                    default_bulk_velocity_x=0.0,
                )
            case LinWaveKind.Alfven:
                if leftward:
                    momentum_xyz = (0.0, 0.0, 1.0)
                else:
                    momentum_xyz = (0.0, 0.0, -1.0)
                return _LinWaveEigenVec(
                    rho=0.0,
                    momentum_xyz=momentum_xyz,
                    magnetic_xyz=(0.0, 0.0, 1.0),
                    E=0.0,
                    wave_speed=1.0,
                    default_bulk_velocity_x=0.0,
                )
            case LinWaveKind.MHDContact:
                wave_speed = 1.0
                if leftward:
                    default_bulk_velocity_x = -1 * wave_speed
                else:
                    default_bulk_velocity_x = wave_speed
                return _LinWaveEigenVec(
                    rho=1.0,
                    momentum_xyz=(1.0, 0.0, 0.0),
                    magnetic_xyz=(0.0, 0.0, 0.0),
                    E=0.5,
                    wave_speed=wave_speed,
                    default_bulk_velocity_x=default_bulk_velocity_x,
                )
            case _:
                raise ValueError("unexpected waveKind")


class WaveAxis(Enum):
    X = auto()
    Y = auto()
    Z = auto()

    def __str__(self) -> str:
        return f"{self.name}axis"


def pick_from_xyz(seq_xyz, axis):
    match axis:
        case WaveAxis.X:
            return seq_xyz[0]
        case WaveAxis.Y:
            return seq_xyz[1]
        case WaveAxis.Z:
            return seq_xyz[2]
        case _:
            raise ValueError("Invalid value of wave_axis")


class Direction(Enum):
    LEFT = auto()
    RIGHT = auto()

    def __str__(self) -> str:
        return self.name


def _inclined_lin_wave_launch_args(
    wave_kind: LinWaveKind,
    wave_axis: WaveAxis,
    N: int = 32,
    domain: float = 0.5,
    leftward: bool | None = None,
) -> dict[str, float | str]:
    """
    Supports linear waves initial conditions as a parameterized test
    with varying angles. Details in Gardiner & Stone 2008
    """
    eigenvec = _LinWaveEigenVec.from_kind(wave_kind, leftward=leftward)

    gamma = 5.0 / 3.0
    tOut = 2 * domain / eigenvec.wave_speed

    # Define vector values
    x_len = domain
    y_len = domain
    z_len = domain
    nx = N
    ny = N
    nz = N
    vx_rot, vy_rot, vz_rot = eigenvec.default_bulk_velocity_x, 0, 0
    Bx_rot, By_rot, Bz_rot = 1, 1.5, 0

    rEigenVec_Bx_rot = eigenvec.magnetic_xyz[0]
    rEigenVec_By_rot = eigenvec.magnetic_xyz[1]
    rEigenVec_Bz_rot = eigenvec.magnetic_xyz[2]

    rEigenVec_MomentumX_rot = eigenvec.momentum_xyz[0]
    rEigenVec_MomentumY_rot = eigenvec.momentum_xyz[1]
    rEigenVec_MomentumZ_rot = eigenvec.momentum_xyz[2]

    match wave_axis:
        case WaveAxis.X:
            x_len *= 2
            nx *= 2
            pitch, yaw = 0.0, 0.0
        case WaveAxis.Y:  # swap X and Y
            y_len *= 2
            ny *= 2
            pitch, yaw = 0.0, 0.5 * math.pi
        case WaveAxis.Z:  # swap X and Z
            z_len *= 2
            nz *= 2
            pitch, yaw = 0.5 * math.pi, 0.0
        case _:
            raise ValueError("Invalid value of wave_axis")

    return {
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "tout": tOut,
        "outstep": tOut,
        "init": "Linear_Wave",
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
        "rho": 1.0,
        "vx": vx_rot,
        "vy": vy_rot,
        "vz": vz_rot,
        "P": 1 / gamma,
        "Bx": Bx_rot,
        "By": By_rot,
        "Bz": Bz_rot,
        "A": 1e-6,
        "gamma": gamma,
        "rEigenVec_rho": eigenvec.rho,
        "rEigenVec_MomentumX": rEigenVec_MomentumX_rot,
        "rEigenVec_MomentumY": rEigenVec_MomentumY_rot,
        "rEigenVec_MomentumZ": rEigenVec_MomentumZ_rot,
        "rEigenVec_E": eigenvec.E,
        "rEigenVec_Bx": rEigenVec_Bx_rot,
        "rEigenVec_By": rEigenVec_By_rot,
        "rEigenVec_Bz": rEigenVec_Bz_rot,
        "pitch": pitch,
        "yaw": yaw,
    }


# UGH! The way that we handle our convergence tests is ugly!


@pytest.mark.parametrize("direction", [Direction.LEFT, Direction.RIGHT])
@pytest.mark.parametrize("wave_axis", [WaveAxis.X, WaveAxis.Y, WaveAxis.Z])
@pytest.mark.bpreset_mhd
def test_inclined_fast_magnetosonic(
    direction: Direction, wave_axis: WaveAxis, simtester: SimTester
):
    expected_step_count = {"N32": [214, 204, 220], "N16": [107, 102, 110]}
    # Get expected rslts. Vals supposedly based on results in Gardiner & Stone 2008
    match (simtester.binary_props["reconstruct_kind"], direction):
        case ("PCM", _):
            err_req = {"N32": ErrVecReqs(4.2e-7, 5.4e-7), "N16": None}
        case ("PLMC", _):
            _N16_req = None
            if direction is Direction.RIGHT:
                _N16_req = ErrVecReqs(7.0e-8, 1.5e-7)
            err_req = {"N32": ErrVecReqs(6.5e-8, 6.5e-8), "N16": _N16_req}
        case ("PPMC", Direction.LEFT):
            err_req = {"N32": ErrVecReqs(6.1e-8, 5.5e-8), "N16": None}
        case ("PPMC", Direction.RIGHT):
            err_req = {"N32": ErrVecReqs(6.11e-8, 5.5e-8), "N16": None}
        case _:
            raise RuntimeError("unexpected reconstruction method")

    keys = ("N32",) if (err_req.get("N16") is None) else ("N32", "N16")
    # configure the simulations
    for key in keys:
        launch_args = _inclined_lin_wave_launch_args(
            wave_kind=LinWaveKind.FastMagnetosonic,
            wave_axis=wave_axis,
            leftward=direction is Direction.LEFT,
            N=int(key[1:]),
        )
        simtester.configure_sim(
            name=key, nproc=1, param_file=None, override_params=launch_args
        )

    # run the simulations
    rslts = simtester.exec()

    # perform checks
    err_vecs = {}
    for key in keys:
        rslt = rslts[key]
        err_vecs[key] = converge_error_test(
            rslt.path / "1.h5.0",
            rslt.path / "0.h5.0",
            err_msg="error while comparing the {key} run",
            max_L1_errvec_mag=err_req[key].max_L1_errvec_mag,
            max_Linf_errvec_comp=err_req[key].max_Linf_errvec_comp,
            expected_step_count=pick_from_xyz(expected_step_count[key], wave_axis),
            is_initial_final=True,
        )

    if "N16" in keys:
        lo_res_err = err_vecs["N16"].L1_errvec_mag()
        hi_res_err = err_vecs["N32"].L1_errvec_mag()
        ratio = lo_res_err / hi_res_err
        np.testing.assert_allclose(ratio, 4.0, rtol=0.0, atol=0.2)


@pytest.mark.parametrize("direction", [Direction.LEFT, Direction.RIGHT])
@pytest.mark.parametrize("wave_axis", [WaveAxis.X, WaveAxis.Y, WaveAxis.Z])
@pytest.mark.bpreset_mhd
def test_inclined_slow_magnetosonic(
    direction: Direction, wave_axis: WaveAxis, simtester: SimTester
):
    expected_step_count = {"N32": [854, 813, 880], "N16": [427, 407, 440]}
    # Get expected rslts. Vals supposedly based on results in Gardiner & Stone 2008
    match (simtester.binary_props["reconstruct_kind"], direction):
        case ("PCM", Direction.LEFT):
            err_req = {"N32": ErrVecReqs(4.0e-7, 4.0e-7), "N16": None}
        case ("PCM", Direction.RIGHT):
            err_req = {"N32": ErrVecReqs(4.2e-7, 5.4e-7), "N16": None}
        case ("PLMC", Direction.LEFT):
            err_req = {"N32": ErrVecReqs(2.0e-8, 2.75e-8), "N16": None}
        case ("PLMC", Direction.RIGHT):
            err_req = {
                "N32": ErrVecReqs(6.5e-8, 6.5e-8),
                "N16": ErrVecReqs(5.4e-8, 8.0e-8),
            }
        case ("PPMC", Direction.LEFT):
            err_req = {"N32": ErrVecReqs(1.45e-9, 1.3e-9), "N16": None}
        case ("PPMC", Direction.RIGHT):
            err_req = ErrVecReqs(6.1e-8, 5.5e-8)
        case _:
            raise RuntimeError("unexpected reconstruction method")

    keys = ("N32",) if (err_req.get("N16") is None) else ("N32", "N16")
    # configure the simulations
    for key in keys:
        launch_args = _inclined_lin_wave_launch_args(
            wave_kind=LinWaveKind.SlowMagnetosonic,
            wave_axis=wave_axis,
            leftward=direction is Direction.LEFT,
            N=int(key[1:]),
        )
        simtester.configure_sim(
            name=key, nproc=1, param_file=None, override_params=launch_args
        )

    # run the simulations
    rslts = simtester.exec()

    # perform checks
    err_vecs = {}
    for key in keys:
        rslt = rslts[key]
        err_vecs[key] = converge_error_test(
            rslt.path / "1.h5.0",
            rslt.path / "0.h5.0",
            err_msg="error while comparing the {key} run",
            max_L1_errvec_mag=err_req[key].max_L1_errvec_mag,
            max_Linf_errvec_comp=err_req[key].max_Linf_errvec_comp,
            expected_step_count=pick_from_xyz(expected_step_count[key], wave_axis),
            is_initial_final=True,
        )

    if "N16" in keys:
        lo_res_err = err_vecs["N16"].L1_errvec_mag()
        hi_res_err = err_vecs["N32"].L1_errvec_mag()
        ratio = lo_res_err / hi_res_err
        np.testing.assert_allclose(ratio, 4.0, rtol=0.0, atol=0.2)


@pytest.mark.parametrize("direction", [Direction.LEFT, Direction.RIGHT])
@pytest.mark.parametrize("wave_axis", [WaveAxis.X, WaveAxis.Y, WaveAxis.Z])
@pytest.mark.bpreset_mhd
def test_inclined_alfven(
    direction: Direction, wave_axis: WaveAxis, simtester: SimTester
):
    expected_step_count = {"N32": [427, 407, 440], "N16": [214, 204, 220]}
    # Get expected rslts. Vals supposedly based on results in Gardiner & Stone 2008
    match (simtester.binary_props["reconstruct_kind"], direction):
        case ("PCM", _):
            err_req = {"N32": ErrVecReqs(4.0e-7, 4.0e-7), "N16": None}
        case ("PLMC", _):
            _N16_req = None
            if direction is Direction.RIGHT:
                _N16_req = ErrVecReqs(4.5e-8, 8.0e-8)
            err_req = {"N32": ErrVecReqs(3.0e-8, 3.0e-8), "N16": _N16_req}
        case ("PPMC", _):
            err_req = {"N32": ErrVecReqs(1.95e-9, 2.16e-9), "N16": None}
        case _:
            raise RuntimeError("unexpected reconstruction method")

    keys = ("N32",) if (err_req.get("N16") is None) else ("N32", "N16")
    # configure the simulations
    for key in keys:
        launch_args = _inclined_lin_wave_launch_args(
            wave_kind=LinWaveKind.Alfven,
            wave_axis=wave_axis,
            leftward=direction is Direction.LEFT,
            N=int(key[1:]),
        )
        simtester.configure_sim(
            name=key, nproc=1, param_file=None, override_params=launch_args
        )

    # run the simulations
    rslts = simtester.exec()

    # perform checks
    err_vecs = {}
    for key in keys:
        rslt = rslts[key]
        err_vecs[key] = converge_error_test(
            rslt.path / "1.h5.0",
            rslt.path / "0.h5.0",
            err_msg="error while comparing the {key} run",
            max_L1_errvec_mag=err_req[key].max_L1_errvec_mag,
            max_Linf_errvec_comp=err_req[key].max_Linf_errvec_comp,
            expected_step_count=pick_from_xyz(expected_step_count[key], wave_axis),
            is_initial_final=True,
        )

    if "N16" in keys:
        lo_res_err = err_vecs["N16"].L1_errvec_mag()
        hi_res_err = err_vecs["N32"].L1_errvec_mag()
        ratio = lo_res_err / hi_res_err
        np.testing.assert_allclose(ratio, 4.0, rtol=0.0, atol=0.2)


@pytest.mark.parametrize("wave_axis", [WaveAxis.X, WaveAxis.Y, WaveAxis.Z])
@pytest.mark.bpreset_mhd
def test_inclined_mhd_contact_wave(wave_axis: WaveAxis, simtester: SimTester):
    direction = Direction.RIGHT
    expected_step_count = {"N32": [641, 620, 654], "N16": [321, 310, 327]}
    # Get expected rslts. Vals supposedly based on results in Gardiner & Stone 2008
    match simtester.binary_props["reconstruct_kind"]:
        case "PCM":
            err_req = {"N32": ErrVecReqs(5.4e-7, 5.4e-7), "N16": None}
        case "PLMC":
            err_req = {
                "N32": ErrVecReqs(3.0e-8, 3.0e-8),
                "N16": ErrVecReqs(5.0e-8, 8.0e-8),
            }
        case "PPMC":
            err_req = {"N32": ErrVecReqs(1.41e-09, 1.5e-09), "N16": None}
        case _:
            raise RuntimeError("unexpected reconstruction method")

    keys = ("N32",) if (err_req.get("N16") is None) else ("N32", "N16")
    # configure the simulations
    for key in keys:
        launch_args = _inclined_lin_wave_launch_args(
            wave_kind=LinWaveKind.MHDContact,
            wave_axis=wave_axis,
            leftward=direction is Direction.LEFT,
            N=int(key[1:]),
        )
        simtester.configure_sim(
            name=key, nproc=1, param_file=None, override_params=launch_args
        )

    # run the simulations
    rslts = simtester.exec()

    # perform checks
    err_vecs = {}
    for key in keys:
        rslt = rslts[key]
        err_vecs[key] = converge_error_test(
            rslt.path / "1.h5.0",
            rslt.path / "0.h5.0",
            err_msg="error while comparing the {key} run",
            max_L1_errvec_mag=err_req[key].max_L1_errvec_mag,
            max_Linf_errvec_comp=err_req[key].max_Linf_errvec_comp,
            expected_step_count=pick_from_xyz(expected_step_count[key], wave_axis),
            is_initial_final=True,
        )

    if "N16" in keys:
        lo_res_err = err_vecs["N16"].L1_errvec_mag()
        hi_res_err = err_vecs["N32"].L1_errvec_mag()
        ratio = lo_res_err / hi_res_err
        np.testing.assert_allclose(ratio, 4.0, rtol=0.0, atol=0.2)


def _lin_wave_launch_args(wave_kind: LinWaveKind) -> dict[str, float | str]:
    # Constant for all tests
    N = 32
    gamma = 5.0 / 3.0
    domain = 0.5

    eigenvec = _LinWaveEigenVec.from_kind(wave_kind)
    tOut = 2 * domain / eigenvec.wave_speed

    return {
        "nx": 2 * N,
        "ny": N,
        "nz": N,
        "tout": tOut,
        "outstep": tOut,
        "init": "Linear_Wave",
        "xmin": 0.0,
        "ymin": 0.0,
        "zmin": 0.0,
        "xlen": 2 * domain,
        "ylen": domain,
        "zlen": domain,
        "xl_bcnd": 1,
        "xu_bcnd": 1,
        "yl_bcnd": 1,
        "yu_bcnd": 1,
        "zl_bcnd": 1,
        "zu_bcnd": 1,
        "rho": 1.0,
        "vx": eigenvec.default_bulk_velocity_x,
        "vy": 0,
        "vz": 0,
        "P": 1 / gamma,
        "Bx": 1,
        "By": 1.5,
        "Bz": 0,
        "A": 1e-6,
        "gamma": gamma,
        "rEigenVec_rho": eigenvec.rho,
        "rEigenVec_MomentumX": eigenvec.momentum_xyz[0],
        "rEigenVec_MomentumY": eigenvec.momentum_xyz[1],
        "rEigenVec_MomentumZ": eigenvec.momentum_xyz[2],
        "rEigenVec_E": eigenvec.E,
        "rEigenVec_Bx": eigenvec.magnetic_xyz[0],
        "rEigenVec_By": eigenvec.magnetic_xyz[1],
        "rEigenVec_Bz": eigenvec.magnetic_xyz[2],
    }


@pytest.mark.parametrize("nproc", [1, 2, 4])
@pytest.mark.parametrize("direction", [Direction.LEFT, Direction.RIGHT])
@pytest.mark.bpreset_mhd
def test_mpi_slow_magnetosonic(nproc: int, direction: Direction, simtester: SimTester):
    # Get expected rslts. Vals supposedly based on results in Gardiner & Stone 2008
    # -> these are somewhat different from the error values quoted up above
    match (simtester.binary_props["reconstruct_kind"], direction):
        case ("PCM", _):
            err_req = ErrVecReqs(4.0e-7, 4.0e-7)
        case ("PLMC", Direction.LEFT):
            err_req = ErrVecReqs(2.0e-8, 2.8e-8)
        case ("PLMC", Direction.RIGHT):
            err_req = ErrVecReqs(2.0e-8, 2.75e-8)
        case ("PPMC", _):
            err_req = ErrVecReqs(1.4e-9, 1.3e-9)
        case _:
            raise RuntimeError("unexpected reconstruction method")

    rslt = simtester.exec_single_sim(
        nproc=nproc,
        param_file=None,
        override_params=_lin_wave_launch_args(LinWaveKind.SlowMagnetosonic),
    )

    converge_error_test(
        rslt.path / "1.h5.0",
        rslt.path / "0.h5.0",
        err_msg="",
        max_L1_errvec_mag=err_req.max_L1_errvec_mag,
        max_Linf_errvec_comp=err_req.max_Linf_errvec_comp,
        expected_step_count=854,
        is_initial_final=True,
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
