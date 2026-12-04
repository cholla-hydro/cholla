import os
import pathlib

import pytest

from utils import (
    AnswerTestConf,
    ClassicAbsErrReqs,
    ErrVecReqs,
    perform_answer_test,
    SimTester,
    SnapSpec,
)


# TODO: come up with a better solution (for this stuff)
_TMP = pathlib.Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_ROOT = _TMP / "src" / "system_tests" / "input_files"
_TEMPLATE = "tMHDSYSTEMParameterizedMpi_{id}CorrectInputExpectCorrectOutput{ext}"


def _param_and_legacyname(id: str) -> tuple[pathlib.Path, str]:
    """Construct path to param file and ref-answer from legacy identifier"""
    param_file = _ROOT / _TEMPLATE.format(id=id, ext=".txt")
    legacy_cpp_name = _TEMPLATE.format(id=id, ext="")
    return param_file, legacy_cpp_name


_NPROC_ANSWER = [1, 2, 4]


@pytest.mark.parametrize("nproc", _NPROC_ANSWER)
@pytest.mark.bpreset_mhd
def test_constant_with_0_mag_field(
    nproc: int, simtester: SimTester, answertestconf: AnswerTestConf
):
    # Test constant state with all magnetic fields set to zero
    param_file, legacy_cpp_name = _param_and_legacyname("ConstantWithZeroMagneticField")

    rslt = simtester.exec_single_sim(nproc=nproc, param_file=param_file)
    perform_answer_test(
        SnapSpec.Field(rslt.path, 1),
        expected_step_count=None,
        err_spec=ClassicAbsErrReqs(),
        answertestconf=answertestconf,
        legacy_cpp_name=legacy_cpp_name,
    )


@pytest.mark.parametrize("nproc", _NPROC_ANSWER)
@pytest.mark.bpreset_mhd
def test_constant_with_mag_field(
    nproc: int, simtester: SimTester, answertestconf: AnswerTestConf
):
    # Test constant state with all magnetic fields set to 1
    param_file, legacy_cpp_name = _param_and_legacyname("ConstantWithMagneticField")

    rslt = simtester.exec_single_sim(nproc=nproc, param_file=param_file)
    perform_answer_test(
        SnapSpec.Field(rslt.path, 1),
        expected_step_count=None,
        err_spec=ClassicAbsErrReqs(),
        answertestconf=answertestconf,
        legacy_cpp_name=legacy_cpp_name,
    )


@pytest.mark.parametrize("nproc", _NPROC_ANSWER)
@pytest.mark.bpreset_mhd
def test_einfeldt_strong_rarefactio(
    nproc: int, simtester: SimTester, answertestconf: AnswerTestConf
):
    # Test the MHD Einfeldt Strong Rarefaction (Einfeldt et al. 1991)
    param_file, legacy_cpp_name = _param_and_legacyname("EinfeldtStrongRarefaction")

    rslt = simtester.exec_single_sim(nproc=nproc, param_file=param_file)
    perform_answer_test(
        SnapSpec.Field(rslt.path, 1),
        expected_step_count=None,
        err_spec=ClassicAbsErrReqs(),
        answertestconf=answertestconf,
        legacy_cpp_name=legacy_cpp_name,
    )


@pytest.mark.parametrize("nproc", _NPROC_ANSWER)
@pytest.mark.bpreset_mhd
def test_brio_and_wu_shocktube(
    nproc: int, simtester: SimTester, answertestconf: AnswerTestConf
):
    # Test the Brio & Wu Shock Tube (Brio & Wu 1988)
    param_file, legacy_cpp_name = _param_and_legacyname(id="BrioAndWuShockTube")
    rslt = simtester.exec_single_sim(nproc=nproc, param_file=param_file)
    perform_answer_test(
        SnapSpec.Field(rslt.path, 1),
        expected_step_count=None,
        err_spec=ClassicAbsErrReqs(),
        answertestconf=answertestconf,
        legacy_cpp_name=legacy_cpp_name,
    )


@pytest.mark.parametrize("nproc", _NPROC_ANSWER)
@pytest.mark.bpreset_mhd
def test_dai_and_woodward_shocktube(
    nproc: int, simtester: SimTester, answertestconf: AnswerTestConf
):
    # Test the Dai & Woodward Shock Tube (Dai & Woodward 1998)
    param_file, legacy_cpp_name = _param_and_legacyname("DaiAndWoodwardShockTube")
    rslt = simtester.exec_single_sim(nproc=nproc, param_file=param_file)
    perform_answer_test(
        SnapSpec.Field(rslt.path, 1),
        expected_step_count=None,
        err_spec=ClassicAbsErrReqs(),
        answertestconf=answertestconf,
        legacy_cpp_name=legacy_cpp_name,
    )


@pytest.mark.parametrize("nproc", _NPROC_ANSWER)
@pytest.mark.bpreset_mhd
def test_ryu_and_jones_1a_shocktube(
    nproc: int, simtester: SimTester, answertestconf: AnswerTestConf
):
    # Test the Ryu & Jones 1a Shock Tube (Ryu & Jones 1995)
    param_file, legacy_cpp_name = _param_and_legacyname("RyuAndJones1aShockTube")
    rslt = simtester.exec_single_sim(nproc=nproc, param_file=param_file)
    perform_answer_test(
        SnapSpec.Field(rslt.path, 1),
        expected_step_count=None,
        err_spec=ClassicAbsErrReqs(),
        answertestconf=answertestconf,
        legacy_cpp_name=legacy_cpp_name,
    )


@pytest.mark.parametrize("nproc", _NPROC_ANSWER)
@pytest.mark.bpreset_mhd
def test_ryu_and_jones_4d_shocktube(
    nproc: int, simtester: SimTester, answertestconf: AnswerTestConf
):
    # Test the Ryu & Jones 4d Shock Tube (Ryu & Jones 1995)
    param_file, legacy_cpp_name = _param_and_legacyname("RyuAndJones4dShockTube")

    # This test is particularly sensitive to minor changes in the initial conditions,
    # the kind of changes that are expected from compiler to compiler. As such the
    # limits have been loosened slightly.

    rslt = simtester.exec_single_sim(nproc=nproc, param_file=param_file)
    perform_answer_test(
        SnapSpec.Field(rslt.path, 1),
        expected_step_count=None,
        err_spec=ClassicAbsErrReqs(atol=7.3e-12),
        answertestconf=answertestconf,
        legacy_cpp_name=legacy_cpp_name,
    )


@pytest.mark.parametrize("nproc", _NPROC_ANSWER)
@pytest.mark.bpreset_mhd
def test_advecting_field_loop(
    nproc: int, simtester: SimTester, answertestconf: AnswerTestConf
):
    # Test the Advecting Field Loop
    param_file, legacy_cpp_name = _param_and_legacyname("AdvectingFieldLoop")

    # Only do the comparisons of error-vectors (the cell-to-cell absolute difference
    # comparisons is brittle for this test across systems)

    rslt = simtester.exec_single_sim(nproc=nproc, param_file=param_file)
    perform_answer_test(
        SnapSpec.Field(rslt.path, 1),
        expected_step_count=None,
        err_spec=ErrVecReqs(3.9e-8, 2.25e-6),
        answertestconf=answertestconf,
        legacy_cpp_name=legacy_cpp_name,
    )


@pytest.mark.parametrize("nproc", _NPROC_ANSWER)
@pytest.mark.bpreset_mhd
def test_mhd_blast_wave(
    nproc: int, simtester: SimTester, answertestconf: AnswerTestConf
):
    # Test the MHD Blast Wave
    param_file, legacy_cpp_name = _param_and_legacyname("MhdBlastWave")

    # Only do the comparisons of error-vectors (the cell-to-cell absolute difference
    # comparisons is brittle for this test across systems)
    rslt = simtester.exec_single_sim(nproc=nproc, param_file=param_file)
    perform_answer_test(
        SnapSpec.Field(rslt.path, 1),
        expected_step_count=None,
        err_spec=ErrVecReqs(2.2e-4, 0.35),
        answertestconf=answertestconf,
        legacy_cpp_name=legacy_cpp_name,
    )


@pytest.mark.parametrize("nproc", _NPROC_ANSWER)
@pytest.mark.bpreset_mhd
def test_orszag_tang_vortex(
    nproc: int, simtester: SimTester, answertestconf: AnswerTestConf
):
    # Test the Orszag-Tang Vortex
    param_file, legacy_cpp_name = _param_and_legacyname("OrszagTangVortex")

    # Only do the comparisons of error-vectors (the cell-to-cell absolute difference
    # comparisons is brittle for this test across systems & for small changes)
    rslt = simtester.exec_single_sim(nproc=nproc, param_file=param_file)
    perform_answer_test(
        SnapSpec.Field(rslt.path, 1),
        expected_step_count=None,
        err_spec=ErrVecReqs(2.0e-4, 2.0e-3),
        answertestconf=answertestconf,
        legacy_cpp_name=legacy_cpp_name,
    )
