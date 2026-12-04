import os
import pathlib

from utils import AnswerTestConf, ErrVecReqs, SimTester, perform_answer_test, SnapSpec

import pytest

# TODO: come up with a better solution (for this stuff)
_TMP = pathlib.Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_ROOT = _TMP / "src" / "system_tests" / "input_files"


@pytest.mark.bpreset_cosmology
def test_cosmo_50_Mpc(simtester: SimTester, answertestconf: AnswerTestConf):
    legacy_cpp_name = "tCOSMOLOGYSYSTEM50Mpc_CorrectInputExpectCorrectOutput"
    param_file = _ROOT / f"{legacy_cpp_name}.txt"
    rslt = simtester.exec_single_sim(
        nproc=1, param_file=param_file, override_params={"w0": 0.0}
    )

    # unlike the old C++ test, we don't compare the deposited particle density field
    perform_answer_test(
        SnapSpec.Field_Particle_Grav(rslt.path, 1),
        expected_step_count=True,
        err_spec=ErrVecReqs(1.0e-07, 0.0006),
        answertestconf=answertestconf,
        legacy_cpp_name=legacy_cpp_name,
    )
