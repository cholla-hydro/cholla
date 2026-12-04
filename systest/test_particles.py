import os
import pathlib

from utils import (
    AnswerTestConf,
    SimTester,
    ClassicAbsErrReqs,
    perform_answer_test,
    SnapSpec,
)

import pytest

# TODO: come up with a better solution (for this stuff)
_TMP = pathlib.Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_ROOT = _TMP / "src" / "system_tests" / "input_files"


# THIS TEST WAS DISABLED IN THE ORIGINAL C++ TESTING FRAMEWORK
@pytest.mark.skip("this test is disabled")
@pytest.mark.bpreset_particles
def test_spherical_collapse(simtester: SimTester, answertestconf: AnswerTestConf):
    legacy_name = "tPARTICLESSYSTEMSphericalCollapse_CorrectInputExpectCorrectOutput"
    rslt = simtester.exec_single_sim(nproc=1, param_file=_ROOT / f"{legacy_name}.txt")
    perform_answer_test(
        SnapSpec.Field_Particle(rslt.path, 1),
        err_spec=ClassicAbsErrReqs(),
        answertestconf=answertestconf,
        legacy_cpp_name=legacy_name,
    )
