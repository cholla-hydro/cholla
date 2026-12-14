from utils import (
    AnswerTestConf,
    SimTester,
    ClassicAbsErrReqs,
    perform_answer_test,
    SnapSpec,
    systest_inputfile_dir,
)

import pytest

_ROOT = systest_inputfile_dir() / "legacy_cpp_inputs"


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
