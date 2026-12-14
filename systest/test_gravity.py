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


@pytest.mark.bpreset_gravity
def test_system_collapse(simtester: SimTester, answertestconf: AnswerTestConf):
    legacy_name = "tGRAVITYSYSTEMSphericalCollapse_CorrectInputExpectCorrectOutput"
    rslt = simtester.exec_single_sim(nproc=1, param_file=_ROOT / f"{legacy_name}.txt")
    perform_answer_test(
        SnapSpec.Field(rslt.path, 1),
        err_spec=ClassicAbsErrReqs(),
        answertestconf=answertestconf,
        legacy_cpp_name=legacy_name,
    )
