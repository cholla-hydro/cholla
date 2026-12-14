# Testing

Cholla employs a wide variety of automated tests to validate its behavior.

The tests are primarily organized into 2 test suites:

1. the unit-test suite
   -  It is composed of unit tests that validate the behavior of  a small unit of the codebase (ideally, in from other components).
   - These tests are written in C++ using the Googletest framework
   - The tests are located in filenames with the suffixes `_test.cu` or `_test.cpp` that are distributed throughout the `src` directory 

2. the system-test suite
   - It is composed of systems tests (aka "end-to-end" tests) that execute the fully compiled cholla binary
   - These tests are written in python using the [pytest](https://docs.pytest.org/en/stable/) framework
   - These tests are all located in the `systest` directory.
     Each the basename of each python file containing these test is prefixed with `test_`

## Running the unit-test suite

**TODO:** ADD ME

## Running the system-test suite

### Setting up Python

The test-suit depends on a few dependencies that include the repository's local cholla_utils package and the pytest framework.
The easiest way to install the dependencies is to invoke the following snippet from the root of the repository:

```shell-session
# ensure that pip is up to date (we need version 25.1+)
$ python -m pip install --upgrade pip
# install the python-dependencies
$ python -m pip install --group=cholla-systests .
```

:::{note}
We strongly encourage you to install dependencies inside of a virtual environment (rather than use your system install)
:::

### Running the test-suite

To actually run the test-suite you need to invoke a command of the from the root of the systest subdirectory (**NOTE:** invoking this command from the root of the cholla repository won't work)

```shell-session
$ pytest \
    --launcher=<launcher-args> \
    --cholla-bin=<path/to/cholla-bin> \
    --answer-dir=<path/to/answers>
```

You'll notice that we need to pass 3 extra required options

:::{hint}
Due to quirks with pytest, it's important that pass flag-value pairs as `--<flag>=<value>` without any spaces.
If you insert spaces, pytest's behavior becomes a little hard to predict
:::

:::{option} --launcher=<launcher-args>

Semicolon delimited list of launcher arguments.
Occurrences of `{nproc}` are be replaced wth the desired number of process.

If you normally execute cholla by invoking `mpirun -np<nproc> <path/to/cholla-bin>`, then you would pass
`--launcher=mpirun;-np;{nproc}`.
:::


:::{option} --cholla-bin=<path/to/cholla-bin>

Specifies the path to the cholla binary.
At the time of writing, the tests in the suite are tied to compilation settings (hopefully this will change in the future).
This means that binary compiled with a non-standard configuration may skip all of the tests.
:::


:::{option} --answer-dir=<PATH>

Specifies the path to the "answer-directory" where the reference results are stored for-answer comparisons.

If you are invoking the command from the `systest` subdirectory, then this is commonly `--answer-dir=../cholla-tests-data/system_tests/`
:::


*For contributors:* you may find pytest's [build-in command-line interface](https://docs.pytest.org/en/stable/how-to/usage.html) useful during debugging (e.g. you can instruct pytest to only run a subset of all available tests).


### Example test-suite output

It may be instructive to see what the output of the test-suite looks like.
Consider the sample command:

```shell-session
$ pytest \
    --launcher='mpirun;-np;{nproc}'
    --cholla-bin=../bin/cholla.hydro.crc 
    --answer-dir=../cholla-tests-data/system_tests/
```

```shell-session
============================= test session starts ==============================
platform linux -- Python 3.11.5, pytest-9.2.0, pluggy-1.7.0
cholla-bin: ../bin/cholla.hydro.crc
launcher: 'mpirun;-np;{nproc}'
answer-dir: ../cholla-tests-data/system_tests/
basesimrundir: test-work-dir-hydro
rootdir: /ihome/eschneider/mwa25/hydro/cholla
configfile: pyproject.toml
plugins: platformdirs-4.14.3
collected 83 items

test_cool.py ...                                                         [  3%]
test_cosmo.py s                                                          [  4%]
test_gravity.py s                                                        [  6%]
test_hydro.py ...........                                                [ 19%]
test_io.py .                                                             [ 20%]
test_mhd.py sssssssssssssssssssssssssssssss                              [ 57%]
test_mhd_cpaw.py ssss                                                    [ 62%]
test_mhd_misc.py ssssssssssssssssssssssssssssss                          [ 98%]
test_particles.py s                                                      [100%]

=========================== short test summary info ============================
SKIPPED [1] conftest.py:212: test requires build-preset in ['cosmology']
SKIPPED [1] conftest.py:212: test requires build-preset in ['gravity']
SKIPPED [65] conftest.py:212: test requires build-preset in ['mhd']
SKIPPED [1] test_particles.py:16: this test is disabled
======================= 15 passed, 68 skipped in 42.20s ========================
```