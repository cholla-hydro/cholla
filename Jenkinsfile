pipeline
{
    agent none

    environment
    {
        CHOLLA_ROOT           = "${env.WORKSPACE}"
        CHOLLA_MACHINE        = 'crc'
        CHOLLA_LAUNCH_COMMAND = 'mpirun -np'
    }

    stages
    {
        stage('BuildAndTest')
        {
            matrix
            {
                agent
                {
                    label
                    {
                        label 'eschneider-ppc-n4'
                        customWorkspace "${env.JOB_NAME}/${env.CHOLLA_MAKE_TYPE}"
                    }
                }

                axes
                {
                    axis
                    {
                        name 'CHOLLA_MAKE_TYPE'
                        values 'hydro', 'gravity', 'disk', 'particles', 'cosmology', 'mhd', 'dust'
                    }
                }

                stages
                {
                    stage('Determine if system tests will be run')
                    {
                        steps {
                            // temporarily log to a file named TMP whether
                            // we'll run system test
                            sh  '''#!/bin/bash -le
                                # enable tracing mode now that the shell
                                # configuration has been read
                                set -x

                                if [ "${CHOLLA_MAKE_TYPE}" = "cosmology" ] ||
                                   [ "${CHOLLA_MAKE_TYPE}" = "mhd" ] ||
                                   [ "${CHOLLA_MAKE_TYPE}" = "hydro" ] ||
                                   [ "${CHOLLA_MAKE_TYPE}" = "gravity" ]; then
                                    echo "1" > TMP
                                else
                                    echo "0" > TMP
                                fi
                                '''

                            // record the result to an environment variable
                            script {
                                env.RUN_SYSTEST = \
                                    sh(script: 'cat TMP', returnStdout: true).trim()
                            }

                            // delete the temporary file
                            sh "rm TMP"
                        }
                    }
                    stage('Clone Repo Cholla')
                    {
                        steps
                        {
                            sh  '''#!/bin/bash -le
                                # enable tracing mode now that the shell
                                # configuration has been read
                                set -x

                                echo "run_systest: ${RUN_SYSTEST}"

                                if [ "${CHOLLA_MAKE_TYPE}" = "cosmology" ] ||
                                   [ "${CHOLLA_MAKE_TYPE}" = "mhd" ] ||
                                   [ "${CHOLLA_MAKE_TYPE}" = "hydro" ] ||
                                   [ "${CHOLLA_MAKE_TYPE}" = "gravity" ]; then
                                    ./tools/ci-setup-submodule.py \
                                       --color \
                                       --fallback-manual-lfs-download
                                else
                                    # we skip the download because it's not currently
                                    # necessary & we want to minimize calls to
                                    # downloads from GitHub's raw-urls (when git-lfs
                                    # commonly fails)
                                    echo "hard-coded to skip submodule download"
                                fi
                                make clobber
                                '''
                        }
                    }
                    stage('Build Cholla')
                    {
                        steps
                        {
                            sh  '''#!/bin/bash -le
                                # enable tracing mode now that the shell
                                # configuration has been read
                                set -x

                                source config/run_tests.sh
                                setupTests -c gcc -t ${CHOLLA_MAKE_TYPE}

                                buildCholla OPTIMIZE
                                '''
                        }
                    }
                    stage('Build Tests')
                    {
                        steps
                        {
                            sh  '''#!/bin/bash -le
                                # enable tracing mode now that the shell
                                # configuration has been read
                                set -x

                                source config/run_tests.sh
                                setupTests -c gcc -t ${CHOLLA_MAKE_TYPE}

                                buildChollaTests
                                '''
                        }
                    }
                    stage('Run Tests')
                    {
                        steps
                        {
                            retry(2)
                            {
                                sh  '''#!/bin/bash -le
                                    # enable tracing mode now that the shell
                                    # configuration has been read
                                    set -x

                                    source config/run_tests.sh
                                    setupTests -c gcc -t ${CHOLLA_MAKE_TYPE}

                                    runTests
                                    '''
                            }
                        }
                    }
                    stage('Prepare for systems test')
                    {
                        steps
                        {
                            sh  '''#!/bin/bash -le
                                # enable tracing mode now that the shell
                                # configuration has been read
                                set -x

                                # load conda module
                                module load python/anaconda3-2020.11

                                # install python 3.11 in a subdirectory
                                # -> it's important we install h5py, which will
                                #    install a copy of hdf5. For reference, the
                                #    cluster's hdf5 library on the ppc nodes seems
                                #    to be incompatible with h5py
                                conda create \
                                    --yes \
                                    --prefix=./py311_env \
                                    python=3.11 h5py pip>=25.1

                                source activate ./py311_env

                                # finish installation
                                # -> we are installing the local cholla_utils
                                #    package AND its cholla-systests dependency
                                #    group (specifies extra dependencies)
                                python -m pip install --group=cholla-systests .
                                '''
                        }
                    }
                    stage('Execute systems test')
                    {
                        steps
                        {
                            sh  '''#!/bin/bash -le
                                # enable tracing mode now that the shell
                                # configuration has been read
                                set -x

                                # load some env variables
                                source config/run_tests.sh
                                setupTests -c gcc -t ${CHOLLA_MAKE_TYPE}

                                # load the python environment
                                module load python/anaconda3-2020.11
                                source activate ./py311_env

                                cd ./systest

                                # TODO: we need to stop hardcoding PLMC reconstruction
                                python -m pytest \
                                    -v \
                                    --launcher='mpirun;-np;{nproc}' \
                                    --cholla-bin=../bin/cholla.${CHOLLA_MAKE_TYPE}.${CHOLLA_MACHINE} \
                                    --answer-dir=../cholla-tests-data/system_tests/
                                '''
                        }
                    }
                }
            }
        }
    }
}
