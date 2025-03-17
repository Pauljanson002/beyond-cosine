ROCM_VERSION=6.1.3
module reset
module load rocm/$ROCM_VERSION
module load ums/default  ums012/default
module load gcc/12.2.0
module load PrgEnv-gnu/8.5.0

export ROCM_HOME=/opt/rocm-6.1.3
export ROCM_ROOT=/opt/rocm-6.1.3
export ROCM_PATH=/opt/rocm-6.1.3

mkdir /tmp/paul_mpi_cache
mkdir /tmp/paul_miopen_db_path
export MIOPEN_USER_DB_PATH=/tmp/paul_miopen_db_path
export MIOPEN_DISABLE_CACHE=1
export MIOPEN_CACHE_DIR=/tmp/paul_mpi_cache
source /lustre/orion/bif151/world-shared/btherien/miniconda3/bin/activate