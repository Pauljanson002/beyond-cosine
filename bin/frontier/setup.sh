ROCM_VERSION=6.1.3
module reset
module load rocm/$ROCM_VERSION
module load ums/default  ums012/default
module load gcc/12.2.0
module load PrgEnv-gnu/8.5.0
module load miniforge3/23.11.0-0

export ROCM_HOME=/opt/rocm-6.1.3
export ROCM_ROOT=/opt/rocm-6.1.3
export ROCM_PATH=/opt/rocm-6.1.3

# CONDA_HOME=/ccs/home/pauljanson002/aml/mae/miniconda3

# export PATH=$CONDA_HOME/bin:$PATH
# export LD_LIBRARY_PATH=$CONDA_HOME/lib:$LD_LIBRARY_PATH
# export CPATH=$CONDA_HOME/include:$CPATH

mkdir /tmp/paul_mpi_cache
mkdir /tmp/paul_miopen_db_path
export MIOPEN_USER_DB_PATH=/tmp/paul_miopen_db_path
export MIOPEN_DISABLE_CACHE=1
export MIOPEN_CACHE_DIR=/tmp/paul_mpi_cache
export PATH=/ccs/home/pauljanson002/.local/23.11.0-0/bin:$PATH

source /sw/frontier/miniforge3/23.11.0-0/etc/profile.d/conda.sh
conda activate ./env