python -m venv $SLURM_TMPDIR/env
source $SLURM_TMPDIR/env/bin/activate

pip install --no-index torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1
pip install --no-index timm==0.3.2 --find-links ~/wheels
pip install --no-index wandb numpy==1.25.2 matplotlib 
pip install --no-index tensorboard
bash bin/narval/fix_timm.sh