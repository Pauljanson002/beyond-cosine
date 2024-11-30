export DATA_PATH="$SLURM_TMPDIR/datasets/" 


export NCCL_SOCKET_FAMILY=AF_INET
export MASTER_ADDR=$(hostname -i | awk '{print $1}')
export MASTER_PORT=29400

echo "Master node IP: $MASTER_ADDR"
echo "Master port: $MASTER_PORT"
echo "Number of nodes: $SLURM_JOB_NUM_NODES"
echo "Running MAE pretraining script..."


srun --pty --cpu-bind=cores python main_pretrain.py \
        --epochs=10 \
        --blr=1e-3 \
        --lr_scheduler=cosine \
        --batch_size=256 \
        --task_id=0 \
        --warmup_epochs=40 \
        --output_dir=/tmp \
        --num_workers=4 \
        --cooldown_ratio=0.01 \
        --constant_lr_ratio=0.5 \
        --name=tmp

srun --pty --cpu-bind=cores python test_distributed.py