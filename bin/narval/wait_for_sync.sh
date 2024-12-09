while squeue -u $USER | grep -q -e " R " -e " PD "; do
    echo "Waiting for jobs to finish...";
    sleep 3600;
done
echo "All jobs are complete. Launching extra experiments and  Running sync script..."
bash bin/narval/sequential_submit.sh
module load python/3.10
pip install wandb
bash bin/narval/sync_wandb.sh
sbatch bin/narval/notification.sh