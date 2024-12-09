while squeue -u $USER | grep -q -e " R " -e " PD "; do
    echo "Waiting for jobs to finish...";
    sleep 3600;
done
echo "All jobs are complete. Launching extra experiments and  Running sync script..."
bash bin/beluga/sequential_submit.sh
module load python/3.10
bash bin/beluga/sync_wandb.sh
sbatch bin/beluga/notification.sh