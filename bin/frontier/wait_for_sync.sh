while squeue -u $USER | grep -q -e " R " -e " PD "; do
    echo "Waiting for jobs to finish...";
    sleep 3600;
done
echo "All jobs are complete. Launching linear probe and  Running sync script..."
# bash /lustre/orion/bif151/scratch/pauljanson002/projects/mae/bin/frontier/sequential_submit.sh
bash /lustre/orion/bif151/scratch/pauljanson002/projects/mae/bin/frontier/sync_wandb.sh
