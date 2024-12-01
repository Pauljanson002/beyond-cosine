# test_distributed.py
import os
import torch
import torch.distributed as dist
import socket

def setup(rank, world_size, backend='nccl'):
    print(f"Environment Variables: SLURM_NTASKS={os.environ.get('SLURM_NTASKS')}, SLURM_PROCID={os.environ.get('SLURM_PROCID')}, SLURM_LOCALID={os.environ.get('SLURM_LOCALID')}")
    os.environ['MASTER_ADDR'] = os.environ.get('MASTER_ADDR', 'localhost')
    os.environ['MASTER_PORT'] = os.environ.get('MASTER_PORT', '29400')
    
    print(f"Rank {rank}: Initializing process group")
    print(f"Rank {rank}: MASTER_ADDR={os.environ['MASTER_ADDR']}")
    print(f"Rank {rank}: MASTER_PORT={os.environ['MASTER_PORT']}")
    print(f"Rank {rank}: Hostname={socket.gethostname()}")
    
    dist.init_process_group(
        backend=backend,
        world_size=world_size,
        rank=rank
    )
    
    print(f"Rank {rank}: Process group initialized")

def cleanup():
    dist.destroy_process_group()

def simple_test(rank, world_size):
    setup(rank, world_size)
    
    # Get local rank for this process
    local_rank = int(os.environ.get('SLURM_LOCALID', 0))
    
    # Set device using local rank
    device = torch.device(f'cuda:{local_rank % torch.cuda.device_count()}')
    print(f"Rank {rank} (Local rank {local_rank}): Using device cuda:{local_rank % torch.cuda.device_count()}")
    try:
        torch.cuda.set_device(device)
    except Exception as e:
        print(f"Rank {rank} (Local rank {local_rank}): Error setting device: {str(e)}")
    
    
    
    try:
        # Each process contributes 10/world_size to sum to 10
        contribution = 10.0 / world_size
        tensor = torch.tensor([contribution], device=device)
        print(f"Rank {rank} contributing: {contribution}")
        
        # All reduce operation
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        print(f"Rank {rank} sees final sum: {tensor.item()}")
        
        # Barrier to ensure all processes complete
        dist.barrier()
        print(f"Rank {rank} completed all operations")
    except Exception as e:
        print(f"Rank {rank} encountered error: {str(e)}")
    finally:
        cleanup()

def main():
    world_size = int(os.environ.get('SLURM_NTASKS', 1))
    rank = int(os.environ.get('SLURM_PROCID', 0))
    local_rank = int(os.environ.get('SLURM_LOCALID', 0))
    
    print(f"Starting process: rank={rank}, local_rank={local_rank}, world_size={world_size}")
    simple_test(rank, world_size)
    if rank == 0:
        print("Success")

if __name__ == "__main__":
    main()