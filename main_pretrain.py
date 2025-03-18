# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------
import argparse
import datetime
import json
from random import shuffle
import numpy as np
import os
import time
from pathlib import Path


import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
import torchvision.datasets as datasets

import timm

assert timm.__version__ == "0.3.2"  # version check
import timm.optim.optim_factory as optim_factory

import util.misc as misc
from util.misc import NativeScalerWithGradNormCount as NativeScaler
import signal
import sys
import models_mae
import logger
from engine_pretrain import train_one_epoch
from util.task_dataset_manager import get_task_dataset
from util.signal_handling import signal_handler

# Global flag to track if we need to terminate
terminate_flag = False


def siguser_handler(signum, frame):
    """Handle termination signal from SLURM"""
    print(f"\nReceived signal {signum}. Starting graceful shutdown...")
    signal_handler.set_terminate()
signal.signal(signal.SIGUSR1, siguser_handler)

def get_args_parser():
    parser = argparse.ArgumentParser("MAE pre-training", add_help=False)
    parser.add_argument(
        "--batch_size",
        default=64,
        type=int,
        help="Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus",
    )
    parser.add_argument("--epochs", default=400, type=int)
    parser.add_argument(
        "--accum_iter",
        default=1,
        type=int,
        help="Accumulate gradient iterations (for increasing the effective batch size under memory constraints)",
    )

    # Model parameters
    parser.add_argument(
        "--model",
        default="mae_vit_base_patch16",
        type=str,
        metavar="MODEL",
        help="Name of model to train",
    )

    parser.add_argument("--input_size", default=224, type=int, help="images input size")

    parser.add_argument(
        "--mask_ratio",
        default=0.75,
        type=float,
        help="Masking ratio (percentage of removed patches).",
    )

    parser.add_argument(
        "--norm_pix_loss",
        action="store_true",
        help="Use (per-patch) normalized pixels as targets for computing loss",
    )
    parser.set_defaults(norm_pix_loss=False)

    # Optimizer parameters
    parser.add_argument(
        "--weight_decay", type=float, default=0.05, help="weight decay (default: 0.05)"
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        metavar="LR",
        help="learning rate (absolute lr)",
    )
    parser.add_argument(
        "--blr",
        type=float,
        default=1e-3,
        metavar="LR",
        help="base learning rate: absolute_lr = base_lr * total_batch_size / 256",
    )
    parser.add_argument(
        "--min_lr",
        type=float,
        default=0.0,
        metavar="LR",
        help="lower lr bound for cyclic schedulers that hit 0",
    )
    parser.add_argument(
        "--cooldown_ratio",
        type=float,
        default=0.58,
    )
    parser.add_argument(
        "--constant_lr_ratio",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--warmup_epochs", type=int, default=40, metavar="N", help="epochs to warmup LR"
    )

    # Dataset parameters
    parser.add_argument(
        "--data_path",
        default="/datasets01/imagenet_full_size/061417/",
        type=str,
        help="dataset path",
    )
    parser.add_argument(
        "--dataset",
        default="imagenet",
        type=str,
    )
    parser.add_argument(
        "--output_dir",
        default="./output_dir",
        help="path where to save, empty for no saving",
    )
    parser.add_argument(
        "--log_dir", default="./output_dir", help="path where to tensorboard log"
    )
    parser.add_argument(
        "--device", default="cuda", help="device to use for training / testing"
    )
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--resume", default="", help="resume from checkpoint")

    parser.add_argument(
        "--start_epoch", default=0, type=int, metavar="N", help="start epoch"
    )
    parser.add_argument("--start_data_iter", default=0, type=int, help="start data iter")
    parser.add_argument("--num_workers", default=7, type=int)
    parser.add_argument(
        "--pin_mem",
        action="store_true",
        help="Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.",
    )
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument(
        "--world_size", default=1, type=int, help="number of distributed processes"
    )
    parser.add_argument("--local_rank", default=-1, type=int)
    parser.add_argument("--dist_on_itp", action="store_true")
    parser.add_argument(
        "--dist_url", default="env://", help="url used to set up distributed training"
    )
    parser.add_argument('--num_tasks', default=5, type=int, help='Number of tasks for continual learning')
    parser.add_argument('--mem_size', default=10, type=int, help='Number of samples to keep in buffer per class')
    parser.add_argument("--lr_scheduler", default="cosine", type=str, help="scheduler (default: cosine)")
    parser.add_argument("--constant_ratio", default=0.8, type=float, help="constant ratio")
    parser.add_argument("--task_id", default=0, type=int, help="task id")
    parser.add_argument("--name",default="",type=str , help="name of experiment")
    parser.add_argument("--reduction_factor",default=0.05,type=float,help="reduction factor for previous tasks i.e reduce to 5%  , 0 means no buffer")
    return parser


def main(args):
    misc.init_distributed_mode(args)

    print("job dir: {}".format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(", ", ",\n"))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    # simple augmentation
    transform_train = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                args.input_size, scale=(0.2, 1.0), interpolation=3
            ),  # 3 is bicubic
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    # dataset_train = datasets.ImageFolder(
    #     os.path.join(args.data_path, "train"), transform=transform_train
    # )
    
    dataset_train = get_task_dataset(args.task_id, args.reduction_factor)
    # if global_rank == 0:
    #     print(dataset_train)

    # args.distributed:
    if args.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()

        if isinstance(dataset_train, torch.utils.data.ConcatDataset):
            from util.sampler import DistributedContinualSampler
            sampler_train = DistributedContinualSampler(dataset_train,num_tasks,global_rank,shuffle=True,seed=args.seed)
        else:
            sampler_train = torch.utils.data.DistributedSampler(
                dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True,seed=args.seed
            )
        print("Sampler_train = %s" % str(sampler_train))
    else:
        global_rank = 0
        # * Changed here to use the ContinualSampler
        if isinstance(dataset_train, torch.utils.data.ConcatDataset):
            from util.sampler import ContinualSampler
            sampler_train = ContinualSampler(dataset_train)
        else:
            sampler_train = torch.utils.data.RandomSampler(
                dataset_train
            )

    if global_rank == 0 and args.log_dir is not None:
        # os.makedirs(args.log_dir, exist_ok=True)
        # log_writer = SummaryWriter(log_dir=args.log_dir)
        log_writer = logger.Logger()
        log_writer.init("MAE_Continual_Learning", args.name, args.output_dir,args)
    else:
        log_writer = None

    
    def collate_fn(batch):
        """Custom collate function that returns only the images with dummy labels."""
        images = torch.stack([item[0] for item in batch])
        # Create dummy labels (zeros)
        dummy_labels = torch.zeros(len(batch))
        return images, dummy_labels

    # Data loader with custom collate function
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
        collate_fn=collate_fn,
    )
    
    print("Data_loader_train = %s" % len(data_loader_train))
    # define the model
    model = models_mae.__dict__[args.model](norm_pix_loss=args.norm_pix_loss)

    model.to(device)

    model_without_ddp = model
    print("Model = %s" % str(model_without_ddp))

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()

    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True
        )
        model_without_ddp = model.module

    # following timm: set wd as 0 for bias and norm layers
    param_groups = optim_factory.add_weight_decay(model_without_ddp, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    print(optimizer)
    loss_scaler = NativeScaler()

    misc.load_model(
        args=args,
        model_without_ddp=model_without_ddp,
        optimizer=optimizer,
        loss_scaler=loss_scaler,
    )

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()

    # if task > 0:
    # # Load the model from the before-annealing checkpoint of the previous task
    #     loaded = misc.load_annealed_model(args, model_without_ddp,task)
    #     if loaded:
    #         print(f"Resumed training from the annealed checkpoint of task {task}")
    #     else:
    #         print(f"Could not find annealed checkpoint for task {task-1}. Starting from current model state.")

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        metric_dict = train_one_epoch(
            model,
            data_loader_train,
            optimizer,
            device,
            epoch,
            loss_scaler,
            args=args,
        )

        if args.output_dir and (epoch % 1 == 0 or epoch + 1 == args.epochs):
            misc.save_model(
                args=args,
                model=model,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                loss_scaler=loss_scaler,
                epoch=epoch,
            )
            if args.lr_scheduler == "cosine" and epoch+1 == args.epochs:
                misc.save_model_before_annealing(
                    args, epoch, model, model_without_ddp, optimizer, metric_dict["loss"]
                )
        if signal_handler.should_terminate():
            if misc.is_main_process():
                print("Performing graceful shutdown...")
            torch.distributed.barrier()
            break


    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print("Training time {}".format(total_time_str))
    if args.output_dir and misc.is_main_process():
        if log_writer is not None:
            log_writer.finish()
        if signal_handler.should_terminate():
            if misc.is_main_process():
                print("Graceful shutdown complete.")
                
        # with open(
        #     os.path.join(args.output_dir, f"task_{args.dataset}_log.txt"), mode="w", encoding="utf-8"
        # ) as f:
        #     f.write(json.dumps(log_stats) + "\n")

if __name__ == "__main__":
    args = get_args_parser()
    args = args.parse_args()

    args.annealed_checkpoint_dir = os.path.join(args.output_dir, "annealed_checkpoints")

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        Path(args.annealed_checkpoint_dir).mkdir(parents=True, exist_ok=True)

    main(args)
