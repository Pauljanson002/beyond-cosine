# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------
import math
import sys
from typing import Iterable
import torch

import util.misc as misc
import util.lr_sched as lr_sched
import logger
import util.misc as misc
from util.signal_handling import signal_handler
if misc.get_rank() == 0:
    log_writer = logger.Logger()
else:
    log_writer = None




def train_one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    loss_scaler,
    args=None,
):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = "Epoch: [{}]".format(epoch)
    print_freq = 20

    accum_iter = args.accum_iter

    optimizer.zero_grad()

    if log_writer is not None:
        print("log_dir: {}".format(args.log_dir))

    for data_iter_step, (samples, _) in enumerate(
        metric_logger.log_every(data_loader, print_freq, header)
    ):
        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            # lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)
            if args.lr_scheduler == "cosine":
                lr = lr_sched.adjust_learning_rate(
                    optimizer, data_iter_step / len(data_loader) + epoch, args
                )
            elif args.lr_scheduler == "inverse_sqrt_infinite":
                lr = lr_sched.adjust_learning_rate_2(
                    optimizer,
                    data_iter_step,
                    len(data_loader),
                    epoch,
                    args,
                    current_task=args.task_id,
                    decay_style="inverse_sqrt_infinite",
                )
            elif args.lr_scheduler == "cosine_cooldown_infinite":
                lr = lr_sched.adjust_learning_rate_2(
                    optimizer,
                    data_iter_step,
                    len(data_loader),
                    epoch,
                    args,
                    current_task=args.task_id,
                    decay_style="cosine_cooldown_infinite",
                )

        samples = samples.to(device, non_blocking=True)

        with torch.amp.autocast("cuda"):
            loss, _, _ = model(samples, mask_ratio=args.mask_ratio)

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss /= accum_iter
        loss_scaler(
            loss,
            optimizer,
            parameters=model.parameters(),
            update_grad=(data_iter_step + 1) % accum_iter == 0,
        )
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if args.lr_scheduler != "cosine":
            if epoch * len(data_loader) + data_iter_step == math.floor(
                args.constant_ratio * args.epochs * len(data_loader)
            ):
                if args.distributed:
                    misc.save_model_before_annealing(
                        args, epoch, model, model.module, optimizer, loss_value_reduce
                    )
                else:
                    misc.save_model_before_annealing(
                        args, epoch, model, model, optimizer, loss_value_reduce
                    )
        if (
            log_writer is not None
            and (data_iter_step + 1) % accum_iter == 0
            and misc.get_rank() == 0
        ):
            """We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.log(
                {
                    "train_loss": loss_value_reduce,
                    "lr": lr,
                    "epoch_1000x": epoch_1000x,
                    "iteration": data_iter_step,
                    "epoch": epoch,
                }
            )
        if signal_handler.should_terminate():
            print("Received signal to terminate: exiting before completing epoch")
            break
        

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    out_dict =  {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    out_dict["data_iter_step"] = data_iter_step
    return out_dict
