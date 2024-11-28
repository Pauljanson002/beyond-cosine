# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math

from util.lr_infinite import infinite_lr

def adjust_learning_rate(optimizer, epoch, args):
    """Decay the learning rate with half-cycle cosine after warmup"""
    if epoch < args.warmup_epochs:
        lr = args.lr * epoch / args.warmup_epochs
    else:
        lr = args.min_lr + (args.lr - args.min_lr) * 0.5 * (
            1.0
            + math.cos(
                math.pi
                * (epoch - args.warmup_epochs)
                / (args.epochs - args.warmup_epochs)
            )
        )
    for param_group in optimizer.param_groups:
        if "lr_scale" in param_group:
            param_group["lr"] = lr * param_group["lr_scale"]
        else:
            param_group["lr"] = lr
    return lr


def adjust_learning_rate_2(optimizer, iter_num ,total_iters, epoch,args,current_task=0,decay_style="inverse_sqrt_infinite"):
    lr = infinite_lr(
        current_iter=iter_num,
        total_iters=total_iters,
        current_epoch=epoch,
        total_epochs=args.epochs,
        current_task=current_task,
        warmup_ratio=0.13,
        cooldown_ratio=args.cooldown_ratio,
        constant_ratio=0.86,
        start_lr=args.lr,
        constant_lr=args.lr * args.constant_lr_ratio,
        min_lr=args.lr * 0.01,
        decay_style="inverse_sqrt_infinite",
        timescale=10,
    )
    for param_group in optimizer.param_groups:
        if "lr_scale" in param_group:
            param_group["lr"] = lr * param_group["lr_scale"]
        else:
            param_group["lr"] = lr
    return lr
