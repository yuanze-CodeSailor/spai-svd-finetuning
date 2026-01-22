# SPDX-FileCopyrightText: Copyright (c) 2025 Centre for Research and Technology Hellas
# and University of Amsterdam. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Dataset module - reuses SPAI's data processing
"""

import sys
from pathlib import Path

from data.data_finetune import CSVDataset, build_loader_test as spai_build_loader_test
from data import build_loader as spai_build_loader


def build_loader(config, logger, is_train=True):
    """Build data loader"""
    dataset_train, dataset_val, dataloader_train, dataloader_val, mixup_fn = spai_build_loader(
        config, logger, is_pretrain=False
    )

    if mixup_fn is not None:
        logger.warning("Current training pipeline does not use mixup_fn, if needed please handle explicitly in train.py.")

    return dataloader_train if is_train else dataloader_val


def build_loader_test(config, logger, split="test"):
    """Build test data loader"""
    return spai_build_loader_test(config, logger, split=split)

