# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse

from autoswe.utils.util import get_root_path
from autoswe.evaluate.localization_eval import print_precision_recall, eval_localization

LITE_ENTITY_ORACLE = f'{get_root_path()}/../../logs/swebench_lite_info/instance_content_map_oracle_entity_checked.jsonl'
VERIFIED_ENTITY_ORACLE = f'{get_root_path()}/../../logs/swebench_verified_info/instance_content_map_oracle_entity.jsonl'


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument('--loc_f', type=str, help='Entity localization result file')
    parser.add_argument('--target_set', type=str, default='verified', help='Target dataset')

    return parser.parse_args()


def main():
    args = parse_arguments()
    if args.target_set == 'verified':
        oracle_f = VERIFIED_ENTITY_ORACLE
    else:
        oracle_f = LITE_ENTITY_ORACLE

    print_precision_recall(args.loc_f, oracle_f)


if __name__ == "__main__":
    main()