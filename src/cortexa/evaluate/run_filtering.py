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
import logging
import os
import json
from cortexa.evaluate.filter_solution import apply_filtering
from cortexa.utils.util import get_root_path, read_problems_list

# Configure logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(levelname)s - %(message)s')

def parse_arguments():
    parser = argparse.ArgumentParser(description='Run filtering for candidate solutions')
    parser.add_argument('--log_dir', type=str, default=f'{get_root_path()}/logs', help='Log directory path')
    parser.add_argument('--inference_file', type=str, default='summary_inference.jsonl', help='Inference file path')
    parser.add_argument('--regression_file', type=str, default='summary_regre.jsonl', help='Regression file path')
    parser.add_argument('--reproduction_file', type=str, default='summary_repro.jsonl', help='Reproduction file path')
    parser.add_argument('--eval_file', type=str, default='summary_eval.jsonl', help='Evaluation file path')
    parser.add_argument('--normalized_file', type=str, default='normalized_outputs.pickle', help='Normalized outputs file path')
    parser.add_argument('--hash_map_file', type=str, default='outputs_hash_map.pickle', help='Hash map file path')
    parser.add_argument('--patch_file', type=str, default='final_patches.jsonl', help='Patch file path')
    parser.add_argument('--results_file', type=str, default='results.json', help='Results file path')
    parser.add_argument('--dataset_name_or_path', type=str, default='princeton-nlp/SWE-bench_Verified', help='Dataset name or path')
    parser.add_argument('--repo_playground', type=str, default=f'{os.path.dirname(os.path.dirname(get_root_path()))}/repo_playground', help='Repository playground path')
    parser.add_argument('--vote_mode', type=str, default='llm_judge', help='Voting mode (majority or llm_judge)')
    parser.add_argument('--model_name', type=str, default='o3-mini', help='Model name for LLM judge')
    parser.add_argument('--run_normalization', action='store_true', help='If set, run normalization')
    return parser.parse_args()

def main():
    args = parse_arguments()
    logging.info("Starting the filtering process")
    
    chosen_outs = apply_filtering(inference_file=os.path.join(os.path.abspath(args.log_dir), args.inference_file),
                                 regression_file=os.path.join(os.path.abspath(args.log_dir), args.regression_file),
                                 eval_file=os.path.join(os.path.abspath(args.log_dir), args.eval_file),
                                 reproduction_file=os.path.join(os.path.abspath(args.log_dir), args.reproduction_file),
                                 normalized_file=os.path.join(os.path.abspath(args.log_dir), args.normalized_file),
                                 hash_map_file=os.path.join(os.path.abspath(args.log_dir), args.hash_map_file),
                                 dataset_name_or_path=args.dataset_name_or_path,
                                 repo_playground=os.path.abspath(args.repo_playground),
                                 vote_mode=args.vote_mode,
                                 model_name=args.model_name,
                                 run_normalization=args.run_normalization)
    
    logging.info(f"Filtering completed for {len(chosen_outs)} instances")
    
    eval_file = os.path.join(args.log_dir, args.eval_file)
    eval_results = read_problems_list(eval_file)
    
    resolved_ids = set()
    generated_ids = set()
    unresolved_ids = set()
    final_patches = {}
    for instance_id in chosen_outs:
        chosen_out = chosen_outs[instance_id]
        if isinstance(chosen_out, list):
            chosen_out = chosen_out[0]
        generated_ids.add(instance_id)
        if 'chosen_patch_id' in chosen_out:
            chosen_patch_id = chosen_out['chosen_patch_id']
        else:
            chosen_patch_id = f"{chosen_out['model']}_{chosen_out['context']}_{chosen_out['edit_style']}_{chosen_out['temp']}_{chosen_out['run_num']}"
        if instance_id not in eval_results:
            print(f"Instance {instance_id} not found in eval results")
            continue
        for output in eval_results[instance_id]:
            cur_patch_id = f"{output['model']}_{output['context']}_{output['edit_style']}_{output['temp']}_{output['run_num']}"
            if chosen_patch_id == cur_patch_id:
                final_patches[instance_id] = output['model_patch']
                if output['resolution'] == 'RESOLVED_FULL':
                    resolved_ids.add(instance_id)
                else:
                    unresolved_ids.add(instance_id) 
                    
    error_ids = generated_ids - resolved_ids - unresolved_ids
    # Write the sets to a JSON file
    results_summary = {
        'generated_ids': list(generated_ids),
        'resolved_ids': list(resolved_ids),
        'unresolved_ids': list(unresolved_ids),
        'error_ids': list(error_ids)
    }
    
    output_file = os.path.join(os.path.abspath(args.log_dir), args.patch_file)
    with open(output_file, 'w') as f:
        for instance_id, patch in final_patches.items():
            f.write(json.dumps({'instance_id': instance_id, 'model_patch': patch, 'model_name_or_path': args.model_name}) + '\n')
    
    logging.info(f"Final patches written to {output_file}")
    
    
    output_file = os.path.join(os.path.abspath(args.log_dir), args.results_file)
    with open(output_file, 'w') as f:
        json.dump(results_summary, f, indent=4)
    
    logging.info(f"Results written to {output_file}")
    
    
    logging.info(f"Generated instances: {len(generated_ids)}")
    logging.info(f"Resolved instances: {len(resolved_ids)}")
    logging.info(f"Unresolved instances: {len(unresolved_ids)}")
    logging.info(f"Error instances: {len(error_ids)}")

if __name__ == "__main__":
    main()