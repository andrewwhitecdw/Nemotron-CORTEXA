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
import traceback
from typing import Dict, Any
from concurrent.futures import ProcessPoolExecutor, as_completed
from datasets import load_dataset
from tqdm import tqdm

from cortexa.repair.repair_agent import create_repair_agent
from cortexa.repair.configs import (
    get_default_candidate_solutions,
    get_default_loc_log_file_map,
    get_context_file_id
)
from cortexa.utils.repo_foundary import create_instance_obj
from cortexa.utils.util import (
    get_root_path, 
    read_problems_list, 
    read_config, 
    default_config_path
)
from cortexa.evaluate.eval_instance import check_patch_exists

logging.basicConfig(level=logging.INFO)



def run_repair_for_candidate(
    candidate: Dict[str, Any],
    instance: Dict[str, Any],
    loc_log_file_map: Dict[str, str],
    repo_playground: str,
    log_dir: str,
    out_inference_file: str = 'summary_inference.jsonl'
) -> str:
    """Run repair process for a single candidate solution."""
    instance_id = instance['instance_id']
    
    try:
        repair_agent = create_repair_agent(solution=candidate, 
                                           repo_playground=repo_playground, 
                                           log_dir=log_dir, 
                                           out_inference_file=out_inference_file)
        
        repair_history = repair_agent.repair(
            instance=instance, 
            context_file_or_data=loc_log_file_map.get(get_context_file_id(candidate['context']), ''),  
            edit_style=candidate['edit_style'], 
            context_type=candidate['context'],
            temperature=candidate['temp'],
            run_num=candidate['run_num']
        )
        
        logging.info(f'Instance {instance_id}: Candidate {candidate} - Processing status: SUCCESS')
        return 'SUCCESS'
        
    except TimeoutError as e:
        logging.error(f'Instance {instance_id}: Candidate {candidate} - Processing status: TIMEOUT - {str(e)}')
        return 'TIMEOUT'
    except Exception as e:
        logging.error(f'Instance {instance_id}: Candidate {candidate} - Processing status: FAIL - {str(e)}')
        logging.error(traceback.format_exc())
        return 'FAIL'


def process_instance_repairs(
    instance: Dict[str, Any],
    candidate_solutions: Dict[str, Dict[str, Any]],
    loc_log_file_map: Dict[str, str],
    repo_playground: str,
    log_dir: str,
    out_inference_file: str = 'summary_inference.jsonl'
) -> Dict[str, str]:
    """Process all candidate solutions for a single instance."""
    instance_id = instance['instance_id']
    logging.info(f'Processing instance {instance_id}...')
    
    results = {}
    for solution_key, solution in candidate_solutions.items():
        try:
            result = run_repair_for_candidate(
                candidate=solution,
                instance=instance,
                loc_log_file_map=loc_log_file_map,
                repo_playground=repo_playground,
                log_dir=log_dir,
                out_inference_file=out_inference_file
            )
            results[solution_key] = result
        except Exception as e:
            logging.error(f'Instance {instance_id}: Solution {solution_key} - Error: {str(e)}')
            results[solution_key] = 'ERROR'
    
    return results


def process_single_instance(
    instance: Dict[str, Any],
    repo_playground: str,
    dataset_name_or_path: str,
    candidate_solutions: Dict[str, Dict[str, Any]],
    loc_log_file_map: Dict[str, str],
    log_dir: str,
    out_inference_file: str = 'summary_inference.jsonl'
) -> str:
    """Process a single instance with all candidate solutions."""
    try:
        # Create instance object
        instance_obj = create_instance_obj(
            instance, 
            repo_playground=repo_playground, 
            dataset_name=dataset_name_or_path
        )
        instance = instance_obj.instance
        instance['repo_playground'] = repo_playground
        
        # Process all repair candidates for this instance
        results = process_instance_repairs(
            instance=instance,
            candidate_solutions=candidate_solutions,
            loc_log_file_map=loc_log_file_map,
            repo_playground=repo_playground,
            log_dir=log_dir,
            out_inference_file=out_inference_file
        )
        
        success_count = sum(1 for r in results.values() if r == 'SUCCESS')
        logging.info(f'Instance {instance["instance_id"]}: Completed with {success_count}/{len(results)} successful repair generations')
        
        return 'SUCCESS'
        
    except Exception as e:
        logging.error(f'Instance {instance["instance_id"]} processing failed: {str(e)}')
        logging.error(traceback.format_exc())
        return 'FAIL'



def run_patch_generation(
    instance_id: str = '',
    repo_playground: str = f'{os.path.dirname(os.path.dirname(get_root_path()))}/repo_playground',
    dataset_name_or_path: str = 'princeton-nlp/SWE-bench_Verified',
    log_dir: str = None,
    out_inference_file: str = 'summary_inference.jsonl',
    num_workers: int = 1,
    candidate_solutions: Dict[str, Dict[str, Any]] = None
):
    """Function to run patch generation, callable from other scripts."""
    if log_dir is None:
        log_dir = f'{get_root_path()}/logs'
    if candidate_solutions is None:
        candidate_solutions = get_default_candidate_solutions()
    loc_log_file_map = get_default_loc_log_file_map()
    dataset = load_dataset(dataset_name_or_path, split='test')
    instances_to_process = []
    if instance_id:
        if ',' in instance_id:
            ids_to_process = instance_id.split(',')
        else:
            ids_to_process = [instance_id]
        for instance in tqdm(dataset, desc="Loading dataset"):
            if instance['instance_id'] in ids_to_process:
                instances_to_process.append(instance)
        if not instances_to_process:
            logging.error(f"Instance(s) {instance_id} not found in dataset")
            return
    else:
        instances_to_process = list(dataset)
        
    repair_jobs = []
    problems_per_file = {}
    remaining_instances_candidate_solutions = {}
    out_inf_file = os.path.join(os.path.abspath(log_dir), out_inference_file)
    if os.path.exists(out_inf_file):
        problems_per_file[out_inf_file] = read_problems_list(out_inf_file)
    model_config = read_config(default_config_path())
    for instance in instances_to_process:
        instance_id = instance['instance_id']
        for solution in candidate_solutions.values():
            model_name = model_config[solution['model']]['model_name'] if solution['model'] in model_config else solution['model']
            patch_id = f"{model_name}_{solution['context']}_{solution['edit_style']}_{solution['temp']}_{solution['run_num']}"
            if check_patch_exists(problems_per_file.get(out_inf_file, out_inf_file), instance_id, patch_id, single_patch_eval=False, print_warning=False):
                continue
            repair_jobs.append((instance, solution))
            if instance_id not in remaining_instances_candidate_solutions:
                remaining_instances_candidate_solutions[instance_id] = {}
            remaining_instances_candidate_solutions[instance_id][len(remaining_instances_candidate_solutions[instance_id])+1] = solution
    
    logging.info(f"Processing {len(remaining_instances_candidate_solutions)} instances. Will run {len(repair_jobs)} repair jobs.")
    # Run all jobs in parallel using threads
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(process_single_instance, instance, repo_playground, dataset_name_or_path, candidate_solutions, loc_log_file_map, log_dir, out_inference_file)
                   for instance, candidate_solutions in remaining_instances_candidate_solutions.items()]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Running repair jobs"):
            try:
                future.result()
            except Exception as exc:
                logging.error(f"Exception during repair generation: {exc}")


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Generate candidate patches for instances')
    parser.add_argument('--instance_id', type=str, default='', 
                        help='Instance ID(s) to generate candidate patches for. Can be a single ID or comma-separated list of IDs. If not provided, all instances will be processed.')
    parser.add_argument('--repo_playground', type=str, default=f'{os.path.dirname(os.path.dirname(get_root_path()))}/repo_playground', 
                        help='Path to repository playground')
    parser.add_argument('--dataset_name_or_path', type=str, default='princeton-nlp/SWE-bench_Verified', 
                        help='Dataset name or path')
    parser.add_argument('--log_dir', type=str, default=f'{get_root_path()}/logs', 
                        help='Log directory')
    parser.add_argument('--out_inference_file', type=str, default='summary_inference.jsonl', 
                        help='Output inference file name')
    parser.add_argument('--num_workers', type=int, default=1, help='Number of parallel workers')

    return parser.parse_args()

def main():
    args = parse_arguments()
    candidate_solutions = get_default_candidate_solutions()
    run_patch_generation(
        instance_id=args.instance_id,
        repo_playground=args.repo_playground,
        dataset_name_or_path=args.dataset_name_or_path,
        log_dir=os.path.abspath(args.log_dir),
        out_inference_file=args.out_inference_file,
        num_workers=args.num_workers,
        candidate_solutions=candidate_solutions
    )


if __name__ == "__main__":
    main()