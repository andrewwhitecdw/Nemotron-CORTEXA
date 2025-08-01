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

import os
import json
import time
import argparse
import logging
import multiprocessing as mp
from functools import partial
from typing import Dict, Any, Optional
from datasets import load_dataset
from tqdm import tqdm
import traceback
from cortexa.repair.repair_agent import (
    run_docker_eval,
    create_repair_agent
)
from cortexa.utils.util import (
    get_root_path, 
    read_problems, 
    write_jsonl, 
    create_patch_from_code
)
from cortexa.repair.configs import (
    get_default_test_gen_candidates, 
    get_default_loc_log_file_map
)
from cortexa.evaluate.eval_instance import extract_test_exit_code
from cortexa.utils.repo_foundary import create_instance_obj
from cortexa.evaluate.eval_util import generate_scripts

def get_context_file_id(context_type: str) -> str:
    """Get the context file ID based on context type."""
    if not context_type:
        return ''
    return 'file' if 'file' in context_type else context_type

def save_test_file(test_file: str, instance_id: str, test_script: str, raw_test_script: str) -> None:
    """Save test data to a JSON file."""
    with open(test_file, 'w') as f:
        json.dump({
            'instance_id': instance_id,
            'test_patch': [test_script],
            'raw_tests': [raw_test_script]
        }, f)

def process_eval_results(eval_data: Dict, instance_id: str, test_file: str) -> Optional[str]:
    """Process evaluation results and return test output if successful."""
    if instance_id not in eval_data or 'reproduction_tests_results' not in eval_data[instance_id]:
        os.remove(test_file)
        return "Skipping this test as no eval data is found."
        
    if extract_test_exit_code(eval_data[instance_id]) == [2]:
        return '[done]'
        
    os.remove(test_file)
    test_output = '\n'.join(result['test_output'] for result in eval_data[instance_id]['reproduction_tests_results'])
    return test_output

def run_test_gen_for_candidate(
    candidate: Dict[str, Any],
    instance: Dict[str, Any],
    repro_dir: str,
    dataset_name_or_path: str,
    loc_log_file_map: Dict[str, str],
    repo_playground: str,
    log_dir: str,
    max_rounds: int = 3,
    out_inference_file: str = 'summary_test_gen.jsonl',
    singularity_base_dir: str = f'{os.path.dirname(os.path.dirname(get_root_path()))}/singularity_images'
) -> None:
    """Run test generation process for a given solution."""
    logging.info(
        f'Creating test generation agent for {candidate["model"]} with context {candidate["context"]}...')
    repair_agent = create_repair_agent(solution=candidate, 
                                       repo_playground=repo_playground, 
                                       log_dir=log_dir, 
                                       out_inference_file=out_inference_file)
    raw_test_script = ''
    test_output = ''
    early_exit = False
    instance_id = instance['instance_id']
    test_file = f"{repro_dir}/{instance['instance_id']}_reproduction.json"
    
    for i in range(max_rounds):
        logging.info(f'Running test generation round {i+1} for {instance_id}...')
        revise_test = bool(raw_test_script)
        
        test_scripts = repair_agent.test_gen(
            instance=instance,
            context_file_or_data=loc_log_file_map.get(get_context_file_id(candidate['context']), ''),
            context_type=candidate['context'],
            temperature=candidate['temp'],
            run_num=candidate['run_num'],
            revise_test=revise_test,
            test_script=raw_test_script,
            test_output=test_output
        )
        
        if not test_scripts:
            logging.warning('No test scripts generated. Retrying!')
            continue
        
        first_result = test_scripts[list(test_scripts.keys())[0]]
        if not first_result:
            logging.warning('No test scripts generated. Retrying!')
            continue
        
        test_script = first_result['test_script'][-1]
        raw_test_script = first_result['raw_test_scripts'][-1]
        
        if not raw_test_script:
            logging.warning('No test scripts generated. Retrying!')
            continue
            
        save_test_file(test_file, instance['instance_id'], test_script, raw_test_script)
        
        logging.info('Running the reproduction test...')
        out_eval_file = f"{repro_dir}/{instance['instance_id']}_eval.jsonl"
        if os.path.exists(out_eval_file):
            os.remove(out_eval_file)
            
        run_docker_eval(
            work_dir=get_root_path(),
            instance_id=instance['instance_id'],
            out_inf_file='',
            out_eval_file=os.path.abspath(out_eval_file),
            patch_id='',
            mode='repro',
            dataset_name_or_path=dataset_name_or_path,
            dataset_info_file=os.path.join(os.path.abspath(log_dir), 'dataset_info.json'),
            hostname='draco-oci-login-03.cm.cluster',
            repro_test_dir=os.path.abspath(repro_dir),
            singularity_base_dir=singularity_base_dir
        )
        
        max_time = 30 * 60
        start_t = time.time()
        while True:
            if time.time() - start_t > max_time:
                early_exit = True
                os.remove(test_file)
                logging.warning('Test generation timed out!')
                break
                
            time.sleep(5)
            if os.path.exists(out_eval_file):
                eval_data = read_problems(out_eval_file)
                test_output = process_eval_results(eval_data, instance['instance_id'], test_file)
                if test_output == '[done]':
                    early_exit = True
                break
                
        if os.path.exists(out_eval_file):
            os.remove(out_eval_file)
            
        if early_exit:
            logging.info('Test generation is done!')
            break

def merge_reproduction_tests(repro_test_dir: str, candidates: Dict[str, Dict], instance_id: str) -> None:
    """Merge reproduction tests from multiple candidates into a single file."""
    repro_target_dir = f"{repro_test_dir}/merged"
    os.makedirs(repro_target_dir, exist_ok=True)
    repro_file = f'{repro_target_dir}/{instance_id}_reproduction.json'
    
    formatted_tests, raw_tests, test_map = [], [], {}
    if os.path.exists(repro_file):
        repro_content = read_problems(repro_file)
        formatted_tests = repro_content[instance_id]['test_patch']
        raw_tests = repro_content[instance_id]['raw_tests']
        test_map = repro_content[instance_id]['test_map']
    
    unique_tests = set(raw_tests)
    prev_idx = len(formatted_tests)
    
    for candidate in candidates.values():
        model_name = candidate['model']
        test_file = f"{repro_test_dir}/{model_name}_context_issue{candidate['context']}_temp{candidate['temp']}_{candidate['run_num']}/{instance_id}_reproduction.json"
        if os.path.exists(test_file):
            test = read_problems(test_file)[instance_id]['raw_tests'][-1]
            if 'import sys' in test and test not in unique_tests:
                unique_tests.add(test)
                prev_idx += 1
                formatted_tests.append(create_patch_from_code(test, prev_idx))
                raw_tests.append(test)
                test_map[prev_idx] = f"{model_name}_context_issue{candidate['context']}_temp{candidate['temp']}_{candidate['run_num']}"
    
    if not formatted_tests:
        logging.warning('No tests found for this instance!')
        return
    
    write_jsonl(repro_file, {
        instance_id: {
            'instance_id': instance_id,
            'test_patch': formatted_tests,
            'raw_tests': raw_tests,
            'test_map': test_map
        }
    })

def generate_reproduction_tests(
    instance: Dict[str, Any],
    repo_playground: str,
    dataset_name_or_path: str,
    log_dir: str,
    repro_test_dir: str = None,
    test_gen_candidates: Dict[str, Dict] = None,
    loc_log_file_map: Dict[str, str] = None,
    max_rounds: int = 3,
    out_inference_file: str = 'summary_test_gen.jsonl',
    singularity_base_dir: str = f'{os.path.dirname(os.path.dirname(get_root_path()))}/singularity_images'
) -> None:
    """Main function to generate reproduction tests for a given instance."""
    if not repro_test_dir:
        repro_test_dir = f'{os.path.dirname(os.path.dirname(get_root_path()))}/reproduction_tests'

    instance_obj = create_instance_obj(instance, repo_playground=repo_playground, dataset_name=dataset_name_or_path)
    instance = instance_obj.instance
    instance_id = instance['instance_id']
    instance['repo_playground'] = repo_playground

    for candidate in test_gen_candidates.values():
        model_name = candidate['model']
        repro_dir = f"{repro_test_dir}/{model_name}_context_issue{candidate['context']}_temp{candidate['temp']}_{candidate['run_num']}"
        os.makedirs(repro_dir, exist_ok=True)
        if os.path.exists(f"{repro_dir}/{instance['instance_id']}_reproduction.json"):
            continue
        try:
            run_test_gen_for_candidate(candidate=candidate, 
                                instance=instance, 
                                repro_dir=repro_dir, 
                                dataset_name_or_path=dataset_name_or_path, 
                                loc_log_file_map=loc_log_file_map, 
                                repo_playground=repo_playground,
                                log_dir=log_dir,
                                max_rounds=max_rounds,
                                out_inference_file=out_inference_file,
                                singularity_base_dir=singularity_base_dir)
        except Exception as e:
            logging.error(f"Error running test generation for {instance_id} with candidate {candidate}: {e}")
            logging.error(traceback.format_exc())
            continue
    
    merge_reproduction_tests(repro_test_dir, test_gen_candidates, instance_id)
    
    
def process_single_instance(instance, repo_playground, dataset_name_or_path, test_gen_candidates, loc_log_file_map, log_dir, out_inference_file, max_rounds, repro_test_dir, singularity_base_dir):
    generate_reproduction_tests(
        instance=instance,
        repo_playground=repo_playground,
        dataset_name_or_path=dataset_name_or_path,
        test_gen_candidates=test_gen_candidates,
        loc_log_file_map=loc_log_file_map,
        log_dir=log_dir,
        max_rounds=max_rounds,
        out_inference_file=out_inference_file,
        repro_test_dir=repro_test_dir,
        singularity_base_dir=singularity_base_dir
    )

def run_test_generation(
    instance_id: str = '',
    repo_playground: str = f'{os.path.dirname(os.path.dirname(get_root_path()))}/repo_playground',
    dataset_name_or_path: str = 'princeton-nlp/SWE-bench_Verified',
    max_rounds: int = 3,
    log_dir: str = None,
    out_inference_file: str = 'summary_test_gen.jsonl',
    repro_test_dir: str = None,
    num_workers: int = 1,
    singularity_base_dir: str = f'{os.path.dirname(os.path.dirname(get_root_path()))}/singularity_images'
):
    """Orchestrate test generation for multiple instances, callable from other scripts."""
    if log_dir is None:
        log_dir = f'{get_root_path()}/logs'
    test_gen_candidates = get_default_test_gen_candidates()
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
    
    for instance in tqdm(instances_to_process, desc="Generating eval scripts"):
        generate_scripts(instance, f'{os.path.dirname(os.path.dirname(get_root_path()))}/eval_scripts')

    logging.info(f"Processing {len(instances_to_process)} instances")
    if num_workers == 1:
        for instance in tqdm(instances_to_process, desc="Processing instances"):
            process_single_instance(
                instance=instance,
                repo_playground=repo_playground,
                dataset_name_or_path=dataset_name_or_path,
                test_gen_candidates=test_gen_candidates,
                loc_log_file_map=loc_log_file_map,
                log_dir=log_dir,
                out_inference_file=out_inference_file,
                max_rounds=max_rounds,
                repro_test_dir=repro_test_dir,
                singularity_base_dir=singularity_base_dir
            )
    else:
        process_func = partial(
            process_single_instance,
            repo_playground=repo_playground,
            dataset_name_or_path=dataset_name_or_path,
            test_gen_candidates=test_gen_candidates,
            loc_log_file_map=loc_log_file_map,
            log_dir=log_dir,
            out_inference_file=out_inference_file,
            max_rounds=max_rounds,
            repro_test_dir=repro_test_dir,
            singularity_base_dir=singularity_base_dir
        )
        
        with mp.Pool(processes=num_workers) as pool:
            for _ in tqdm(pool.imap_unordered(process_func, instances_to_process), 
                         total=len(instances_to_process), desc="Processing instances"):
                pass

def parse_arguments():
    """Parse command line arguments for reproduction test generation."""
    parser = argparse.ArgumentParser(description='Generate reproduction tests for a given instance')
    parser.add_argument('--instance_id', type=str, default='', help='Instance ID to generate tests for')
    parser.add_argument('--repo_playground', type=str, default=f'{os.path.dirname(os.path.dirname(get_root_path()))}/repo_playground', 
                        help='Path to repository playground')
    parser.add_argument('--dataset_name_or_path', type=str, default='princeton-nlp/SWE-bench_Verified', 
                        help='Dataset name or path')
    parser.add_argument('--max_rounds', type=int, default=3, 
                        help='Maximum number of test generation rounds')
    parser.add_argument('--log_dir', type=str, default=f'{get_root_path()}/logs', 
                        help='Log directory')
    parser.add_argument('--repro_test_dir', type=str, default=f'{os.path.dirname(os.path.dirname(get_root_path()))}/reproduction_tests', 
                        help='Base directory for reproduction tests')
    parser.add_argument('--out_inference_file', type=str, default='summary_test_gen.jsonl', 
                        help='Output inference file name')
    parser.add_argument('--num_workers', type=int, default=1, help='Number of parallel workers')
    parser.add_argument('--singularity_base_dir', type=str, default=f'{os.path.dirname(os.path.dirname(get_root_path()))}/singularity_images', help='Singularity base directory')
    return parser.parse_args()


def main():
    args = parse_arguments()
    dataset = load_dataset(args.dataset_name_or_path, split='test')
    dataset_info_file = os.path.join(os.path.abspath(args.log_dir), 'dataset_info.json')
    os.makedirs(os.path.dirname(dataset_info_file), exist_ok=True)
    with open(dataset_info_file, 'w') as f:
        json.dump({inst['instance_id']: inst for inst in dataset}, f)
    run_test_generation(
        instance_id=args.instance_id,
        repo_playground=args.repo_playground,
        dataset_name_or_path=args.dataset_name_or_path,
        max_rounds=args.max_rounds,
        log_dir=os.path.abspath(args.log_dir),
        repro_test_dir=args.repro_test_dir,
        out_inference_file=args.out_inference_file,
        num_workers=args.num_workers,
        singularity_base_dir=args.singularity_base_dir
    )

if __name__ == '__main__':
    main()
