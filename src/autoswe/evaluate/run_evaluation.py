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
from autoswe.repair.repair_agent import run_docker_eval
from autoswe.repair.configs import get_default_candidate_solutions
from autoswe.utils.util import (
    get_root_path, 
    read_problems_list, 
    command_exists, 
    read_config, 
    default_config_path
)
from autoswe.repair.repair_gen import run_patch_generation
from autoswe.repair.repro_test_gen import run_test_generation
from datasets import load_dataset
from tqdm import tqdm
import time
import os
import json
from autoswe.evaluate.eval_instance import check_patch_exists
from autoswe.evaluate.eval_util import generate_scripts
import concurrent.futures
import multiprocessing as mp
mp.set_start_method('spawn', force=True) 
# Configure logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(levelname)s - %(message)s')

def eval_task(instance, solution, mode, eval_file_name, out_inf_file, repro_test_dir, model_config, args):
    instance_id = instance['instance_id']
    model_name = model_config[solution['model']]['model_name'] if solution['model'] in model_config else solution['model']
    patch_id = f"{model_name}_{solution['context']}_{solution['edit_style']}_{solution['temp']}_{solution['run_num']}"
    if args.single_patch_eval:
        patch_id = 'single_patch'
    out_eval_file = os.path.join(os.path.abspath(args.log_dir), eval_file_name)
    dataset_info_file = os.path.join(os.path.abspath(args.log_dir), args.dataset_info_file)
    logging.info(f'Running evaluation for instance {instance_id}, patch {patch_id} in {mode} mode')
    run_docker_eval(
        work_dir=get_root_path(),
        instance_id=instance_id,
        out_inf_file=out_inf_file,
        out_eval_file=out_eval_file,
        patch_id=patch_id,
        mode=mode,
        dataset_name_or_path=args.dataset_name_or_path,
        hostname=args.hostname,
        repro_test_dir=repro_test_dir,
        dataset_info_file=dataset_info_file,
        singularity_base_dir=args.singularity_base_dir
    )
    time.sleep(1)
    
def patch_gen_thread(args, out_inf_file, candidate_solutions):
    logging.info("Starting patch generation (repair_gen.py)...")
    run_patch_generation(
        instance_id=args.instance_id,
        repo_playground=args.repo_playground,
        dataset_name_or_path=args.dataset_name_or_path,
        log_dir=os.path.abspath(args.log_dir),
        out_inference_file=os.path.basename(out_inf_file),
        num_workers=args.num_workers_patch_gen,
        candidate_solutions=candidate_solutions
    )
    logging.info("Patch generation completed successfully")
    
def test_gen_thread(args, out_testgen_file, repro_test_dir):
    logging.info("Starting test generation (repro_test_gen.py)...")
    run_test_generation(
        instance_id=args.instance_id,
        repo_playground=args.repo_playground,
        dataset_name_or_path=args.dataset_name_or_path,
        max_rounds=args.max_rounds,
        log_dir=os.path.abspath(args.log_dir),
        out_inference_file=os.path.basename(out_testgen_file),
        num_workers=args.num_workers_test_gen,
        repro_test_dir=repro_test_dir,
        singularity_base_dir=args.singularity_base_dir
    )
    logging.info("Test generation completed successfully")


def parse_arguments():
    parser = argparse.ArgumentParser(description='Run evaluation for candidate solutions on one or more instances')
    parser.add_argument('--dataset_name_or_path', type=str, default='princeton-nlp/SWE-bench_Verified', help='Dataset name or path')
    parser.add_argument('--repo_playground', type=str, default=f'{os.path.dirname(os.path.dirname(get_root_path()))}/repo_playground', help='Directory to store the repo codebase')
    parser.add_argument('--instance_id', type=str, default='', help='Instance ID(s) to evaluate. Can be a single ID or comma-separated list of IDs. If not set, runs on all.')
    parser.add_argument('--hostname', type=str, default='draco-oci-login-03.cm.cluster', help='Hostname for SSH job submission')
    parser.add_argument('--repro_test_dir', type=str, default=None, help='Directory for reproduction tests (default: auto)')
    parser.add_argument('--modes', type=str, default='eval,repro,regre', help='Comma-separated list of evaluation modes to run (default: eval,repro,regre)')
    parser.add_argument('--run_patch_generation', action='store_true', help='If set, run patch generation (repair_gen.py) before evaluation')
    parser.add_argument('--run_test_generation', action='store_true', help='If set, run test generation (repro_test_gen.py) before evaluation')
    parser.add_argument('--log_dir', type=str, default=f'{get_root_path()}/logs', help='Log directory')
    parser.add_argument('--num_workers_patch_gen', type=int, default=1, help='Number of parallel workers for patch generation')
    parser.add_argument('--num_workers_test_gen', type=int, default=1, help='Number of parallel workers for test generation')
    parser.add_argument('--num_workers_eval', type=int, default=4, help='Number of parallel workers for evaluation')
    parser.add_argument('--max_rounds', type=int, default=3, help='Maximum number of test generation rounds (for test generation)')
    parser.add_argument('--out_inference_file', type=str, default='summary_inference.jsonl', help='Output inference file name for patch generation')
    parser.add_argument('--out_testgen_file', type=str, default='summary_test_gen.jsonl', help='Output inference file name for test generation')
    parser.add_argument('--dataset_info_file', type=str, default='dataset_info.json', help='Dataset stored in a json file')
    parser.add_argument('--single_patch_eval', action='store_true', 
                        help='If set, run evaluation for a single patch. Otherwise, run evaluation for all candidate patches. Should be used when only one patch needs to be evaluated.')
    parser.add_argument('--singularity_base_dir', type=str, default=f'{os.path.dirname(os.path.dirname(get_root_path()))}/singularity_images', help='Singularity base directory')
    return parser.parse_args()

def main():
    args = parse_arguments()
    logging.info("Starting the evaluation process")
    candidate_solutions = get_default_candidate_solutions()
    work_dir = get_root_path()
    dataset = load_dataset(args.dataset_name_or_path, split='test')
    dataset_info_file = os.path.join(os.path.abspath(args.log_dir), args.dataset_info_file)
    os.makedirs(os.path.dirname(dataset_info_file), exist_ok=True)
    with open(dataset_info_file, 'w') as f:
        json.dump({inst['instance_id']: inst for inst in dataset}, f)
    

    # Parse modes
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    logging.info(f"Running evaluation modes: {modes}")

    # Select instances
    instances_to_process = []
    if args.instance_id:
        ids_to_process = args.instance_id.split(',') if ',' in args.instance_id else [args.instance_id]
        for instance in tqdm(dataset, desc="Loading dataset"):
            if instance['instance_id'] in ids_to_process:
                instances_to_process.append(instance)
        if not instances_to_process:
            logging.error(f"Instance(s) {args.instance_id} not found in dataset")
            return
    else:
        instances_to_process = list(dataset)
    logging.info(f"Processing {len(instances_to_process)} instances")

    if args.repro_test_dir is None:
        repro_test_dir = f"{os.path.dirname(os.path.dirname(work_dir))}/reproduction_tests/merged"
    else:
        repro_test_dir = os.path.abspath(args.repro_test_dir)
        
    out_inf_file = os.path.join(os.path.abspath(args.log_dir), args.out_inference_file)
    out_testgen_file = os.path.join(os.path.abspath(args.log_dir), args.out_testgen_file)
                
    # Parallel or sequential generation
    threads = []
    if args.run_patch_generation:
        t_patch = mp.Process(target=patch_gen_thread, args=(args, out_inf_file, candidate_solutions))
        t_patch.daemon = False
        threads.append(t_patch)
    if args.run_test_generation:
        t_test = mp.Process(target=test_gen_thread, args=(args, out_testgen_file, repro_test_dir))
        t_test.daemon = False
        threads.append(t_test)
    # Start threads
    for t in threads:
        t.start()
    # Wait for all to finish
    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        print("Keyboard interrupt received")
        for t in threads:
            t.terminate()
    
    if args.run_patch_generation or args.run_test_generation:   
        logging.info("All generation threads completed")
    logging.info(f"Using reproduction test directory: {repro_test_dir}")

    # Only start evaluation after generation steps are done

    # Generate scripts for all instances first (to avoid race conditions)
    for instance in tqdm(instances_to_process, desc="Generating eval scripts"):
        generate_scripts(instance, f'{os.path.dirname(os.path.dirname(get_root_path()))}/eval_scripts')

    # Prepare all (instance, solution, mode) combinations to evaluate
    eval_jobs = []
    remaining_instances = set()
    problems_per_file = {}
    if os.path.exists(out_inf_file):
        problems_per_file[out_inf_file] = read_problems_list(out_inf_file)
    
    singularity_run = command_exists('singularity')
    file_tag = ''
    if singularity_run:
        file_tag = '_singularity'
    model_config = read_config(default_config_path())
    for instance in instances_to_process:
        instance_id = instance['instance_id']
        for solution in candidate_solutions.values():
            model_name = model_config[solution['model']]['model_name'] if solution['model'] in model_config else solution['model']
            patch_id = f"{model_name}_{solution['context']}_{solution['edit_style']}_{solution['temp']}_{solution['run_num']}"
            if args.single_patch_eval:
                patch_id = 'single_patch'
            if not check_patch_exists(problems_per_file.get(out_inf_file, out_inf_file), instance_id, patch_id, single_patch_eval=args.single_patch_eval, print_warning=False):
                continue
            for mode in modes:
                out_eval_file = os.path.join(os.path.abspath(args.log_dir), f'summary_{mode}{file_tag}.jsonl')
                if os.path.exists(out_eval_file) and out_eval_file not in problems_per_file:
                    problems_per_file[out_eval_file] = read_problems_list(out_eval_file)
                if check_patch_exists(problems_per_file.get(out_eval_file, out_eval_file), instance_id, patch_id, print_warning=True):
                    continue
                eval_jobs.append((instance, solution, mode, os.path.basename(out_eval_file)))
                remaining_instances.add(instance_id)
            if args.single_patch_eval:
                break

    logging.info(f'Running {len(eval_jobs)} evaluation jobs for {len(remaining_instances)} instances.')
    # Run all jobs in parallel using threads
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_workers_eval if hasattr(args, 'num_workers_eval') else 4) as executor:
        with tqdm(total=len(eval_jobs), desc="Evaluation progress") as pbar:
            futures = [executor.submit(eval_task, instance, solution, mode, out_eval_file, out_inf_file, repro_test_dir, model_config, args)
                    for instance, solution, mode, out_eval_file in eval_jobs]
            for future in tqdm(concurrent.futures.as_completed(futures)):
                try:
                    future.result() 
                except Exception as exc:
                    logging.error(f"Exception during evaluation: {exc}")
                finally:
                    pbar.update(1)
    logging.info("Evaluation process completed")

if __name__ == "__main__":
    main()