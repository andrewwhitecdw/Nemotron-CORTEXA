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
from concurrent.futures import ProcessPoolExecutor
import logging

from cortexa.utils.repo_foundary import create_repo_instance
logging.basicConfig(level=logging.INFO)
import os
import pickle
import time
import yaml
from tqdm import tqdm

from datasets import load_dataset

from cortexa.utils.util import get_root_path, write_jsonl, default_config_path
from cortexa.utils.graph import RepoGraph
from cortexa.localize.localize import LocalizeAgent, load_retrieval
from cortexa.evaluate.localization_eval import extract_localization_results, convert_entity_format, merge_entity_localization_results
from cortexa.localize.configs import get_default_entity_localization_model_config

CORTEXA_RETRIEVAL_F = f'{get_root_path()}/retrieval/files/cortexa_all_llmsummary_ordered_files.pickle'
RET_MAP = {
    'cortexa': CORTEXA_RETRIEVAL_F
}


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument("--repo_playground", type=str, default=f'{os.path.dirname(os.path.dirname(get_root_path()))}/repo_playground', help='Repo playground directory')
    parser.add_argument("--model_config", type=str, default=default_config_path(), help='Model config yaml file')
    parser.add_argument("--num_turns", type=int, default=5, help="Number of turns for running tree search")
    parser.add_argument("--target_set", type=str, default='verified', 
                        help="Dataset name")
    parser.add_argument("--instance_id", type=str, default='', help="Comma separated indices of instances to evaluate")
    parser.add_argument("--log_dir", type=str, default=f'{get_root_path()}/logs', 
                        help="Root log directory")
    parser.add_argument("--embed_results", type=str, default='', help="Name of the embedding results file, if not provided, will use the pre-computed file")
    parser.add_argument("--num_top_files", type=int, default=6, 
                        help="Number of top files to present to the agent")
    parser.add_argument("--max_tokens", type=int, default=1024, help="Max number of tokens in an LLM response")
    parser.add_argument("--use_summary", action="store_true", help="Use summarized issue description")
    parser.add_argument("--num_parallel", type=int, default=1, help="Parallel instances to evaluate")
    parser.add_argument("--run_id", type=int, default=1, help="Run ID")

    return parser.parse_args()


def read_config(config_f):
    with open(config_f, 'r') as f:
        config = yaml.safe_load(f)

    return config


def process_instance(task_input):
    """Use localization agent to solve one instance."""

    instance_idx, instance, log_dir, model_info, args = task_input
    instance_id = instance['instance_id']
    logging.info(f'Processing instance {instance_idx}: {instance_id}')
    instance_log_dir = os.path.join(log_dir, 'results', instance_id)
    data_f = os.path.join(instance_log_dir, 'data.pickle')
    if os.path.exists(data_f):
        return
    
    os.makedirs(instance_log_dir, exist_ok=True)
    try:
        repo_root = os.path.join(args.repo_playground, instance_id)

        # clone repo if not exists
        if not os.path.exists(repo_root):
            create_repo_instance(instance, repo_root)
            
        repo_graph = RepoGraph(repo_root)
        start_time = time.time()
        agent = LocalizeAgent(
            repo_graph,
            model_info=model_info,
            temperature=model_info['temperature'],
            max_tokens=args.max_tokens, 
            streaming=False
            )
        retrieval_f = f'{args.log_dir}/{args.embed_results}'
        if not os.path.exists(retrieval_f): 
            retrieval_f = RET_MAP['cortexa']
        top_files = load_retrieval(retrieval_f, instance_id=instance_id)

        # start search from top files from file retrieval
        agent.initialize(top_files, max_init_f=args.num_top_files)
        direct_prompt_res, agent_res, history = agent.localize(
            instance['problem_statement'], 
            max_turn=args.num_turns, 
            query_id=instance_id,
            task_type='bug_fix',
            use_summary=args.use_summary,
            )

        with open(data_f, 'wb') as f:
            pickle.dump({
                'direct_prompt_result': direct_prompt_res,
                'localization_agent_result': agent_res,
                'history': history
            }, f)

        # cache the repo graph
        # available as graph.pickle
        agent.repo_graph.to_pickle(instance_log_dir)

        end_time = time.time()
        logging.info(f'Instance {instance_idx}: {instance_id} evaluation time: {end_time - start_time}')
    except Exception as e:
        logging.error(f'Failed to evaluate instance {instance_idx}: {instance_id}')
        logging.exception(e)


def main():
    args = parse_arguments()
    num_parallel = args.num_parallel
    model_info_dict = read_config(args.model_config)
    for model_name, model_info in model_info_dict.items():
        if 'api_key_name' in model_info:
            model_info_dict[model_name]['api_key'] = os.environ[model_info['api_key_name']]

    if args.target_set == 'verified':
        dataset_name = 'princeton-nlp/SWE-bench_Verified'
    else:
        dataset_name = 'princeton-nlp/SWE-bench_Lite'
    dataset = load_dataset(dataset_name, split='test')
        
    instances_to_process = []
    if args.instance_id:
        if ',' in args.instance_id:
            ids_to_process = args.instance_id.split(',')
        else:
            ids_to_process = [args.instance_id]
        for instance in tqdm(dataset, desc="Loading dataset"):
            if instance['instance_id'] in ids_to_process:
                instances_to_process.append(instance)
        if not instances_to_process:
            logging.error(f"Instance(s) {args.instance_id} not found in dataset")
            return
    else:
        instances_to_process = list(dataset)

    ensemble_model_config = get_default_entity_localization_model_config()
    result_files = []
    # run entity localization for each model
    for model_idx, model_config in ensemble_model_config.items():
        model_name = model_config['model_name']
        log_dir = os.path.join(args.log_dir, f'{args.target_set}_{model_name}_temp{model_config["temperature"]}_cortexa_{args.num_turns}turns_run{args.run_id}')
        os.makedirs(log_dir, exist_ok=True)

        # only process unprocessed instances
        remain_indices = []
        for instance in instances_to_process:
            instance_id = instance['instance_id']
            instance_log_dir = os.path.join(log_dir, 'results', instance_id)
            data_f = os.path.join(instance_log_dir, 'data.pickle')
            if not os.path.exists(data_f):
                remain_indices.append(instance)

        copy_model_info = model_info_dict[model_name]
        copy_model_info['temperature'] = model_config['temperature']
        tasks = [(idx, instance, log_dir, copy_model_info, args) for idx, instance in enumerate(remain_indices)]

        with ProcessPoolExecutor(max_workers=num_parallel) as pool:
            list(tqdm(pool.map(process_instance, tasks), total=len(tasks)))

        # extract entity localization results and save them in jsonl files
        direct_prompt, localization_agent = extract_localization_results(log_dir)
        direct_prompt_f = os.path.join(log_dir, 'direct_prompt_entity.jsonl')
        localization_agent_f = os.path.join(log_dir, 'localization_agent_entity.jsonl')
        logging.info(f"Extracting entities for direct prompt results...")
        dp_convert = convert_entity_format(direct_prompt, os.path.join(log_dir, 'results'))
        logging.info(f"Extracting entities for localization agent results...")
        la_convert = convert_entity_format(localization_agent, os.path.join(log_dir, 'results'))
        write_jsonl(direct_prompt_f, dp_convert)
        write_jsonl(localization_agent_f, la_convert)
        # merge direct prompt and localization agent results
        merged_res = merge_entity_localization_results([direct_prompt_f, localization_agent_f])
        merged_f= os.path.join(log_dir, 'merged_entity.jsonl')
        write_jsonl(merged_f, merged_res)
        result_files.append(merged_f)
        logging.info(f"Logging directory: {log_dir}")
        logging.info(f"Wrote results in {os.path.basename(direct_prompt_f)}, {os.path.basename(localization_agent_f)}, and {os.path.basename(merged_f)}")

    # merge all results
    ensemble_res = merge_entity_localization_results(result_files)
    ensemble_f = os.path.join(args.log_dir, f'{args.target_set}_ensemble_entity.jsonl')
    write_jsonl(ensemble_f, ensemble_res)
    logging.info(f"Logging directory: {args.log_dir}")
    logging.info(f"Wrote ensemble results in {os.path.basename(ensemble_f)}")


if __name__ == "__main__":
    main()