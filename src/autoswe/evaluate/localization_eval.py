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

import ast
from collections import defaultdict
import json
import os
import time
from multiprocessing import Pool
import re
import pickle
import logging
import argparse
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from datasets import load_dataset
import traceback
from tqdm import tqdm

from autoswe.utils.util import stream_jsonl, write_jsonl, get_root_path, read_problems, read_jsonl
from autoswe.utils.graph import RepoGraph
from autoswe.localize.localize import LocalizeAgent, load_retrieval

from autoswe.evaluate.extract_oracle import parse_diff_for_filenames_and_lines_and_new_entities
from autoswe.utils.preprocess_input import get_edited_entities_name
from autoswe.utils.repo_foundary import create_instance_obj

logging.basicConfig(level=logging.INFO)

CORTEXA_RETRIEVAL_F = f'{get_root_path()}/retrieval/files/cortexa_all_llmsummary_ordered_files.pickle'
RET_MAP = {
    'cortexa': CORTEXA_RETRIEVAL_F
}
REPO_DIR = f'{os.path.dirname(os.path.dirname(get_root_path()))}/repo_playground'
REPO_GRAPH_DIR = f'{get_root_path()}/repo_graphs'


def parse_model_info(string):
    """Parse a string representation of a dictionary."""

    try:
        # First try to parse as JSON
        return json.loads(string)
    except json.JSONDecodeError:
        try:
            # If JSON fails, try Python literal evaluation
            return ast.literal_eval(string)
        except:
            return string


def format_code_dict(code_dict):
    """Return a str repr of a code dict."""

    snippets = []
    snippet_digests = []
    for command, value in code_dict.items():
        if not value:
            snippet = f'{command} did not return any code snippet. It is likely that you made mistakes in your query by specifying a wrong file name or entity name. Please correct them if you want to execute this command.'
            snippet_digest = snippet
            snippets.append(snippet)
            snippet_digests.append(snippet_digest)
        else:
            snippet = ''
            snippet_digest = ''
            for f_name, codes in value.items():
                if f_name == 'error':
                    snippet += codes[0]
                    snippet += codes[0]
                else:
                    snippet += f'file: {f_name}' + '\n' + '\n'.join([x.text for x in codes])
                    snippet_digest += f'file: {f_name}' + '\n' + '\n'.join([x.summary for x in codes])
            snippets.append(f'{command} returned the following code\n{snippet}')
            snippet_digests.append(f'{command} returned the following code\n{snippet_digest}')

    code_snippets = '\n'.join(snippets)
    code_snippets_digest = '\n'.join(snippet_digests)
    
    return code_snippets_digest


def print_localization_history(history):
    """Return a string repr of a localizatioin history containing model response and code context.
    """

    history_str = []
    for idx, content in history.items():
        history_str.append(f'Turn {idx}')
        code_dict = content['context']
        if code_dict:
            context_summary = format_code_dict(code_dict)
            history_str.append(context_summary)
        else:
            history_str.append('No code context')

        history_str.append(content['response'].content)

    print('\n'.join(history_str))


def print_history(instance_id, log_dir):
    data_f = os.path.join(log_dir, 'results', instance_id, 'data.pickle')
    with open(data_f, 'rb') as f:
        data = pickle.load(f)

    history_str = print_localization_history(data['history'])
    print(history_str)


def read_entity_file(entity_file):
    """Return a dict with instance id as key and a list of entities as value."""

    oracle_entities = {}
    for instance_oracle in stream_jsonl(entity_file):
        instance_id = instance_oracle['instance_id']
        entity_res = []
        content_map = instance_oracle['content_map']
        for fname, entities in content_map.items():
            if entities == 'ALL':
                entity_res.append((fname, 'ALL'))
            else:
                class_entities = entities.get('classes', {})
                func_entities = entities.get('functions', [])
                for class_name, value in class_entities.items():
                    if value == 'ALL':
                        entity_res.append((fname, class_name))
                    else:
                        for method in value['methods']:
                            entity_res.append((fname, f'{class_name}.{method}'))

                for func_name in func_entities:
                    entity_res.append((fname, func_name))

        oracle_entities[instance_id] = entity_res[:]

    return oracle_entities


def parse_end_command(command):
    pattern = r'<end>(.*?)</end>'
    matches = re.findall(pattern, command, re.DOTALL)
    if not matches:
        return None
    
    match = matches[0]
    match_items = match.split(',')
    if len(match_items) == 2:
        file_name = match_items[0].strip()
        entity_name = match_items[1].strip()
    else:
        file_name = match_items[0].strip()
        entity_name = 'ALL'

    return (file_name, entity_name)


def get_end_entity(log_file):
    """Parse the end code_dict for <end> commands.
    
    Return a list of entities.
    """

    with open(log_file, 'rb') as f:
        data = pickle.load(f)

    code_dict = data['code_dict']
    entity_lst = []
    for command in code_dict:
        entity = parse_end_command(command)
        if entity:
            entity_lst.append(entity)

    return list(set(entity_lst))


def read_code_dict_entity(code_dict, include_commands=False):
    entity_lst = []
    for command, value in code_dict.items():
        if command == 'reason':
            continue

        if value:
            for fname, codes in value.items():
                if fname == 'error':
                    continue
                
                for code in codes:
                    # class method
                    if code.class_name and code.name != code.class_name:
                        entity_name = f'{code.class_name}.{code.name}'
                    else:
                        # function, class, or variable
                        entity_name = code.name

                entity_lst.append((fname, entity_name))
        elif include_commands:
            entity = parse_end_command(command)
            if not entity:
                continue

            file_name, entity_name = entity
            entity_parts = entity_name.split('.')
            # back up a level for entity
            # class/function -> file
            # method -> class
            if len(entity_parts) == 1:
                entity_lst.append((file_name, 'ALL'))
            else:
                entity_lst.append((file_name, entity_parts[0]))

    return list(set(entity_lst))


def get_codesnippet_entity(log_file, include_commands=False):
    """Parse the direct prompt and localization agent code snippets for entities.
    
    Direct prompt contains results after the first turn.
    Localization agent contains results after the last turn.
    If include_commands = True, also parse entities in the commands that have empty values.
    Perform a level backup on the entity, because sometimes the agent can end up proposing
    a new function or method.

    Return a list of entities.
    """    

    with open(log_file, 'rb') as f:
        data = pickle.load(f)

    direct_prompt = data['direct_prompt_result']
    localization_agent = data['localization_agent_result']
    return {'direct_prompt': read_code_dict_entity(direct_prompt, include_commands),
            'localization_agent': read_code_dict_entity(localization_agent, include_commands)
            }


def get_history_entity(log_file):
    with open(log_file, 'rb') as f:
        data = pickle.load(f)

    code_history = data['history']
    entity_lst = []

    for idx, turn_data in code_history.items():
        entity_lst.extend(read_code_dict_entity(turn_data['context'], include_commands=False))
            
    return list(set(entity_lst))


def read_log_file(log_file, entity_source):
    """Process a localization log file.
    
    Return a list of entities (file_name, entity_name).
    """

    if not os.path.exists(log_file):
        return []
    
    # extract entities from <end> commands
    if entity_source == 'command':
        entities = get_end_entity(log_file)
    elif entity_source == 'code':
        # extract entities from returned CodeSnippets
        entities = get_codesnippet_entity(log_file, include_commands=False)
    elif entity_source == 'history':
        entities = get_history_entity(log_file)
    else:
        raise ValueError(f'Unknown entity source: {entity_source}')

    return {entity_source: entities}


def parse_swebench_instance(instance_id, patch, dataset_name):
    try:
        instance_obj = create_instance_obj(instance_id, REPO_DIR, dataset_name)
        content_map = get_edited_entities_name(
            parse_diff_for_filenames_and_lines_and_new_entities(
                instance_obj, 
                patch), 
                instance_obj)
        return content_map
    except Exception as e:
        logging.error(f'Parse instance {instance_id} result failed.')
        logging.error(str(e))
        logging.error(traceback.format_exc())
        return {}
    finally:
        logging.info(f'Finished parsing instance {instance_id}')


def parse_swebench_submission_entity(pred_jsonl):
    """Parse submission files for edit locations."""

    if 'lite' in pred_jsonl:
        dataset_name = 'princeton-nlp/SWE-bench_Lite'
    else:
        dataset_name = 'princeton-nlp/SWE-bench_Verified'

    instance_content_map = {}
    tasks = []
    for instance_result in stream_jsonl(pred_jsonl):
        model_patch = instance_result['model_patch']
        instance_id = instance_result['instance_id']
        tasks.append((instance_id, model_patch, dataset_name))

    with Pool(processes=16) as pool:
        content_map_results = pool.starmap(parse_swebench_instance, tasks)

    for task, result in zip(tasks, content_map_results):
        instance_id = task[0]
        instance_content_map[instance_id] = {
            'instance_id': instance_id,
            'content_map': result
        }

    write_jsonl(os.path.join(os.path.dirname(pred_jsonl), 'instance_content_map_entity.jsonl'), 
                instance_content_map)


def ensemble_runs(run_dirs, entity_source):
    """Combine entity results from multiple runs."""

    log_entities = {}

    for run_dir in run_dirs:
        run_dir = os.path.join(run_dir, 'results')
        for instance_dir in os.listdir(run_dir):
            instance_log_file = os.path.join(run_dir, instance_dir, 'data.pickle')
            if not os.path.exists(instance_log_file):
                continue
            
            log_res = read_log_file(instance_log_file, entity_source) 
            if instance_dir not in log_entities:
                log_entities[instance_dir] = log_res
            else:           
                log_entities[instance_dir].extend(log_res)

    for k, v in log_entities.items():
        log_entities[k] = list(set(v))

    return log_entities


def save_ensemble_runs(run_dirs, entity_source, repo_graph_dir, save_dir, save_name):
    log_entities = ensemble_runs(run_dirs, entity_source)
    json_f = os.path.join(save_dir, f'{save_name}.json')
    with open(json_f, 'w') as f:
        json.dump(log_entities, f)

    out_f = os.path.join(save_dir, f'format_{save_name}.jsonl')
    convert_entity_format(json_f, repo_graph_dir, out_f)


def merge_content_maps(file_dicts):
    merged_dict = defaultdict(lambda: {'classes': defaultdict(lambda: {'methods': []}), 'functions': []})

    for file_dict in file_dicts:
        for file_name, content in file_dict.items():
            if file_name in merged_dict and merged_dict[file_name] == 'ALL':
                continue
            if content == 'ALL':
                merged_dict[file_name] = content
                continue
            # Merge classes
            for class_name, class_content in content.get('classes', {}).items():
                if class_content == 'ALL': 
                    merged_dict[file_name]['classes'][class_name] = class_content
                    continue
                if class_name in merged_dict[file_name]['classes']:
                    if merged_dict[file_name]['classes'][class_name] == 'ALL': 
                        continue
                    merged_dict[file_name]['classes'][class_name]['methods'].extend(class_content['methods'])
                    merged_dict[file_name]['classes'][class_name]['methods'] = list(set(merged_dict[file_name]['classes'][class_name]['methods']))
                else:
                    merged_dict[file_name]['classes'][class_name] = class_content
            
            # Merge functions
            merged_dict[file_name]['functions'].extend(content.get('functions', []))
            merged_dict[file_name]['functions'] = list(set(merged_dict[file_name]['functions']))

    return merged_dict


def merge_entity_localization_results(file_lst):
    res_lst = [read_problems(f) for f in file_lst]
    instance_ids = []
    for res in res_lst:
        res_ids = list(res.keys())
        for instance_id in res_ids:
            if instance_id not in instance_ids:
                instance_ids.append(instance_id)

    merged_res = {}
    for instance_id in instance_ids:
        instance_dicts = [res[instance_id]['content_map'] for res in res_lst if instance_id in res]
        merged_dict = merge_content_maps(instance_dicts)
        merged_res[instance_id] = {'instance_id': instance_id,
                                   'content_map': merged_dict}
        
    return merged_res



def eval_localization(entity_file, oracle_file):
    """Evaluate localization accuracy.
    
    Return two types of metrics: the first is exact match, the second is when the returned set 
    is a superset of the oracle.

    entity_file is a jsonl file with each line an instance entities.
    oracle_file is a jsonl file with each line an instance oracle entities.
    """

    log_dir = os.path.join(log_dir, 'results')
    oracle_entities = read_entity_file(oracle_file)
    log_entities = read_entity_file(entity_file)
    # collect how many turns the localization agent takes
    turns = {}
    empty_log = []

    for instance_id, val in log_entities.items():
        if not val:
            empty_log.append(instance_id)

    entity_result, file_result = compute_match_metric(log_entities, oracle_entities)

    return entity_result, file_result, empty_log, turns


def extract_localization_results(log_dir):
    """Extract entity localization results from a log_dir."""

    log_dir = os.path.join(log_dir, 'results')
    direct_prompt_entities = {}
    agent_entities = {}

    for instance_dir in os.listdir(log_dir):
        instance_log_file = os.path.join(log_dir, instance_dir, 'data.pickle')
        if not os.path.exists(instance_log_file):
            continue
        else:
            try:
                log_res = read_log_file(instance_log_file, 'code')
                direct_prompt_entities[instance_dir] = log_res['code']['direct_prompt']
                agent_entities[instance_dir] = log_res['code']['localization_agent']
            except Exception as e:
                logging.error(f'reading instance {instance_dir} log file failed due to {repr(e)}')

    return direct_prompt_entities, agent_entities


def compute_match_metric(log_entities, oracle_entities):

    entity_result = {}
    file_result = {}

    for instance_id in log_entities:
        if instance_id not in oracle_entities:
            continue
        oracles = oracle_entities[instance_id]
        locs = log_entities[instance_id]

        if entity_match(oracles, locs):
            entity_result[instance_id] = 'exact'
        elif entity_include(oracles, locs):
            entity_result[instance_id] = 'include'
        else:
            entity_result[instance_id] = 'fail'

        oracle_files = set([x[0] for x in oracles])
        loc_files = set([x[0] for x in locs])
        
        if file_match(oracle_files, loc_files):
            file_result[instance_id] = 'exact'
        elif file_include(oracle_files, loc_files):
            file_result[instance_id] = 'include'
        else:
            file_result[instance_id] = 'fail'    

    return entity_result, file_result


def file_match(list1, list2):
    """Return True if the files in list1 match them in list2.
    
    Perform fuzzy match by matching suffix.
    """

    return file_include(list1, list2) and len(list1) == len(list2)


def file_include(list1, list2):
    """Return True if the files in list1 is a subset of those in list2.
    
    Perform fuzzy match by matching suffix.
    """

    include = 0
    for f1 in list1:
        for f2 in list2:
            if f1.endswith(f2):
                include += 1
                break

    return include == len(set(list1))


def entity_match(list1, list2):
    """Return True if the entities in list1 exactly match those in list2.
    
    Perform fuzzy match. Each entity has a file name and an entity name. We consider an entity in list1 to be in list2 if there is an entity in list2 that has a suffix in both file name and entity name for that entity. 
    """

    include = 0
    for item1 in list1:
        for item2 in list2:
            if item1[0].endswith(item2[0]) and (item1[1] == item2[1]):
               include += 1
               break

    return include == len(list1) and len(list1) == len(list2)


def entity_include(list1, list2):
    """Return True if the entities in list1 is a subset of those in list2.
    
    Perform fuzzy match. Each entity has a file name and an entity name. We consider an entity in list1 to be in list2 if there is an entity in list2 that has a suffix in the file name and a matching entity name for that entity or ALL for inclusion. 
    """

    include = 0
    for item1 in list1:
        for item2 in list2:
            if (item1[0].endswith(item2[0]) and 
            (item1[1] == item2[1] 
            or item2[1] == 'ALL' or 
            ('.' in item1[1] and item2[1] == item1[1].split('.')[0]))):
               include += 1
               break

    return include == len(list1)


def entity_intersection(list1, list2):
    include = 0
    for item1 in list1:
        for item2 in list2:
            if (item1[0].endswith(item2[0]) and 
            (item1[1] == item2[1] 
            or item2[1] == 'ALL' or 
            ('.' in item1[1] and item2[1] == item1[1].split('.')[0]))):
               include += 1
               break

    return include


def file_intersection(list1, list2):
    """Return True if the files in list1 is a subset of those in list2.
    
    Perform fuzzy match by matching suffix.
    """

    include = 0
    for f1 in list1:
        for f2 in list2:
            if f1.endswith(f2):
                include += 1
                break

    return include


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument('--model_info', type=parse_model_info, help='Model endpoint information')
    parser.add_argument("--num_turns", type=int, default=5, help="Number of turns for running tree search")
    parser.add_argument("--target_set", type=str, default='verified', 
                        help="Dataset name")
    parser.add_argument("--idx_str", type=str, default='', help="Comma separated indices of instances to evaluate")
    parser.add_argument("--embed_model", type=str, default='cortexa', help="Name of the embedding model")
    parser.add_argument("--num_top_files", type=int, default=6, 
                        help="Number of top files to present to the agent")
    parser.add_argument("--log_root", type=str, default=f'{get_root_path()}/localize/files', 
                        help="Root log directory")
    parser.add_argument("--max_tokens", type=int, default=1024, help="Max number of tokens in an LLM response")
    parser.add_argument("--use_summary", action="store_true", help="Use summarized issue description")
    parser.add_argument("--num_parallel", type=int, default=1, help="Parallel instances to evaluate")
    parser.add_argument("--temperature", type=float, default=0.0, help="Temperature for sampline")

    return parser.parse_args()


def process_instance(task_input):
    """Use localization agent to solve one instance."""

    instance_idx, instance, log_dir, args = task_input
    instance_id = instance['instance_id']
    logging.info(f'Processing instance {instance_idx}: {instance_id}')
    instance_log_dir = os.path.join(log_dir, 'results', instance_id)
    data_f = os.path.join(instance_log_dir, 'data.pickle')
    if os.path.exists(data_f):
        return
    
    os.makedirs(instance_log_dir, exist_ok=True)
    try:
        repo_root = os.path.join(REPO_DIR, instance_id)
        repo_graph = RepoGraph(repo_root)
        start_time = time.time()
        agent = LocalizeAgent(
            repo_graph,
            model_info=args.model_info,
            temperature=args.temperature,
            max_tokens=args.max_tokens, 
            streaming=False
            )
        retrieval_f = RET_MAP[args.embed_model]
        top_files = load_retrieval(retrieval_f, instance_id=instance_id)

        # start search from top files from file retrieval
        agent.initialize(top_files, max_init_f=args.num_top_files)
        code_dict, history = agent.localize(
            instance['problem_statement'], 
            max_turn=args.num_turns, 
            query_id=instance_id,
            task_type='bug_fix',
            use_summary=args.use_summary
            )

        with open(data_f, 'wb') as f:
            pickle.dump({
                'code_dict': code_dict,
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


def chunk_iterator(lst, chunk_size):
    """Turn a list into equal length chunk iterator."""

    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]


def split_list(lst, n):
    """Divide a list into n equal(ish) parts. Returns a list of lists."""

    # Handle edge cases
    if n <= 0:
        return []
    if n == 1:
        return [lst]
    
    # Calculate the size of each chunk
    chunk_size = len(lst) // n  # Integer division
    remainder = len(lst) % n    # Get the remainder
    
    result = []
    start = 0
    
    for i in range(n):
        # Add one extra element to the first 'remainder' chunks
        end = start + chunk_size + (1 if i < remainder else 0)
        result.append(lst[start:end])
        start = end
        
    return result


def compare_runs(run_dirs, oracle_file, entity_source):
    
    def count_values(d, value):
        ctr = 0
        for k, v in d.items():
            if v == value:
                ctr += 1

        return ctr
    
    table_data = {
        'Entity Match': [],
        'Entity Include': [],
        'Entity Total': [],
        'File Match': [],
        'File Include': [],
        'File Total': [],
        'No Logs': [],
        'Empty Logs': [],
        'Total Instances': []
    }

    index = []
    for run_dir in run_dirs:
        index.append(os.path.basename(run_dir))
        entity_result, file_result, empty_log, no_log, oracle_entities, log_entities, turns = eval_localization(run_dir, oracle_file, entity_source)

        entity_match = count_values(entity_result, 'exact')
        entity_include = count_values(entity_result, 'include')
        entity_total = entity_match + entity_include
        file_match = count_values(file_result, 'exact')
        file_include = count_values(file_result, 'include')
        file_total = file_match + file_include
        empty_log = len(empty_log)
        no_log = len(no_log)

        table_data['Entity Match'].append(entity_match)
        table_data['Entity Include'].append(entity_include)
        table_data['Entity Total'].append(entity_total)
        table_data['File Match'].append(file_match)
        table_data['File Include'].append(file_include)
        table_data['File Total'].append(file_total)
        table_data['No Logs'].append(no_log)
        table_data['Empty Logs'].append(empty_log)
        table_data['Total Instances'].append(len(log_entities))

    df = pd.DataFrame(table_data, index=index)
    print(df)


def convert_entity_format(entity_dict, repo_graph_dir):
    """Convert entity result to a unified format.
    
    The current format: an entity is a tuple of (filename, entity name).
    The entity name can be:
        ALL
        a class name or a function name
        a class method (class.method)
        a variable name

    For a variable, if it is a global variable, regard it as ALL of a file.
    If it is a class variable, regard it as ALL of that class.
    """

    tasks = []
    convert_results = {}
    instance_ids = []
    for instance_id, entity_lst in entity_dict.items():
        instance_ids.append(instance_id)
        repo_graph_f = os.path.join(repo_graph_dir, instance_id, 'graph.pickle')
        if os.path.exists(repo_graph_f):
            tasks.append((instance_id, repo_graph_f, entity_lst))

    with ProcessPoolExecutor(max_workers=16) as pool:
        content_map_results = list(tqdm(pool.map(
            convert_entity_from_repo_graph, tasks), total=len(tasks)))
        
    for instance_id, map_results in zip(instance_ids, content_map_results):
        convert_entity, _ = map_results
        convert_results[instance_id] = {"instance_id": instance_id, "content_map": convert_entity}

    print(f'Converted {len(convert_results)} instances')
    return convert_results


def convert_entity_from_repo_graph(task_input):
    instance_id, repo_graph_f, entity_lst = task_input
    repo_graph = RepoGraph.from_pickle(repo_graph_f)
    convert_result = {}
    has_var = False

    try:
        for entity in entity_lst:
            filename, entity_name = entity
            match_filename = repo_graph.match_file_name(filename)
            if not match_filename:
                continue
            filename = match_filename

            # file ALL overwrites any individual entities
            if entity_name == 'ALL':
                convert_result[filename] = 'ALL'
            else:
                file_result = convert_result.get(filename, {"classes": {}, "functions": []})
                if file_result == 'ALL':
                    continue

                # a class method entity
                if '.' in entity_name:
                    class_name, method_name = entity_name.split('.', maxsplit=1)
                    class_result = file_result['classes'].get(class_name, {"methods": []})

                    # if a whole class is included
                    # do not include individual methods
                    if class_result == 'ALL':
                        continue

                    class_result['methods'].append(method_name)
                    file_result['classes'][class_name] = class_result
                    convert_result[filename] = file_result
                else:
                    file_entities = repo_graph.entities[filename]
                    if (entity_name, 'class') in file_entities:
                        file_result['classes'][entity_name] = 'ALL'
                        convert_result[filename] = file_result
                    elif (entity_name, 'function') in file_entities:
                        file_result['functions'].append(entity_name)
                        convert_result[filename] = file_result
                    else:
                        # variable, edit the whole file
                        convert_result[filename] = 'ALL'
                        has_var = True
    except Exception as e:
        logging.error(f'failed to convert {instance_id}')
        logging.error(str(e))

    return convert_result, has_var


def print_localization_results(entity_f, oracle_f, dataset_name):
    if entity_f.endswith('.json'):
        with open(entity_f, 'r') as f:
            log_entities = json.load(f)
    elif entity_f.endswith('.jsonl'):
        log_entities = read_entity_file(entity_f)

    oracle_entities = read_entity_file(oracle_f)
    entity_result, file_result = compute_match_metric(log_entities, oracle_entities)
    
    num_entity_match = 0
    num_entity_include = 0
    entity_num = []
    for k, v in entity_result.items():
        if v == 'exact':
            num_entity_match += 1
        elif v == 'include':
            num_entity_include += 1
        entity_num.append(len(set(log_entities[k])))

    num_file_match = 0
    num_file_include = 0
    file_num = []
    for k, v in file_result.items():
        if v == 'exact':
            num_file_match += 1
        elif v == 'include':
            num_file_include += 1
        loc_files = set([x[0] for x in log_entities[k]])
        file_num.append(len(loc_files))

    if dataset_name == 'lite':
        total = 300
    else:
        total = 500

    print('Entity: ', 
          round(100 * num_entity_match / total, 2), 
          round(100 * (num_entity_include + num_entity_match) / total, 2))
    print(round(sum(entity_num) / total, 2))
    print('File: ', 
          round(100 * num_file_match / total, 2), 
          round(100 * (num_file_match + num_file_include) / total, 2))
    print(round(sum(file_num) / total, 2))


def print_precision_recall(entity_f, oracle_f):
    if entity_f.endswith('.json'):
        with open(entity_f, 'r') as f:
            log_entities = json.load(f)
    elif entity_f.endswith('.jsonl'):
        log_entities = read_entity_file(entity_f)


    instance_ids = list(log_entities.keys())

    oracle_entities = read_entity_file(oracle_f)
    entity_precision_lst = []
    entity_recall_lst = []
    entity_f1_lst = []

    for instance_id in instance_ids:
        if instance_id not in oracle_entities:
            continue

        log_res = log_entities.get(instance_id, [])
        oracle_res = oracle_entities[instance_id]
        oracle_fs = set([x[0] for x in oracle_res])
        log_fs = set([x[0] for x in log_res])
        f_intersect = oracle_fs.intersection(log_fs)
        intersect_res = entity_intersection(oracle_res, log_res)
        if len(log_res) > 0:
            entity_precision_lst.append(100 * intersect_res / len(log_res))
        else:
            entity_precision_lst.append(0)
        entity_recall_lst.append(100 * intersect_res / len(oracle_res))

    for p, r in zip(entity_precision_lst, entity_recall_lst):
        if p > 0 and r > 0:
            entity_f1_lst.append(2 / (100 / p + 100 / r))
        else:
            entity_f1_lst.append(0)

    avg_entity_precision = sum(entity_precision_lst) / len(entity_precision_lst)
    avg_entity_recall = sum(entity_recall_lst) / len(entity_recall_lst)
    avg_entity_f1 = sum(entity_f1_lst) / len(entity_f1_lst)
    print(f'Entity Precision: {round(avg_entity_precision, 2)}%')
    print(f'Entity Recall: {round(avg_entity_recall, 2)}%')
    print('Entity F1: ', round(avg_entity_f1, 2))
    print('Avg num of entities: ', sum([len(x) for x in log_entities.values()]) / len(log_entities))