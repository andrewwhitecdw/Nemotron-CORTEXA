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

import json
from collections import Counter
import random
from tqdm import tqdm
import ast
import re
import os
import ast
import hashlib
import copy
from collections import defaultdict
import pickle
from copy import deepcopy
from autoswe.utils.util import (
    read_problems_list,
    extract_python_blocks,
    write_pickle,
    get_root_path
)

from autoswe.utils.repo_foundary import (
    get_instance,
    create_instance_obj
)

from autoswe.utils.postprocess_results import (
    apply_patch,
    check_and_fix_indentation
)

from autoswe.repair.repair_agent import create_repair_agent



def remove_comments_docstrings_and_empty_lines(source):
    """
    Remove comments, docstrings, and empty lines from source code.

    Parameters:
    source (str): The source code as a string.

    Returns:
    str: Cleaned source code with comments, docstrings, and empty lines removed.
    """
    class RemoveDocstrings(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            # Remove docstring from functions
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Str):
                node.body.pop(0)
            self.generic_visit(node)
            return node

        def visit_ClassDef(self, node):
            # Remove docstring from classes
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Str):
                node.body.pop(0)
            self.generic_visit(node)
            return node

        def visit_Module(self, node):
            # Remove docstring from modules
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Str):
                node.body.pop(0)
            self.generic_visit(node)
            return node

    try:
        # Step 1: Parse and remove comments/docstrings
        parsed_ast = ast.parse(source)
        transformer = RemoveDocstrings()
        cleaned_ast = transformer.visit(parsed_ast)
        cleaned_ast = ast.fix_missing_locations(cleaned_ast)
        cleaned_code = ast.unparse(cleaned_ast)
        
        # Step 2: Remove empty lines
        cleaned_code = re.sub(r'(?m)^\\s*\\n', '', cleaned_code)  # Remove lines that only contain whitespace or are empty
        return cleaned_code
    except Exception as e:
        print(f"Error processing code: {e}")
        return source




class CodeNormalizer(ast.NodeTransformer):
    """
    AST Transformer to normalize variable, function, and class names.
    """
    def __init__(self):
        super().__init__()
        self.name_map = {}
        self.counter = 0

    def _get_new_name(self, original_name):
        if original_name not in self.name_map:
            self.counter += 1
            self.name_map[original_name] = f"name_{self.counter}"
        return self.name_map[original_name]

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Load, ast.Del)):
            node.id = self._get_new_name(node.id)
        return node

    def visit_FunctionDef(self, node):
        node.name = self._get_new_name(node.name)
        self.generic_visit(node)
        return node

    def visit_ClassDef(self, node):
        node.name = self._get_new_name(node.name)
        self.generic_visit(node)
        return node
    
def read_and_merge_files(f_eval):
    if isinstance(f_eval, dict):  ## already have the results, don't need to read from file
        return f_eval
    if isinstance(f_eval, list):
        problems = {}
        for f in f_eval:
            if f.endswith('.jsonl'):
                p = read_problems_list(f)
            elif f.endswith('.pickle'):
                p = pickle.load(open(f, 'rb'))
            else:
                raise ValueError(f)
            for key, value in p.items():
                if key not in problems:
                    problems[key] = value
                else:
                    if isinstance(value, list):
                        problems[key].extend(value)
                    else:
                        problems[key].update(value)
            # problems = dict(problems)
    else:
        if f_eval.endswith('.jsonl'):
            problems = read_problems_list(f_eval)
        elif f_eval.endswith('.pickle'):
            problems = pickle.load(open(f_eval, 'rb'))
        else:
            raise ValueError(f)
        
    return problems


def normalize_code(source):
    """Normalize the code by removing comments and renaming identifiers."""
    source = remove_comments_docstrings_and_empty_lines(source)
    try:
        parsed_ast = ast.parse(source)
        normalizer = CodeNormalizer()
        normalized_ast = normalizer.visit(parsed_ast)
        normalized_ast = ast.fix_missing_locations(normalized_ast)
        return ast.unparse(normalized_ast)
    except Exception as e:
        print(f"Error normalizing code: {e}")
        return source
    
def hash_code(code):
    """Generate a hash for the given code."""
    return hashlib.sha256(code.encode('utf-8')).hexdigest()


def process_set(python_files, edited_files):
    """Process a set of Python files in a directory."""
    # Return default hash if no edited files
    if not edited_files:
        return frozenset([hash_code("NO_CHANGE")])
    
    normalized_hashes = set()
    for filename in sorted(edited_files):
        if filename.endswith('.py'):
            source = '\n'.join(python_files[filename]['text'])
            normalized_code = normalize_code(source)
            code_hash = hash_code(normalized_code)
            normalized_hashes.add(code_hash)
    return frozenset(normalized_hashes)

def get_unique_outputs(file_path):
    """
    Extracts and returns unique outputs from the inference results.

    args:
        file_path: path to the inference results
    """
    unique_outputs = {}
    problem_data = read_problems_list(file_path)

    for problem_id, outputs in problem_data.items():
        unique_edits = set()
        filtered_outputs = []

        for output in outputs:
            extracted_code = '\n'.join(extract_python_blocks(output['llm_output']))
            if extracted_code not in unique_edits:
                unique_edits.add(extracted_code)
                filtered_outputs.append(output)

        unique_outputs[problem_id] = filtered_outputs

    return unique_outputs


def get_normalized_sets(correct_syntax_outputs, 
                        output_file, 
                        hash_map_file, 
                        dataset='princeton-nlp/SWE-bench_lite', 
                        repo_playground = f'{os.path.dirname(os.path.dirname(get_root_path()))}/repo_playground',
                        write_results=False):
    """
    Normalizes and groups unique edits from outputs filtered by syntax.
    """
    normalized_outputs = {}
    hash_map = {}
    if os.path.exists(output_file):
        normalized_outputs = read_and_merge_files(output_file)
    if os.path.exists(hash_map_file):
        hash_map = read_and_merge_files(hash_map_file)

    for instance in tqdm(correct_syntax_outputs):
        unique_edits = set(list(normalized_outputs[instance].keys())) if instance in normalized_outputs else set()
        instance_outputs = normalized_outputs[instance] if instance in normalized_outputs else {}
        if instance not in hash_map:
            hash_map[instance] = []

        for output in correct_syntax_outputs[instance]:
            found = False
            for out_llm, hash_edit in hash_map[instance]:
                if out_llm.strip() == output['llm_output'].strip():
                    found = True
                    break
            if found:
                cur_candidate = f'{output["model"]}-{output["context"]}-{output["temp"]}-{output["edit_style"]}-{output["run_num"]}'
                print(f'[{instance}] {cur_candidate} found')
                continue
            instance_dict = get_instance(instance, dataset_name=dataset)
            instance_obj = create_instance_obj(instance_dict, 
                                           repo_playground=repo_playground,
                                           dataset_name=dataset)
            assert 'llm_output' in output, f'llm_output not in {output.keys()}'
            assert 'edit_style' in output, f'edit_style not in {output.keys()}'
            llm_output = output['llm_output'] if 'model_patch' not in output else output['model_patch']
            edit_style = output['edit_style'] if 'model_patch' not in output else 'git_diff'
            python_files, edited_files = apply_patch(llm_output=llm_output, 
                                                    instance_obj=instance_obj, 
                                                    repo_playground=repo_playground,
                                                    edit_style=edit_style)


            resolution, syntax_status = '', ''
            
            if len(edited_files) == 0:
                resolution = 'NO_CHANGE'
                syntax_status = 'No edits applied'
                
            for file in edited_files:
                status, final_code = check_and_fix_indentation('\n'.join(python_files[file]['text']))
                python_files[file]['text'] = final_code.splitlines()
                syntax_status += status

            hash_edit = process_set(python_files, edited_files)

            if hash_edit not in unique_edits:
                unique_edits.add(hash_edit)
                instance_outputs[hash_edit] = {
                    'out': [output], 
                    'count': 1, 
                    'resolution': [resolution], 
                    'syntax_status': [syntax_status]
                }
            else:
                instance_outputs[hash_edit]['count'] += 1
                instance_outputs[hash_edit]['out'].append(output)
                instance_outputs[hash_edit]['resolution'].append(resolution)
                instance_outputs[hash_edit]['syntax_status'].append(syntax_status)

            hash_map[instance].append((output['llm_output'], hash_edit))

        normalized_outputs[instance] = instance_outputs

        if write_results:
            write_pickle(output_file, normalized_outputs)
            write_pickle(hash_map_file, hash_map)

    return normalized_outputs, hash_map


def get_syntax_status(merged_results_inf, out_hash_map_file, out_normalized_file):
    out_hash_map = deepcopy(out_hash_map_file) if isinstance(out_hash_map_file, dict) else read_and_merge_files(out_hash_map_file)
    out_normalized_map = deepcopy(out_normalized_file) if isinstance(out_normalized_file, dict) else read_and_merge_files(out_normalized_file)
    p_eval = {}
    for instance in merged_results_inf:
        p_eval[instance] = []
        for out in merged_results_inf[instance]:
            llm_output_inf = out['llm_output'] 
            for (llm_output, hash_edit)  in out_hash_map[instance]:
                if llm_output_inf == llm_output:
                    ## assuming everything that has the same hash, has the same resolution
                    out['resolution'] = out_normalized_map[instance][hash_edit]['resolution'][0]
                    out['syntax_status'] = out_normalized_map[instance][hash_edit]['syntax_status'][0]
                    p_eval[instance].append(out)
                    break
                
            if 'resolution' not in out: ## if it wasn't found before, it's because no change is applied 
                out['resolution'] = 'NO_CHANGE'
                p_eval[instance].append(out)
                            
    return p_eval


def filter_syntax_errors(instances_with_syntax):
    """
    Filters out instances with syntax errors and retains only those with valid syntax.
    
    Parameters:
        instances_with_syntax (dict): Dictionary containing syntax analysis results.
        out_file (str): Path to save the filtered results (if write_results is True).
        write_results (bool): Whether to save the results to a file.
    
    Returns:
        dict: A dictionary with instances containing only valid syntax outputs.
    """
    filtered_outputs = {}
    
    for key, outputs in instances_with_syntax.items():
        valid_outputs = [out for out in outputs if 'resolution' in out and not (
            out['resolution'] == 'NO_CHANGE' or
            out['syntax_status'] == '' or
            'Could not fix' in out['syntax_status'] or
            'not exist' in out['syntax_status']
        )]
        
        if valid_outputs:
            filtered_outputs[key] = valid_outputs

    
    return filtered_outputs

def get_eval_results(target_set, eval_files):
    """
    Merges evaluation results with inference results.
    """
    eval_data = read_and_merge_files(eval_files)
    instances = {}

    for instance_id, outputs in target_set.items():
        instances[instance_id] = []
        for output in outputs.values() if isinstance(outputs, dict) else outputs:
            output_data = output['out'][0] if isinstance(output.get('out'), list) else output
            output_data['instance_id'] = instance_id
            if 'chosen_patch_id' in output_data:
                target_patch_id = output_data['chosen_patch_id']
            else:
                target_patch_id = f"{output_data['model']}_{output_data['context']}_{output_data['edit_style']}_{output_data['temp']}_{output_data['run_num']}"

            if instance_id in eval_data:
                for eval_output in eval_data[instance_id]:
                    cur_patch_id = f"{eval_output['model']}_{eval_output['context']}_{eval_output['edit_style']}_{eval_output['temp']}_{eval_output['run_num']}"
                    if target_patch_id == cur_patch_id:
                        output_data.update(eval_output)
                        break
            else:
                output_data['resolution'] = 'RESOLVED_NO'

            instances[instance_id].append(output_data)

    return instances

def get_passed_instances(eval_results):
    passed_instances = set()
    for instance_id, outputs in eval_results.items():
        if any('resolution' in output and output['resolution'] == 'RESOLVED_FULL' for output in outputs):
            passed_instances.add(instance_id)
    return passed_instances


def convert_data_format(target_set):
    """
    Convert the data format of the normalized sets to format of the inference results.
    """
    instances = {}

    for instance_id, outputs in target_set.items():
        instances[instance_id] = []
        for output in outputs.values() if isinstance(outputs, dict) else outputs:
            output_data = output['out'][0] if isinstance(output.get('out'), list) else output
            output_data['instance_id'] = instance_id
            
            instances[instance_id].append(output_data)

    return instances

def regression_test_filter(instances):
    filtered_instances = {}
    
    for instance_id, outputs in instances.items():
        test_scores = [out.get('pass_to_pass') for out in outputs if 'pass_to_pass' in out]
        if len(test_scores) == 0:
            print(f'No regression test for {instance_id}')
            ## re-include all the solutions
            filtered_instances[instance_id] = [
                {**out, 'instance_id': instance_id, 'resolution': 'RESOLVED_PARTIAL'} for out in outputs
            ]
            continue
        
        target = max(test_scores)
        
        filtered_instances[instance_id] = [
            {**out, 'resolution': 'RESOLVED_PARTIAL'} for out in outputs 
            if 'report' in out and out.get('pass_to_pass') == target
        ]
    
    return filtered_instances

def reproduction_test_filter(filtered_outputs, f_repro, only_keep_max_score=True, printable_test_status=False):
    p_repro = deepcopy(f_repro) if isinstance(f_repro, dict) else read_and_merge_files(f_repro)
    resolved_issues = {}
    passed_test_count = {}
    status_pattern = re.compile(r'reproduction test status:(\w+)')
    
    cur_candidate = None
    for instance_id, outputs in filtered_outputs.items():
        passed_test_count[instance_id] = []
        max_score = 0
        if instance_id in p_repro:
            for out in outputs:
                cur_candidate = f"{out['model']}-{out['temp']}-{out['context']}-{out['edit_style']}-{out['run_num']}"
                for out_repro in p_repro[instance_id]:
                    if 'reproduction_tests_results' not in out_repro:
                        continue
                    
                    cur_repro_candidate = f"{out_repro['model']}-{out_repro['temp']}-{out_repro['context']}-{out_repro['edit_style']}-{out_repro['run_num']}"
                    if cur_candidate != cur_repro_candidate:
                        continue
                    
                    all_status = []
                    for i in range(len(out_repro['reproduction_tests_results'])):
                        if printable_test_status:
                            if 'Issue resolved' in  out_repro['reproduction_tests_results'][i]['test_output']:
                                all_status.append(0)
                            else:
                                all_status.append(2)
                        else:
                            match = re.search(status_pattern, out_repro['reproduction_tests_results'][i]['test_output'])
                            if match:
                                all_status.append(int(match.group(1)))
                            
                    passed = 0 in all_status
                    if passed:
                        out['resolution'] = 'RESOLVED_FULL_REPRO'
                        resolved_issues.setdefault(instance_id, []).append({**out, 'reproduction_score': sum(status == 0 for status in all_status) / len(out_repro['reproduction_tests_results'])})
                        passed_test_count[instance_id].append(sum(status == 0 for status in all_status) / len(out_repro['reproduction_tests_results']))
                        
                        max_score = max(max_score, passed_test_count[instance_id][-1])
                    
                    break
                
        if only_keep_max_score:
            if instance_id in resolved_issues:
                pruned_out = []
                for out in resolved_issues[instance_id]:
                    if 'reproduction_score' in out and out['reproduction_score'] == max_score:
                        pruned_out.append(out)
                if pruned_out:
                    resolved_issues[instance_id] = pruned_out
                    
        ## if reproduction test filtered all the solutions, add all previous solutions
        if instance_id not in resolved_issues:
            resolved_issues[instance_id] = filtered_outputs[instance_id]
    
    return resolved_issues

def majority_voting(filtered_outputs, out_hash_map_file, all_normalized_outputs, threshold=0.5, include_reproduction_score=False):
    chosen_outs = {}
    out_hash_map = read_and_merge_files(out_hash_map_file)
    
    for m in filtered_outputs:
        results = filtered_outputs[m]
        elements = [r['llm_output'] for r in results]
        if len(elements) == 0:
            continue
        out_count_map = {
            output: all_normalized_outputs[m][hash_edit]['count'] if hash_edit in all_normalized_outputs[m] else 0
            for (output, hash_edit) in out_hash_map[m]
        }
        frequencies = [out_count_map[e] for e in elements]
        adjusted_freq = [frequencies[i] / len(elements) for i in range(len(frequencies))]
        if include_reproduction_score:
            adjusted_freq = [(frequencies[i] / len(frequencies)) * (results[i].get('reproduction_score', 0.01)+0) for i in range(len(frequencies))]
        max_frequency = max(adjusted_freq)

        tied_indices = [i for i, freq in enumerate(adjusted_freq) if freq >= threshold * max_frequency]
        tied_elements = [results[i] for i in tied_indices]
        tied_weights = [adjusted_freq[i] for i in tied_indices]
        
        # Weighted random sampling
        chosen_element = random.choices(tied_elements, weights=tied_weights, k=1)[0]
        
        # Store all relevant details of the chosen result (r)
        chosen_outs[m] = chosen_element
    
    return chosen_outs


def llm_judge_voting(filtered_outputs, 
                     repo_playground, 
                     model_name='o3-mini', 
                     dataset_name_or_path='princeton-nlp/SWE-bench_Verified',
                     temperature=0.0,
                     run_num=1,
                     log_dir=f'{get_root_path()}/logs',
                     inference_file='summary_llm_judge.jsonl',
                     out_hash_map_file=None,
                     all_normalized_outputs=None):
    chosen_outs = {}
    
    repair_agent = create_repair_agent(solution={'model': model_name}, 
                                       repo_playground=repo_playground, 
                                       log_dir=log_dir, 
                                       out_inference_file=inference_file,
                                       max_tokens=1024,
                                       max_input_tokens=64000)

    if os.path.exists(repair_agent.out_inference_file):
        prev_inference_results = read_problems_list(repair_agent.out_inference_file)
    else:
        prev_inference_results = {}

    
    for instance_id in tqdm(filtered_outputs.keys()):
        outputs = filtered_outputs[instance_id]
        found = False
        if instance_id in prev_inference_results:
            patch_id = f"{model_name}_patches_{temperature}_{run_num}"
            for result in prev_inference_results[instance_id]:
                if patch_id == f"{result['model']}_{result['context']}_{result['temp']}_{result['run_num']}":
                    print(f'Skipping LLM Judge of {patch_id} for {instance_id} as result already exists')
                    chosen_outs[instance_id] = result
                    found = True
                    break
        if found:
            continue
        if len(outputs) > 1:
            instance = get_instance(instance_id, dataset_name=dataset_name_or_path)
            try:
                chosen_outs[instance_id] = repair_agent.llm_judge(instance=instance, 
                                                                context_file_or_data=outputs,  
                                                                temperature=temperature,
                                                                run_num=run_num,
                                                                context_type='patches')[instance_id][0]
            except Exception as e:
                print(f'Error in llm_judge for {instance_id}: {e}')
                chosen_outs[instance_id] = majority_voting(filtered_outputs={instance_id: outputs}, 
                                                            out_hash_map_file=out_hash_map_file, 
                                                            all_normalized_outputs=all_normalized_outputs)[instance_id]
        else:
            chosen_outs[instance_id] = outputs[0]
            
    return chosen_outs


def apply_filtering(inference_file = f'{get_root_path()}/logs/summary_inference.jsonl',
                    regression_file = f'{get_root_path()}/logs/summary_regre.jsonl',
                    eval_file = f'{get_root_path()}/logs/summary_eval.jsonl',
                    reproduction_file = f'{get_root_path()}/logs/summary_repro.jsonl',
                    normalized_file = f'{get_root_path()}/logs/normalized_outputs.pickle',
                    hash_map_file = f'{get_root_path()}/logs/outputs_hash_map.pickle',
                    dataset_name_or_path = 'princeton-nlp/SWE-bench_Verified',
                    repo_playground = f'{os.path.dirname(os.path.dirname(get_root_path()))}/repo_playground',
                    vote_mode = 'majority',
                    model_name = 'o3-mini',
                    run_normalization = True,
                    print_stats = True,
                    ):
    
    # unique_outputs = get_unique_outputs(inference_file)
    unique_outputs = read_and_merge_files([inference_file])
    if run_normalization or not os.path.exists(normalized_file):   
        normalized_outputs, hash_map = get_normalized_sets(correct_syntax_outputs=unique_outputs, 
                                                        output_file=normalized_file, 
                                                        hash_map_file=hash_map_file, 
                                                        dataset=dataset_name_or_path, 
                                                        repo_playground=repo_playground,
                                                        write_results=True)
    else:
        normalized_outputs = pickle.load(open(normalized_file, 'rb'))
        hash_map = pickle.load(open(hash_map_file, 'rb'))
    inf_normalized_outputs = convert_data_format(target_set=normalized_outputs)
    inf_normalized_outputs_syntax = filter_syntax_errors(get_syntax_status(merged_results_inf=inf_normalized_outputs, 
                                                                            out_hash_map_file=hash_map, 
                                                                            out_normalized_file=normalized_file))
    
    if print_stats:
        eval_r = get_eval_results(target_set=copy.deepcopy(inf_normalized_outputs_syntax), eval_files=eval_file)
        print(f'Peak performance after syntax filtering: {len(get_passed_instances(eval_r))}')
        
    ## if regression test results are not available, skip filtering the solutions based on regression test
    if os.path.exists(regression_file):     
        normalized_outputs_regression_filtered = regression_test_filter(get_eval_results(target_set=inf_normalized_outputs_syntax, 
                                                                                        eval_files=regression_file))
        if print_stats:
            eval_r = get_eval_results(target_set=copy.deepcopy(normalized_outputs_regression_filtered), eval_files=eval_file)
            print(f'Peak performance after regression test: {len(get_passed_instances(eval_r))}')
    else:
        normalized_outputs_regression_filtered = inf_normalized_outputs_syntax
      
    normalized_outputs_regression_reproduction_filtered = reproduction_test_filter(filtered_outputs=normalized_outputs_regression_filtered, 
                                                                                  f_repro=reproduction_file, 
                                                                                  only_keep_max_score=True)
    if print_stats:
        eval_r = get_eval_results(target_set=copy.deepcopy(normalized_outputs_regression_reproduction_filtered), eval_files=eval_file)
        print(f'Peak performance after reproduction test: {len(get_passed_instances(eval_r))}')
    
    if vote_mode.lower() == 'majority':
        chosen_outs = majority_voting(filtered_outputs=normalized_outputs_regression_reproduction_filtered, 
                                      out_hash_map_file=hash_map, 
                                      all_normalized_outputs=normalized_outputs)
    elif vote_mode.lower() == 'llm_judge':
        chosen_outs = llm_judge_voting(filtered_outputs=normalized_outputs_regression_reproduction_filtered, 
                                       repo_playground=repo_playground, 
                                       model_name=model_name,
                                       dataset_name_or_path=dataset_name_or_path,
                                       log_dir=os.path.dirname(inference_file),
                                       out_hash_map_file=hash_map,
                                       all_normalized_outputs=normalized_outputs)
    else:
        raise ValueError(f'Invalid vote mode: {vote_mode}')
    
    if print_stats:
        eval_r = get_eval_results(target_set={k: [v] for k, v in chosen_outs.items()}, eval_files=eval_file)
        print(f'Final pass@1 performance after voting: {len(get_passed_instances(eval_r))}')
    
    return chosen_outs
        