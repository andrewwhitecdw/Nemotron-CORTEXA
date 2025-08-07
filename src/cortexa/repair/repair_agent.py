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

import difflib
import json
import logging
import os
import pickle
import tempfile
import time
from collections import OrderedDict
from functools import cmp_to_key
from typing import Dict, Any, NamedTuple
import docker
import paramiko
import tiktoken
import subprocess
from filelock import FileLock
from docker.errors import ImageNotFound, APIError, DockerException


from cortexa.evaluate.eval_util import run_command, get_job_info
from cortexa.repair.prompts import *
from cortexa.utils.postprocess_results import (
    apply_patch,
    check_and_fix_indentation,
    extract_llm_choice
)
from cortexa.utils.preprocess_input import create_code_context
from cortexa.utils.repo_foundary import create_instance_obj
from cortexa.utils.util import (
    generate_response,
    get_model_client,
    extract_python_blocks,
    read_problems,
    remove_duplicates,
    add_lines,
    get_root_path,
    count_llm_tokens,
    write_jsonl,
    read_problems_list,
    extract_filenames,
    create_patch_from_code,
    command_exists,
    read_config,
    default_config_path
)


class OverlapEdit(NamedTuple):
    fname: str
    edit1: dict
    edit2: dict


def extract_and_format_code_context(files_dict, instance_obj, add_line_numbers=True, max_tokens=127950):
    all_text = ""
    encoder = tiktoken.encoding_for_model('gpt-4-turbo')
    for filename, contents in files_dict.items():
        new_text = f"[start of {filename}]\n"
        file_content = instance_obj.python_files[filename]
        file_length = len(file_content['text'])
        if file_length != 0:
            if isinstance(contents, list):
                lines_to_extract = set()
                for entry in contents:
                    lines_to_extract.update(range(max(1, entry['start_line']), min(entry['file_length'], entry['end_line'] + 1)+1))
                sorted_lines = sorted(lines_to_extract)
                previous_line = None
                for line_number in sorted_lines:
                    if previous_line is None and line_number != 1:
                        new_text += "...\n"  # '...' for missing lines
                    if previous_line is not None and line_number > previous_line + 1:
                        new_text += "...\n"  # '...' for missing lines
                    if add_line_numbers:
                        new_text += f"{line_number} {file_content['text'][line_number - 1]}\n"
                    else:
                        new_text += f"{file_content['text'][line_number - 1]}\n"
                    previous_line = line_number
                if line_number != file_length:
                    new_text += "...\n"  # '...' for missing lines
            elif isinstance(contents, str): ## 'ALL' is selected
                new_text += add_lines(contents.splitlines(), add_line_numbers)
            else:
                raise ValueError(f'Unexpected input type of {type(contents)}')
        new_text += f"\n[end of {filename}]\n"

        all_text += new_text
        tokens = encoder.encode(all_text)
        if len(tokens) > max_tokens:
            all_text = encoder.decode(tokens[:max_tokens])
            all_text += f"\n...\n[end of {filename}]\n"
            break
        
    return all_text.strip("\n")


def format_repair_history(repair_history, num_prev=5):
    if not repair_history:
        return ''
    else:
        repair_str_lst = ["\nThe following collection of code changes failed to resolve the issue:"]
        for i, json_edits in enumerate(repair_history[-num_prev:]):
            attempt_lst = ([f'Attempt {i}\nEdits:'] + 
                           [json.dumps(edit, indent=4) for edit in json_edits])
            repair_str_lst.extend(attempt_lst)

        return '\n'.join(repair_str_lst)


def is_range_included(range1, range2):
    """
    Check if range1 is completely included within range2
    """
    return range1[0] >= range2[0] and range1[1] <= range2[1]


def dedup_codes(codes):
    """Remove duplicate codes.
    
    Duplicates are defined as one code includes another. 
    """

    # sort by length then by start line
    sorted_codes = sorted(codes, key=lambda x: (int(x[0].split('-')[0])-int(x[0].split('-')[1]), int(x[0].split('-')[0])))

    dedup_res = []
    for code in sorted_codes:
        current_range = [int(x) for x in code[0].split('-')]
        is_included = False
        for selected in dedup_res:
            selected_range = [int(x) for x in selected[0].split('-')]
            if is_range_included(current_range, selected_range):
                is_included = True
                break

        if not is_included:
            dedup_res.append(code)

    return dedup_res


def code_range_compare(code1, code2):
    range1 = [int(x) for x in code1[0].split('-')]
    range2 = [int(x) for x in code2[0].split('-')]
    return range1[0] - range2[0]


def dedup_and_sort_context(context):
    """Remove duplications and inclusions of code snippets in a context. 
    Then sort within each file according to start line numbers.
    """

    result = {}
    for f_name, codes in context.items():
        dedup = dedup_codes(codes)
        sorted_dedup = sorted(dedup, key=cmp_to_key(code_range_compare))
        # discard linerange, keep only numbered line text
        result[f_name] = [x[1] for x in sorted_dedup]

    return result


def already_run(instance_id, target_patch_id, eval_file, inf_file):
    if not os.path.exists(eval_file):
        return False
    
    inf_stats = read_problems_list(inf_file)

    if instance_id not in inf_stats:
        return False
    
    instance_inf_stats = inf_stats[instance_id]
    target_patch_id = ''
    for stats in instance_inf_stats:
        patch_id = f"{stats['model']}_{stats['context']}_{stats['edit_style']}_{stats['temp']}_{stats['run_num']}"
        if patch_id == target_patch_id:
            target_patch_id = patch_id
            break

    if not target_patch_id:
        return False
    
    problem_stats = read_problems_list(eval_file)

    if instance_id in problem_stats:
        eval_stats = problem_stats[instance_id]
        for stats in eval_stats:
            if stats['patch_id'] == target_patch_id:
                return True
            
    return False

def base_image_key(instance_id: str):
    docker_instance_id = instance_id.replace('__', '_1776_')
    return f'docker.io/swebench/sweb.eval.x86_64.{docker_instance_id}'

def clean_docker_env(client):
    client.containers.prune()
    client.images.prune()
    client.images.prune(filters={"dangling": False})

def _build_cortexa_eval_command(work_dir, instance_id, dataset_name_or_path, patch_id, 
                       out_inf_file, out_eval_file, mode, repro_test_dir, dataset_info_file):
    """Build the evaluation command string."""
    return (
        f"python {work_dir}/evaluate/eval_instance.py " 
        f"--instance_id={instance_id} " 
        f"--dataset_name_or_path={dataset_name_or_path} "
        f"--patch_id={patch_id} "
        f"--out_inference_file={out_inf_file} "
        f"--out_eval_file={out_eval_file} " 
        f"--script_dir={os.path.dirname(os.path.dirname(work_dir))}/eval_scripts "
        f"--mode={mode} "
        f"--repro_test_dir={repro_test_dir} "
        f"--dataset_info_file={dataset_info_file}")

def _get_docker_image_name(instance_id):
    """Get the Docker image name for the given instance."""
    docker_instance_id = instance_id.replace('__', '_1776_')
    return f'docker.io/swebench/sweb.eval.x86_64.{docker_instance_id}'

def _run_singularity_job(singularity_image_path, command, work_dir, out_eval_file):
    """Run evaluation using singularity."""
    singularity_command = (f"singularity exec --writable-tmpfs --bind {work_dir}:{work_dir} "
                           f"--bind {os.path.dirname(out_eval_file)}:{os.path.dirname(out_eval_file)} "
                           f"--bind {get_root_path()}:{get_root_path()} "
                           f"--bind {os.path.dirname(os.path.dirname(get_root_path()))}:{os.path.dirname(os.path.dirname(get_root_path()))} "
                           f"{singularity_image_path} "
                           f"bash -c 'pip install filelock && {command}'")

    process = subprocess.run(
        singularity_command,
        shell=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        check=True
    )
    return process


def _run_slurm_job(instance_id, docker_image, command, hostname):
    """Run evaluation using SLURM job submission."""
    submit_job_command = (f"submit_job --name {instance_id} "
                         "--email_mode fail "
                         "--partition cpu_short "
                         f"--image {docker_image} "
                         "--mem 8 "
                         "--cpu 6 "
                         "--duration 2 "
                         "--prolog_command 'pip install filelock' "
                         f"--command '{command}'")
    if not hostname:
        raise ValueError('Hostname is required for SLURM job submission')
    # ssh back to a login node to launch more jobs
    client = paramiko.client.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(hostname, username=os.environ.get('LOGNAME'))

    out_text = run_command(client, submit_job_command)
    logging.info(out_text)
    job_id, _ = get_job_info(out_text)
    client.close()

    return job_id


def _pull_docker_image(client, image_key, max_retries):
    """Pull Docker image with retry logic."""
    for attempt in range(max_retries):
        try:
            print(f"[{attempt+1}/{max_retries}] Pulling image: {image_key}...")
            client.images.pull(image_key)
            return  # success
        except (ImageNotFound, APIError) as e:
            print(f"Failed to pull image: {e}")
            if attempt == max_retries - 1:
                raise RuntimeError(f"Image pull failed after {max_retries} attempts: {image_key}")
            time.sleep(2)


def _run_docker_container(client, image_key, command, out_eval_file, max_retries):
    """Run Docker container with retry logic."""
    full_command = f"pip install filelock datasets && {command}"
    
    for attempt in range(max_retries):
        try:
            container = client.containers.run(
                image=image_key,
                command=["/bin/sh", "-c", full_command],
                volumes={
                    os.path.dirname(out_eval_file): {'bind': os.path.dirname(out_eval_file), 'mode': 'rw'},
                    get_root_path(): {'bind': get_root_path(), 'mode': 'rw'},
                    os.path.dirname(os.path.dirname(get_root_path())): {'bind': os.path.dirname(os.path.dirname(get_root_path())), 'mode': 'rw'},
                },
                working_dir='/testbed',
                remove=True,
                detach=True,
            )
            return container.id
        except ImageNotFound as e:
            # Fallback: try to pull again in case something went wrong
            print(f"Image not found during run — retrying pull: {e}")
            client.images.pull(image_key)
        except APIError as e:
            print(f"Docker API error during run: {e}")
        except DockerException as e:
            print(f"Unexpected Docker error: {e}")
        
        time.sleep(2)
    
    raise RuntimeError(f"Failed to start container after {max_retries} attempts for image: {image_key}")


def get_singularity_image_path(instance_id, singularity_base_dir):
    """Get the singularity image path for the given instance."""
    docker_instance_id = instance_id.replace('__', '_1776_')
    return f'{singularity_base_dir}/sweb.eval.x86_64.{docker_instance_id}.sif'

def run_docker_eval(work_dir,
                    instance_id,
                    out_inf_file,
                    out_eval_file, 
                    dataset_info_file,
                    patch_id, 
                    mode,
                    dataset_name_or_path='princeton-nlp/SWE-bench_Verified',
                    hostname='draco-oci-login-03.cm.cluster',
                    repro_test_dir=f'{os.path.dirname(os.path.dirname(get_root_path()))}/reproduction_tests/agentless',
                    max_docker_retries=3,
                    singularity_base_dir=f'{os.path.dirname(os.path.dirname(get_root_path()))}/singularity_images'):
    """Run docker evaluation.
    
    instance_id: evaluation instance id.
    out_eval_file: path to save results
    patch_id: the ID used to look up the inference results. the format should be: {model}_{context_type}_{edit_style}_{temp}
    mode: choose between 'eval' and 'repro' and 'regre'
    """
    command = _build_cortexa_eval_command(work_dir, instance_id, dataset_name_or_path, 
                                 patch_id, out_inf_file, out_eval_file, mode, repro_test_dir, dataset_info_file)
    
    slurm_run = command_exists('submit_job')
    singularity_run = command_exists('singularity')
    docker_image = _get_docker_image_name(instance_id)
    
    if singularity_run:
        singularity_image_path = get_singularity_image_path(instance_id, singularity_base_dir)
        if not os.path.exists(singularity_image_path):
            logging.warning(f'Singularity image not found: {singularity_image_path}. Running docker instead.')
        else:
            return _run_singularity_job(singularity_image_path, command, work_dir, out_eval_file)
        
    if slurm_run:
        return _run_slurm_job(instance_id, docker_image, command, hostname)
    else:
        client = docker.from_env()
        image_key = base_image_key(instance_id)
        
        _pull_docker_image(client, image_key, max_docker_retries)
        return _run_docker_container(client, image_key, command, out_eval_file, max_docker_retries)


def find_error_block(contents, error_lineno):
    """Return a start and end line number for a block of code including error_lineno.
    
    A block of code is defined as a contiguous sequence of non-empty lines.
    error_lineno is 0-indexed. The return values should be 0-indexed.
    """
    
    prev_empty = error_lineno - 1
    while prev_empty >= 0:
        # an empty line
        if not contents[prev_empty].strip():
            break
        prev_empty -= 1

    if prev_empty == -1:
        error_start = 0
    else:
        error_start = prev_empty + 1
    
    next_empty = error_lineno + 1
    while next_empty < len(contents):
        if not contents[next_empty].strip():
            break
        next_empty += 1

    if next_empty == len(contents):
        error_end = len(contents) - 1
    else:
        error_end = next_empty - 1

    return error_start, error_end

    
def generate_git_diff(file_pairs):
    """
    Generate git-style diffs for a list of file pairs.
    
    :param file_pairs: List of tuples (old_version_file, new_version_file)
    :return: A string containing all diffs in git diff format
    """
    diffs = []
    for file_path, (old_content, new_content) in file_pairs.items():
        # Generate unified diff
        old_file_git = f"a/{file_path}"
        new_file_git = f"b/{file_path}"

        # Generate unified diff with Git-style headers
        diff = list(difflib.unified_diff(
            old_content.splitlines(),
            new_content.splitlines(),
            fromfile=old_file_git,
            tofile=new_file_git,
            lineterm=""
        ))

        if not diff:
            continue
        # Add Git-style diff header
        diff_header = f"diff --git {old_file_git} {new_file_git}\n"
        diff_content = "\n".join(diff)

        # Combine header and diff content
        diffs.append(f"{diff_header}{diff_content}\n")
    
    return '\n'.join(diffs)


class RepairAgent(object):
    """An agent for generating repairs based on localization results."""

    def __init__(
            self,
            log_dir,
            repair_model_info,
            temperature=0,
            max_tokens=1024,
            max_input_tokens=127950,
            streaming=False,
            retrieval_hits=1,
            out_inference_file='summary_inference.jsonl',
            out_eval_file='summary_eval.jsonl',
            repo_playground=f'{os.path.dirname(os.path.dirname(get_root_path()))}/repo_playground',
            ):
        """
            args:
                max_tokens: maximum number of output tokens
        """
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.work_dir = get_root_path()
        if isinstance(repair_model_info, str):
            self.repair_model_name = repair_model_info
        else:
            self.repair_model_name = repair_model_info['model_name']

        self.run_num = 1 ## to track the number of runs for the same instance with similar model, context, edit style, and temperature
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.streaming = streaming
        self.retrieval_hits = retrieval_hits
        self.repair_model = get_model_client(model_info=repair_model_info)
        self.out_inference_file = f'{self.log_dir}/{out_inference_file}'
        self.out_eval_file = f'{self.log_dir}/{out_eval_file}'
        self.repo_playground = repo_playground
        self.max_input_tokens = max_input_tokens

    def update_repair_model(self, model_info):
        if isinstance(model_info, str):
            self.model_name = model_info
        else:
            self.model_name = model_info['model_name']

        self.repair_model = get_model_client(model_info=model_info)

    def retrieve_context(self, entity_lst):
        """Build code context for repair.

        entity_lst is a list of (filename, entity name) tuples.
        """

        context = {}
        for entity in entity_lst:
            entity_code = self.repo_graph.get_entity_code(entity, include_lineno=True)
            if not entity_code:
                logging.error(f'{entity} not found')
                continue

            file_name, linerange, code_text = entity_code
            if file_name not in context:
                context[file_name] = [(linerange, code_text)]
            else:
                context[file_name].append((linerange, code_text))

        # remove inclusion and sort the context according to starting line
        return dedup_and_sort_context(context)
    
    def set_context(self, context_file_or_data, context_type):
        """Extract the context for prompt given retrieval results or patch data"""
        # Load context data from file or use provided data
        context_data = self._load_context_data(context_file_or_data)
        
        # Process context based on type
        content_map = self._process_context_by_type(context_data, context_type)
        
        print(content_map['content_map'])
        return {**content_map, 'code_map': create_code_context(self.instance_obj, content_map['content_map'])}

    def _load_context_data(self, context_file_or_data):
        """Load context data from file or return provided data"""
        if isinstance(context_file_or_data, str):
            if not os.path.exists(context_file_or_data):
                raise FileNotFoundError(f'Context file not found: {context_file_or_data}')
            if not (context_file_or_data.endswith('.jsonl') or context_file_or_data.endswith('.pickle')):
                raise ValueError(f'Invalid context file: {context_file_or_data}')
            return read_problems(context_file_or_data) if context_file_or_data.endswith('.jsonl') else pickle.load(open(context_file_or_data, 'rb'))
        return context_file_or_data

    def _process_context_by_type(self, context_data, context_type):
        """Process context data based on type"""
        if 'file' in context_type.lower():
            return self._process_file_context(context_data)
        elif 'patch' in context_type.lower():
            return self._process_patch_context(context_data)
        elif 'la' in context_type.lower() or 'dp' in context_type.lower():
            return self._process_entity_context(context_data)
        else:
            raise ValueError(f'Unknown context type: {context_type}')

    def _process_file_context(self, context_data):
        """Process file-based context"""
        assert self.instance_id in context_data, f'{self.instance_id} not present in context data'
        all_docid_instance = context_data[self.instance_id]
        
        # Handle special case for localization file format
        if len(context_data[self.instance_id]) == 2 and isinstance(context_data[self.instance_id][0], list):
            all_docid_instance = all_docid_instance[0]
            
        all_docid_instance = remove_duplicates(all_docid_instance)[:int(self.retrieval_hits)]
        return {'content_map': OrderedDict((filename, 'ALL') for filename in all_docid_instance)}

    def _process_patch_context(self, context_data):
        """Process patch-based context"""
        assert isinstance(context_data, list), f'Expected a list of patches, got {type(context_data)}'
        
        choices = []
        seen_content = set()
        repo_name = self.instance_obj.instance['repo']
        filenames = set()
        
        for out in context_data:
            model_patch = out['model_patch']
            if model_patch and model_patch not in seen_content:
                seen_content.add(model_patch)
                choices.append(out)
                self._add_patch_files(model_patch, repo_name, filenames)
                
        return {
            'content_map': OrderedDict((filename, 'ALL') for filename in filenames),
            'choices': choices
        }

    def _add_patch_files(self, model_patch, repo_name, filenames):
        """Add files from patch to filenames set"""
        for ff in extract_filenames(model_patch):
            base_path = repo_name.split('/')[-1]
            filenames.add(f'{base_path}/{ff}')

    def _process_entity_context(self, context_data):
        """Process default context format"""
        assert self.instance_id in context_data, f'{self.instance_id} not present in context data'
        assert 'content_map' in context_data[self.instance_id], f'expected a dictionary of contents for {self.instance_id}'
        return {'content_map': context_data[self.instance_id]['content_map']}
    
    def retrieve_context_and_generate_prompt(self, 
               instance, 
               context_file_or_data, 
               edit_style,
               context_type,
               repo_graph_file=None,):
        """Takes the localization results and generate a prompt for the repair stage based on 
                the requested edit_style
        """

        self.instance = instance
        assert isinstance(instance, dict)
        self.instance_obj = create_instance_obj(instance, repo_playground=self.repo_playground)
        self.instance_id = instance['instance_id']
        ## FIXME: commenting for now as we're not using it yet
        # if not os.path.exists(repo_graph_file):
        #     raise FileNotFoundError(f'Repo graph file not found: {repo_graph_file}')
        
        # self.repo_graph = RepoGraph.from_pickle(repo_graph_file)

        logging.info('Retrieving code context...')
        code_context = self.set_context(context_file_or_data=context_file_or_data, context_type=context_type)
        logging.info(f'Generating edit commands...')
        llm_message = self.generate_edit_prompt(
                code_context['code_map'], 
                edit_style,)
        
        return llm_message, code_context

    def repair(self, 
               instance, 
               context_file_or_data,  
               edit_style, 
               context_type,
               temperature,
               run_num,
               repo_graph_file=None):
        """Generate inference results based on localization results or patch data.
        """
        
        self.context_type = context_type
        self.edit_style = edit_style
        self.temperature = temperature
        self.run_num = run_num
        if os.path.exists(self.out_inference_file):
            patch_id = f"{self.repair_model_name}_{context_type}_{edit_style}_{temperature}_{run_num}"
            prev_inference_results = read_problems_list(self.out_inference_file)
            if instance['instance_id'] in prev_inference_results:
                for result in prev_inference_results[instance['instance_id']]:
                    if patch_id == f"{result['model']}_{result['context']}_{result['edit_style']}_{result['temp']}_{result['run_num']}":
                        logging.info(f'Skipping {patch_id} for {instance["instance_id"]} as it already exists')
                        return None
        
        llm_message, _ = self.retrieve_context_and_generate_prompt(instance, context_file_or_data, edit_style, context_type)
        logging.info(f'Generating patch...')
        repair_history = []

        start_t = time.time()
        results = self.generate_edit_patch(llm_message, repair_history, edit_style)
        end_t = time.time()
        
        logging.info(f'Received the LLM response in {end_t - start_t} seconds')
        responses = []
        for idx, result in enumerate(results):
            edit_results = {
                'llm_output': result['response'],
                'edited_files': result['edited_files'],
                'python_files': result['python_files'], 
                'model_patch': result['model_patch']
            }
            repair_history.append(edit_results)
            logging.info(result['response'])
            responses.append(result['response'])
            
            repair_data = {instance['instance_id']: {
                'instance_id': instance['instance_id'],
                'final_prompt': llm_message,
                'input_num_tokens': count_llm_tokens(llm_message['user']),
                'llm_output': result['response'], 
                'output_num_tokens': count_llm_tokens(result['response']),
                'model_patch': result['model_patch'],
                'model': self.repair_model_name,
                'temp': self.temperature,
                'run_num': self.run_num+idx,
                'context': context_type,
                'edit_style': edit_style,
            }}
            
            syntax_status = ''
            for file in edit_results['edited_files']:
                status, revised_code = check_and_fix_indentation('\n'.join(edit_results['python_files'][file]['text']))
                edit_results['python_files'][file]['text'] = revised_code.splitlines()
                syntax_status += f'{file}: {status}'

            if len(edit_results['edited_files']) == 0:
                ## LLM didn't generate any valid edits
                repair_data[instance['instance_id']]["resolution"] = 'NO_CHANGE'
                
            repair_data[instance['instance_id']]["syntax_status"] = syntax_status
            with FileLock(self.out_inference_file + ".lock"):  
                write_jsonl(filename=self.out_inference_file, data=repair_data, append=True)    
            # syntax check fails, try again
            if 'Could not fix' in syntax_status:
                logging.info(f'Applying edits failed...')
                

        return repair_history


    def generate_edit_prompt(self, code_context, edit_style):
        """Returns the prompt to generate the patch
        
        The edit command can be in the json format, edit_file API, or search/replace format
            (refer to prompt.py for more details)

        """

        issue_text = self.instance['problem_statement']
        
        if edit_style == 'JSON':
            edit_format_instruction = EDIT_INSTRUCTION_JSON
            add_line_numbers = True
        elif edit_style == 'EDIT_COMMAND':
            edit_format_instruction = EDIT_INSTRUCTION_COMMAND
            add_line_numbers = True
        elif edit_style == 'SEARCH_REPLACE':
            edit_format_instruction = EDIT_INSTRUCTION_SEARCH_REPLACE
            add_line_numbers = False
        elif edit_style == 'SEARCH_REPLACE_THINKING':
            edit_format_instruction = EDIT_INSTRUCTION_SEARCH_REPLACE_THINKING
            add_line_numbers = False
        else:
            raise ValueError(f'Unknown edit style: {edit_style}')
        
        snippets = extract_and_format_code_context(code_context, self.instance_obj, add_line_numbers=add_line_numbers, max_tokens=self.max_input_tokens)
        

        repair_message = {
            'system': "",
            'user': '\n'.join([
                EDIT_PREMISE,
                edit_format_instruction.format(problem_statement=issue_text, content=snippets),
            ])
        }
        
        return repair_message

    def generate_edit_patch(self, llm_message, repair_history, edit_style):
        
        repair_history_str = format_repair_history(repair_history, num_prev=5)
        responses = generate_response(
            model_client=self.repair_model, 
            model_name=self.repair_model_name, 
            temperature=self.temperature, 
            messages={'system': llm_message['system'], 'user': llm_message['user']+repair_history_str},
            max_tokens=self.max_tokens,
            )

        
        results = []
        for response in responses:
            response_content = response.content
            if isinstance(response_content, list): ## claude 4 returns a list of dicts
                assert len(response_content) == 1, f'Expected 1 response, got {len(response_content)}'
                response_content = response_content[0]['text']
            python_files, edited_files = apply_patch(llm_output=response_content, 
                                                    instance_obj=self.instance_obj, 
                                                    repo_playground=self.repo_playground,
                                                    edit_style=edit_style)
            file_pairs = {} 
            for f in edited_files:
                file_path = '/'.join(f.split('/')[1:])
                file_pairs[file_path] = ('\n'.join(self.instance_obj.python_files[f]['text']),
                                        '\n'.join(python_files[f]['text']))
            diff_output = generate_git_diff(file_pairs)
            results.append({
                'response': response_content,
                'edited_files': edited_files,
                'python_files': {file: python_files[file] for file in edited_files},
                'model_patch': diff_output
            })
            

        return results
    
    def test_gen(self, 
               instance, 
               context_file_or_data,  
               context_type,
               temperature,
               run_num,
               revise_test,
               test_script='',
               test_output=''):
        """Generate inference results based on localization results or patch data.
        """
        self.context_type = context_type
        self.temperature = temperature
        self.run_num = run_num
        prompt_style = 'revise-test-gen' if revise_test else 'test-gen'
        if os.path.exists(self.out_inference_file):
            patch_id = f"{self.repair_model_name}_{context_type}_{prompt_style}_{temperature}_{run_num}"
            prev_inference_results = read_problems_list(self.out_inference_file)
            if instance['instance_id'] in prev_inference_results:
                for result in prev_inference_results[instance['instance_id']]:
                    if patch_id == f"{result['model']}_{result['context']}_{result['prompt_style']}_{result['temp']}_{result['run_num']}":
                        logging.info(f'Skipping {patch_id} for {instance["instance_id"]} as it already exists')
                        return {0: {
                                    'response': result['llm_output'],
                                    'test_script': result['test_script'],
                                    'raw_test_scripts': result['raw_test_scripts'],
                                }}
        llm_message, _ = self.process_solutions_and_generate_test_prompt(instance=instance, 
                                                                         revise_test=revise_test,
                                                                         test_script=test_script,
                                                                         test_output=test_output,
                                                                         context_file_or_data=context_file_or_data, 
                                                                         context_type=context_type)
        logging.info(f'Running test generation...')

        start_t = time.time()
        results = self.generate_test_results(llm_message)
        end_t = time.time()
        
        logging.info(f'Received the LLM response in {end_t - start_t} seconds')
        responses = []
        test_scripts = {}
        for idx, result in enumerate(results):
            test_scripts[idx] = result
            logging.info(result['response'])
            responses.append(result['response'])
            repair_data = {instance['instance_id']: {
                'instance_id': instance['instance_id'],
                'final_prompt': llm_message,
                'input_num_tokens': count_llm_tokens(llm_message['user']),
                'llm_output': result['response'], 
                'output_num_tokens': count_llm_tokens(result['response']),
                'test_script': result['test_script'],
                'raw_test_scripts': result['raw_test_scripts'],
                'model': self.repair_model_name,
                'temp': self.temperature,
                'run_num': self.run_num+idx,
                'context': context_type,
                'prompt_style': prompt_style,
            }}
            

            with FileLock(self.out_inference_file + ".lock"):  
                write_jsonl(filename=self.out_inference_file, data=repair_data, append=True)    


        return test_scripts
    
    def process_solutions_and_generate_test_prompt(self, 
               instance, 
               revise_test,
               context_file_or_data,
               context_type,
               test_script='',
               test_output=''):
        """Takes the localization results and generate a prompt for the test generation stage
        """

        self.instance = instance
        assert isinstance(instance, dict)
        self.instance_obj = create_instance_obj(instance, repo_playground=self.repo_playground)
        self.instance_id = instance['instance_id']    
        
        if revise_test:
            assert test_script and test_output, 'Expected a test script and output for revising a test'

        if context_type:
            logging.info('Retrieving code contexts for all candidate solutions...')
            code_context = self.set_context(context_file_or_data=context_file_or_data, context_type=context_type)
        else:
            code_context = {'code_map': ''}
        logging.info(f'Generating test prompt...')
        llm_message = self.generate_test_prompt(
                code_context['code_map'], 
                revise_test,
                test_script,
                test_output)
        
        return llm_message, code_context
    
    def generate_test_prompt(self, code_context, revise_test, test_script='', test_output=''):
        """Returns the prompt to generate the reproduction test
        
        Args:
            code_context (dict): Dictionary containing code snippets and context information
                                 can be None if we're not using context for test generation
            revise_test (bool): Whether to generate a prompt for revising an existing test or creating a new one
            test_script (str): The test script to be revised
            test_output (str): The output of the test script
            
        Returns:
            dict: A dictionary containing the system and user messages for the LLM prompt
        """

        issue_text = self.instance['problem_statement']
        if code_context:
            snippets = extract_and_format_code_context(code_context, self.instance_obj, add_line_numbers=False, max_tokens=self.max_input_tokens)
        else:
            snippets = ''
            
        if revise_test:
            test_format_instruction = REVISE_TEST_GEN_INSTRUCTIONS
            premise = REVISE_TEST_GEN_PREMISE
        else:
            test_format_instruction = TEST_GEN_INSTRUCTIONS
            premise = TEST_GEN_PREMISE
        

        test_gen_message = {
            'system': "",
            'user': '\n'.join([
                premise,
                test_format_instruction,
                "<issue>",
                issue_text,
                "</issue>",
                f"<relevant_files>\n{snippets}\n</relevant_files>\n" if snippets else "",
                f"<sample_test_script>\n```python\n{test_script}\n```\n</sample_test_script>\n<test_output>\n{test_output}\n</test_output>" if revise_test else "",
            ])
        }
        
        return test_gen_message
    
    
    
    def generate_test_results(self, llm_message):
        
        responses = generate_response(
            model_client=self.repair_model, 
            model_name=self.repair_model_name, 
            temperature=self.temperature, 
            messages={'system': llm_message['system'], 'user': llm_message['user']},
            max_tokens=self.max_tokens,
            )

        
        results = []
        for response in responses:
            response_content = response.content
            if isinstance(response_content, list): ## claude 4 returns a list of dicts
                assert len(response_content) == 1, f'Expected 1 response, got {len(response_content)}'
                response_content = response_content[0]['text']
            test_script = extract_python_blocks(response_content)
            if len(test_script) == 0:
                logging.warning(f'No valid test script generated for {self.instance_id} with model {self.repair_model_name} and context {self.context_type}')
                processed_test_script = []
                raw_test_scripts = []
            else:
                processed_test_script = [create_patch_from_code(test_script[-1], len(test_script))] ## only the last test is added as reasoning traces may gradually revise the test
                raw_test_scripts = test_script[-1:]
            results.append({
                'response': response_content,
                'test_script': processed_test_script,
                'raw_test_scripts': raw_test_scripts,
            })
            

        return results
    
    def llm_judge(self, 
               instance, 
               context_file_or_data,  
               temperature,
               run_num,
               context_type='patches',):
        """Generate inference results based on localization results or patch data.
        """

        assert 'patch' in context_type.lower()
        self.temperature = temperature
        self.run_num = run_num
        if os.path.exists(self.out_inference_file):
            patch_id = f"{self.repair_model_name}_{context_type}_{temperature}_{run_num}"
            prev_inference_results = read_problems_list(self.out_inference_file)
            if instance['instance_id'] in prev_inference_results:
                for result in prev_inference_results[instance['instance_id']]:
                    if patch_id == f"{result['model']}_{result['context']}_{result['temp']}_{result['run_num']}":
                        logging.info(f'Skipping {patch_id} for {instance["instance_id"]} as it already exists')
                        return {instance['instance_id']: [result]}
        llm_message, code_context = self.process_solutions_and_generate_llm_judge_prompt(instance, context_file_or_data)
        logging.info(f'Running LLM judge...')

        start_t = time.time()
        results = self.generate_llm_judge_results(llm_message)
        end_t = time.time()
        
        logging.info(f'Received LLM judge response in {end_t - start_t} seconds')
        responses = []
        chosen_results = []
        for idx, result in enumerate(results):
            choices = {f"{chr(65 + i)}": item for i, item in enumerate(code_context['choices'])}
            chosen_result = choices[result['llm_choice']]
            chosen_patch_id = f"{chosen_result['model']}_{chosen_result['context']}_{chosen_result['edit_style']}_{chosen_result['temp']}_{chosen_result['run_num']}"
            logging.info(result['response'])
            responses.append(result['response'])
            chosen_results.append(chosen_result)
            repair_data = {instance['instance_id']: {
                'instance_id': instance['instance_id'],
                'final_prompt': llm_message,
                'input_num_tokens': count_llm_tokens(llm_message['user']),
                'llm_output': result['response'], 
                'output_num_tokens': count_llm_tokens(result['response']),
                'model_patch': chosen_result['model_patch'],
                'chosen_patch_id': chosen_patch_id,
                'model': self.repair_model_name,
                'temp': self.temperature,
                'run_num': self.run_num+idx,
                'context': context_type,
            }}
            

            with FileLock(self.out_inference_file + ".lock"):  
                write_jsonl(filename=self.out_inference_file, data=repair_data, append=True)    


        return {instance['instance_id']: chosen_results}

    def process_solutions_and_generate_llm_judge_prompt(self, 
               instance, 
               context_file_or_data,
               context_type='patches',):
        """Takes the localization results and generate a prompt for the repair stage based on 
                the requested edit_style
        """

        self.instance = instance
        assert isinstance(instance, dict)
        self.instance_obj = create_instance_obj(instance, repo_playground=self.repo_playground)
        self.instance_id = instance['instance_id']        

        logging.info('Retrieving code contexts for all candidate solutions...')
        code_context = self.set_context(context_file_or_data=context_file_or_data, context_type=context_type)
        logging.info(f'Generating LLM judge prompt...')
        llm_message = self.generate_llm_judge_prompt(
                code_context['code_map'], 
                code_context['choices'])
        
        return llm_message, code_context
    
    
    def generate_llm_judge_prompt(self, code_context, choices):
        """Returns a prompt for the LLM to judge between multiple candidate patches
        
        The prompt includes:
        - The issue description
        - Relevant code context
        - Multiple candidate patches labeled A, B, C, etc.
        
        The LLM will evaluate the patches and select the best one based on:
        - How well it addresses the issue
        - Code quality and maintainability
        - Minimal changes to existing functionality
        """

        issue_text = self.instance['problem_statement']
        
        snippets = extract_and_format_code_context(code_context, self.instance_obj, add_line_numbers=False, max_tokens=self.max_input_tokens)
        
        llm_judge_message = {
            'system': "",
            'user': '\n'.join([
                META_JUDGE_SOLUTION_PREMISE,
                "<issue>",
                issue_text,
                "</issue>",
                "<relevant_files>",
                snippets,
                "</relevant_files>\n",
                "<choices>",
                "\n".join(f"{chr(65 + i)}: {item['model_patch']}" for i, item in enumerate(choices)),
                "</choices>\n"
            ])
        }
        
        return llm_judge_message
    
    def generate_llm_judge_results(self, llm_message):
        
        responses = generate_response(
            model_client=self.repair_model, 
            model_name=self.repair_model_name, 
            temperature=self.temperature, 
            messages={'system': llm_message['system'], 'user': llm_message['user']},
            max_tokens=self.max_tokens,
            )

        
        results = []
        for response in responses:
            response_content = response.content
            if isinstance(response_content, list): ## claude 4 returns a list of dicts
                assert len(response_content) == 1, f'Expected 1 response, got {len(response_content)}'
                response_content = response_content[0]['text']
            
            results.append({
                'response': response_content,
                'llm_choice': extract_llm_choice(response_content)
            })
            

        return results
    
    
    def postprocess_dict_edits(self, dict_edits):
        """Postprocess edits.
        
        Retrieve full file path from the repo graph.
        Sort edits according to start line within each file.
        """

        edit_results = {}
        for obj in dict_edits:
            filepath = self.repo_graph.match_file_name(obj['filepath'])
            if not filepath:
                logging.error(f"{obj} cannot be applied because {obj['filepath']} does not exist!")
                continue

            content = obj['content']

            # add a new line character at the end
            if not content.endswith('\n'):
                content = content + '\n'

            if filepath not in edit_results:
                edit_results[filepath] = [{
                    'start': obj['start'],
                    'end': obj['end'],
                    'content': content}]
            else:
                edit_results[filepath].append({
                    'start': obj['start'],
                    'end': obj['end'],
                    'content': content})

        for filepath, edits in edit_results.items():
            edit_results[filepath] = sorted(edits, key=lambda x: x['start'])

        return edit_results
    
    def verify_edit_results(self, edit_results):
        """Verfity the edit results are valid.
        
        Return a list of OverlapEdit objects, if any.
        """

        overlaps = []
        for fname, edits in edit_results.items():
            for i in range(len(edits) - 1):
                if edits[i]['end'] >= edits[i+1]['start']:
                    overlaps.append(OverlapEdit(fname, edits[i], edits[i+1]))

        return overlaps

    
def create_repair_agent(solution: Dict[str, Any], 
                        repo_playground: str,
                        log_dir: str,
                        out_inference_file: str = 'summary_inference.jsonl',
                        out_eval_file: str = 'summary_eval.jsonl',
                        max_tokens: int = 4096,
                        max_input_tokens: int = 115000) -> RepairAgent:
    """Create and configure a RepairAgent instance."""
    return RepairAgent(
        log_dir=log_dir,
        repair_model_info=read_config(default_config_path())[solution['model']],
        max_tokens=max_tokens,
        out_inference_file=out_inference_file,
        out_eval_file=out_eval_file,
        repo_playground=repo_playground,
        retrieval_hits=solution.get('retrieval_hits', 1),
        max_input_tokens=max_input_tokens
    )
