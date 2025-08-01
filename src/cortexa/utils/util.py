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

import re
import tiktoken
import os
import logging
from typing import Dict, Iterable
import json
import pickle
import unidiff
import re
import datetime, pytz
import secrets
import string
import numpy as np
from openai import OpenAI
import tiktoken
from multiprocessing import Pool
from pathlib import Path
import pickle
import yaml
import cortexa
import difflib
import shutil

from langchain.schema import AIMessage


def is_test(name, test_phrases=None):
    if test_phrases is None:
        test_phrases = ["test", "tests", "testing"]
    words = set(re.split(r" |_|\/|\.", name.lower()))
    return any(word in words for word in test_phrases)


def count_llm_tokens(text, model='gpt-4-turbo'):
    try:
        encoder = tiktoken.encoding_for_model(model)
        tokens = encoder.encode(text)
        return len(tokens)
    except Exception as e:
        print(f"Error counting tokens: {e}")
        return -1


def create_patch_from_code(python_code: str, test_id=0):
        patch_header = f"""diff --git a/reproduce_bug_{test_id}.py b/reproduce_bug_{test_id}.py
new file mode 100644
index 0000000..e69de29
"""
        patch_body = []
        patch_body.append("--- /dev/null")
        patch_body.append(f"+++ b/reproduce_bug_{test_id}.py")

        code_lines = python_code.split("\n")
        patch_body.append(f"@@ -0,0 +1,{len(code_lines)} @@")

        for line in code_lines:
            patch_body.append(f"+{line}")

        return patch_header + "\n".join(patch_body) + "\n"
    
    
    

def get_lines_from_file(file_name, start_line=-1, end_line=-1, include_lineno=False):
    """Return lines in file_name from start_line to end_line, inclusive.
    
    If both start_line and end_line are -1, return the whole file text.

    If include_lineno is True, prepend line numbers (1-indexed).
    """

    with open(file_name, 'r') as f:
        lines = f.readlines()

    if start_line == -1 and end_line == -1:
        start_line = 0
        end_line = len(lines) - 1

    extracted_lines = lines[start_line:end_line+1]
    if not include_lineno:
        return extracted_lines
    
    number_lines = []
    for i in range(start_line, end_line+1):
        number_lines.append(str(i+1) + extracted_lines[i-start_line])

    return number_lines


def get_root_path():
    return str(Path(cortexa.__file__).resolve().parent)

def generate_random_string(length=12):
    """Generate a random string with the given length."""
    characters = string.ascii_letters + string.digits
    random_string = ''.join(secrets.choice(characters) for _ in range(length))
    return random_string


def get_current_ts(zone='US/Pacific'):
    return datetime.datetime.now(pytz.timezone(zone)).strftime(
        '%Y-%m-%dT%H-%M-%S.%f')

tstamp = None
def get_ts():
    global tstamp
    if not tstamp:
        tstamp = get_current_ts()
    return tstamp

def print_stats(l, label='stat'):
    l_np=np.array(l)
    print('#:', len(l))
    print(f'min {label}:', l_np.min())
    print(f'max {label}:', l_np.max())
    print(f'mean {label}: {l_np.mean():.2f}')
    print(f'std {label}: {l_np.std():.2f}')
    
def remove_duplicates(lst):
    seen = set()
    return [x for x in lst if not (x in seen or seen.add(x))]
    

def read_problems(evalset_file) -> Dict[str, Dict]:
    return {f'{task["instance_id"]}': task for task in stream_jsonl(evalset_file)}  


def read_problems_list(evalset_file) -> Dict[str, Dict]:
    problems = {}
    for task in stream_jsonl(evalset_file):
        if task["instance_id"] not in problems:
            problems[task["instance_id"]] = [task]
        else:
            problems[task["instance_id"]].append(task)
    return problems


def stream_jsonl(filename: str) -> Iterable[Dict]:
    """
    Parses each jsonl line and yields it as a dictionary
    """
    with open(filename, "r") as fp:
        for line in fp:
            if any(not x.isspace() for x in line):
                yield json.loads(line)

def write_jsonl(filename: str, data: Dict[str, Dict], append: bool = False):
    """
    Writes an iterable of dictionaries to jsonl
    Skipping None in data
    """
    if append:
        mode = 'ab'
    else:
        mode = 'wb'
    filename = os.path.expanduser(filename)
    
    with open(filename, mode) as fp:
        for x in data:
            if x:
                fp.write((json.dumps(data[x]) + "\n").encode('utf-8'))
                

def write_pickle(pickle_file_path, data):
    with open(pickle_file_path, 'wb') as filep:
        pickle.dump(data, filep, pickle.HIGHEST_PROTOCOL)
        

def extract_patch_code(text):
    # Define the regular expression patterns for both formats
    pattern_backticks = re.compile(r'```patch\s*(.*?)\s*```', re.DOTALL)
    pattern_tags = re.compile(r'<patch>\s*(.*?)\s*</patch>', re.DOTALL)
    
    # Find all matches for both patterns
    matches_backticks = pattern_backticks.findall(text)
    matches_tags = pattern_tags.findall(text)
    
    # Combine the matches into a single list
    matches = matches_backticks + matches_tags
    assert len(matches) == 1
    
    return matches[0]

def llm_output_to_patch(text):
    pattern_old = r'--- a/[^/]+/'
    pattern_new = r'\+\+\+ b/[^/]+/'
    patch = extract_patch_code(text)
    patch = re.sub(pattern_old, '--- a/', patch)
    patch = re.sub(pattern_new, '+++ b/', patch)
    patch_lines = patch.split('\n')
    final_patch = f"""diff --git {patch_lines[0][4:]} {patch_lines[1][4:]}\n{patch}"""
    
    return final_patch

def extract_signature(text):
    # Regular expression to match the signature of class/method/function
    signature_pattern = re.compile(r'^\s*(class|def)\s+[^\(:]+[^\)]*\)?', re.MULTILINE)
    match = signature_pattern.search(text)
    
    if match:
        return match.group(0)
    return "Unknown signature"

def extract_signature_exclude_docstring(text):
    signature = ""
    inside_signature = False
    
    for line in text.splitlines():
        # Check if the line starts a signature (class or def)
        if re.match(r'^\s*(?:async)?\s*(class|def)\s', line) or inside_signature:
            signature += line.strip() + " "
            inside_signature = True
            
            # Check if the line ends the signature (ends with ':')
            if line.strip().endswith(':'):
                inside_signature = False
                break

    if signature:
        return signature.strip()
    return None

def extract_scores(text):
    metric_pattern = re.compile(r'(\w[\w\s\(\)]+):\nScore:\s*(\d)\nJustification:\s*(.*?)(?=\n\w|\Z)', re.DOTALL)

    parsed_results = {}

    # Find all matches for each metric
    for match in metric_pattern.finditer(text):
        metric_name = match.group(1).strip()
        score = int(match.group(2).strip())
        justification = match.group(3).strip()
        
        parsed_results[metric_name] = score

    return parsed_results


def extract_filenames(text):
    # Regular expression to match the 'diff --git' line and capture python filenames
    diff_pattern = re.compile(r'^diff --git (?:a/|b/)?(.+?) (?:a/|b/)?(.+?)$', re.MULTILINE)
    matches = diff_pattern.findall(text)
    filenames = list(set([match[1] for match in matches if '/dev/null' not in match[1]]))   
    
    return filenames

# Regular expression pattern to match ```python\n{text}\n```
PYTHON_BLOCK_PATTERN = r"```python\n(.*?)\n```"
def extract_python_blocks(text):
    """Extract Python code blocks from the given text."""
    python_blocks = re.findall(PYTHON_BLOCK_PATTERN, text, re.DOTALL)
    if python_blocks:
        return python_blocks
    
    pattern = re.compile(
        r"""
        ^-+\s*                      # Line with only dashes
        \n                         # Newline
        (                          # Start capture group for the code block
            \#\!/usr/bin/env\ python.*?   # Shebang line and rest of the code (non-greedy)
            (?=                    # Lookahead to find where to stop:
                \n^-+\s*$          # Either another line of dashes
                |                  # OR
                \Z                # End of string
            )
        )
        """,
        re.MULTILINE | re.DOTALL | re.VERBOSE
    )

    match = pattern.search(text)
    return [match.group(1).strip().replace('#!/usr/bin/env python', '')] if match else []

EDIT_COMMAND_PATTERN = r'<edit>(.*?)</edit>'
def extract_edit_commands(text):
    return re.findall(EDIT_COMMAND_PATTERN, text, re.DOTALL)

DICT_IN_PYTHON_BLOCK_PATTERN = r"```python\n\{(.*?)\n\}```"
def extract_dict_in_python_blocks(text):
    """Extract Python code blocks from the given text."""
    return re.findall(DICT_IN_PYTHON_BLOCK_PATTERN, text, re.DOTALL)

def code_extractor(str_data):
    list_data = str_data.splitlines()
    
    start_ind = list_data.index('--- BEGIN FILE ---')
    end_ind = list_data.index('--- END FILE ---')
    return '\n'.join(list(filter(lambda line: line != "```", list_data[start_ind+1: end_ind])))

def print_diff(string1, string2, only_diff=True):
    string1 = string1.splitlines()
    string2 = string2.splitlines()
    diff = difflib.ndiff(string1, string2)
    if only_diff:
        diff_edit = [d for d in diff if d.startswith('+') or d.startswith('-') or d.startswith('?')]
    else:
        diff_edit = [d for d in diff]
    print('\n'.join(diff_edit))  # Outputs the difference in a readable format
    
def add_lines_list(content, add_line_numbers=True, start=1):
    content_with_lines = list()
    for ix, line in enumerate(content, start=start):
        if add_line_numbers:
            content_with_lines.append(f"{ix} {line}")
        else:
            content_with_lines.append(f"{line}")
    return content_with_lines

def add_lines(content, add_line_numbers=True, start=1):
    return "\n".join(add_lines_list(content, add_line_numbers, start))

def entity_starting_number(entity):
    return entity['start_line']

def make_code_text(files_dict, add_line_numbers=True, max_tokens=128000):
    all_text = ""
    num_tokens = 0
    for filename, contents in files_dict.items():
        new_text = f"[start of {filename}]\n"
        if isinstance(contents, list):
            prev_end = 0
            contents = sorted(
                contents, key=entity_starting_number, reverse=False
            )
            for content in contents:
                if prev_end != content['start_line'] - 1:
                    new_text += '\n...\n' ## indicating that some parts of code is excluded 
                new_text += add_lines(content['text'], add_line_numbers, start=content['start_line'])
                prev_end = content['end_line']
            if content['end_line'] != content['file_length']:
                new_text += '\n...\n' ## indicating that some parts of code is excluded 
        elif isinstance(contents, str):
            new_text += add_lines(contents.splitlines(), add_line_numbers)
        else:
            raise ValueError(f'Unexpected input type of {type(contents)}')
        new_text += f"\n[end of {filename}]\n"
        new_tokens_count = count_llm_tokens(new_text)
        if num_tokens + new_tokens_count < max_tokens:
            all_text += new_text
            num_tokens += new_tokens_count
        else:
            print(f'Cannot include {filename} as the number of tokens will be {num_tokens + new_tokens_count} which exceeds max token count of {max_tokens}')
            break
    return all_text.strip("\n")


def find_add_line_numbers(instance_obj, file_paths, lines_to_search):
    # Search for lines in the file content and get line numbers
    lines_with_numbers = [l for l in lines_to_search]
    start_idx = 0
    f_idx = 0
    code_chunk = True
    for idx, search_line in enumerate(lines_to_search):
        if search_line.startswith('###'):
            if file_paths[f_idx] not in instance_obj.python_files:
                raise RuntimeError(f'{file_paths[f_idx]} does not exist.')
            file_lines = instance_obj.python_files[file_paths[f_idx]]['text']
            lines_with_numbers[idx] = f"### {file_paths[f_idx]}"
            f_idx += 1
            start_idx = 0
            
        elif '...' in search_line:
            code_chunk = False
            continue
        else:
            for index, line in enumerate(file_lines[start_idx:]):
                if not search_line.strip():
                    if code_chunk and not line.strip():
                        if idx > 0:
                            if lines_to_search[idx-1].strip() in file_lines[start_idx+index-1]:
                                lines_with_numbers[idx] = f'{start_idx+index + 1} {search_line}'
                                start_idx += index+1
                                break
                else:
                    code_chunk = True
                    if search_line.strip() in line:
                        lines_with_numbers[idx] = f'{start_idx+index + 1} {search_line}'
                        start_idx += index+1
                        break
        
    assert len(lines_to_search) == len(lines_with_numbers)
    return lines_with_numbers


def get_python_files(python_files, structure):
    for k, v in structure.items():
        if k.endswith('.py'): python_files[v['relative_path']] = v
        elif len(v) > 0:
            if type(v) is dict:
                get_python_files(python_files, v)

def get_readme_files(readmes, structure):
    for k, v in structure.items():
        if k.split('/')[-1].lower().startswith('readme'): readmes[v['relative_path']] = v
        elif not k.endswith('.py') and len(v) > 0:
            if type(v) is dict:
                get_readme_files(readmes, v)

def get_golden_patch_files(instance, file_prefix='a/'):
    '''
        instance: a problem instance from SWE-bench
    '''
    if isinstance(instance, dict) and 'patch' in instance:
        patch = unidiff.PatchSet(instance['patch'])
    else:
        patch = unidiff.PatchSet(instance)
    return [patched_file.source_file.split(file_prefix, 1)[-1] for patched_file in patch]

def get_starting_edit_line_patch(diff_text):
    """
    Parses the diff text to extract the starting line of lines affected by the patch.
    
    :param diff_text: The raw diff input as a string.
    :return: A list of the starting line of the changed lines.
    """
    line_change_pattern = re.compile(r'@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@')
    start_changed_lines = [int(match.group(1)) for match in line_change_pattern.finditer(diff_text)]
    
    return start_changed_lines

def parse_diff_for_filenames_and_lines(diff_text):
    """
    Parse the diff text to extract the filenames and the starting line numbers of edits.
    
    :param diff_text: The raw diff input as a string.
    :return: A dictionary where keys are filenames and values are lists of starting line numbers of edits.
    """
    # Regex patterns to extract the file names and line numbers
    file_change_pattern = re.compile(r'^diff --git a/(.*?) b/(.*?)$')
    line_change_pattern = re.compile(r'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@')

    files_and_lines = {}
    current_file = None

    for line in diff_text.splitlines():
        file_match = file_change_pattern.match(line)
        if file_match:
            current_file = file_match.group(2)  # We take the 'b/...' file as the current file
            files_and_lines[current_file] = []

        line_match = line_change_pattern.match(line)
        if line_match and current_file:
            start_line = int(line_match.group(1))
            hunk_length = int(line_match.group(2))
            files_and_lines[current_file].extend(range(start_line, start_line + hunk_length))

    return files_and_lines


def parse_diff_for_filenames_and_starting_lines(patch_str):
    """Parse the patch file to extract the edited lines and their line numbers,
    """
    edits = {}
    current_file = None
    
    patch_list = patch_str.splitlines()
    for idx, line in enumerate(patch_list):
        if line.startswith('diff --git'):
            current_file = line.split(' ')[2][2:]
            edits[current_file] = {'starting_lines': set(),
                                   'first_lines' : {}, ## line_number: code
                                   'hunk_length' : {}  ## line_number: hunk_length
                                   }
        elif line.startswith('@@'):
            # Extract the line numbers for the original file
            m = re.match(r'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@', line)
            if m:
                line_number = int(m.group(1)) - 1
                if m.group(2) is not None:
                    hunk_length = int(m.group(2))
                else:
                    hunk_length = 0
                
            edits[current_file]['starting_lines'].add(line_number)
            edits[current_file]['first_lines'][line_number] = patch_list[idx+1]
            edits[current_file]['hunk_length'][line_number] = hunk_length

    return edits


def get_model_client(model_info):

    try:
        if 'api_key' not in model_info:
            assert 'api_key_name' in model_info
            api_key = os.environ[model_info['api_key_name']]
            model_info['api_key'] = api_key
        model_url, api_key = model_info['base_url'], model_info['api_key']
    except Exception as e:
        logging.error(repr(e))
        raise e
    
    model = OpenAI(
        base_url=model_url,
        api_key=api_key
    )

    return model


def truncate_messages(messages, max_output_tokens, token_limit=128000):
    """Truncate messages to fit the token limit.
    
    messages is a dict with two keys: 'system' and 'user'
    first truncate the system message then the user message.
    The end result is such that the total number of input tokens = token_limit - max_output_tokens
    """

    # use gpt-4o tokenizer to count tokens
    encoding = tiktoken.get_encoding("o200k_base")

    system_tokens = encoding.encode(messages['system'])
    user_tokens = encoding.encode(messages['user'])

    input_token_limit = token_limit - max_output_tokens
 
    if len(system_tokens) > input_token_limit:
        truncated_system_tokens = system_tokens[:input_token_limit]
    else:
        truncated_system_tokens = system_tokens
    
    # Calculate remaining tokens for user message
    remaining_tokens = input_token_limit - len(truncated_system_tokens)
    truncated_user_tokens = user_tokens[:remaining_tokens] if remaining_tokens > 0 else []
    
    # Decode back to strings
    truncated_system = encoding.decode(truncated_system_tokens)
    truncated_user = encoding.decode(truncated_user_tokens)

    return {
        'system': truncated_system,
        'user': truncated_user
    }


def generate_response(
        model_client, 
        model_name, 
        temperature, 
        messages,
        max_tokens=1024, 
        num_response=1):
    """Generate LLM response based on input messages.
    
    messages is a dict with two keys: 'system' and 'user'
    Return a list of AIMessage objects.
    """
    
    system_msg = messages['system']
    user_msg = messages['user']
    responses = []

    # openai api
    if system_msg:
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
    else:
        messages = [
            {"role": "user", "content": user_msg},
        ]

    model_info = {'base_url': model_client.base_url, 'api_key': model_client.api_key}
    tasks = [(model_info, model_name, messages, temperature, max_tokens) for _ in range(num_response)]

    responses = []
    for task in tasks:
        responses.append(make_request(*task))
    
    return [AIMessage(content=response) for response in responses]


def make_request(
        model_info,
        model_name, 
        messages, 
        request_temperature,
        max_tokens):
    
    model_client = get_model_client(model_info)
    completion = model_client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=request_temperature,
        max_tokens=max_tokens,
        stream=False
    )
    return completion.choices[0].message.content


def save_to_json(data: dict, filename: str) -> None:
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def default_config_path():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), 'model_config.yml')

def read_config(config_f):
    with open(config_f, 'r') as f:
        config = yaml.safe_load(f)

    return config

def command_exists(command):
    return shutil.which(command) is not None

def looks_like_path(path):
    return isinstance(path, str) and (
        os.path.isabs(path) or os.path.sep in path or os.path.altsep and os.path.altsep in path
    )

def read_jsonl(file_path):
    """
    Read a JSONL file and return a list of JSON objects.
    
    Args:
        file_path (str): Path to the JSONL file
        
    Returns:
        list: List of dictionaries, each representing a JSON object
    """
    data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            for line in file:
                if line.strip():  # Skip empty lines
                    json_obj = json.loads(line.strip())
                    data.append(json_obj)
        return data
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found")
        return None
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON: {e}")
        return None
