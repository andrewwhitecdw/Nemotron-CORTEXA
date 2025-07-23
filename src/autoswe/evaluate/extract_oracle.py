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

import sys
import os
import re
from datasets import load_dataset
from tqdm import tqdm

from autoswe.utils.repo_foundary import (
    create_instance_obj,
    repo_to_top_folder
)
from autoswe.utils.util import (
    write_jsonl,
    get_golden_patch_files,
    get_root_path
)
from autoswe.utils.preprocess_input import (
    get_edited_entities_name, 
    find_matching_line
)


def parse_diff_for_filenames_and_lines_and_new_entities(instance_obj, patch_str=None):
    """Parse the patch file to extract the edited lines and their numbers,
       along with line number for new functions/classes
    """
    edits = {}
    current_file = None
    
    if not patch_str:
        patch_str = instance_obj.instance['patch']
    patch_list = patch_str.splitlines()
    for idx, line in enumerate(patch_list):
        if line.startswith('diff --git'):
            current_file = line.split(' ')[2][2:]
            edits[current_file] = {'lines': set(),
                                   'new_entities' : {} ## line_number: indent_level
                                   }
            names = set()
        elif line.startswith('@@'):
            # Extract the line numbers for the original file
            m = re.match(r'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@', line)
            if m:
                line_number = int(m.group(1)) - 1
                line_number = fix_hunk_starting_line(instance_obj, line_number, current_file, patch_list[idx+1:])
        elif line.startswith(' ') or (line.startswith('-') and line[1:].lstrip().startswith('#')): ## unchanged lines and deleted comments
            line_number += 1
        elif line.startswith('-') and not line.startswith('---'):
            line_number += 1
            if line[1:].strip():
                edits[current_file]['lines'].add(line_number)
            for pattern in [r'-\s*def\s+(\w+)\s*\(', r'-\s*class\s+(\w+)\s*\(', r'^-import' , r'^-from']:
                matched = re.match(pattern, line)
                if matched:
                    if matched.groups():
                        name = matched.group(1)
                        if name not in names:
                            names.add(name)
                            ## always keep track of the entity at the least indent level
                            if line_number not in edits[current_file]['new_entities'] or \
                                len(line[1:]) - len(line[1:].lstrip()) < edits[current_file]['new_entities'][line_number]:
                                edits[current_file]['new_entities'][line_number] = len(line[1:]) - len(line[1:].lstrip())           
                    else:
                        edits[current_file]['new_entities'][line_number] = len(line[1:]) - len(line[1:].lstrip())            
            
        elif line.startswith('+') and not line.startswith('+++'):
            if line[1:].strip():
                edits[current_file]['lines'].add(line_number)
            for pattern in [r'\+\s*def\s+(\w+)\s*\(', r'\+\s*class\s+(\w+)\s*\(', r'^\+import' , r'^\+from']:
                matched = re.match(pattern, line)
                if matched:
                    if matched.groups():
                        name = matched.group(1)
                        if name not in names:
                            names.add(name)
                            ## always keep track of the entity at the least indent level
                            if line_number not in edits[current_file]['new_entities'] or \
                                len(line[1:]) - len(line[1:].lstrip()) < edits[current_file]['new_entities'][line_number]:
                                edits[current_file]['new_entities'][line_number] = len(line[1:]) - len(line[1:].lstrip())     
                        else: ## it's not a new entity. an existing entity is being edited
                            ## assumes that no non-comment code comes between the `- def` line and `+ def` line
                            if line_number in edits[current_file]['new_entities']:
                                edits[current_file]['new_entities'].pop(line_number)
                    else:
                        edits[current_file]['new_entities'][line_number] = len(line[1:]) - len(line[1:].lstrip())            
        
    
    return edits

def fix_hunk_starting_line(instance_obj, line_number, current_file, target_line_content):
    repo_folder = repo_to_top_folder[instance_obj.instance['repo']]
    if f'{repo_folder}/{current_file}' not in instance_obj.python_files:
        return 0
    
    file_content = instance_obj.python_files[f'{repo_folder}/{current_file}']['text']
    if len(file_content) == 0 or \
        (file_content[line_number].strip() == target_line_content[0].strip() \
         and file_content[line_number+1].strip() == target_line_content[1].strip()):
        return line_number
    match_forward = find_matching_line(file_content, target_line_content[0], line_number + 1, len(file_content), 1)

    if match_forward is not None:
        ## make sure it's a match by checking the next line as well
        assert target_line_content[1][0] == ' ' ## FIXME: skipping cases that start with - or + meaning that the next line is changing
        match_forward_next = find_matching_line(file_content, target_line_content[1], match_forward, len(file_content), 1)
        if match_forward_next is not None:
            if file_content[match_forward_next-1].strip() == target_line_content[0].strip():
                return match_forward_next - 1
        
    match_backward = find_matching_line(file_content, target_line_content[0], line_number - 1, -1, -1)
    if match_backward is not None:
        return match_backward
    
    return line_number


if __name__ == '__main__':
    dataset_name = 'princeton-nlp/SWE-bench_lite'
    swebench = load_dataset(dataset_name, split='test')

    repo_playground = f'{os.path.dirname(os.path.dirname(get_root_path()))}/repo_playground'
    f_out_entity = f'{get_root_path()}/logs/swebench_lite_info/instance_content_map_oracle_entity.jsonl'
    f_out_file = f'{get_root_path()}/logs/swebench_lite_info/instance_oracle_file.jsonl'
    instance_content_map = {}
    instance_oracle_file = {}
    for instance in tqdm(swebench):
        instance_id = instance['instance_id']
        print(instance_id)
        instance_obj = create_instance_obj(instance_id, repo_playground=repo_playground, dataset_name=dataset_name)
        content_map = get_edited_entities_name(parse_diff_for_filenames_and_lines_and_new_entities(instance_obj), instance_obj)
        repo_folder = repo_to_top_folder[instance_obj.instance['repo']]
        oracle_files = [f'{repo_folder}/{file}' for file in get_golden_patch_files(instance_obj.instance)]
        instance_content_map[instance_id] = {'instance_id': instance_id, 'content_map': content_map}
        instance_oracle_file[instance_id] = {'instance_id': instance_id, 'oracle_files': oracle_files}
        
        write_jsonl(f_out_entity, instance_content_map)
        write_jsonl(f_out_file, instance_oracle_file)