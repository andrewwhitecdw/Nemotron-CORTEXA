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

from collections import OrderedDict
from bisect import bisect_left, bisect_right
import copy
from autoswe.utils.util import (
    get_golden_patch_files, 
    parse_diff_for_filenames_and_starting_lines
)
from autoswe.utils.repo_foundary import repo_to_top_folder

''' content_map style:
content_map = {file: context} if context == 'ALL', it means include all that
content_map = {
    'requests/requests/sessions.py': 
        {'classes': {
            'SessionRedirectMixin': {'methods': ['resolve_redirects']}},
        'functions': ['merge_setting']
        }
}
'''

def find_and_remove_nested_functions(functions_dict):
    function_list = [(func_name, func_content['start_line'], func_content['end_line']) for func_name, func_content in functions_dict.items()]

    nested_functions = set()
    for func1 in function_list:
        name1, start1, end1 = func1
        for func2 in function_list:
            name2, start2, end2 = func2
            if name1 != name2 and start2 < start1 and end1 < end2:
                nested_functions.add(name1)
                break  
    
    for nested_function in nested_functions:
        functions_dict.pop(nested_function, None)

    return functions_dict


def find_matching_line(file_content, target_line, start, end, step):
    """
    Searches for a matching line in file_content within the range from start to end with a given step.
    """
    for cur_line in range(start, end, step):
        if file_content[cur_line].strip() == target_line.strip():
            return cur_line
    return None


def extract_patch_starting_line_number(instance_obj):
    try:
        files = get_golden_patch_files(instance_obj.instance)
    except:
        ## FIXME: if patch couldn't be parsed, skip the instance
        ## unidiff.errors.UnidiffParseError: Hunk is shorter than expected
        return None
    if '/dev/null' in files: ## FIXME: skipping instances that create a new file
        return None
    if any(not f.endswith('.py') for f in files): ## FIXME: skipping non-python codes
        return None
    entities = parse_diff_for_filenames_and_starting_lines(instance_obj.instance['patch'])
    for f in files:
        repo_folder = repo_to_top_folder(instance_obj.instance['repo'])
        file_path = f'{repo_folder}/{f}'
        file_content = instance_obj.python_files[file_path]['text']
        if len(file_content) == 0:
            continue

        for line in entities[f]['starting_lines']:
            target_line = entities[f]['first_lines'][line].strip()
            if file_content[int(line)].strip() == target_line:
                continue

            # Search forward from the current line
            match_forward = find_matching_line(file_content, target_line, line + 1, len(file_content), 1)
            if match_forward is not None:
                entities[f]['first_lines'][match_forward] = entities[f]['first_lines'][line]
                entities[f]['hunk_length'][match_forward] = entities[f]['hunk_length'][line]
                del entities[f]['first_lines'][line]
                continue

            # Search backward from the current line
            match_backward = find_matching_line(file_content, target_line, line - 1, -1, -1)
            if match_backward is not None:
                entities[f]['first_lines'][match_backward] = entities[f]['first_lines'][line]
                entities[f]['hunk_length'][match_backward] = entities[f]['hunk_length'][line]
                del entities[f]['first_lines'][line]
                
    return entities



def get_edited_entities_name(edits, instance_obj):
    content_map = {}
    repo_prefix = repo_to_top_folder[instance_obj.instance['repo']]
    for path in edits:
        whole_class_included = set()
        function_included = set()
        lines = sorted(list(edits[path]['lines']))
        new_entities = edits[path]['new_entities']
        f_path = f'{repo_prefix}/{path}'
        # skip new file
        if f_path not in instance_obj.python_files:
            continue

        file = instance_obj.python_files[f_path]
        content_map[f_path] = {'classes': {}, 'functions': []}
        if len(new_entities) > 0:
            if any(indent == 0 for indent in new_entities.values()):
                content_map[f_path] = 'ALL'
                continue
            else:
                indent_class_map = {}
                line_class_map = {}
                indent_function_map = {}
                line_function_map = {}
                for class_name, class_content in file['classes'].items():
                    line_class_map[class_content['start_line']-1] = class_name
                
                for func_name, func_content in file['functions'].items():
                    line_function_map[func_content['start_line']-1] = func_name
                    
                for idx, line in enumerate(file['text']):
                    ## the scope for this part will be the last class with one fewer indentation level
                    class_name = None
                    if idx in new_entities:
                        for f in OrderedDict(sorted(indent_class_map.items())):
                            if f < new_entities[idx]:
                                class_name = indent_class_map[f]
                        if class_name is None:
                            for f in OrderedDict(sorted(indent_function_map.items())):
                                if f < new_entities[idx]:
                                    func_name = indent_function_map[f]
                            function_included.add(func_name)
                        else:    
                            content_map[f_path]['classes'][class_name] = 'ALL'
                            whole_class_included.add(class_name)
                            left_idx = bisect_left(lines, file['classes'][class_name]['start_line'])
                            num_white_lines = 0
                            for l in file['text'][file['classes'][class_name]['end_line']:]:
                                if not l.strip():
                                    num_white_lines += 1
                                else:
                                    break
                            right_idx = bisect_right(lines, file['classes'][class_name]['end_line']+num_white_lines) ## in case the new content is added to the end of the class, the next line is also considered part of the class
                            lines = lines[:left_idx] + lines[right_idx:] 
                        if len(whole_class_included) + len(function_included) == len(new_entities):
                            break
                        
                    if idx in line_class_map:
                        class_name = line_class_map[idx]
                        indent_class_map[len(line) - len(line.lstrip())] = class_name      
                        
                    if idx in line_function_map:
                        func_name = line_function_map[idx]
                        indent_function_map[len(line) - len(line.lstrip())] = func_name                                       
        
        if len(lines) == 0:
            continue
        # Check classes
        for class_name, class_content in file['classes'].items():
            if class_name in whole_class_included:
                continue
            if any(class_content['start_line'] <= line <= class_content['end_line'] for line in lines):
                methods = [
                    m for m, m_content in class_content['methods'].items()
                    if any(m_content['start_line'] <= line <= m_content['end_line'] for line in lines)
                ]
                ## if there is any line that is edited in the class but doesn't belong the the methods,
                ## the whole class should be considered
                covered_lines = set()
                for m in methods:
                    for line in lines:
                        if class_content['methods'][m]['start_line'] <= line <= class_content['methods'][m]['end_line']:
                            covered_lines.add(line)
                if any(class_content['start_line'] <= line <= class_content['end_line'] and line not in covered_lines for line in lines):
                    content_map[f_path]['classes'][class_name] = 'ALL'
                else:
                    content_map[f_path]['classes'][class_name] = {'methods': methods} if methods else 'ALL'
                left_idx = bisect_left(lines, class_content['start_line'])
                right_idx = bisect_right(lines, class_content['end_line'])
                lines = lines[:left_idx] + lines[right_idx:]    
                
            if len(lines) == 0:
                continue
        
        if len(lines) == 0:
            continue
        
        # Check functions
        function_dict = find_and_remove_nested_functions(copy.deepcopy(file['functions']))
        content_map[f_path]['functions'] = [
            func_name for func_name, func_content in function_dict.items()
            if any(func_content['start_line'] <= line <= func_content['end_line'] for line in lines)
        ]
        
        content_map[f_path]['functions'].extend(list(function_included))
        content_map[f_path]['functions'] = list(set(content_map[f_path]['functions']))

        ## if there is any edit location left, the whole file must be considered
        remaining_lines = copy.deepcopy(lines)
        for f in content_map[f_path]['functions']:
            for line in lines:
                if function_dict[f]['start_line'] <= line <= function_dict[f]['end_line'] + 1: ## +1 to consider cases where the new content is added to the end of the function
                    remaining_lines.remove(line)

        if len(remaining_lines) != 0 or (len(content_map[f_path]['functions']) == 0 and len(content_map[f_path]['classes']) == 0):
            content_map[f_path] = 'ALL'
                    
    return content_map


def create_code_context(instance_obj, content_map, logger=None):
    '''
        given a content map of files and the contents you want from it, return the code map
        assuming that either the whole entity is needed, whether it's class, function, or the entire file
    '''
    
    if logger: logFunc = logger.warning
    else: logFunc = print
    code_map = {}
    for file, file_content in content_map.items():
        if file not in instance_obj.python_files:
            logFunc(f'{file} does not exist. Skipping!!')
            continue
        file_data = instance_obj.python_files[file]
        code_map[file] = []
        if isinstance(file_content, dict):
            if 'classes' in file_content:
                for class_name, class_content in file_content['classes'].items():
                    if isinstance(class_content, dict):
                        assert 'methods' in class_content
                        for method_name in class_content['methods']:
                            method = file_data['classes'][class_name]['methods'][method_name]
                            code_map[file].append({
                                'name': method_name,
                                'start_line': method['start_line'],
                                'end_line': method['end_line'],
                                'text': method['text'],
                                'file_length': len(file_data['text']),
                            })
                    elif class_content == 'ALL':
                        class_data = file_data['classes'][class_name]
                        code_map[file].append({
                            'name': class_name,
                            'start_line': class_data['start_line'],
                            'end_line': class_data['end_line'],
                            'text': class_data['text'],
                            'file_length': len(file_data['text']),
                        })
                    else:
                        raise ValueError(f'Unknown content for class {class_name}: {class_content}')

            if 'functions' in file_content:                    
                for func_name in file_content['functions']:
                    func_data = file_data['functions'][func_name]
                    code_map[file].append({
                        'name': func_name,
                        'start_line': func_data['start_line'],
                        'end_line': func_data['end_line'],
                        'text': func_data['text'],
                        'file_length': len(file_data['text']),
                    })    
                                  
        elif file_content == 'ALL':
            code_map[file].append({
                'name': file,
                'start_line': 1,
                'end_line': len(file_data['text']),
                'text': file_data['text'],
                'file_length': len(file_data['text']),
            })
                                  
        else:
            raise ValueError(f'Unknown content for {file}: {file_content}')
        
    return code_map
