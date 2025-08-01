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

from functools import cmp_to_key
import json
import logging
import os
import pickle
import re
import time

from cortexa.localize.prompts import PROMPTS_DICT, SUMMARIZE_ISSUE
from cortexa.utils.graph import CodeSnippet
from cortexa.utils.util import get_lines_from_file, get_model_client, generate_response


logging.basicConfig(level=logging.INFO)

def make_location(name, file, location):
    return {
        'name': name,
        'file': file,
        'location': location
    }


def load_retrieval(ret_f, instance_id=''):
    """Return the retrieval data.
    
    If ret_f is a .jsonl file, it has one line.
    If ret_f is a .pickle file, it contains a dictionary of {instance_id: (ordered_files, golden_patch_files)}
    """

    top_files = []
    if ret_f.endswith('.jsonl'):
        with open(ret_f, 'r') as file:
            # Read each line in the file
            for line in file:
                data = json.loads(line)

        top_hits = data['hits']
        for hit in top_hits:
            docid = hit['docid']
            if docid not in top_files:
                top_files.append(docid)
    elif ret_f.endswith('.pickle'):
        dedup_files = []
        assert instance_id != ''
        with open(ret_f, 'rb') as f:
            top_files = pickle.load(f)[instance_id][0]

        for f in top_files:
            if isinstance(f, str):
                f_name = f
            else:
                f_name = f['file_name']

            if f_name not in dedup_files:
                dedup_files.append(f_name)

        top_files = dedup_files

    return top_files


def format_str_info(code_dict, keep_code_dict):
    """Construct strings from code dict.
    
    Return a string for all the code to show in the next turn.
    A summary string for debugging purpose.
    A string containing invalid commands in code_dict, identified by having 'error' in the key.
    """

    snippets = []
    snippet_digests = []
    invalid_commands = []
    for command, value in code_dict.items():
        if 'error' in value:
            invalid_commands.append(command + ' ' + value['error'][0])
        else:
            snippet = ''
            snippet_digest = ''
            for f_name, codes in value.items():
                code_strs = []
                code_summary_strs = []
                for code in codes:
                    if code.class_name and code.name != code.class_name:
                        code_strs.append(f'method: {code.class_name}.{code.name}\n' + code.text)
                        code_summary_strs.append(f'method: {code.class_name}.{code.name}\n' + code.summary)
                    else:
                        code_strs.append(code.text)
                        code_summary_strs.append(code.summary)

                snippet += f'file: {f_name}\n' + '\n'.join(code_strs) + '\n'
                snippet_digest += f'file: {f_name}\n' + '\n'.join(code_summary_strs) + '\n'

            snippets.append(f'{command} returned the following code\n{snippet}')
            snippet_digests.append(f'{command} returned the following code\n{snippet_digest}')

    keep_snippets = []
    keep_snippet_digests = []
    for _, value in keep_code_dict.items():
        if 'error' in value:
            continue
        for f_name, codes in value.items():
            code_strs = []
            code_summary_strs = []
            for code in codes:
                if code.class_name and code.name != code.class_name:
                    code_strs.append(f'method: {code.class_name}.{code.name}\n' + code.text)
                    code_summary_strs.append(f'method: {code.class_name}.{code.name}\n' + code.summary)
                else:
                    code_strs.append(code.text)
                    code_summary_strs.append(code.summary)

            snippet = f'file: {f_name}\n' + '\n'.join(code_strs)
            snippet_digest = f'file: {f_name}\n' + '\n'.join(code_summary_strs)
            keep_snippets.append(snippet)
            keep_snippet_digests.append(snippet_digest)
        
    if keep_snippets:
        snippets.append('Additional relevant code snippets are\n' + '\n'.join(keep_snippets))
        snippet_digests.append('Additional relevant code snippets are\n' + '\n'.join(keep_snippet_digests))

    code_snippets = '\n'.join(snippets)
    code_snippets_digest = '\n'.join(snippet_digests)

    if invalid_commands:
        invalid_str = ' The following commands were invalid, most likely because the file names or the entity names for classes or functions were incorrect. Please produce correct names to retrieve code snippets. The invalid commands are\n' + '\n'.join(invalid_commands)
    else:
        invalid_str = ''

    return code_snippets, code_snippets_digest, invalid_str



class LocalizeAgent(object):
    
    def __init__(self, repo_graph, model_info, temperature=0, max_tokens=512, streaming=False):
        self.repo_graph = repo_graph
        # model_info is either a str for model_name
        # or a dict consisting of 'base_url', 'api_key' and 'model_name' for openai api
        if isinstance(model_info, str):
            self.model_name = model_info
        else:
            self.model_name = model_info['model_name']
        self.model_info = model_info
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.streaming = streaming
        self.model_client = get_model_client(model_info=model_info)

    def update_model(self, model_info, temperature=0, max_tokens=512, streaming=False):
        if isinstance(model_info, str):
            self.model_name = model_info
        else:
            self.model_name = model_info['model_name']
        self.model_info = model_info
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.streaming = streaming
        self.model_client = get_model_client(model_info=model_info)

    def initialize(self, top_files, max_init_f=10):
        top_files = top_files[:max_init_f]
        matched_top_files = []
        for top_f in top_files:
            matched_top_f = self.repo_graph.match_file_name(top_f)
            if matched_top_f:
                matched_top_files.append(matched_top_f)
        self.top_files = matched_top_files

    def localize(self, 
                 query_text, 
                 max_turn=5, 
                 query_id='', 
                 debug=False, 
                 task_type='code_retrieval', 
                 use_summary=False):
        """Agentic localization."""

        self.repo_graph.restart_lsp_server()
        self.query_id = query_id

        # present top entites from top files only
        top_level_entity = self.repo_graph.format_top_level_entity(self.top_files)

        # agent strategy:
        # start with a top-level entity
        # optionally follow dependency relation to gather info
        # end with a top-level entity or a whole file for editing

        code_snippets = ''
        code_snippets_digest = ''
        invalid_str = ''
        history = {}
        # key is command
        # value is a dict mapping filenames to a list of CodeSnippets
        direct_prompt_res = {}
        code_dict = {}
        code_history = {}
        keep_code_dict = {}

        command_history = []
        turn_idx = 0

        system_prompt = PROMPTS_DICT[task_type]['system']
        start_prompt = PROMPTS_DICT[task_type]['start']
        middle_prompt = PROMPTS_DICT[task_type]['middle']
        end_prompt = PROMPTS_DICT[task_type]['end']

        if use_summary:
            messages = {
                'system': '',
                'user': SUMMARIZE_ISSUE.format(query_text=query_text)
            }

            logging.info(f"Summarizing issue with {self.model_name} with temperature {self.temperature}. Waiting for response...")
            response_start = time.time()

            response_lst = generate_response(
                model_client=self.model_client,
                model_name=self.model_name,
                temperature=self.temperature,
                messages=messages,
                max_tokens=self.max_tokens)
            
            query_text = response_lst[0].content

            response_end = time.time()
            logging.info(f'Received response in {response_end - response_start} seconds')
            print(query_text)

        while turn_idx < max_turn:
            if turn_idx == 0:
                system_msg = system_prompt
                user_msg = start_prompt.format(
                    entity_description=top_level_entity,
                    query_text=query_text)
            elif turn_idx == max_turn-1:
                system_msg = None
                user_msg = end_prompt.format(
                    query_text=query_text,
                    code_snippets=code_snippets)
            else:
                system_msg = system_prompt
                user_msg = middle_prompt.format(
                    query_text=query_text,
                    invalid_commands=invalid_str,
                    code_snippets=code_snippets)

            if debug:
                print('-----------------------')
                print(f'Turn #{turn_idx}')
                print('invalid command warning: ', invalid_str)
                print(code_snippets_digest)
            
            messages = {
                'system': system_msg,
                'user': user_msg
            }

            logging.info(f"[Turn {turn_idx+1}/{max_turn}] Running {self.model_name} with temperature {self.temperature}. Waiting for response...")
            response_start = time.time()

            response_lst = generate_response(
                model_client=self.model_client,
                model_name=self.model_name,
                temperature=self.temperature,
                messages=messages,
                max_tokens=self.max_tokens,
                num_response=1)
            
            response = response_lst[0]
            
            response_end = time.time()
            logging.info(f'Received response in {response_end - response_start} seconds')

            if debug:
                print(response.content)
                
            history[turn_idx] = {
                'prompt': messages,
                'response': response,
                'context': code_dict
                }

            code_dict, terminate = self.retrieve_code(
                response.content, 
                keep_code_dict,
                code_history,
                )

            if turn_idx == 0:
                direct_prompt_res = code_dict

            if terminate:
                return direct_prompt_res, code_dict, history
            else:
                # if a command has valid return value, keep it in the history
                for command in code_dict:
                    if code_dict[command] and command not in command_history:
                        command_history.extend(command)

                    # add to code_history
                    if command not in code_history:
                        code_history[command] = code_dict[command]
                    else:
                        code_history[command] = merge_code_dicts(
                            code_history[command], 
                            code_dict[command])

                turn_idx += 1

                # last turn present all history code snippets for selection
                if turn_idx == max_turn - 1:
                    code_snippets, code_snippets_digest, invalid_str = format_str_info(
                        {}, 
                        code_history)
                else:
                    code_snippets, code_snippets_digest, invalid_str = format_str_info(
                        code_dict, 
                        keep_code_dict)

        return direct_prompt_res, code_dict, history

    def resolve_entity(self, file_name, name, code_dict):
        """Find the start line number for an entity.
        
        We use file name and the entity name as the query. 
        First try to find in top-level entities.
        Then try to find in the code snippets in code_dict.
        Return a list of matched EntityLocation objects and an error message if entity is not found.
        """

        input_file_name = file_name
        # sometimes model will output a relative path
        if file_name not in self.repo_graph.files:
            file_name = self.repo_graph.match_file_name(input_file_name)
            # no such file in the repository
            if not file_name:
                return [], f'The file {input_file_name} does not exist!'

        # first look in the repo graph entities
        # potentially a class method
        name_parts = name.split('.')
        try:
            if len(name_parts) == 2:
                class_name, method_name = name_parts[0], name_parts[1]
                file_entities = self.repo_graph.entities[file_name]
                if ((class_name, 'class') in file_entities and 
                    (method_name, 'method') in file_entities[(class_name, 'class')]):
                    location = file_entities[(class_name, 'class')][(method_name, 'method')]['location']
                    return [make_location(
                        name=method_name, 
                        file=file_name, 
                        location=location)], None
                else:
                    location = None
                    class_linerange = file_entities[(class_name, 'class')]['linerange']
                    class_start_line = class_linerange.split('-')[0]
                    class_id = f'{class_name}:class:{file_name}:{class_start_line}'
                    superclasses = self.repo_graph.node_deps.get(class_id, [])[:]

                    while superclasses:
                        supercls = superclasses.pop()
                        # these are reference location information for a superclass
                        # not the definition location
                        supercls_name = supercls.name
                        supercls_file = supercls.rel_path
                        supercls_location = supercls.range

                        supercls_info = self.repo_graph.get_definition(
                            supercls_name,
                            supercls_file,
                            supercls_location)
                        
                        if supercls_info:
                            supercls_info = supercls_info[0]
                            supercls_node = self.repo_graph.graph.nodes[supercls_info]
                            supercls_name = supercls_node['name']
                            supercls_file = supercls_node['file']
                            supercls_file_entities = self.repo_graph.entities[supercls_file]
                            if ((supercls_name, 'class') in supercls_file_entities and 
                                (method_name, 'method') in supercls_file_entities[(supercls_name, 'class')]):
                                location = supercls_file_entities[(supercls_name, 'class')][(method_name, 'method')]['location']
                                return [make_location(
                                    name=method_name, 
                                    file=supercls_file, 
                                    location=location)], None

                            supercls_linerange = supercls_file_entities[(class_name, 'class')]['linerange']
                            supercls_start_line = supercls_linerange.split('-')[0]
                            supercls_node_id = f'{supercls_name}:class:{supercls_file}:{supercls_start_line}'
                            additional_superclasses = self.repo_graph.node_deps.get(supercls_node_id, [])[:]
                            superclasses.extend(additional_superclasses)

                    if not location:
                        raise ValueError(f"Instance {self.query_id}: {name} from {file_name} does not exist in any class definitions")
            else:
                if (name, 'class') in self.repo_graph.entities[file_name]:
                    location = self.repo_graph.entities[file_name][(name, 'class')]['location']
                elif (name, 'function') in self.repo_graph.entities[file_name]:
                    location = self.repo_graph.entities[file_name][(name, 'function')]['location']
                else:
                    raise ValueError(f"Instance {self.query_id}: {name} does not exist in {file_name} top-level entities")
                
                return [make_location(
                    name=name, 
                    file=file_name, 
                    location=location)], None
        except Exception as e:
            logging.error(repr(e))

            # second look in the code_dict
            name = name_parts[-1]
            locations = []
            for command, value in code_dict.items():
                if file_name not in value:
                    continue

                codes = value[file_name]
                for code in codes:
                    code_text = code.text.splitlines()
                    for line in code_text:
                        # find line number
                        pattern = r'^\d+'
                        num_match = re.match(pattern, line)

                        # convert to 0-based
                        if num_match:
                            line_num = int(num_match.group()) - 1
                        else:
                            continue

                        if re.search(name, line):
                            locations.append(
                                make_location(
                                    name=name,
                                    file=file_name,
                                    location=line_num,
                                )
                            )

            error_msg = None
            if not locations:
                logging.info(f'{name} does not exist in existing code, search in the entire file.')
                def_codes = self.repo_graph.get_definition(name, file_name, None)
                if not def_codes:
                    error_msg = f'{name} does not exist in {file_name}'
                    logging.info(error_msg)
                else:
                    for def_code in def_codes:
                        # first line of the definition should contain the name
                        line_num = int(def_code.linerange.split('-')[0])
                        locations.append(make_location(
                            name=name,
                            file=file_name,
                            location=line_num))
                
            return locations, error_msg

    def retrieve_code(self, response, keep_code_dict, code_history):
        """Retrieve code snippets according to model response which can include multiple commands.
        
        Return a dict where key is a command string, value is a dict of (file name, list of CodeSnippet)
        and a boolean variable about whether we should terminate.

        The condition for terminatiion is model response has <end> tags.

        code_dict is the code in the current context window. Its keys are commands and values are dicts of
        (filename: list of CodeSnippet). Use code_dict for entity resolution in new queries.

        keep_code_dict contains all the code the model has issued <keep> commands for. We aggregate them and 
        show them as context in the next turn.

        code_history is a dict of filename: list of CodeSnippet which contains all snippets in the agent has
        retrieved so far. Use code_history in <end> and <keep> command entity search.
        """

        def handle_pattern(response, pattern, pattern_type):
            """Parse a response for a given pattern.
            
            Save file name, entity name and entity start line.
            Valid pattern types are 'end' and 'keep'.
            """

            matches = re.findall(pattern, response, re.DOTALL)
            entity_lst = []
            pattern_lst = []
            for match in matches:
                match_items = match.split(',')
                if len(match_items) == 2:
                    file_name = match_items[0].strip()
                    entity_name = match_items[1].strip()
                    entity_lst.append(
                        make_location(
                            file=file_name, 
                            name=entity_name, 
                            location=None,
                            )
                            )
                    pattern_lst.append(f'<{pattern_type}>{match}</{pattern_type}>')
                elif len(match_items) == 1 and pattern_type == 'end':
                    entity_lst.append(
                        make_location(
                            file=match_items[0].strip(),
                            name='ALL',
                            location=None,
                        )
                    )
                    pattern_lst.append(f'<{pattern_type}>{match}</{pattern_type}>')

            return entity_lst, pattern_lst

        def handle_tool(response):
            """Extract tool use calls."""

            pattern = r'<tool>(.*?)</tool>'
            matches = re.findall(pattern, response, re.DOTALL)
            tool_call = []
            command_lst = []
            invalid_commands = []
            for match in matches:
                parts = match.split(':')
                call_type = parts[0].strip()
                args = parts[1].strip()
                args_items = args.split(',')
                if len(args_items) == 2:
                    file_name = args_items[0].strip()
                    entity_name = args_items[1].strip()
                    locations, error_msg = self.resolve_entity(file_name, entity_name, code_history)
                    # entity does not exist
                    if not locations:
                        invalid_commands.append((f'<tool>{match}</tool>', error_msg))
                    else:
                        for loc in locations:
                            command_lst.append(f'<tool>{match}</tool>')
                            tool_call.append((call_type, loc))
                else:
                    invalid_commands.append(f'<tool>{match}</tool>')
                    
            return tool_call, command_lst, invalid_commands

        command_lst = []

        # first check if <end> tag appears
        # if so terminate the search
        end_lst, pattern_lst = handle_pattern(
            response, 
            pattern=r'<end>(.*?)</end>', 
            pattern_type='end')

        # code_history holds all code snippets during the interaction
        # if code_history is empty, force it to continue
        if end_lst and code_history:
            end_code_dict = self.end_code_snippets(end_lst, pattern_lst, code_history)
            # extract reasoning
            reason_pattern = r'<reason>(.*?)</reason>'
            reason_match = re.search(reason_pattern, response, re.DOTALL)
            if reason_match:
                reason = reason_match.group(1)
            else:
                reason = ''
            end_code_dict['reason'] = reason.strip()

            return end_code_dict, True
        else:
            req_lst, command_lst, invalid_command_lst = handle_tool(response)
            tool_code_dict = self.query_code_snippets(req_lst, command_lst)

            for invalid in invalid_command_lst:
                invalid_command = invalid[0]
                invalid_error = invalid[1]
                tool_code_dict[invalid_command] = {'error': [invalid_error]}
                    
            keep_lst, pattern_lst = handle_pattern(
                response, 
                pattern = r'<keep>(.*?)</keep>', 
                pattern_type='keep')

            if keep_lst:
                # filter code_dict to keep ones in keep_lst
                new_keep_code_dict = self.keep_code_snippets(keep_lst, pattern_lst, code_history)
                # aggregate keep code library
                for k, v in new_keep_code_dict.items():
                    if k not in keep_code_dict:
                        keep_code_dict[k] = v
                    else:
                        keep_code_dict[k] = merge_code_dicts(keep_code_dict[k], v)

            return tool_code_dict, False

    def get_code_snippets(self, entity_lst):
        """Return a dict with code snippets from entity_lst, a list of node ids (str) or CodeSnippet.
        
        Return a dict: the key is a file name and the value is a list of CodeSnippet.
        """
        
        snippets = {}
        for entity in entity_lst:
            # entity is a node id in the graph
            if isinstance(entity, str):
                entity_node = self.repo_graph.graph.nodes[entity]
                file = entity_node['file']
                class_name = entity_node['classname']
                name = entity_node['name']
                linerange = entity_node['linerange']
                abs_f = os.path.join(self.repo_graph.repo_root, file)

                if os.path.exists(abs_f) and abs_f.endswith('.py'):
                    if name == 'ALL':
                        code_lines = get_lines_from_file(abs_f)
                        snippet = CodeSnippet(
                            name='ALL',
                            class_name='',
                            file=file,
                            linerange=f'0-{len(code_lines)-1}',
                            text=''.join(code_lines),
                            summary=file
                        )
                    else:
                        linerange_parts = linerange.split('-')
                        code_lines = get_lines_from_file(
                            abs_f, 
                            int(linerange_parts[0]), 
                            int(linerange_parts[1]))

                        snippet = CodeSnippet(
                            name=name,
                            class_name=class_name,
                            file=file,
                            linerange=linerange,
                            text=''.join(code_lines),
                            summary=code_lines[0]
                            )
                            
                    if file in snippets:
                        snippets[file].append(snippet)
                    else:
                        snippets[file] = [snippet]

            elif type(entity) == CodeSnippet:
                file = entity.file
                if file in snippets:
                    snippets[file].append(entity)
                else:
                    snippets[file] = [entity]
                
        return snippets

    def end_code_snippets(self, end_lst, pattern_lst, code_dict):
        """Return a dict for end code snippets.
        
        Iterate over CodeSnippet in code_dict to match file_name and entity_name.
        """
        
        all_end_code_dict = {}
        non_all_entity = []
        non_all_pattern = []
        for end_entity, pattern in zip(end_lst, pattern_lst):
            end_res = {}
            file_name = self.repo_graph.match_file_name(end_entity['file'])
            if not file_name:
                continue

            entity_name = end_entity['name']
            if entity_name == 'ALL':
                abs_f = os.path.join(self.repo_graph.repo_root, file_name)
                code_lines = get_lines_from_file(abs_f)
                snippet = CodeSnippet(
                    name='ALL',
                    class_name='',
                    file=file_name,
                    linerange=f'0-{len(code_lines)-1}',
                    text=''.join(code_lines),
                    summary=file_name
                )
                if file_name in end_res:
                    end_res[file_name].append(snippet)
                else:
                    end_res[file_name] = [snippet]
            else:
                non_all_entity.append(end_entity)
                non_all_pattern.append(pattern)

            all_end_code_dict[pattern] = end_res
            
        non_all_end_code_dict = self.keep_code_snippets(non_all_entity, non_all_pattern, code_dict)
        return dedup_code_dict({**all_end_code_dict, **non_all_end_code_dict})
    
    def keep_code_snippets(self, keep_lst, pattern_lst, code_dict):
        """Return a dict for kept code snippets."""

        keep_code_dict = {}
        for keep, pattern in zip(keep_lst, pattern_lst):
            keep_res = {}
            file_name = self.repo_graph.match_file_name(keep['file'])
            if not file_name:
                continue
            
            keep_name = keep['name']
            if '.' in keep_name:
                keep_name_parts = keep_name.split('.')
                class_name = keep_name_parts[0]
                keep_name = keep_name_parts[-1]
            else:
                class_name = None

            for command, value in code_dict.items():
                # skip non-existenet file and invalid command with error message
                if file_name not in value:
                    continue

                for code in value[file_name]:
                    if not class_name and code.name == keep_name:
                        if file_name in keep_res:
                            keep_res[file_name].append(code)
                        else:
                            keep_res[file_name] = [code]
                    elif class_name:
                        if code.name == keep_name and code.class_name == class_name:
                            if file_name in keep_res:
                                keep_res[file_name].append(code)
                            else:
                                keep_res[file_name] = [code]
                        elif code.name == class_name:
                            # check if keep_name is a method in a class in code_dict
                            method_name = keep_name
                            if (method_name, 'method') in self.repo_graph.entities[file_name][(class_name, 'class')]:
                                method_info = self.repo_graph.entities[file_name][(class_name, 'class')][(method_name, 'method')]
                                method_linerange = method_info['linerange']
                                start_line, end_line = method_linerange.split('-')
                                abs_f = os.path.join(self.repo_graph.repo_root, file_name)
                                method_lines = get_lines_from_file(abs_f, int(start_line), int(end_line))
                                # construct a CodeSnippet for the method
                                method_code = CodeSnippet(
                                    name=method_name,
                                    class_name=class_name,
                                    file=file_name,
                                    linerange=method_info['linerange'],
                                    text=''.join(method_lines),
                                    summary=method_lines[0]
                                )
                                if file_name in keep_res:
                                    keep_res[file_name].append(method_code)
                                else:
                                    keep_res[file_name] = [method_code]

            # if no match found, perform fuzzy string matching
            if not keep_res:
                keep_res = self.string_match(file_name, keep_name, code_dict)

            keep_code_dict[pattern] = keep_res

        return dedup_code_dict(keep_code_dict)
    
    def string_match(self, file_name, name, code_dict):
        """Return a dict of (file_name, list of CodeSnippets) where each code snippet contains pattern."""

        match_res = {}
        for command, value in code_dict.items():
            if file_name not in value:
                continue

            for code in value[file_name]:
                if name in code.text:
                    if file_name in match_res:
                        match_res[file_name].append(code)
                    else:
                        match_res[file_name] = [code]

        return match_res

    def query_code_snippets(self, req_lst, command_lst):
        """Return a dict for queried code snippets."""

        query_code_dict = {}

        for req, command in zip(req_lst, command_lst):
            if command not in query_code_dict:
                query_code_dict[command] = {}

            call_type = req[0]
            entity_info = req[1]
            if call_type == 'get_outgoing_dependency':
                deps = self.repo_graph.get_outgoing_dependency(
                    entity_info['name'],
                    entity_info['file'],
                    entity_info['location']
                    )
            elif call_type == 'get_incoming_dependency':
                deps = self.repo_graph.get_incoming_dependency(
                    entity_info['name'],
                    entity_info['file'],
                    entity_info['location']
                    )
            elif call_type == 'get_definition':
                deps = self.repo_graph.get_definition(
                    entity_info['name'],
                    entity_info['file'],
                    entity_info['location'],
                )
            else:
                logging.info(f'Unknown tool: {call_type}')
                continue
                
            # None return value indicates invalid command
            if not deps:
                continue

            query_res = self.get_code_snippets(deps)
            query_code_dict[command] = merge_code_dicts(query_code_dict[command], query_res)

        return dedup_code_dict(query_code_dict)


def code_location_compare(code1, code2):
    range1 = [int(x) for x in code1.linerange.split('-')]
    range2 = [int(x) for x in code2.linerange.split('-')]
    return range1[0] - range2[0]


def dedup_code_dict(code_dict):
    """Remove duplicate code snippets from a code_dict."""
    
    new_code_dict = {}
    for command, value in code_dict.items():
        new_code_dict[command] = {}
        for file, codes in value.items():
            dedup_codes = sorted(list(set(codes)), key=cmp_to_key(code_location_compare))
            new_code_dict[command][file] = dedup_codes

    return new_code_dict


def merge_code_dicts(dict1, dict2):
    """Merge two code dicts.
    
    Both code dicts have file names as keys and a list of CodeSnippet objects as values.
    When both dicts have a same key, merge their list values and deduplicate.
    """

    new_dict = {}
    for k1, v1 in dict1.items():
        if k1 in dict2:
            v2 = dict2[k1]
            new_v = list(set(v1 + v2))
            new_dict[k1] = new_v
        else:
            new_dict[k1] = v1

    for k2, v2 in dict2.items():
        if k2 not in dict1:
            new_dict[k2] = v2

    return sort_code_dict(new_dict)


def sort_code_dict(code_dict):
    """Sort code snippets according to their positions.
    
    code_dict has file names as keys and a list of CodeSnippet objects as values.
    CodeSnippet has linerange(str) indicating its location in the file.
    """

    sorted_code_dict = {}
    for f_name, codes in code_dict.items():
        sorted_code_dict[f_name] = sorted(codes, key=cmp_to_key(code_location_compare))
    
    return sorted_code_dict


def normalize_code_snippets(codes):
    """Return a list of dict from a list of CodeSnippets"""

    new_codes = []
    for code in codes:
        start, end = [int(x) for x in code.linerange.split('-')]
        new_codes.append(
            {
                'file': code.file,
                'name': code.name,
                'class_name': code.class_name,
                'start': start,
                'end': end,
                'text': code.text
            }
        )

    return new_codes


def parse_code_dict(code_dict):
    """Return a reason and a dict of code results."""

    reason = ''
    entity_dict = {}
    for k, v in code_dict.items():
        if k == 'reason':
            reason = v
        else:
            for fname, codes in v.items():
                if fname not in entity_dict:
                    entity_dict[fname] = codes[:]
                else:
                    entity_dict[fname].extend(codes[:])

    # dedup
    for k, v in entity_dict.items():
        entity_dict[k] = list(set(v))

    entity_dict = sort_code_dict(entity_dict)

    normalize_entity_dict = {}
    for filename, codes in entity_dict.items():
        normalize_entity_dict[filename] = normalize_code_snippets(codes)

    return reason, normalize_entity_dict