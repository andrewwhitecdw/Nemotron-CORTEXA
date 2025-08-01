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
import json
from jsonschema import validate, ValidationError
import re
import os
from copy import deepcopy
import autopep8
import logging
import subprocess
import tempfile
import stat

from cortexa.utils.util import (
    extract_python_blocks,
    extract_filenames
)
from cortexa.utils.repo_foundary import (
    repo_to_top_folder,
    bash_script_content
)

def check_syntax(code_string):
    try:
        ast.parse(code_string)
        return None
    except SyntaxError as e:
        logging.error(str(e))
        return e


def parse_edit_file(input_string):
    # Match both single-line and multiline code blocks, and single/double-quoted filenames
    pattern = re.compile(
        r'edit_file\(\s*'
        r'[\'"](.*?)[\'"]\s*,\s*'  # Match the filename in single or double quotes
        r'(\d+)\s*,\s*'           # Match the starting line (second argument)
        r'(\d+)\s*,\s*'           # Match the ending line (third argument)
        r'(?:\"\"\"(.*?)\"\"\"|[\'"](.*?)[\'"])'  # Match triple-quoted or single/double-quoted code blocks
        r'\s*\)', 
        re.DOTALL                  # To handle multiline code blocks
    )
    
    match = pattern.search(input_string)
    if not match:
        return '', -1, -1, ''
        # raise ValueError("Input string does not match the expected format.")
    
    filename = match.group(1)
    start_line = int(match.group(2))
    end_line = int(match.group(3))
    
    # Choose the appropriate group for the code block
    code_block = match.group(4) if match.group(4) else match.group(5)
    code_block = code_block # .strip()  # Strip excess whitespace from the code block
    
    return filename, start_line, end_line, code_block

def extract_valid_json_objects(text):
    """
    Extract and validate JSON objects from a string containing mixed content.
    
    Args:
        text (str): Input string containing JSON objects and other content
        schema (dict): JSON schema to validate against
        
    Returns:
        list: List of valid JSON objects that match the schema
    """
    # Find potential JSON objects using regex
    # Look for text between curly braces, handling nested structures
    valid_objects = []
    bracket_count = 0
    start_pos = None
    current_str = ""
    schema = {
        "type": "object",
        "properties": {
            "filepath": {"type": "string"},
            "start": {"type": "integer", "minimum": 1},
            "end": {"type": "integer", "minimum": 1},
            "content": {"type": "string"},
        },
        "required": ["filepath", "start", "end", "content"]
    }
    
    for i, char in enumerate(text):
        if char == '{':
            if bracket_count == 0:
                start_pos = i
            bracket_count += 1
            current_str += char
        elif char == '}':
            bracket_count -= 1
            current_str += char
            
            # When we find a matching closing brace, try to parse as JSON
            if bracket_count == 0 and start_pos is not None:
                try:
                    # Attempt to parse the string as JSON
                    json_obj = json.loads(current_str)
                    
                    # Validate against schema
                    try:
                        validate(instance=json_obj, schema=schema)
                        valid_objects.append(json_obj)
                    except ValidationError:
                        pass  # Object doesn't match schema
                        
                except json.JSONDecodeError:
                    pass  # Not valid JSON
                    
                current_str = ""
                start_pos = None
        elif bracket_count > 0:
            current_str += char
            
    return valid_objects


def parse_edit_json(response):
    def safe_parse(json_string):
        try:
            return json.loads(json_string)
        except json.JSONDecodeError:
            return None

    schema = {
        "type": "object",
        "properties": {
            "filepath": {"type": "string"},
            "start": {"type": "integer", "minimum": 1},
            "end": {"type": "integer", "minimum": 1},
            "content": {"type": "string"},
        },
        "required": ["filepath", "start", "end", "content"]
    }

    # json_objects = [safe_parse(match) for match in extract_json_blocks(response)]
    json_objects = extract_valid_json_objects(response)

    edit_results = {}
    valid_edits = []
    for obj in json_objects:
        if not obj:
            continue

        try:
            validate(obj, schema)
            valid_edits.append(obj)
        except Exception as e:
            print(str(e))
            continue
        
        filepath = obj['filepath']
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
        edit_results[filepath] = sorted(edits, key=lambda x: x['start'], reverse=True)

    return edit_results, valid_edits


def check_and_fix_indentation(code):
    try:
        compile(code, '<string>', 'exec')
        return "No Syntax Errors", code
    except SyntaxError as e:
        # If a SyntaxError is raised, attempt to auto-fix the code using autopep8
        formatted_code = autopep8.fix_code(code)
        
        # Check again if the formatted code is syntactically correct
        try:
            compile(formatted_code, '<string>', 'exec')
            return "Fixed Syntax and Indentation", formatted_code
        except SyntaxError as e2:
            return f"Could not fix indentation: {e2}", formatted_code


def normalize_indentation(content):
    # Normalize indentation by removing leading spaces
    lines = content.split('\n')
    stripped_lines = [line.strip() for line in lines if line.strip()]

    return '\n'.join(stripped_lines)

def get_indent_level(line: str) -> int:
    """Return the number of leading spaces in the given line."""
    return len(line) - len(line.lstrip())

def content_nonempty_index(content) -> int:
    """Get the index of the first non-empty line."""
    lines = content.splitlines()
    index = 0
    for index, line in enumerate(lines):
        if line.strip():
            return index
    return 0

def adjust_indent(content: str, indent_diff: int) -> str:
    lines = content.splitlines()
    adjusted_lines = []
    for line in lines:
        if not line.strip(): ## skip new lines
            adjusted_lines.append(line)
        if indent_diff > 0:
            # Add spaces to increase indentation
            adjusted_lines.append(' ' * indent_diff + line)
        elif indent_diff < 0:
            # Remove spaces to decrease indentation
            adjusted_lines.append(line[-indent_diff:]) 
        else:
            adjusted_lines.append(line)
    return '\n'.join(adjusted_lines)


def extract_file_name(subcommand):
    try:
        path = ast.literal_eval(subcommand.split(",")[0].split('=')[-1])
    except:
        path = ''
    return path.lstrip('/') if path.startswith('/') else path

def extract_starting_number(subcommand):
    try:
        line_num = int(subcommand.split(",")[1].split("start=")[-1].strip())
    except:
        line_num = -1
    return line_num

def extract_ending_number(subcommand):
    try:
        line_num = int(subcommand.split(",")[2].split("end=")[-1].strip())
    except:
        line_num = -1
    return line_num

def extract_changed_content(subcommand):
    """Extract the changed content from the subcommand."""
    try:
        content_str = (")".join(",".join(subcommand.split(",")[3:]).split(")")[:-1])).split('content=')[-1]       
        changed_content = eval(content_str)
    except:
        # content_str = (")".join(",".join(subcommand.split(",")[3:]).split(")")[:-1])).split('content=')[-1].strip().strip('"').replace('\\n', '\n')
        # content_str = re.sub(r'"\s*"', '', content_str)
        content_str = (")".join(",".join(subcommand.split(",")[3:]).split(")")[:-1])).split('content=')[-1].strip() 
        changed_content = content_str
    return changed_content

def normalize_content(changed_content):
    if not isinstance(changed_content, str):
        return '' ### FIXME: ignoring the cases where changed_content creates a tuple
    
    if changed_content.startswith("content="):
        changed_content = changed_content[8:]

    if changed_content.startswith('"""'):
        changed_content = changed_content[3:]
    if changed_content.endswith('"""'):
        changed_content = changed_content[:-3]
    if changed_content.startswith('"') or changed_content.startswith("'"):
        changed_content = changed_content[1:]
    if changed_content.endswith('"') or changed_content.endswith("'"):
        changed_content = changed_content[:-1]
        
    return changed_content

def parse_and_apply_json_edit(response, instance_obj, logger=None, inplace = False):
    if logger: logFunc = logger.warning
    else: logFunc = print
    python_files = deepcopy(instance_obj.python_files)
    edited_files = set()

    edit_results, valid_edits = parse_edit_json(response)
    for command_file, command_list in edit_results.items():
        if command_file not in python_files:
            command_file = f"{repo_to_top_folder(instance_obj.instance['repo'])}/{command_file}"
            if command_file not in python_files:
                logFunc(f"File {command_file} does not exist in this repo. Skipping the edit. The recieved command was:\n{response}")
                continue
            
        for command in command_list:
            command_start, command_end, changed_content = command['start'], command['end'], command['content']
        
            # small thing to ensure right white space indent
            if (
                command_start == command_end
                and len(changed_content.splitlines()) == 1
                and (len(changed_content) - len(changed_content.lstrip())) == 0
                and command_start - 1 < len(python_files[command_file]['text'])
            ):
                indent_length = len(python_files[command_file]['text'][command_start - 1]) - len(
                    python_files[command_file]['text'][command_start - 1].lstrip()
                )
                changed_content = " " * indent_length + changed_content.lstrip()

            changed_content = normalize_content(changed_content)   
            
                    
            
            # adjust indentation if the first lines match
            if 0 < command_start <= len(python_files[command_file]['text']):
                ## FIXME: what if the bug to fix is to correct the indentation? 
                ref_line = python_files[command_file]['text'][command_start - 1]
                content_index = content_nonempty_index(changed_content)
                if content_index < len(changed_content.splitlines()) and ref_line.strip() == changed_content.splitlines()[content_index].strip():
                    indent_diff = get_indent_level(ref_line) - get_indent_level(changed_content.splitlines()[content_index])
                    changed_content = adjust_indent(changed_content, indent_diff)

            python_files[command_file]['text'][command_start - 1 : command_end] = changed_content.splitlines()
            edited_files.add(command_file)
            for class_name, class_content in python_files[command_file]['classes'].items():
                if int(class_content['start_line']) <= command_start <= int(class_content['end_line']):
                    start, end = command_start - class_content['start_line'], command_end - class_content['start_line']
                    class_content['text'][start : end+1] = changed_content.splitlines()
                    class_content['end_line'] = class_content['start_line'] + len(class_content['text']) - 1
                    for method in class_content['methods']:
                        if int(class_content['methods'][method]['start_line']) <= command_start <= int(class_content['methods'][method]['end_line']):
                            start, end = command_start - class_content['methods'][method]['start_line'], command_end - class_content['methods'][method]['start_line']
                            class_content['methods'][method]['text'][start : end+1] = changed_content.splitlines()
                            class_content['methods'][method]['end_line'] = class_content['methods'][method]['start_line'] + \
                                                                            len(class_content['methods'][method]['text']) - 1

            for func_name, func_content in python_files[command_file]['functions'].items():
                if int(func_content['start_line']) <= command_start <= int(func_content['end_line']):
                    start, end = command_start - func_content['start_line'], command_end - func_content['start_line']
                    func_content['text'][start : end+1] = changed_content.splitlines()
                    func_content['end_line'] = func_content['start_line'] + len(func_content['text']) - 1
                    
    if inplace:
        instance_obj.python_files = python_files
    return python_files, edited_files



def parse_and_apply_edit_commands(commands, instance_obj, logger=None, inplace = False):
    if logger: logFunc = logger.warning
    else: logFunc = print
    python_files = deepcopy(instance_obj.python_files)
    edited_files = set()
    # Make a list of the subcommands
    subcommands = []

    for command in commands:
        for subcommand in command.split("edit_file(")[1:]:
            subcommands.append(subcommand)

    # Remove duplicates while preserving order
    seen = set()
    unique_subcommands = []
    for subcommand in subcommands:
        if subcommand not in seen:
            unique_subcommands.append(subcommand)
            seen.add(subcommand)

    # Sort the unique subcommands by the starting number in reverse order
    unique_sorted_subcommands = sorted(
        unique_subcommands, key=extract_starting_number, reverse=True
    )

    for subcommand in unique_sorted_subcommands:
        command_file = extract_file_name(subcommand)
        command_start = extract_starting_number(subcommand)
        command_end = extract_ending_number(subcommand)
        if command_start == -1 or command_end == -1:
            logFunc(f"cannot process the command with starting line number {command_start} and ending line number of {command_end}")
            continue
            
        changed_content = extract_changed_content(subcommand)
        if command_file not in python_files:
            command_file = f"{repo_to_top_folder(instance_obj.instance['repo'])}/{command_file}"
            if command_file not in python_files:
                logFunc(f"File {command_file} does not exist in this repo. Skipping the edit. The recieved command was:\n{subcommand}")
                continue
            
        # small thing to ensure right white space indent
        if (
            command_start == command_end
            and len(changed_content.splitlines()) == 1
            and (len(changed_content) - len(changed_content.lstrip())) == 0
            and command_start - 1 < len(python_files[command_file]['text'])
        ):
            indent_length = len(python_files[command_file]['text'][command_start - 1]) - len(
                python_files[command_file]['text'][command_start - 1].lstrip()
            )
            changed_content = " " * indent_length + changed_content.lstrip()

        changed_content = normalize_content(changed_content)   
        
                   
        
        # adjust indentation if the first lines match
        if 0 < command_start <= len(python_files[command_file]['text']):
            ## FIXME: what if the bug to fix is to correct the indentation? 
            ref_line = python_files[command_file]['text'][command_start - 1]
            content_index = content_nonempty_index(changed_content)
            if content_index < len(changed_content.splitlines()) and ref_line.strip() == changed_content.splitlines()[content_index].strip():
                indent_diff = get_indent_level(ref_line) - get_indent_level(changed_content.splitlines()[content_index])
                changed_content = adjust_indent(changed_content, indent_diff)

        python_files[command_file]['text'][command_start - 1 : command_end] = changed_content.splitlines()
        edited_files.add(command_file)
        for class_name, class_content in python_files[command_file]['classes'].items():
            if int(class_content['start_line']) <= command_start <= int(class_content['end_line']):
                start, end = command_start - class_content['start_line'], command_end - class_content['start_line']
                class_content['text'][start : end+1] = changed_content.splitlines()
                class_content['end_line'] = class_content['start_line'] + len(class_content['text']) - 1
                for method in class_content['methods']:
                    if int(class_content['methods'][method]['start_line']) <= command_start <= int(class_content['methods'][method]['end_line']):
                        start, end = command_start - class_content['methods'][method]['start_line'], command_end - class_content['methods'][method]['start_line']
                        class_content['methods'][method]['text'][start : end+1] = changed_content.splitlines()
                        class_content['methods'][method]['end_line'] = class_content['methods'][method]['start_line'] + \
                                                                        len(class_content['methods'][method]['text']) - 1

        for func_name, func_content in python_files[command_file]['functions'].items():
            if int(func_content['start_line']) <= command_start <= int(func_content['end_line']):
                start, end = command_start - func_content['start_line'], command_end - func_content['start_line']
                func_content['text'][start : end+1] = changed_content.splitlines()
                func_content['end_line'] = func_content['start_line'] + len(func_content['text']) - 1
                
    if inplace:
        instance_obj.python_files = python_files
    return python_files, edited_files



def parse_search_replace(commands, llm_output):
    """Parse search and replace commands from LLM output into a dictionary of patches.
    
    Args:
        commands: List of command strings in the format "### filename\ncontent"
        llm_output: Raw LLM output string containing code blocks and filenames
        
    Returns:
        dict: Mapping of filenames to lists of search/replace content
    """
    patches = {}
    
    def add_patch(filename, content):
        """Helper to add a patch to the patches dict if it's valid."""
        if '< SEARCH' not in content or '> REPLACE' not in content:
            return
            
        filename = filename.strip('[]').strip()
        if not filename:
            return
            
        if filename not in patches:
            patches[filename] = []
            
        content = content.strip()
        if content and content not in patches[filename]:
            patches[filename].append(content)
    
    try:
        for command in commands:
            assert ("### ") in command
                
            for block in command.split("\n### "):
                if not block.strip():
                    continue
                    
                lines = block.splitlines()
                filename = (lines[0].split('###')[-1]
                          .strip()
                          .strip('[]')
                          .replace('complete filepath: ', ''))
                content = "\n".join(lines[1:])
                add_patch(filename, content)
                
    except:
        # Look for filenames inside code blocks
        for filename, content in re.findall(r"```python\n### (.+?)\n(.*?)```", llm_output, re.DOTALL):
            add_patch(filename, content)
            
        # Look for filenames before code blocks
        filenames = re.findall(r"### (.+?)\n```python", llm_output)
        contents = re.findall(r"```python\n(.*?)```", llm_output, re.DOTALL)
        
        for filename, content in zip(filenames, contents):
            add_patch(filename, content)
            
    return patches
    
def apply_search_replace(patches, original_content_list):
    """
    Generated after several iterations with Gemini-2.5-pro-max
    
    Applies search/replace patches to original content provided as a list of lines.
    Handles variations in indentation by finding the search block based on
    stripped content and applying the found indentation to the replace block.
    Only replaces the first matched occurrence for each patch.

    Args:
        patches (iterable): An iterable of patch strings in the diff format
                           (<<<<<<< SEARCH...=======...>>>>>>> REPLACE).
        original_content_list (list): A list of strings representing the original file content.

    Returns:
        list: A list of strings representing the updated file content.
    """

    def get_indent(line):
        """Returns the leading whitespace (indentation) of a line."""
        match = re.match(r"^(\s*)", line)
        return match.group(1) if match else ""

    def find_match_and_indentation(original_lines, search_lines):
        """
        Finds the first occurrence of search_lines within original_lines,
        ignoring leading whitespace for comparison purposes.

        Args:
            original_lines (list): The list of lines to search within.
            search_lines (list): The list of lines to search for.

        Returns:
            tuple: (start_index, end_index, indentation_string) if found,
                   otherwise (None, None, None). The indentation_string is
                   the actual indentation of the first matched line in original_lines.
        """
        if not search_lines:
            return None, None, None # Cannot match an empty search block

        # Prepare stripped search lines for comparison.
        stripped_search_lines = [line.lstrip() for line in search_lines]

        # If the search block contained only whitespace lines originally,
        # it's ambiguous and hard to match reliably. Skip.
        # Check the original search_lines, not the stripped ones here.
        if all(not s.strip() for s in search_lines):
             return None, None, None

        search_len = len(search_lines)
        original_len = len(original_lines)

        for i in range(original_len - search_len + 1):
            match = True
            # Check if the block matches, comparing line by line after stripping leading whitespace
            for k in range(search_len):
                original_stripped = original_lines[i + k].lstrip()
                search_stripped = stripped_search_lines[k]

                # Stripped lines must be identical for a match
                if original_stripped != search_stripped:
                    match = False
                    break

            if match:
                # Found a match based on content.
                # Get the indentation of the *first line* of the matched block in the original content.
                indentation = get_indent(original_lines[i])
                return i, i + search_len, indentation

        # No match found after checking all possible starting positions
        return None, None, None

    # --- Main function logic ---
    updated_lines = original_content_list.copy() # Work with a mutable list of lines

    for patch_content in patches:
        # Basic validation of patch format markers
        if "<<<<<<< SEARCH" not in patch_content or "\n=======\n" not in patch_content or "\n>>>>>>> REPLACE" not in patch_content:
            # print(f"Skipping malformed patch: {patch_content[:100]}...") # Optional warning
            continue # Skip invalid patch format

        # Extract search and replace parts robustly
        try:
            # Split by SEARCH marker, take content after it
            search_part_full = patch_content.split("<<<<<<< SEARCH\n", 1)[1]
            # Split the rest by EQUALS marker
            search_part, replace_part_full = search_part_full.split("\n=======\n", 1)
            # Split the replace part by REPLACE marker
            replace_part = replace_part_full.split("\n>>>>>>> REPLACE", 1)[0]
        except IndexError:
            # print(f"Skipping patch with parsing error: {patch_content[:100]}...") # Optional warning
            continue # Error during split, indicates malformed patch

        # Convert parts to lists of lines using splitlines to handle different newline types
        search_lines = search_part.splitlines()
        replace_lines = replace_part.splitlines()

        # Find the first match in the current state of updated_lines, ignoring indentation
        start_idx, end_idx, base_indent = find_match_and_indentation(updated_lines, search_lines)

        if start_idx is not None:
            # If a match was found

            # Helper to get indentation
            def get_indent(line):
                import re
                match = re.match(r"^(\s*)", line)
                return match.group(1) if match else ""

            # Check if the indentation of the found block exactly matches the search block from the patch
            search_indentation_correct = True
            if len(search_lines) == (end_idx - start_idx):
                for i in range(len(search_lines)):
                    # Compare the indentation of the corresponding lines
                    original_line_indent = get_indent(updated_lines[start_idx + i])
                    search_line_indent = get_indent(search_lines[i])
                    if original_line_indent != search_line_indent:
                        search_indentation_correct = False
                        break
            else:
                # Lengths mismatch implies indentation cannot be identical
                search_indentation_correct = False

            if search_indentation_correct:
                # If the indentation in the search block perfectly matched the source,
                # assume the replace block is also provided with the correct final indentation.
                reindented_replace_lines = replace_lines
                # print("DEBUG: Using replace block directly due to matching search indentation.") # Optional debug
            else:
                # If search indentation didn't match (or couldn't be compared),
                # proceed with re-indenting the replace block relative to the base indent found.
                # print(f"DEBUG: Re-indenting replace block relative to base indent '{base_indent}'.") # Optional debug

                # Determine the indentation of the first non-empty line in the replacement block
                replace_first_line_indent = ""
                for line in replace_lines:
                    if line.strip(): # Find first non-empty line
                        replace_first_line_indent = get_indent(line)
                        break
                # print(f"DEBUG: Replace block first line indent: '{replace_first_line_indent}'") # Optional debug

                reindented_replace_lines = []
                for line in replace_lines:
                    current_indent = get_indent(line)
                    stripped_line = line.lstrip()

                    # Calculate indentation relative to the replace block's first line
                    relative_indent = ""
                    # Check if current line's indent is based on the first line's indent
                    if len(current_indent) >= len(replace_first_line_indent) and current_indent.startswith(replace_first_line_indent):
                         # The relative indent is the part after the first line's indent
                         relative_indent = current_indent[len(replace_first_line_indent):]
                    elif not stripped_line and line.isspace():
                         # Handle lines that are only whitespace - try to preserve relative indent if possible
                         if len(current_indent) >= len(replace_first_line_indent) and current_indent.startswith(replace_first_line_indent):
                             relative_indent = current_indent[len(replace_first_line_indent):]
                         else:
                             # Fallback for whitespace lines with inconsistent indentation: keep original whitespace
                             relative_indent = current_indent # Keep the original whitespace as relative indent
                         stripped_line = "" # Ensure content remains empty
                    elif stripped_line:
                         # Fallback for content lines with inconsistent indentation (e.g., less indented than first line)
                         # Keep the line's original indentation relative to nothing (treat as root indent)
                         relative_indent = current_indent
                    # else: If line is empty (not just whitespace), relative_indent remains "" and stripped_line is ""

                    # Construct the new line: base indent + relative indent + content
                    # Handle completely empty lines correctly (output an empty line, not just indent)
                    if not line and not stripped_line: # Check if the original line was completely empty
                        new_line = ""
                    else:
                        new_line = base_indent + relative_indent + stripped_line
                        # print(f"DEBUG: Original='{line}', Base='{base_indent}', Rel='{relative_indent}', Stripped='{stripped_line}', New='{new_line}'") # Optional debug


                    reindented_replace_lines.append(new_line)
                # End of the 'else' block for re-indentation logic

            # Apply the replacement by slicing the list
            updated_lines = updated_lines[:start_idx] + reindented_replace_lines + updated_lines[end_idx:]
            # Note: This replaces only the *first* occurrence found in the file for this specific patch.
            # If the same patch needs to be applied multiple times, it would need to be present multiple times in the input `patches`.

    return updated_lines # Return the modified list of lines

def parse_and_apply_search_replace(commands, instance_obj, llm_output, logger=None, inplace = False):
    if logger: logFunc = logger.warning
    else: logFunc = print
    python_files = deepcopy(instance_obj.python_files)
    edited_files = set()
    # Make a list of the subcommands
    unique_sorted_subcommands = parse_search_replace(commands, llm_output) ## FIXME: not sorted

    for subcommand in unique_sorted_subcommands:
        command_file = subcommand
        patches = unique_sorted_subcommands[command_file]
        if command_file not in python_files:
            command_file = f"{repo_to_top_folder(instance_obj.instance['repo'])}/{command_file}"
            if command_file not in python_files:
                logFunc(f"File {command_file} does not exist in this repo. Skipping the edit. The recieved command was:\n{subcommand}")
                continue

        updated_content = apply_search_replace(patches, python_files[command_file]['text'])
        if updated_content and updated_content != python_files[command_file]['text']:
            python_files[command_file]['text'] = updated_content
            edited_files.add(command_file)
                
    if inplace:
        instance_obj.python_files = python_files
    return python_files, edited_files


def apply_git_diff_patch(instance_obj, 
                         patch, 
                         repo_playground,
                         inplace=False):
    """
    Apply a git diff patch to the repository and update the Python files accordingly.

    Args:
        instance_obj: An InstanceObj containing the repository information and Python files. created by utils.repo_foundary.create_instance_obj
        patch (str): The git diff patch to apply
        repo_playground (str): Path to the repository playground directory where the repo is cloned in repo_playground/instance_id
        inplace (bool, optional): If True, update the instance_obj's Python files in place. Defaults to False.

    Returns:
        tuple: A tuple containing:
            - dict: Updated Python files dictionary
            - set: Set of edited file paths
    """
    changed_files = extract_filenames(patch)
    repo_folder = repo_to_top_folder(instance_obj.instance['repo'])
    python_files = deepcopy(instance_obj.python_files)
    edited_files = set()
    repo_path = f"{repo_playground}/{instance_obj.instance['instance_id']}"
    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        # Copy repo folder to temp directory
        if os.path.exists(repo_path):
            os.makedirs(os.path.dirname(f"{temp_dir}/{os.path.basename(repo_path)}"), exist_ok=True)
            subprocess.run(['cp', '-r', repo_path, f"{temp_dir}/{os.path.basename(repo_path)}"])
        
        content_script = ('#!/bin/bash\n'  
                    + f'cd {temp_dir}/{os.path.basename(repo_path)}/{repo_folder}\n'  
                    + (f"{bash_script_content['begin_git_apply']}")
                    +  (f"{patch}")
                    + (f"{bash_script_content['end_git_apply']}"))
        script_path = os.path.join(temp_dir, 'apply_patch.sh')
        with open(script_path, 'w', newline='') as temp_script:
            temp_script.write(content_script)
            temp_script.flush()
            os.fsync(temp_script.fileno())  # Ensure all data is written to disk
            os.chmod(script_path, os.stat(script_path).st_mode | stat.S_IEXEC)
        # Apply patch
        try:
            result = subprocess.run([script_path], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            out = result.stdout.replace('…', '...')
            err = result.stderr.replace('…', '...')
            content = out + err
            if 'error:' not in content.lower():
                print("Update patch script executed successfully.")
            else:
                print("Update patch script failed.")
                print(content)
                return python_files, set()
            
            # Read back modified files
            for file_path_ in changed_files:
                file_path = f'{repo_folder}/{file_path_}'
                if file_path not in python_files:
                    continue
                edited_files.add(file_path)
                temp_file_path = os.path.join(temp_dir, os.path.basename(repo_path), file_path)
                if os.path.exists(temp_file_path):
                    with open(temp_file_path, 'r', newline='') as f:
                        python_files[file_path]['text'] = f.read().splitlines(keepends=False)
        except subprocess.CalledProcessError:
            # If patch fails, leave files unchanged
            print("Script execution failed.")
            pass
        
    if inplace:
        instance_obj.python_files = python_files
    
    return python_files, edited_files



def apply_patch(llm_output, 
                instance_obj, 
                repo_playground,
                edit_style,
                logger=None):
    '''
        Applies the generated patch
        
        The patch can be either in `edit_command` format:
            edit_file(filename: str, start: int, end: int, content: str) -> None:
                Edit a file. It replaces lines `start` through `end` (inclusive) with the given text `content` in the open file.
                Args:
                filename: str: The full file name to edit.
                start: int: The start line number to be replaced. Must satisfy start >= 1.
                end: int: The end line number to be replaced. Please note this line will also be changed. Must satisfy start <= end <= number of lines in the file.
                content: str: The content to replace the lines [start:end+1] with. Do not include the line numbers here.
        
        or, the `search_replace` format:
            ### filepath
            <<<<<<< SEARCH
            original content
            =======
            new content
            >>>>>>> REPLACE
            
        or, the `json` format:
            {
                "filepath": "string,
                "start": "integer",
                "end": "integer",
                "content": "string"
            }
            
        or, the `git_diff` format:
            diff --git a/foo.py b/foo.py
            --- a/foo.py
            +++ b/foo.py\n@@ -1,1 +1,1 @@
            -print("Hello, world!")
            +print("Hello, world!2")
            
        Args:
            llm_output (str): The output from the LLM. If the edit_style is 'git_diff', the llm_output should be only the git diff patch.
            instance_obj: An InstanceObj containing the repository information and Python files. created by utils.repo_foundary.create_instance_obj
            repo_playground (str): Path to the repository playground directory where the repo is cloned in repo_playground/instance_id. Only used if edit_style is 'git_diff'.
            edit_style (str): The style of the edit patch. One of: 'json', 'search_replace', 'edit_command', 'git_diff'
            logger (optional): Logger object for logging messages

        Returns:
            tuple: (python_files, edited_files) where:
                - python_files: Dictionary mapping file paths to their contents
                - edited_files: List of file paths that were modified
            
    '''
    
    if edit_style.lower() == 'json':
        return parse_and_apply_json_edit(llm_output, instance_obj, logger=logger, inplace=False)
    elif edit_style.lower() in ['search_replace', 'search_replace_thinking']:
        if edit_style.lower() == 'search_replace_thinking':
            if '<solution>' in llm_output:
                llm_output = llm_output.split('<solution>')[1]
            if '</solution>' in llm_output:
                llm_output = llm_output.split('</solution>')[0]
            
        return parse_and_apply_search_replace(extract_python_blocks(llm_output), instance_obj, llm_output=llm_output, logger=logger, inplace=False)
    elif edit_style.lower() == 'edit_command':
        return parse_and_apply_edit_commands(extract_python_blocks(llm_output), instance_obj, logger=logger, inplace=False)
    elif edit_style.lower() == 'git_diff':
        return apply_git_diff_patch(instance_obj, llm_output, repo_playground, inplace=False)
    else:
        raise ValueError(f'Unknown edit style: {edit_style}')


def find_text_location(filepath: str, search_text: str) -> tuple[int, int]:
    """
    Find the start and end line numbers (1-indexed) where the search_text appears in the file.
    Matches text exactly, including newlines.
    
    Args:
        filepath: Path to the text file to search in
        search_text: String containing one or more lines to find
    
    Returns:
        tuple: (start_line, end_line) where the text was found
        
    Raises:
        ValueError: If the text is found multiple times or not found at all
    """
    # Read the entire file as a single string to preserve newlines
    with open(filepath, 'r') as f:
        file_content = f.read()
    
    # Get the number of lines in search_text by counting newlines
    search_lines_count = search_text.count('\n') + 1
    
    matches = []
    current_pos = 0
    
    # Find all occurrences of the exact text
    while True:
        pos = file_content.find(search_text, current_pos)
        if pos == -1:
            break
            
        # Count newlines before this position to get the starting line number
        start_line = file_content.count('\n', 0, pos) + 1
        end_line = start_line + search_lines_count - 1
        
        matches.append((start_line, end_line))
        current_pos = pos + 1
    
    if len(matches) == 0:
        raise ValueError("Text not found in file")
    elif len(matches) > 1:
        raise ValueError(f"Text found multiple times: {matches}")
    
    return matches[0]


def process_search_replace_results(dict_edits, repo_graph):
    """Process results of parse_search_replace into a list of edits.
    
    An edit is a dict with 'filepath', 'start', 'end', and 'content' keys.
    The results of parse_search_replace have 'search' and 'replace' fields.
    Use 'search' field value to find the 'start' and 'end' line numbers.
    Reject an edit if there are more than 1 match to 'search'.
    """

    new_dict_edits = []

    for edit in dict_edits:
        filename = edit['filepath']
        matched_filename = repo_graph.match_file_name(filename)
        if not matched_filename:
            logging.error(f'{filename} does not exist in the repo. From edit {edit}')
            continue

        try:
            abs_f = os.path.join(repo_graph.repo_root, matched_filename)
            start, end = find_text_location(abs_f, edit['search'])
            new_dict_edits.append(
                {'filepath': matched_filename,
                'start': start,
                'end': end,
                'content': edit['replace']}
            )
        except ValueError as e:
            logging.error(str(e))

    return new_dict_edits


def extract_llm_choice(llm_output):
    """Extract the LLM's choice from its output using various regex patterns.
    
    Args:
        llm_output (str): The output text from the LLM
        
    Returns:
        str: The extracted choice (A-Z) if found, None otherwise
    """
    patterns = [
        (r"<chosen_id>\s*([^\nA-Z])\s*</chosen_id>", re.MULTILINE),  
        (r"<([A-Z])>", re.MULTILINE),                               
        (r'(?m)^\s*([A-Z])\s*$', re.MULTILINE),                         
        (r"<chosen_id>\s*\[?([A-Z])\]?\s+", re.MULTILINE),          
        (r'\[Label of chosen fix:\s*(\w+)', re.MULTILINE),          
        (r"<chosen_id>\s*\[?([A-Z])\]?\s+</chosen_id>", re.MULTILINE), 
        (r"<chosen_id>\s*\[?Fix ([A-Z])\]?\s+", re.MULTILINE),      
        (r"(?m)^Option\s*:?\s*([A-Z])\b", re.MULTILINE)             
    ]
    
    for pattern, flags in patterns:
        match = re.search(re.compile(pattern, flags), llm_output)
        if match:
            return match.group(1)
            
    return None