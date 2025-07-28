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

EDIT_PREMISE = (
    f"You will be provided with a partial code base and an issue statement explaining a problem to resolve. "
    + f"`...` means that some code has been left out for brevity. "
    + f"Each line of the code may be prefixed with its corresponding line number."
)

EDIT_INSTRUCTION_COMMAND = """
<issue>
{problem_statement}
</issue>
<code>
{content}
</code>

Please generate `edit_file` commands to fix the issue.

The `edit_file` command takes four arguments:

edit_file(filepath: str, start: int, end: int, content: str) -> None:
    Edit a file. It replaces lines `start` through `end` (inclusive) with the given text `content` in the open file.
    Args:
    filepath: str: The full file path to edit. Each code snippet starts with [start of FILE_PATH]. Give the full file path with all directories. Do NOT shorten it. 
    start: int: The start line number to be replaced. Must satisfy start >= 1.
    end: int: The end line number to be replaced. Please note this line will also be changed. Must satisfy start <= end <= number of lines in the file.
    content: str: The content to replace the lines [start:end+1] with. Do not include the line numbers here.
    
Important Instructions:
1. Preserve Indentation: The content string must maintain the exact indentation as required by the original code. Each line of the content should be indented to match the indentation level of the surrounding code to ensure proper functionality. For example, if you would like to add the line '        print(x)', you must fully write that out, with all those spaces before the code!

2. Correct Format: Ensure that each line of content maintains proper indentation. For instance, if the code block is inside a function or a loop, the new content should align with that structure.

3. Preserve Existing Content: Ensure that important content is not inadvertently removed. If a line within the range to be replaced should be preserved, include it in the `content` string. 

4. Correct Line Numbers: Ensure that the start and end line numbers are correctly identified. When replacing lines from `start` to `end` (inclusive) with new content, verify that the resulting code will be free of syntax errors and functionally correct.

Wrap the `edit_file` command in ```python...``` blocks."""

EDIT_INSTRUCTION_JSON = """
<issue>
{problem_statement}
</issue>
<code>
{content}
</code>

Please generate edit commands in the form of valid json objects to fix the issue. A valid json object must follow the structure:
{
    "filepath": "string,
    "start": "integer",
    "end": "integer",
    "content": "string"
}
This json object represents the action of editing a file in `filepath`. It replaces lines `start` through `end` (inclusive) with the given text `content` in the selected file. Please note the `end` is inclusive, meaning the content on that line will be replaced.
Detailed descriptions of the fields:
filepath: string: The full file path to edit. Each code snippet starts with a filepath. Give the full file path with all directories. Do NOT shorten it. 
start: integer: The start line number to be replaced. Must satisfy start >= 1.
end: integer: The end line number to be replaced. Please note this line will also be changed. Must satisfy start <= end <= number of lines in the file.
content: string: The content to replace the lines [start:end+1] with. Do not include the line numbers here.

Important Instructions:
1. Preserve Indentation: The content string must maintain the exact indentation as required by the original code. Each line of the content should be indented to match the indentation level of the surrounding code to ensure proper functionality. For example, if you would like to add the line '        print(x)', you must fully write that out, with all those spaces before the code!

2. Correct Format: Ensure that each line of content maintains proper indentation. For instance, if the code block is inside a function or a loop, the new content should align with that structure.

3. Preserve Existing Content: Ensure that important content is not inadvertently removed. If a line within the range to be replaced should be preserved, include it in the `content` string. Do not make format changes to lines where you don't plan to make content changes, e.g., do not attempt to fix coding style issues in the original file.

4. Correct Line Numbers: Ensure that the start and end line numbers are correctly identified. When replacing lines from `start` to `end` (inclusive) with new content, verify that the resulting code will be free of syntax errors and functionally correct. The end line number should not be smaller than the start line number. Note the line numbers start at 1 instead of 0.

5. If you need to add a new variable/function/class/method, make sure you do not overwrite existing code. A helpful tip is to make sure the start line is an empty line. Be sure to include any new imports that your new code needs and make sure they do not overwrite existing import statements."""

EDIT_INSTRUCTION_SEARCH_REPLACE = """
<issue>
{problem_statement}
</issue>
<code>
{content}
</code>

Please generate *SEARCH/REPLACE* edits to fix the issue.

Every *SEARCH/REPLACE* edit must use this format:
1. ### followed by the file path
2. The start of search block: <<<<<<< SEARCH
3. A contiguous chunk of lines to search for in the existing source code
4. The dividing line: =======
5. The lines to replace into the source code
6. The end of the replace block: >>>>>>> REPLACE

Here is an example:

```python
### mathweb/flask/app.py
<<<<<<< SEARCH
from flask import Flask
=======
import math
from flask import Flask
>>>>>>> REPLACE
```
    
Important Instructions:
1. Preserve Indentation: The content string must maintain the exact indentation as required by the original code. Each line of the content should be indented to match the indentation level of the surrounding code to ensure proper functionality. For example, if you would like to add the line '        print(x)', you must fully write that out, with all those spaces before the code!

2. Correct Format: Ensure that each line of content maintains proper indentation. For instance, if the code block is inside a function or a loop, the new content should align with that structure.

Wrap the *SEARCH/REPLACE* edit in ```python...``` blocks."""

REPAIR_SYSTEM = """You are an expert Python programmer and are experienced in fixing bugs. I will provide you an issue description related to a repository. I will also show you several code snippets from the repository. Each code snippet starts with the file name it appears in. Each line is prefixed with its line number within the file. Pay close attention to the line numbers when you make edits. These code snippets are candidate locations for editing to fix the described issue. Please read them carefully and think step-by-step to come up with a fix. After you have the fix, please follow the instruction below to produce edit commands. You can generate multiple edit commands if you wish to edit multiple locations.

{edit_format_instruction}"""

# REPAIR_INSTRUCTION = """The issue is
# {issue_text}
# The relevant code snippets are 
# {code_snippets}
# {failed_repairs}
# Please read the issue description and the relevant code snippets carefully. If there are failed repairs, read them carefully too to understand why they were wrong so you would not make the same mistakes. Please think step-by-step then generate edit commands following instructions in the system prompt as valid json formats. You should make minimal changes to fix the issue and be mindful not to change existing functionalities unrelated to the issue. Please do not include the line numbers in the content. Please pay close attention to ensure the indentation levels in your new code is consistent."""

REPAIR_INSTRUCTION = """
<issue>
{issue_text}
</issue>
<code>
{code_snippets}
</code>
Please read the issue description and the relevant code snippets carefully. Please think step-by-step then generate edit commands following instructions in the system prompt. You should make minimal changes to fix the issue and be mindful not to change existing functionalities unrelated to the issue. Please do not include the line numbers in the content. Please pay close attention to ensure the indentation levels in your new code is consistent."""

SYNTAX_FIX_INSTRUCTION = """The following code snippet contains syntax errors. Each line is prefixed with its line number. Please read the code and the syntax error message carefully. You should output the entire corrected code snippet in your response. Be sure to preserve all indentations and newlines. Do not change the functionality of the code. Only fix syntax errors. Do not include line numbers in your response.
<error>
{syntax_error}
</error>
<code>
{code_snippets}
</code>
Important Instructions:
1. Preserve Indentation: The content string must maintain the exact indentation as required by the original code. Each line of the content should be indented to match the indentation level of the surrounding code to ensure proper functionality. For example, if you would like to add the line '        print(x)', you must fully write that out, with all those spaces before the code!

Wrap the corrected code in a single ```python...``` block.
"""

raw_prompt_cortexa = """You will be provided with a partial code base and an issue statement explaining a problem to resolve.
<issue>
{problem_statement}
</issue>
<code>
{content}
</code>

Please first localize the bug based on the issue statement, and then generate *SEARCH/REPLACE* edits to fix the issue.

Every *SEARCH/REPLACE* edit must use this format:
1. ### followed by the file path
2. The start of search block: <<<<<<< SEARCH
3. A contiguous chunk of lines to search for in the existing source code
4. The dividing line: =======
5. The lines to replace into the source code
6. The end of the replace block: >>>>>>> REPLACE

Here is an example:

```python
### mathweb/flask/app.py
<<<<<<< SEARCH
from flask import Flask
=======
import math
from flask import Flask
>>>>>>> REPLACE
```
    
Important Instructions:
1. Preserve Indentation: The content string must maintain the exact indentation as required by the original code. Each line of the content should be indented to match the indentation level of the surrounding code to ensure proper functionality. For example, if you would like to add the line '        print(x)', you must fully write that out, with all those spaces before the code!

2. Correct Format: Ensure that each line of content maintains proper indentation. For instance, if the code block is inside a function or a loop, the new content should align with that structure.

Output format requirement: Please put your reasoning tokens in a separate code block, starting with <think> and ending with </think>, and the solution tokens containing the *SEARCH/REPLACE* edits in a separate code block, starting with <solution> and ending with </solution>. 
Wrap the *SEARCH/REPLACE* edits in ```python...``` blocks. If you have multiple *SEARCH/REPLACE* edits, use a separate ```python...``` block for each one.
<think>
"""


META_JUDGE_SOLUTION_PREMISE = """You are an expert Python coder and are given:
- An issue description from a code repository.  
- Relevant file contents or snippets that may need adjustments.  
- Several proposed fixes (labeled A, B, C, etc) provided as git diffs.  

<task_description>
Your task is to evaluate the proposed code changes strictly with the context provided here:

1) Make sure you understand each proposed fix:  
   - Why might someone propose it?  
   - Which part of the issue does it aim to address?  

2) Based on the problem statement and the snippet shown, decide which fix correctly addresses the stated issue.

3) Choose exactly one fix that you consider best. Have a bias towards simpler solutions that maintain clear and predictable behavior. New abstractions or APIs should only be introduced if simpler approaches are inadequate.

4) Never, ever, refer to any code that is not present here.

IMPORTANT: Ensure that all analysis and justification are provided first BEFORE making any selection.

You must adhere to **ALL** guidelines specified here.

Finally, output your recommended fix with a short rationale:
- Logical justification: A concise rationale for why you chose that fix, referencing only the content in this prompt.  
- Output a final tag in the format:  
<chosen_id>  
[Label of chosen fix]  
</chosen_id>
For example, if you choose fix A, you should output:
<chosen_id>
A
</chosen_id>
</task_description>
"""

TEST_GEN_PREMISE = """You are an expert Python coder and are given:
- An issue description from a code repository.  
- (Optional) Relevant file contents or snippets that may need adjustments.  

Your task is to generate a complete test that can be used to both reproduce the issue and check whether the issue is resolved. 
"""

TEST_GEN_INSTRUCTIONS = """
The complete test should contain the following:
1. Necessary imports
2. Code to reproduce the issue described in the issue text
- If your test script determines that the issue is NOT YET SOLVED, it should return an exit code of 2. This should happen when running your test on the original codebase (before any edits are applied).
- If your test script determines that the issue is SOLVED, it should return an exit code of 0. This should only happen when running your test on an edited codebase that fixes the issue.
- If your test script crashes or something unexpected happens, it should return an exit code of 1. 

Here is an example:

```python
import sys

def test_issue():
    try:
        # Setup: Import necessary modules and initialize test conditions
        import some_module  # Replace with actual module
        from some_module import function_to_test  # Replace with actual function

        # Step 1: Define the input that triggers the issue
        input_data = "some input that causes the bug"  # Replace with actual problematic input

        # Step 2: Compute the actual output
        actual_output = function_to_test(input_data)

        # Step 3: Define the expected correct output
        expected_output = "expected correct result"  # Replace with correct expected output

        # Step 4: Compare results
        if actual_output == expected_output:
            sys.exit(0)  # Issue is fixed
        else:
            print(f"Issue still exists. Actual output: {actual_output} != Expected output: {expected_output}")
            sys.exit(2)  # Issue still exists

    except Exception as e:
        print(f"Unexpected error occurred: {e}")
        sys.exit(1)  # Unexpected error occurred

if __name__ == "__main__":
    test_issue()
```

Please ensure the generated test reflects the issue described in the provided issue text. 
Since you are writing the test script before the issue is resolved, your test should fail and return an exit code of 2. I will run your script without any modifications, so do not leave any placeholders that I need to fill in.
Wrap the complete test in ```python...```.

IMPORTANT: Your script should be the FINAL thing you output. You MUST first talk through the problem and plan how you'll write your test BEFORE writing it. Do not give the script first and then explain your reasoning afterwards. Also, do not output any ```python...``` blocks besides the ones surrounding your script.
"""

REVISE_TEST_GEN_PREMISE = """You are an expert Python coder and are given:
- An issue description from a code repository.  
- (Optional) Relevant file contents or snippets that may need adjustments.  
- A test script that attempts to reproduce the issue.  
- The output of the test script.  

The test script may not be functioning correctly or may not accurately test for the issue described. Your task is to analyze the provided information, identify any problems with the test script, and revise it to create a reliable test.
"""


REVISE_TEST_GEN_INSTRUCTIONS = """
The revised test should contain the following:
1. Necessary imports
2. Code to reproduce the issue described in the issue text
- If your test script determines that the issue is NOT YET SOLVED, it should return an exit code of 2. This should happen when running your test on the original codebase (before any edits are applied).
- If your test script determines that the issue is SOLVED, it should return an exit code of 0. This should only happen when running your test on an edited codebase that fixes the issue.
- If your test script crashes or something unexpected happens, it should return an exit code of 1. This automatically happens when your program crashes, so no need to add extra try-catch logic for this.

Since you are writing the test script before the issue is resolved, your test should fail and return an exit code of 2. Before writing your revised test script, please follow these steps:

1. Analyze the provided issue and test script output to understand why the test did not return an exit code of 2.
2. Plan and outline the necessary changes to the test script to address any identified problems.
3. I will run your script without any modifications, so do not leave any placeholders that I need to fill in.

Wrap the complete test in ```python...```.

IMPORTANT: Your script should be the FINAL thing you output. You MUST first talk through the problem and plan how you'll write your test BEFORE writing it. Do not give the script first and then explain your reasoning afterwards. Also, do not output any ```python...``` blocks besides the ones surrounding your script.
"""