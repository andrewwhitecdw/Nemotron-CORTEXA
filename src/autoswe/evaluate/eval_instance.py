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
import os
import logging
import subprocess
import json
import re
import tempfile
import pickle
import stat
from enum import Enum
from typing import Union, Dict, Any, TypedDict
from filelock import FileLock
from typing import Dict, Iterable
import re
import xml.etree.ElementTree as ET


logging.basicConfig(
    level=logging.INFO
)

repo_to_top_folder_lite = {
    "django/django": "django",
    "sphinx-doc/sphinx": "sphinx",
    "scikit-learn/scikit-learn": "scikit-learn",
    "sympy/sympy": "sympy",
    "pytest-dev/pytest": "pytest",
    "matplotlib/matplotlib": "matplotlib",
    "astropy/astropy": "astropy",
    "pydata/xarray": "xarray",
    "mwaskom/seaborn": "seaborn",
    "psf/requests": "requests",
    "pylint-dev/pylint": "pylint",
    "pallets/flask": "flask",
}

repo_list = [value for _, value in repo_to_top_folder_lite.items()]

APPLY_PATCH_FAIL = "error: patch"
RESET_FAILED = "Reset Failed"
TESTS_ERROR = "Tests Errored"
TESTS_TIMEOUT = "Tests Timed Out"
class ResolvedStatus(Enum):
    NO = "RESOLVED_NO"
    PARTIAL = "RESOLVED_PARTIAL"
    FULL = "RESOLVED_FULL"
    
# Taken from SWEbench
# Constants - Task Instance Class
class SWEbenchInstance(TypedDict):
    repo: str
    instance_id: str
    base_commit: str
    patch: str
    test_patch: str
    problem_statement: str
    hints_text: str
    created_at: str
    version: str
    FAIL_TO_PASS: str
    PASS_TO_PASS: str
    environment_setup_commit: str
    
class TestStatus(Enum):
    FAILED = "FAILED"
    PASSED = "PASSED"
    SKIPPED = "SKIPPED"
    ERROR = "ERROR"


FAIL_TO_PASS = "FAIL_TO_PASS"
PASS_TO_PASS = "PASS_TO_PASS"

def looks_like_path(path):
    return isinstance(path, str) and (
        os.path.isabs(path) or os.path.sep in path or os.path.altsep and os.path.altsep in path
    )
    
def stream_jsonl(filename: str) -> Iterable[Dict]:
    """
    Parses each jsonl line and yields it as a dictionary
    """
    with open(filename, "r") as fp:
        for line in fp:
            if any(not x.isspace() for x in line):
                yield json.loads(line)
                
def read_problems_list(evalset_file) -> Dict[str, Dict]:
    problems = {}
    for task in stream_jsonl(evalset_file):
        if task["instance_id"] not in problems:
            problems[task["instance_id"]] = [task]
        else:
            problems[task["instance_id"]].append(task)
    return problems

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



def parse_eval_output(line):
    success_pattern = re.compile(r"=+ (\d+) passed.*$")
    failure_pattern = re.compile(r"=+ (\d+) failed, (\d+) passed.*$")

    failure_match = failure_pattern.match(line)
    if failure_match:
        failed_count, passed_count = map(int, failure_match.groups())
        return failed_count, passed_count
    
    # Check for success pattern
    success_match = success_pattern.match(line)
    if success_match:
        passed_count = int(success_match.group(1))
        return 0, passed_count
    
    return -1, -1


def parse_xml_eval_output(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for testsuite in root.findall(f'testsuite'):
        out =  {'error_count': int(testsuite.get('errors')),
                'failed_count': int(testsuite.get('failures')),
                'skipped_count': int(testsuite.get('skipped')),
                'passed_count': int(testsuite.get('tests')) - (int(testsuite.get('errors')) + int(testsuite.get('failures')) + int(testsuite.get('skipped'))),
                'total_count': int(testsuite.get('tests')),
                }
        if out:
            return out
    out = None
    
def parse_pytest_eval_output(log):
    stat = {'error_count': 0,
            'failed_count': 0,
            'skipped_count': 0,
            'passed_count': 0,
            'total_count': 0,
            }    
    for test in ['passed', 'skipped', 'failed']:
        pattern = re.compile(fr'(\d+) \b{test}\b')
        match = pattern.search(log)
        if match:
            stat[f'{test}_count'] = int(match.group(1))
    stat['total_count'] = sum([count for key, count in stat.items() if key != 'total_count'])
    
    return stat

def get_testname(name):
    option_pattern = re.compile(r"(.*?)\[(.*)\]")
    has_option = option_pattern.search(name)
    if has_option:
        main, option = has_option.groups()
        if option.startswith("/") and not option.startswith("//") and "*" not in option and '-/' not in option: ### updated condition for pallets__flask-5014
            option = "/" + option.split("/")[-1]
        test_name = f"{main}[{option}]"
    else:
        test_name = name
    return test_name

def detailed_parse_pytest_eval_output_v2(log):
    stat = {'error_count': 0,
            'failed_count': 0,
            'skipped_count': 0,
            'passed_count': 0,
            'total_count': 0,
            }    
    for test in ['passed', 'skipped', 'failed']:
        pattern = re.compile(fr'(\d+) \b{test}\b')
        match = pattern.search(log)
        if match:
            stat[f'{test}_count'] = int(match.group(1))
    stat['total_count'] = sum([count for key, count in stat.items() if key != 'total_count'])
    
    #### taken from SWEbench
    test_status_map = {}
    escapes = "".join([chr(char) for char in range(1, 32)])
    
    for line in log.split("\n"):
        line = re.sub(r"\[(\d+)m", "", line)
        line = re.sub(r"\s*\[\s*\d+\s*%\s*]$", "", line)  ### remove [ d%] at the end of the line
        translator = str.maketrans("", "", escapes)
        line = line.translate(translator)
        line = line.replace("MouseButton.LEFT", "1")
        line = line.replace("MouseButton.RIGHT", "3")
        if any([line.startswith(x.value) for x in TestStatus]):
            if line.startswith(TestStatus.FAILED.value):
                line = line.replace(" - ", " ")
            test_case = line.split()
            if len(test_case) <= 1:
                continue
            test_status_map[get_testname(test_case[1])] = test_case[0]
        # Support older pytest versions by checking if the line ends with the test status
        elif any([line.endswith(x.value) for x in TestStatus]):
            test_case = line.split()
            if len(test_case) <= 1:
                continue
            test_status_map[get_testname(test_case[0])] = test_case[1]
            
    stat.update({'test_status_map': test_status_map})
    
    return stat


def detailed_parse_pytest_eval_output(log):
    stat = {'error_count': 0,
            'failed_count': 0,
            'skipped_count': 0,
            'passed_count': 0,
            'total_count': 0,
            }    
    for test in ['passed', 'skipped', 'failed']:
        pattern = re.compile(fr'(\d+) \b{test}\b')
        match = pattern.search(log)
        if match:
            stat[f'{test}_count'] = int(match.group(1))
    stat['total_count'] = sum([count for key, count in stat.items() if key != 'total_count'])
    
    #### taken from SWEbench
    test_status_map = {}    
    for line in log.split("\n"):
        if any([line.startswith(x.value) for x in TestStatus]):
            if line.startswith(TestStatus.FAILED.value):
                line = line.replace(" - ", " ")
            test_case = line.split()
            if len(test_case) <= 1:
                continue
            test_status_map[test_case[1]] = test_case[0]
        # Support older pytest versions by checking if the line ends with the test status
        elif any([line.endswith(x.value) for x in TestStatus]):
            test_case = line.split()
            if len(test_case) <= 1:
                continue
            test_status_map[test_case[0]] = test_case[1]
            
    stat.update({'test_status_map': test_status_map})
    
    return stat
        
    
    
def read_xml(root):
    '''
        sample output:
            ##### parsing testsuites #####
            testsuite {'name': 'pytest', 'errors': '0', 'failures': '0', 'skipped': '0', 'tests': '15', 'time': '0.223', 'timestamp': '2024-07-26T11:45:40.411195', 'hostname': 'batch-block1-1014'} None
            ##### parsing testsuite #####
            testcase {'classname': 'astropy.modeling.tests.test_separable', 'name': 'test_coord_matrix', 'time': '0.002'} None
            ##### parsing testcase #####
            testcase {'classname': 'astropy.modeling.tests.test_separable', 'name': 'test_cdot', 'time': '0.001'} None
            ...
    '''
    print(f'##### parsing {root.tag} #####')
    for child in root:
        print(child.tag, child.attrib, child.text)
        read_xml(child)


def detailed_parse_django_eval_output(log) -> dict[str, str]:
    """
    (taken from SWE-bench repo)
    Parser for test logs generated with Django tester framework

    Args:
        log (str): log content
    Returns:
        dict: test case to test status mapping
    """
    test_status_map = {}
    lines = log.split("\n")
    
    stat = {'error_count': 0,
            'failed_count': 0,
            'skipped_count': 0,
            'passed_count': 0,
            'total_count': 0,
            }

    prev_test = None
    for line in lines:
        line = line.strip()
        line = line.replace('…', '...')
        # Log it in case of error
        if " ... " in line:
            prev_test = line.split(" ... ")[0]

        pass_suffixes = (" ... ok", " ... OK", " ...  OK", "... OK")
        if '…' in line: print(line)
        for suffix in pass_suffixes:
            if line.endswith(suffix):
                # TODO: Temporary, exclusive fix for django__django-7188
                # The proper fix should involve somehow getting the test results to
                # print on a separate line, rather than the same line
                if line.strip().startswith("Applying sites.0002_alter_domain_unique...test_no_migrations"):
                    line = line.split("...", 1)[-1].strip()
                test = line.rsplit(suffix, 1)[0]
                test_status_map[test] = TestStatus.PASSED.value
                stat['passed_count'] += 1
                break
        if " ... skipped" in line:
            test = line.split(" ... skipped")[0]
            test_status_map[test] = TestStatus.SKIPPED.value
            stat['skipped_count'] += 1
        if line.endswith(" ... FAIL"):
            test = line.split(" ... FAIL")[0]
            test_status_map[test] = TestStatus.FAILED.value
            stat['failed_count'] += 1
        if line.startswith("FAIL:"):
            test = line.split()[1].strip()
            test_status_map[test] = TestStatus.FAILED.value
            stat['failed_count'] += 1
        if line.endswith(" ... ERROR"):
            test = line.split(" ... ERROR")[0]
            test_status_map[test] = TestStatus.ERROR.value
            stat['error_count'] += 1
        if line.startswith("ERROR:"):
            test = line.split()[1].strip()
            test_status_map[test] = TestStatus.ERROR.value
            stat['error_count'] += 1

        if line.lstrip().startswith("ok") and prev_test is not None:
            # It means the test passed, but there's some additional output (including new lines)
            # between "..." and "ok" message
            test = prev_test
            stat['passed_count'] += 1
            test_status_map[test] = TestStatus.PASSED.value

    # TODO: This is very brittle, we should do better
    # There's a bug in the django logger, such that sometimes a test output near the end gets
    # interrupted by a particular long multiline print statement.
    # We have observed this in one of 3 forms:
    # - "{test_name} ... Testing against Django installed in {*} silenced.\nok"
    # - "{test_name} ... Internal Server Error: \/(.*)\/\nok"
    # - "{test_name} ... System check identified no issues (0 silenced).\nok"
    patterns = [
        r"^(.*?)\s\.\.\.\sTesting\ against\ Django\ installed\ in\ ((?s:.*?))\ silenced\)\.\nok$",
        r"^(.*?)\s\.\.\.\sInternal\ Server\ Error:\ \/(.*)\/\nok$",
        r"^(.*?)\s\.\.\.\sSystem check identified no issues \(0 silenced\)\nok$"
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, log, re.MULTILINE):
            test_name = match.group(1)
            test_status_map[test_name] = TestStatus.PASSED.value
            stat['passed_count'] += 1
            
    stat['total_count'] = sum([count for key, count in stat.items() if key != 'total_count'])
    stat.update({'test_status_map': test_status_map})
    return stat


def detailed_parse_sympy_eval_output(log: str) -> dict[str, str]:
    """
    (taken from SWE-bench repo with small modifications)
    Parser for test logs generated with Sympy framework

    Args:
        log (str): log content
    Returns:
        dict: test case to test status mapping
    """
    stat = {'error_count': 0,
            'failed_count': 0,
            'skipped_count': 0,
            'passed_count': 0,
            'total_count': 0,
            }
    test_status_map = {}
    pattern = r"(_*) (.*)\.py:(.*) (_*)"
    matches = re.findall(pattern, log)
    for match in matches:
        test_case = f"{match[1]}.py:{match[2]}"
        test_status_map[test_case] = TestStatus.FAILED.value
    for line in log.split("\n"):
        line = line.replace('[OK]', '')
        line = line.replace('[FAIL]', '')
        line = line.strip()
        if line.startswith("test_"):
            if line.endswith(" E"):
                test = line.split()[0]
                test_status_map[test] = TestStatus.ERROR.value
                stat['error_count'] += 1
            if line.endswith(" F"):
                test = line.split()[0]
                test_status_map[test] = TestStatus.FAILED.value
                stat['failed_count'] += 1
            if line.endswith(" ok"):
                test = line.split()[0]
                test_status_map[test] = TestStatus.PASSED.value
                stat['passed_count'] += 1
                
    stat['total_count'] = sum([count for key, count in stat.items() if key != 'total_count'])
    stat.update({'test_status_map': test_status_map})
    return stat

PARSER_FUNCS = {
    repo_name: (
        detailed_parse_sympy_eval_output if repo_name == 'sympy' else 
        detailed_parse_django_eval_output if repo_name == 'django' else 
        detailed_parse_pytest_eval_output if repo_name == 'pytest' else 
        detailed_parse_pytest_eval_output_v2)
    for repo_name in repo_list
}



def test_passed(case: str, sm: dict[str, str]) -> bool:
    return case in sm and sm[case] == TestStatus.PASSED.value


def test_failed(case: str, sm: dict[str, str]) -> bool:
    return case not in sm or any(
        sm[case] == status for status in [TestStatus.FAILED.value, TestStatus.ERROR.value]
    )
    
def compute_fail_to_pass(report: dict[str, dict[str, Any]]) -> float:
    """
    Compute fail-to-pass metric. Accepts single report as argument.
    """
    total = len(report[FAIL_TO_PASS]["success"]) + len(report[FAIL_TO_PASS]["failure"])
    if total == 0:
        return 1
    return len(report[FAIL_TO_PASS]["success"]) / total


def compute_pass_to_pass(report: dict[str, dict[str, Any]]) -> float:
    """
    Compute pass-to-pass metric. Accepts single report as argument.
    """
    total = len(report[PASS_TO_PASS]["success"]) + len(report[PASS_TO_PASS]["failure"])
    if total == 0:
        # TODO: Don't factor in p2p metrics
        return 1
    return len(report[PASS_TO_PASS]["success"]) / total


def get_resolution_status(report: dict[str, dict[str, Any]]) -> str:
    """
    Determine resolved status of an evaluation instance

    Criteria:
        - If fail-to-pass (Resolution) = 1 and pass-to-pass (Maintenance) = 1 -> FULL
        - If (fail-to-pass (Resolution) < 1 and > 0) and pass-to-pass (Maintenance) = 1 -> PARTIAL
        - Otherwise -> NO
    """
    f2p = compute_fail_to_pass(report)
    p2p = compute_pass_to_pass(report)

    if f2p == 1 and p2p == 1:
        return ResolvedStatus.FULL.value, p2p, f2p
    elif f2p < 1 and f2p > 0 and p2p == 1:
        return ResolvedStatus.PARTIAL.value, p2p, f2p
    else:
        return ResolvedStatus.NO.value, p2p, f2p
    
def get_eval_tests_report(
    eval_sm: dict[str, str],
    gold_results: dict[str, str],
) -> dict[str, dict[str, list[str]]]:
    """
    (Taken from SWEbench)
    Create a report based on failure/pass change from gold results to eval results.

    Args:
        eval_sm (dict): evaluation status map
        gold_results (dict): gold results
        calculate_to_fail (bool): whether to calculate metrics for "x to fail" tests
    Returns:
        report (dict): report of metrics

    Metric Definitions (Gold Result Pair + Eval Result):
    - Fail-Pass (F2P) + P: Success (Resolution)
    - Pass-Pass (P2P) + P: Success (Maintenance)
    - Fail-Pass (F2P) + F: Failure
    - Pass-Pass (P2P) + F: Failure

    Miscellaneous Definitions
    - Fail-Fail (F2F) + F: Failure Maintenance
    - Pass-Fail (P2F) + F: Not considered
    - Fail-Fail (F2F) + P: Success (Extra Credit)
    - Pass-Fail (P2F) + P: Not considered
    """
    # Calculate resolution metrics
    f2p_success = []
    f2p_failure = []
    for test_case in gold_results[FAIL_TO_PASS]:
        if test_passed(test_case, eval_sm):
            # Assume silent success for now (test case not in eval_sm)
            f2p_success.append(test_case)
        elif test_failed(test_case, eval_sm):
            f2p_failure.append(test_case)

    # Calculate maintenance metrics
    p2p_success = []
    p2p_failure = []
    for test_case in gold_results[PASS_TO_PASS]:
        test_case = test_case.replace('.*\\\\(1', '') ### for 14 cases of scikit-learn__scikit-learn-25570
        if test_passed(test_case, eval_sm):
            p2p_success.append(test_case)
        elif test_failed(test_case, eval_sm):
            p2p_failure.append(test_case)

    results = {
        FAIL_TO_PASS: {
            "success": f2p_success,
            "failure": f2p_failure,
        },
        PASS_TO_PASS: {
            "success": p2p_success,
            "failure": p2p_failure,
        },
    }

    return results


def analyze_eval_tests(instance, test_map):
    eval_ref = {
        'instance_id': instance['instance_id'],
        FAIL_TO_PASS: json.loads(instance[FAIL_TO_PASS]),
        PASS_TO_PASS: json.loads(instance[PASS_TO_PASS]),
    }
    
    report = get_eval_tests_report(test_map, eval_ref)
    
    return get_resolution_status(report)[0]

def analyze_regression_tests(instance, test_map, regression_test_list):
    eval_ref = {
        'instance_id': instance['instance_id'],
        FAIL_TO_PASS: [], 
        PASS_TO_PASS: regression_test_list,
    }
    
    report = get_eval_tests_report(test_map, eval_ref)
    
    return get_resolution_status(report), report

def get_root_path():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        

def update_files(edit_file_path, patch=None):
    if patch:
        content = ('#!/bin/bash\n'  # Add shebang line
                + 'cd /testbed\n'  # Add newline for better readability
                + "\ngit apply -v - <<'EOF_114329324912'\n"
                +  (f"{patch}")
                + "\nEOF_114329324912\n\n")
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sh', delete=False) as temp_script:
            temp_script.write(content)
            temp_script.flush()
            os.fsync(temp_script.fileno())  # Ensure all data is written to disk
            os.chmod(temp_script.name, os.stat(temp_script.name).st_mode | stat.S_IEXEC)
            
        try:
            result = subprocess.run([temp_script.name], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            logging.info("Update patch script executed successfully.")
            out = result.stdout.replace('…', '...')
            err = result.stderr.replace('…', '...')
            content = out + err
        except subprocess.CalledProcessError as e:
            logging.error("Update patch script execution failed.")
            out = e.stdout.replace('…', '...')
            err = e.stderr.replace('…', '...')
            content = out + err
        finally:
            # Clean up the temporary file
            try:
                os.unlink(temp_script.name)
            except OSError:
                pass

        return content
    else:
        if not edit_file_path.startswith('/'):
            edit_file_path = f'{get_root_path()}/logs/runs/pickles/{edit_file_path}' ## the default log path
        logging.info(f'Edit file path: {edit_file_path}')
        assert os.path.exists(edit_file_path)
        edited_python_files = pickle.load(open(edit_file_path, 'rb'))
        for file in edited_python_files['edited_files']:
            filename = os.path.join('/testbed', "/".join(file.split('/')[1:]))
            
            if os.path.exists(filename):
                logging.info(f'Update file {file} at {filename}')
            else:
                logging.info(f'Create a new file {file} at {filename}')
            
            with open(filename, 'w') as f:
                content = '\n'.join(edited_python_files['python_files'][file]['text'])
                f.write(content)

        return 'Successfully updated files.'


def get_bash_file_path(instance_id, base_dir=f'{os.path.dirname(os.path.dirname(get_root_path()))}/eval_scripts', setup=True, regression=False):
    os.makedirs(base_dir, exist_ok=True)
    script_path = (
        os.path.join(base_dir, f'{instance_id}_regression.sh') if regression 
        else os.path.join(base_dir, f'{instance_id}.sh') if setup 
        else os.path.join(base_dir, f'{instance_id}_test.sh')
    )
    if os.path.exists(script_path):
        os.chmod(script_path, os.stat(script_path).st_mode | stat.S_IEXEC)
    return script_path

def make_reproduction_commands(reproduce_patch):
    env_name = "testbed"
    repo_directory = f"/{env_name}"

    # Some test_cmd seem to be slightly different. Double check.
    HEREDOC_DELIMITER = "EOF_114329324912"
    apply_reproduce_test_command = f"git apply -v - <<'{HEREDOC_DELIMITER}'\n{reproduce_patch}\n{HEREDOC_DELIMITER}"
 
    eval_commands = [
        "source /opt/miniconda3/bin/activate && ",
        f"conda activate {env_name} && ",
        f"cd {repo_directory} && ",
    ]

    eval_commands += [
        apply_reproduce_test_command
    ]

    return "\n".join(eval_commands) 

def get_reproduction_json(instance_id, 
                          base_dir=f'{os.path.dirname(os.path.dirname(get_root_path()))}/reproduction_tests/merged'):
    reproduction_tests = os.path.join(base_dir, f"{instance_id}_reproduction.json")
    if os.path.exists(reproduction_tests):
        with open(reproduction_tests, 'r') as f:
            return json.loads(f.read())
    return None

def format_output_stream(result):
    ansi_escape = re.compile(r'\x1b\[[0-9;]*m')
    out = result.stdout.replace('…', '...')
    out = ansi_escape.sub('', out)
    err = result.stderr.replace('…', '...')
    err = ansi_escape.sub('', err)
    return out + err


def run_evaluation_on_instance(
        instance,
        instance_stats,
        out_file, 
        script_dir=f'{os.path.dirname(os.path.dirname(get_root_path()))}/eval_scripts',
        regression=False,
        log_testmap=False,
        edit_file=True
        ):
    
    log_dir = os.path.dirname(out_file)
    instance_id = instance['instance_id']
    repo_name = instance['instance_id'].split('__')[1].rsplit('-', 1)[0]
    script_setup_path = get_bash_file_path(instance_id, script_dir, setup=True, regression=regression)
    script_test_path = get_bash_file_path(instance_id, script_dir, setup=False, regression=False)
    file_code = instance_stats[instance_id]['patch_id']

    # Define a regex pattern to match ANSI escape codes to remove color from output
    ansi_escape = re.compile(r'\x1b\[[0-9;]*m')
    update_status = None
    try:
        result = subprocess.run([script_setup_path], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8')
        logging.info("Setup script executed successfully.")
        out = result.stdout.replace('…', '...')
        out = ansi_escape.sub('', out)
        err = result.stderr.replace('…', '...')
        err = ansi_escape.sub('', err)
        content = out + err
        logging.info(content)
        
        # apply edits
        if edit_file:
            patch = None
            edit_file_path = None
            if 'model_patch' in instance_stats[instance_id]:
                patch = instance_stats[instance_id]['model_patch']
            if not patch:
                edit_file_path = f"{log_dir}/pickles/{instance['instance_id']}_edited_python_{file_code}.pickle"
                if not os.path.exists(edit_file_path):
                    logging.error('Apply patch pickle file does not exist!')
                    instance_stats[instance_id]['log'] = APPLY_PATCH_FAIL
                    return instance_stats
            
            update_status = update_files(edit_file_path, patch)
            content += update_status
        else:
            update_status = ''
        # run test script
        result = subprocess.run([script_test_path], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8')
        logging.info("Test script executed successfully.")
        out = result.stdout.replace('…', '...')
        out = ansi_escape.sub('', out)
        err = result.stderr.replace('…', '...')
        err = ansi_escape.sub('', err)
        content += out + err
    except subprocess.CalledProcessError as e:
        logging.error("Script execution failed.")
        out = e.stdout.replace('…', '...')
        err = e.stderr.replace('…', '...')
        content = out + err
    logging.info(out+err)
    if not regression:
        if (any([x in content for x in [APPLY_PATCH_FAIL, RESET_FAILED, TESTS_ERROR, TESTS_TIMEOUT,
                                        "Failed to reset task environment", "Could not fix"]])
                or "applied patch" not in content.lower()):
                # Eval patch was not applied successfully
                instance_stats[instance_id]["passed_all"] = False
                instance_stats[instance_id]['resolution'] = ResolvedStatus.NO.value
        else:
            instance_eval_results = PARSER_FUNCS[repo_name](content)
            instance_stats[instance_id]['resolution'] = analyze_eval_tests(instance, instance_eval_results['test_status_map'])   
            if log_testmap:   
                base_dir = os.path.join(os.path.dirname(out_file), 'testmaps')
                os.makedirs(base_dir, exist_ok=True)                                                     
                with open(os.path.join(base_dir, f'{instance_id}.json'), 'w') as file:
                    json.dump(instance_eval_results['test_status_map'], file, indent=4)  
            
            del instance_eval_results['test_status_map']
            instance_stats[instance_id].update(instance_eval_results)
            instance_stats[instance_id]["passed_all"] = instance_stats[instance_id]['error_count'] == 0 \
                                                                and instance_stats[instance_id]['failed_count'] == 0  

    if regression:
        instance_stats[instance_id]["log"] = content
    if not regression:
        with FileLock(out_file + ".lock"):      
            write_jsonl(filename=out_file, 
                        data=instance_stats,
                        append=True)
            
    return instance_stats
            
            
def read_regression_tests(filename=None):
    if not filename:
        raise ValueError('Regression tests filename is required')
    regression_tests = {}
    with open(filename, 'r') as f:
        for t in f.readlines():
            x = json.loads(t)
            regression_tests[x['instance_id']] = x
    return regression_tests

def analyze_regression_log(instance, instance_stats, result_file, regression_tests_list, log_testmap=False):
    """
    Logic mostly same with analyze_eval log.
    regression_tests_list: list of tests selected from regression
    """

    instance_id = f"{instance['instance_id']}"
    repo_name = instance_id.split('__')[1].rsplit('-', 1)[0]

    content = instance_stats[instance_id]['log'] 

    if any([x in content for x in [APPLY_PATCH_FAIL, RESET_FAILED, TESTS_ERROR, TESTS_TIMEOUT,
                                    "Failed to reset task environment", "Could not fix"]]):
            #or "applied patch" not in content.lower()):
            # Eval patch was not applied successfully
            instance_stats[instance_id]["passed_all"] = False
            instance_stats[instance_id]['resolution'] = ResolvedStatus.NO.value
    else:
        instance_eval_results = PARSER_FUNCS[repo_name](content)
        # call analyze_regression_tests instead of analyze_eval_tests
        resolve_status, report = analyze_regression_tests(
            instance, 
            instance_eval_results['test_status_map'],
            regression_tests_list) # input regression_tests_list to override pass_to_pass
        
        instance_stats[instance_id]['report'] = report
        instance_stats[instance_id]['resolution'] = resolve_status[0]
        instance_stats[instance_id]['pass_to_pass'] = resolve_status[1]
        instance_stats[instance_id]['fail_to_pass'] = resolve_status[2]

        if log_testmap:   
            base_dir = os.path.join(os.path.dirname(result_file), 'testmaps')
            os.makedirs(base_dir, exist_ok=True)
            with open(os.path.join(base_dir, f'{instance_id}.json'), 'w') as file:
                json.dump(instance_eval_results['test_status_map'], file, indent=4)  
        
        instance_stats[instance_id].update(instance_eval_results)
        instance_stats[instance_id]["passed_all"] = (instance_stats[instance_id]['error_count'] == 0 and 
                                                     instance_stats[instance_id]['failed_count'] == 0)    
    
    with FileLock(result_file + ".lock"):        
        write_jsonl(filename=result_file, 
                    data=instance_stats,
                    append=True)
        
    return instance_stats
            
        
  
def run_reproduction_on_instance_single(test_patch_command, index):
    """
    Run a script to reproduce a bug.
    """
    # run reproduce script with subprocess
    # capture stdout and stderr

    try:
        ansi_escape = re.compile(r'\x1b\[[0-9;]*m')
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_file = os.path.join(temp_dir, f'temp_{index}.out')
            #redirecting python script output to temp
            test_patch_command =  test_patch_command + f"\npython reproduce_bug_{index}.py > {temp_file} 2>&1" +  f"\necho -e '\nreproduction test status:'$? >> {temp_file}"  
            patch_result = subprocess.run(["bash", "-c", test_patch_command], shell=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            patch_console_output = patch_result.stdout + patch_result.stderr
            if os.path.exists(temp_file):
                with open(temp_file, 'r') as f:
                    result = f.read()
            else:
                result = "Setup issue\nResult file not exist."
        return {'patch_output': patch_console_output, 'test_output': result, 'reproduction_test_index': index, 'test_patch': test_patch_command}
    except subprocess.CalledProcessError as e:
        out = e.stdout.replace('…', '...')
        err = e.stderr.replace('…', '...')
        content = "Setup issues\n" + out + err
        return {'patch_output': patch_console_output, 'test_output': content, 'reproduction_test_index': index, 'test_patch': test_patch_command}

  
def run_reproduction_on_instance(
        instance,
        instance_stats,
        out_file, 
        script_dir=f'{os.path.dirname(os.path.dirname(get_root_path()))}/eval_scripts',
        edit_file=True,
        repro_test_dir=f'{os.path.dirname(os.path.dirname(get_root_path()))}/reproduction_tests/merged'
        ):
    
    log_dir = os.path.dirname(out_file)
    instance_id = instance['instance_id']
    script_setup_path = get_bash_file_path(instance_id, base_dir=script_dir, regression=True)
    reproduction_tests = get_reproduction_json(instance_id, base_dir=repro_test_dir)
    file_code = instance_stats[instance_id]['patch_id']
    
    if not reproduction_tests:
        logging.warning(f'No reproduction tests found in {repro_test_dir}, writing empty results to {out_file}')
        with FileLock(out_file + ".lock"): 
            write_jsonl(filename=out_file, 
                        data=instance_stats,
                        append=True)
        return instance_stats

    # Define a regex pattern to match ANSI escape codes to remove color from output
    update_status = None
    llm_output = ''
    try:
        # run setup script
        result = subprocess.run([script_setup_path], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8')
        logging.info("Script executed successfully.")
        content = format_output_stream(result)
        logging.info(content)
        
        # apply edits
        if edit_file:
            patch = None
            edit_file_path = None
            if 'model_patch' in instance_stats[instance_id]:
                patch = instance_stats[instance_id]['model_patch']
            if not patch:
                edit_file_path = f"{log_dir}/pickles/{instance['instance_id']}_edited_python_{file_code}.pickle"
                if not os.path.exists(edit_file_path):
                    logging.error('Apply patch pickle file does not exist!')
                    instance_stats[instance_id]['log'] = APPLY_PATCH_FAIL
                    return instance_stats
            
            update_status = update_files(edit_file_path, patch)
            content += update_status
        else:
            update_status, llm_output = '', ''

        reproduction_tests_results = []
        # run reproduction tests, I am using for loop for now. 
        # TODO: improve to multiprocessing. not much improvement expected?
        for test_patch in reproduction_tests['test_patch']:
            ## UPDATED: the index may not be the same as the order of the tests in the test_patch
            match = re.search(r'reproduce_bug_(\d+).py', test_patch)
            if match:
                index = int(match.group(1))
            else:
                raise ValueError(f"Could not find index in {test_patch}")
            result = run_reproduction_on_instance_single(make_reproduction_commands(test_patch), index)
            reproduction_tests_results.append(result)

    except subprocess.CalledProcessError as e:
        logging.error("Script execution failed.")
        out = e.stdout.replace('…', '...')
        err = e.stderr.replace('…', '...')
        content = out + err

    instance_stats[instance_id]['reproduction_tests_results'] = reproduction_tests_results
    instance_stats[instance_id]['log'] = content
    
    with FileLock(out_file + ".lock"):        
        write_jsonl(filename=out_file, 
                    data=instance_stats,
                    append=True)
        
    return instance_stats

def extract_test_exit_code(test_output):
    if 'reproduction_tests_results' not in test_output:
        return []
    status_pattern = re.compile(r'reproduction test status:(\w+)')
    exit_codes = []
    for test_output in test_output['reproduction_tests_results']:
        match = re.search(status_pattern, test_output['test_output'])
        if match:
            exit_codes.append(int(match.group(1)))
        else:
            exit_codes.append(-1)
    return exit_codes


def check_patch_exists(file_name, instance_id, patch_id, single_patch_eval=False, print_warning=False):
    """Check if patch already exists in the file for instance_id and patch_id."""
    if looks_like_path(file_name):
        if not os.path.exists(file_name):
            return False
        problem_stats = read_problems_list(file_name)
    elif isinstance(file_name, dict):
        problem_stats = file_name
    else:
        raise ValueError(f'Invalid file name: {file_name}')
    if instance_id in problem_stats:  
        eval_stats = problem_stats[instance_id]
        if single_patch_eval:
            return True
        for stats in eval_stats:
            if 'patch_id' not in stats and 'context' not in stats:
                continue
            current_patch_id = stats.get("patch_id") or f'{stats["model"]}_{stats["context"]}_{stats["edit_style"]}_{stats["temp"]}_{stats["run_num"]}'
            if current_patch_id == patch_id:
                if print_warning:
                    logging.warning(f'Skipping evaluation of {instance_id} with {patch_id} as the results already exist.')
                return True
    return False


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument("--instance_id", type=str, help="SWE-bench instance id")
    parser.add_argument("--dataset_name_or_path", type=str, default='princeton-nlp/SWE-bench_lite')
    parser.add_argument('--out_inference_file', type=str, default=f'summary_inference.jsonl')
    parser.add_argument('--patch_id', type=str, 
                        help='If there are multiple results for an instance, specify the ID in the format {model}_{context_type}_{edit_style}_{temp}_{run_num}')
    parser.add_argument('--out_eval_file', type=str, default=f'summary_eval.jsonl')
    parser.add_argument("--script_dir", type=str, default=f'{os.path.dirname(os.path.dirname(get_root_path()))}/eval_scripts', help="Directory of eval scripts")
    parser.add_argument("--mode", choices=['eval', 'repro', 'regre'], help="Choose between patch evaluation and bug reproduction and regression testing")
    parser.add_argument("--repro_test_dir", type=str, default="", help="Reproduction test directory")
    parser.add_argument("--dataset_info_file", type=str, required=True, help="Dataset stored in a json file")
    # parser.add_argument("--command", type=str, help="Command to run")

    return parser.parse_args()

def main():
    args = parse_arguments()
    if looks_like_path(args.out_inference_file):
        out_inference_file = args.out_inference_file
    else:
        out_inference_file = f'{get_root_path()}/logs/{args.out_inference_file}'
        
    if looks_like_path(args.out_eval_file):
        out_eval_file = args.out_eval_file
    else:
        out_eval_file = f'{get_root_path()}/logs/{args.out_eval_file}'
        
    os.makedirs(os.path.dirname(out_eval_file), exist_ok=True)
    assert os.path.exists(args.dataset_info_file), f'Dataset info file does not exist: {args.dataset_info_file}'
    instance = json.load(open(args.dataset_info_file))[args.instance_id]
    edit_file = True
    if out_inference_file and os.path.exists(out_inference_file) and os.path.isfile(out_inference_file):
        inference_data = read_problems_list(out_inference_file)
        if args.instance_id in inference_data:
            inference_stats = inference_data[args.instance_id]
        else:
            logging.warning(f'Skipping {args.instance_id} with {args.patch_id} as no LLM output is found.')
            exit()
            
        instance_stats = {}
        for stats in inference_stats:
            if 'context' in stats:
                patch_id = f"{stats['model']}_{stats['context']}_{stats['edit_style']}_{stats['temp']}_{stats['run_num']}"
                ## find the patch_id in the inference file
                if patch_id == args.patch_id:
                    instance_stats = {args.instance_id: {**stats, 'patch_id': args.patch_id}}
            else:
                ## if no info related to patch_id is there, there should be only one inference result
                assert len(inference_stats) == 1
                instance_stats = {args.instance_id: {**stats, 'patch_id': args.patch_id}}
                
        if not instance_stats:
            logging.warning(f'Skipping {args.instance_id} with {args.patch_id} as no LLM output is found for the patch {args.patch_id}.')
            exit()
                
        if (instance_stats[args.instance_id].get('resolution', '') == 'NO_CHANGE' or
            instance_stats[args.instance_id].get('syntax_status', 'no syntax results') in ['', 'Could not fix', 'not exist']):
                logging.warning(f'Skipping {args.instance_id} with {patch_id} as LLM output is invalid.')
                with FileLock(out_eval_file + ".lock"):        
                    write_jsonl(filename=out_eval_file, 
                                data=instance_stats,
                                append=True)
                exit()
    else: ## when no inference file is passed, we run the eval on the original repo
        edit_file = False
        instance_stats = {args.instance_id: {'instance_id': args.instance_id, 'patch_id': args.patch_id}}
    
            

    # no matching patch_id found
    if not instance_stats:
        logging.warning(f'Skipping {args.instance_id} with {args.patch_id} as no LLM output is found.')
        exit()
    
    
    if check_patch_exists(out_eval_file, args.instance_id, args.patch_id, print_warning=True):
        exit()
    
    if args.mode == 'eval':
        res_instance_stats = run_evaluation_on_instance(
            instance,
            instance_stats,
            out_eval_file, 
            script_dir=args.script_dir,
            regression=False,
            edit_file=edit_file
        )
    elif args.mode == 'repro':
        res_instance_stats = run_reproduction_on_instance(
            instance,
            instance_stats,
            out_eval_file, 
            script_dir=args.script_dir,
            repro_test_dir=args.repro_test_dir,
            edit_file=edit_file
        )
    elif args.mode == 'regre':
        res_instance_stats = run_evaluation_on_instance(
            instance,
            instance_stats,
            out_eval_file, 
            script_dir=args.script_dir,
            regression=True,
            edit_file=edit_file
        )
        regression_test_list = read_regression_tests(filename=None)[args.instance_id]['tests_passing_in_original_repo']
        analyze_regression_log(instance, 
                               res_instance_stats, 
                               out_eval_file, 
                               regression_test_list, 
                               log_testmap=False)

if __name__ == "__main__":
    main()