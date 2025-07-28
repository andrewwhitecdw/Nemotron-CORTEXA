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

import os
import uuid
import json
import shutil
import pickle
import ast
import json
import subprocess
import uuid
from datasets import load_dataset
from typing import TypedDict
from enum import Enum
from typing import Union, Dict, Any
from time import sleep

from autoswe.utils.util import (
    get_python_files,
    get_readme_files,
    get_root_path,
    extract_signature_exclude_docstring
)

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

default_pip_install = "python -m pip install -e ."
scikit_pip_insatll = "python -m pip install --no-use-pep517 --no-build-isolation -e ."
pytest_install = "pip install pytest\n"

default_base_content = """#!/bin/bash
set -xo pipefail
source /opt/miniconda3/bin/activate
conda activate testbed
cd /testbed
git config --global --add safe.directory /testbed
git stash
"""

default_base_test_content = """#!/bin/bash
set -xo pipefail
source /opt/miniconda3/bin/activate
conda activate testbed
cd /testbed
"""

default_test = "pytest --color=no -rA -vv -o console_output_style=classic --tb=no -p no:cacheprovider"
pytest_test = "pytest --color=no -rA -vv -o console_output_style=classic -p no:cacheprovider"
django_test = "./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1 "  ### test name: test_utils.tests, the name of test patch is: tests/test_utils/tests.py - in general the test path is tests/A/B.py --> use `A.B` in the command
sphinx_test = r"""sed -i '/^commands=/,/^\[/ s/\(pytest\)/\1 -vv --tb=no/' tox.ini
tox --current-env -epy39 -v -- """
sympy_test = "PYTHONWARNINGS='ignore::UserWarning,ignore::SyntaxWarning' bin/test -C --verbose "

django_base_content = """#!/bin/bash
set -xo pipefail
source /opt/miniconda3/bin/activate
conda activate testbed
cd /testbed
sed -i '/en_US.UTF-8/s/^# //g' /etc/locale.gen && locale-gen
export LANG=en_US.UTF-8
export LANGUAGE=en_US:en
export LC_ALL=en_US.UTF-8
git config --global --add safe.directory /testbed
git stash
"""

begin_git_apply="""\ngit apply -v - <<'EOF_114329324912'\n"""
end_git_apply="""\nEOF_114329324912\n\n"""

bash_script_content = {}
bash_script_content['base'] = {
    repo_name: (django_base_content if repo_name == 'django' else default_base_content)
    for repo_name in repo_list
}

bash_script_content['pip'] = {
    repo_name: (
        scikit_pip_insatll if repo_name == 'scikit' else 
        f'{default_pip_install}[dev]' if repo_name == 'seaborn' else 
        f'{default_pip_install}[test]' if repo_name == 'sphinx' or repo_name == 'astropy' else 
        default_pip_install)
    for repo_name in repo_list
} 

bash_script_content['pytest'] = pytest_install
bash_script_content['begin_git_apply'] = begin_git_apply
bash_script_content['end_git_apply'] = end_git_apply

bash_script_content['test'] = {
    repo_name: (
        django_test if repo_name == 'django' else 
        sympy_test if repo_name == 'sympy' else 
        sphinx_test if repo_name == 'sphinx'  else 
        pytest_test if repo_name == 'pytest'  else 
        default_test)
    for repo_name in repo_list
} 

class RepoTopFolder:
    def __getitem__(self, repo):
        # return (repo.split('/')[-1].split('-')[0])
        return (repo.split('/')[-1])

    def __call__(self, repo):
        return self.__getitem__(repo)

repo_to_top_folder = RepoTopFolder()

def repo_to_folder_name(repo_name):
    return repo_name.split('/')[-1]

def get_repo_path(repo_name, repo_playground):
    return os.path.join(repo_playground, repo_to_top_folder[repo_name])

def checkout_commit(repo_name, repo_playground, commit_id, reset = False):
    """Checkout the specified commit in the given local git repository.
    :param repo_name: Name of he repository
    :param repo_playground: Base path to the local git repository
    :param commit_id: Commit ID to checkout
    :return: None
    """
    try:
        # Change directory to the provided repository path and checkout the specified commit
        repo_path = get_repo_path(repo_name, repo_playground)
        print(f"Checking out commit {commit_id} in repository at {repo_path}...")
        if reset:
            subprocess.run(f'cd {repo_path} && git stash && git reset --hard && git clean -fd', shell=True, check=True)
        subprocess.run(["git", "-C", repo_path, "checkout", commit_id], check=True)
        print("Commit checked out successfully.")
        return True
    except:
        print('An error occurred while checking out the commit')
        return False


def clone_repo(repo_name, repo_playground):
    '''
        Taken from AGENTLESS repository
    '''
    if os.path.exists(get_repo_path(repo_name, repo_playground)):
        print(f"Repository {get_repo_path(repo_name, repo_playground)} already exists.")
        return True
    try:

        print(
            f"Cloning repository from https://github.com/{repo_name}.git to {get_repo_path(repo_name, repo_playground)}..."
        )
        subprocess.run(
            [
                "git",
                "clone",
                f"https://github.com/{repo_name}.git",
                f"{repo_playground}/{repo_to_top_folder[repo_name]}",
            ],
            check=True,
        )
        print("Repository cloned successfully.")
        return True
    except subprocess.CalledProcessError as e:
        print(f"An error occurred while running git command: {e}")
        return False
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return False


def parse_python_file(file_path, file_content=None):
    """ Taken from AGENTLESS repository
    Parse a Python file to extract class and function definitions with their line numbers.
    :param file_path: Path to the Python file.
    :return: Class names, function names, and file contents
    """
    if file_content is None:
        try:
            with open(file_path, "r") as file:
                file_content = file.read()
                parsed_data = ast.parse(file_content)
        except Exception as e:  # Catch all types of exceptions
            print(f"Error in file {file_path}: {e}")
            return {}, {}, ""
    else:
        try:
            parsed_data = ast.parse(file_content)
        except Exception as e:  # Catch all types of exceptions
            print(f"Error in file {file_path}: {e}")
            return {}, {}, ""

    class_info = {}
    function_names = {}
    class_methods = set()

    for node in ast.walk(parsed_data):
        if isinstance(node, ast.ClassDef):
            methods = {}
            for n in node.body:
                if isinstance(n, ast.FunctionDef):
                    methods[n.name] = {
                            "name": n.name,
                            "start_line": n.lineno,
                            "end_line": n.end_lineno,
                            "text": file_content.splitlines()[
                                n.lineno - 1 : n.end_lineno
                            ],
                        }
                    
                    class_methods.add(n.name)
            class_info[node.name] = {
                    "name": node.name,
                    "start_line": node.lineno,
                    "end_line": node.end_lineno,
                    "text": file_content.splitlines()[
                        node.lineno - 1 : node.end_lineno
                    ],
                    "methods": methods,
                }
        elif isinstance(node, ast.FunctionDef) and not isinstance(
            node, ast.AsyncFunctionDef
        ):
            if node.name not in class_methods:
                function_names[node.name] = {
                        "name": node.name,
                        "start_line": node.lineno,
                        "end_line": node.end_lineno,
                        "text": file_content.splitlines()[
                            node.lineno - 1 : node.end_lineno
                        ],
                    }

    return class_info, function_names, file_content.splitlines()


def create_structure(directory_path):
    """ Taken from AGENTLESS repository and modified slightly
    Create the structure of the repository directory by parsing Python files.
    :param directory_path: Path to the repository directory.
    :return: A dictionary representing the structure.
    """
    structure = {}

    for root, _, files in os.walk(directory_path):
        repo_name = os.path.basename(directory_path)
        relative_root = os.path.relpath(root, os.path.dirname(directory_path))
        curr_struct = structure
        for part in relative_root.split(os.sep):
            if part not in curr_struct:
                curr_struct[part] = {}
            curr_struct = curr_struct[part]
        for file_name in files:
            if file_name.endswith(".py"):
                file_path = os.path.join(root, file_name)
                class_info, function_names, file_lines = parse_python_file(file_path)
                curr_struct[file_name] = {
                    "classes": class_info,
                    "functions": function_names,
                    "text": file_lines,
                    "relative_path": f'{relative_root}/{file_name}'
                }
            elif os.path.basename(file_name).lower().startswith('readme'):
                try:
                    with open(os.path.join(root, file_name), 'r') as f:
                        content = f.read().splitlines()
                except:
                    content = '[BINARY FILE]'
                curr_struct[file_name] = {
                    "text": content,
                    "relative_path": f'{relative_root}/{file_name}'
                }
            else:
                curr_struct[file_name] = {}

    return structure


def get_instance(instance_id, dataset_name='princeton-nlp/SWE-bench_lite'):
    dataset = load_dataset(dataset_name, split='test')
    instance = dataset.filter(lambda x: x['instance_id'] == instance_id)
    return instance[0]

def get_tests(instance):
    return {
        PASS_TO_PASS: json.loads(instance[PASS_TO_PASS]),
        FAIL_TO_PASS: json.loads(instance[FAIL_TO_PASS]),
    }

def create_repo_instance(instance, repo_playground, create_tmp=False, reset=False):
    '''
        Clones the repo and checkout to the base commit of the instance
        args:
            instance: the instance object from the database
            repo_playground: root project directory to save the repo

        returns:
            path to the repo
    '''
    repo_name = instance['repo']
    repo_playground = os.path.join(repo_playground, str(uuid.uuid4())) if create_tmp else repo_playground
    repo_path = os.path.join(repo_playground, repo_to_folder_name(repo_name))
    return_status = clone_repo(repo_name=repo_name, repo_playground=repo_playground)
    if not return_status:
        ## could not clone the repo
        return '' 
    return_status = checkout_commit(repo_name=repo_name, 
                    repo_playground=repo_playground, 
                    commit_id=instance['base_commit'],
                    reset=reset)
    if not return_status:
        ## could not checkout commit
        return ''
    
    return repo_path


def add_structure_to_instance(instance, repo_path):
    '''
        Goes over the repo and add the repo structure, python files, and readme files
    '''
    structure = create_structure(repo_path)
    python_files, readmes = {}, {}
    get_python_files(python_files, structure)
    get_readme_files(readmes, structure)

    new_content = {'python': python_files, 
                    'readmes': readmes,
                    'structure': structure}
    instance.update(new_content)
    
    
def get_indented_tree_structure(data):
    tree_structure = []
    for file, contents in data.items():
        tree_structure.append(f"{file}")
        if 'classes' in contents:
            for cls, cls_contents in contents['classes'].items():
                cls_signature = extract_signature_exclude_docstring('\n'.join(cls_contents['text']))
                tree_structure.append(f"    {cls_signature}")
                if 'methods' in cls_contents:
                    for method, method_contents in cls_contents['methods'].items():
                        method_signature = extract_signature_exclude_docstring('\n'.join(method_contents['text']))
                        tree_structure.append(f"        {method_signature}")
        
        if 'functions' in contents:
            for function, function_contents in contents['functions'].items():
                function_signature = extract_signature_exclude_docstring('\n'.join(function_contents['text']))
                tree_structure.append(f"    {function_signature}")
                
    return tree_structure
    
    
class InstanceObj(object):
    def __init__(self, instance_id: Union[str, Dict[str, Any]], 
                 repo_playground: str, 
                 dataset_name: str = 'princeton-nlp/SWE-bench_lite',
                 clone_repo: bool = False, 
                 create_tmp: bool = False, 
                 reset: bool = False):
        if isinstance(instance_id, str):
            self.instance = get_instance(instance_id, dataset_name)
            self.instance_id = instance_id
        elif isinstance(instance_id, dict):
            self.instance = instance_id
            assert 'instance_id' in instance_id, "Expected a dictionary with instance_id as a key"
            self.instance_id = instance_id['instance_id']
        else:
            raise ValueError(f"Expected either a string showing the instance_id or a "
                  + f"dictionary representing the instance, but got {type(instance_id)}.")
        
        repo_playground = os.path.abspath(repo_playground)
        repo_base_path = os.path.join(repo_playground, self.instance_id) if not reset else repo_playground
        self.repo_path = os.path.join(repo_base_path, repo_to_folder_name(self.instance['repo']))
        structure_info = os.path.join(repo_playground, 'repo_info', f'{self.instance_id}.pickle')
        os.makedirs(os.path.dirname(structure_info), exist_ok=True)
        
        if os.path.exists(structure_info):
            with open(structure_info, 'rb') as f:
                repo_info = pickle.load(f)
            self.structure = repo_info['structure']
            self.python_files = repo_info['python_files']
        else:
            if reset or clone_repo or not os.path.exists(self.repo_path):
                self.repo_path = ''
                while self.repo_path == '': ## continue until repo is successfully cloned
                    self.repo_path = create_repo_instance(self.instance, repo_base_path, create_tmp=create_tmp, reset=reset)
                    sleep(5)

            if self.repo_path != '':
                self.structure = create_structure(self.repo_path)
                self.python_files = {}
                get_python_files(self.python_files, self.structure)
                repo_info = {'structure': self.structure,
                            'python_files': self.python_files}
                with open(structure_info, 'wb') as f:
                    pickle.dump(repo_info, f, pickle.HIGHEST_PROTOCOL)
                    
        
    def add_readme(self):
        self.readmes = {}
        get_readme_files(self.readmes, self.structure)
    
    def del_repo(self):
        if os.path.isdir(os.path.dirname(self.repo_path)):
            shutil.rmtree(os.path.dirname(self.repo_path))
        

def create_instance_obj(
        instance_id, 
        repo_playground=f'{os.path.dirname(os.path.dirname(get_root_path()))}/repo_playground', 
        dataset_name='princeton-nlp/SWE-bench_lite', 
        reset=False):
    return InstanceObj(instance_id, repo_playground, dataset_name, reset=reset)
            
        
