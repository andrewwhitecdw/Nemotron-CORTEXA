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

import logging
import os
import stat
from filelock import FileLock

from cortexa.utils.util import (
    extract_filenames, 
    get_root_path,
)

from cortexa.utils.repo_foundary import (
    bash_script_content,
    default_base_test_content,
    repo_list,
)

from cortexa.evaluate.eval_instance import get_bash_file_path

from datasets import load_dataset


logging.basicConfig(level=logging.INFO)

def get_job_info(out_text):
    """Extract Job ID and slurm log directory from submit_job output text."""

    lines = out_text.split("\n")
    id_match_text = "Job Id is"
    logdir_match_text = "Creating the logdir:"
    jobid = None
    logdir = None
    for line in lines:
        if id_match_text in line:
            jobid = int(line.split()[-1])
        elif logdir_match_text in line:
            logdir = line.split()[-1]

    if not jobid:
        logging.error(out_text)
        raise ValueError("No Job ID found!")
    elif not logdir:
        raise ValueError("No slurm log dir found!")

    return jobid, logdir


def run_command(client, command):
    """Run a command via an ssh client and return stdout."""
    
    _, stdout, _ = client.exec_command(command)
    # capture output to extract jobid
    out_text = ""
    while out := stdout.read():
        out_text += out.decode("utf-8")

    return out_text


def write_script(instance_id, content, base_dir, setup=True, regression=False):
    script_path = get_bash_file_path(instance_id, base_dir=base_dir, setup=setup, regression=regression)
    with FileLock(script_path + ".lock"):
        with open(script_path, 'w') as script_file:
            script_file.write(content)

    # Make the script executable
    os.chmod(script_path, os.stat(script_path).st_mode | stat.S_IEXEC)
    
def read_script(instance_id, base_dir, setup=True, regression=False):
    script_path = get_bash_file_path(instance_id, base_dir=base_dir, setup=setup, regression=regression)
    with open(script_path, 'r') as script_file:
        content = script_file.read()

    return content

def create_script_content(instance, setup=True, test_patch=True, patch=None):
    repo_name = instance['instance_id'].split('__')[1].rsplit('-', 1)[0]
    if repo_name not in repo_list:
        logging.error(f'Unrecognized repo is used: {repo_name}. Check repo_list in repo_foundary.py for a list of known repos.')
    test_files = extract_filenames(instance['test_patch'])
    invalid_files = ['.txt', '.json']
    test_files = [t for t in test_files if not any(t.endswith(ext) for ext in invalid_files)]
    
    if repo_name == 'django':
        test_format = []
        for file in test_files:
            c_test = (file.split('.')[0]).split('/')
            test_file_str = '.'.join(c_test[1:])
            test_format.append(test_file_str)
            
        test_files = test_format
        
    content = ((f"{bash_script_content['base'][repo_name]}" if setup else default_base_test_content)
        + (f"{bash_script_content['pip'][repo_name]}\n" if setup else '')
        + (f"{bash_script_content['pytest']}" if setup else '')
        + (f"git checkout {instance['base_commit']}\n" if setup else '') # {' '.join(orig_test_files)}\n" 
        + (f"{bash_script_content['begin_git_apply']}" if test_patch else '')
        + (f"{instance['test_patch']}" if test_patch else '')
        + (f"{bash_script_content['end_git_apply']}" if test_patch else '')
        + (f"{bash_script_content['begin_git_apply']}" if patch else '')
        + (f"{patch}" if patch else '')
        + (f"{bash_script_content['end_git_apply']}" if patch else '')
        + (f"{bash_script_content['test'][repo_name]} {' '.join(sorted(test_files))}" if not setup else '')
    )    
    return content

def generate_scripts(instance, base_dir):
    ## regression script
    if not os.path.exists(get_bash_file_path(instance['instance_id'], base_dir=base_dir, setup=True, regression=True)):
        content = create_script_content(instance, setup=True, test_patch=False)
        write_script(instance['instance_id'], content, base_dir=base_dir, setup=True, regression=True)
    
    ## eval script
    if not os.path.exists(get_bash_file_path(instance['instance_id'], base_dir=base_dir, setup=True, regression=False)):
        content = create_script_content(instance, setup=True, test_patch=True)
        write_script(instance['instance_id'], content, base_dir=base_dir, setup=True, regression=False)
    
    ## test script
    if not os.path.exists(get_bash_file_path(instance['instance_id'], base_dir=base_dir, setup=False, regression=False)):
        content = create_script_content(instance, setup=False, test_patch=False)
        write_script(instance['instance_id'], content, base_dir=base_dir, setup=False, regression=False)

if __name__ == "__main__":
    dataset = load_dataset('princeton-nlp/SWE-bench_Verified', split='test')
    base_dir = f'{os.path.dirname(os.path.dirname(get_root_path()))}/eval_scripts'
    os.makedirs(base_dir, exist_ok=True)
    for instance in dataset:
        generate_scripts(instance, base_dir)