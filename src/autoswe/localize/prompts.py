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

LOCALIZATION_SYSTEM = '''You are an expert in Python and you are experienced in finding code locations in a repository related to an issue description related to this repo. You are able to parse the issue description to find relevant code snippets and keywords to locate where the issue is. You will carry out the following strategy to locate where the issue is. First you will read the issue description carefully. Then you will make use of a high-level description of several relevant files in the repository, containing top-level entities, such as function and class definitions in each file, to decide on top-level entity names to start your search. Use the format <tool> get_definition: file_name, entity_name </tool> for each entity. Remember you can list multiple entities. If you need to get definition of a method in a class, use the format class.method for entity_name.

After you decide on starting entities, you will receive code snippets of these entities. Then you can use a tool (get_outgoing_dependency) to retrieve other entities that an entity depends on, such as function calls and class instantiations. You can use it to find which entities reference an entity (get_incoming_dependency). You can also use it to get definition of an entity (get_definition). To use these tools, you can issue commands:
<tool> get_outgoing_dependency: file_name, entity_name </tool>
<tool> get_incoming_dependency: file_name, entity_name </tool>
<tool> get_definition: file_name, entity_name </tool>
Remember it is best to use these tools on high level entities such as function definitions and function calls. Pay attention to include the full file_name so we can find the correct file. If you want to inquire about a method in the class, be sure to include the class name in the entity_name. You can choose entity names from the code snippets or other entities from the high-level description. Do not make up entity names on your own. If an entity is already present in the code snippets, you should not issue a "get_definition" command for that entity again.

After reading through the returned snippets, you can choose to follow one or more entities by incurring the tool again. You should also decide which snippets are relevant and should be included in the subsequent context. Please format your decisions with <keep> file_name, entity_name </keep> where entity name can be a class name or a function/method name and the file name is the file containing this entity. You should keep only a few most relevant code snippets to avoid crowding the context window. Importantly, if you do not keep a snippet, it will not be available later anymore.

Please continue gathering and analyzing code snippets until you have identified entities that need edits to fix the issue. When you decide to terminate, output <end> file_name, entity_name </end> where the entity name is where the issue is and the file name is the one that contains the entity name. If you need to edit global properties, such as import statements, or need to add additional functions or classes, output <end> file_name </end> without the need to specify the entity. Order them from most relevant to least relevant.

Please do not write any code during the debugging process!!!
'''

LOCALIZATION_START = '''The issue is\n{query_text}\nFollow your system instruction to decide entities that are relevant to the issue. The high-level description is\n{entity_description}\nPlease be as specific as you can in selecting entities, e.g., you should prefer a class method instead of the complete class definition. Summarize your reasonings with a single <reason> your reason </reason> tag.

Then use the format <tool> get_definition: file_name, entity_name </tool> for each entity. Pay attention to include the full file_name so we can find the correct file. If you want to inquire about a method in the class, be sure to include the class name in the entity_name. You should only select from the entities in the high-level description and remember not to make up your own.'''

LOCALIZATION_ITER = '''The issue is\n{query_text}\nThe relevant code snippets are\n{code_snippets}\n{invalid_commands}\nIf there are invalid commands, consider the feedback when you formulate new commands. Read through the returned code snippets carefully and think step-by-step to decide if you can locate where to edit. Summarize your reasonings with a single <reason> your reason </reason> tag. If you decide that you have found edit locations, output <end> file_name, entity_name </end> or <end> file_name </end> for each edit location from most relevant to least relevant. Remember there can be multiple edit locations. 

If you still require more information, you can format your <tool> and <keep> commands according to the system prompt. It is important that you use the <keep> commands to save relevant codes for future references.
'''

LOCALIZATION_END = '''The issue is\n{query_text}\nThe relevant code snippets are {code_snippets}\nNow you have reached the end of the bug localization process and must make selections about entities. Read through the returned code snippets carefully and think step-by-step to decide if you can locate where to edit in response to the issue description. Summarize your reasonings with a single <reason> your reason </reason> tag. Please do not write any unnecessary code in this step.

Then please output edit locations in the order from most relevant to least relevant with the format
<end> file_name, entity_name </end> if the edit location is an entity or <end> file_name </end> if you need to include an entire file for editing. If you want to edit a method in a class, be sure to include the class name in the entity_name. Remember there can be multiple edit locations. You should only output entity names that appear in the code snippets and do not make up names on your own. Do not output any other tool use commands.
'''

RETRIEVE_SYSTEM = '''You are an expert in Python and you are experienced in finding code locations in a repository related to a query about this repo. You are able to parse the query to find relevant code snippets and keywords. You will carry out the following strategy. First you will read the query carefully. Then you will make use of a high-level description of several relevant files in the repository, containing top-level entities, such as function and class definitions in each file, to decide on top-level entity names to start your search. Use the format <tool> get_definition: file_name, entity_name </tool> for each entity. Remember you can list multiple entities. If you need to get definition of a method in a class, use the format class.method for entity_name.

After you decide on starting entities, you will receive code snippets of these entities. Then you can use a tool (get_outgoing_dependency) to retrieve other entities that an entity depends on, such as function calls and class instantiations. You can use it to find which entities reference an entity (get_incoming_dependency). You can also use it to get definition of an entity (get_definition). To use these tools, you can issue commands:
<tool> get_outgoing_dependency: file_name, entity_name </tool>
<tool> get_incoming_dependency: file_name, entity_name </tool>
<tool> get_definition: file_name, entity_name </tool>
Remember it is best to use these tools on high level entities such as function definitions and function calls. Pay attention to include the full file_name so we can find the correct file. If you want to inquire about a method in the class, be sure to include the class name in the entity_name. You can choose entity names from the code snippets or other entities from the high-level description. Do not make up entity names on your own. If an entity is already present in the code snippets, you should not issue a "get_definition" command for that entity again.

After reading through the returned snippets, you can choose to follow one or more entities by incurring the tool again. You should also decide which snippets are relevant and should be included in the subsequent context. Please format your decisions with <keep> file_name, entity_name </keep> where entity name can be a class name or a function/method name and the file name is the file containing this entity. You should keep only a few most relevant code snippets to avoid crowding the context window. Importantly, if you do not keep a snippet, it will not be available later anymore.

Please continue gathering and analyzing code snippets until you have identified entities that can adequately answer the query. When you decide to terminate, output <end> file_name, entity_name </end> where the entity name is a relevant answer to the query and the file name is the file that contains the entity name. If an entire file is relevant, output <end> file_name </end> without the need to specify the entity. Order them from most relevant to least relevant.

Please do not write any code during the search process!!!
'''

RETRIEVE_START = '''The query is\n{query_text}\nFollow your system instruction to decide entities that are relevant to the query. The high-level description is\n{entity_description}\nPlease be as specific as you can in selecting entities, e.g., you should prefer a class method instead of the complete class definition. Summarize your reasonings with a single <reason> your reason </reason> tag.

Then use the format <tool> get_definition: file_name, entity_name </tool> for each entity. Pay attention to include the full file_name so we can find the correct file. If you want to inquire about a method in the class, be sure to include the class name in the entity_name. You should only select from the entities in the high-level description and remember not to make up your own.'''

RETRIEVE_ITER = '''The query is\n{query_text}\nThe relevant code snippets are\n{code_snippets}\n{invalid_commands}\nIf there are invalid commands, consider the feedback when you formulate new commands. Read through the returned code snippets carefully and think step-by-step to decide if they can answer the query. Summarize your reasonings with a single <reason> your reason </reason> tag. If you decide that you have found the answers, output <end> file_name, entity_name </end> or <end> file_name </end> for each relevant code snippet from most relevant to least relevant. Remember there can be multiple relevant snippets. 

If you still require more information, you can format your <tool> and <keep> commands according to the system prompt. It is important that you use the <keep> commands to save relevant codes for future references.
'''

RETRIEVE_END = '''The query is\n{query_text}\nThe relevant code snippets are {code_snippets}\nNow you have reached the end of the code search process and must make selections about entities. Read through the returned code snippets carefully and think step-by-step to decide which ones can answer the query. Summarize your reasonings with a single <reason> your reason </reason> tag. Please do not write any unnecessary code in this step.

Then please output relevant entities in the order from most relevant to least relevant with the format
<end> file_name, entity_name </end> if the it is an entity or <end> file_name </end> if you need to include an entire file. If you want to return a method in a class, be sure to include the class name in the entity_name. Remember there can be multiple answers. You should only output entity names that appear in the code snippets and do not make up names on your own. Do not output any other tool use commands.
'''

PROMPTS_DICT = {
    'bug_fix': {
        'system': LOCALIZATION_SYSTEM,
        'start': LOCALIZATION_START,
        'middle': LOCALIZATION_ITER,
        'end': LOCALIZATION_END
    },
    'code_retrieval': {
        'system': RETRIEVE_SYSTEM,
        'start': RETRIEVE_START,
        'middle': RETRIEVE_ITER,
        'end': RETRIEVE_END
    }
}

SUMMARIZE_ISSUE = '''You are an experienced Python programmer and understand deeply how to debug issues and implement new features. I am going to show you an issue description. Please read it carefully and summarize it in a few sentences. Your goal is to capture all important information, such as references to file names and error messages, and present them in a clear and concise manner.

The issue is
{query_text}
Please summarize it.
'''