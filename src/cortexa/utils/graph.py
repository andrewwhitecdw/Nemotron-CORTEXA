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
import pickle
import networkx as nx
from tree_sitter import Language, Parser, Query
from tree_sitter import QueryCursor
import tree_sitter_python as tspython
PY_LANGUAGE = Language(tspython.language())

from typing import NamedTuple

from cortexa.utils.lsp import LSPClient
from cortexa.utils.util import get_lines_from_file, extract_signature_exclude_docstring

class Point(NamedTuple):
    row: int
    column: int

class NodeRange(NamedTuple):
    start: Point
    end: Point

class NodeInfo(NamedTuple):
    name: str
    rel_path: str
    range: NodeRange

class EntityInfo(NamedTuple):
    name: str
    class_name: str
    rel_path: str
    linerange: str

class CodeSnippet(NamedTuple):
    name: str
    class_name: str
    file: str
    linerange: str
    text: str
    summary: str # if full file, file name; for class/function/method, its signature

class RepoGraph(object):

    def __init__(self, repo_root):
        self.graph = nx.DiGraph()
        self.parser = Parser(PY_LANGUAGE)
        # key is node id, in the form name:type:file
        # value is a set of entities it depends on
        self.node_deps = {}
        # key is file:range
        # value is node id
        # note the range here refers to the entity name range only
        self.node_loc = {}
        # reverse map of self.node_loc
        self.node_id_loc = {}
        self.repo_root = repo_root
        self.files = []
        # key is relative file name
        # value is module node id in the graph
        self.module_map = {}
        # cache lookup results
        self.lookup_cache = {}

        # dict for top-level entities
        self.entities = {}

        self.parse_repo()
        self.get_top_level_entity()

        self.lsp_client = LSPClient()
        self.lsp_client.start_server(['pylsp'])
        self.lsp_client.initialize(self.repo_root)
        self.lsp_client.initialized()

    def restart_lsp_server(self):

        try:
            self.lsp_client.shutdown()
        except:
            pass

        self.lsp_client = LSPClient()
        self.lsp_client.start_server(['pylsp'])
        self.lsp_client.initialize(self.repo_root)
        self.lsp_client.initialized()

    def get_node_range(self, node):
        """Return the start and end location of a node."""

        start_point = Point(row=node.start_point.row, column=node.start_point.column)
        end_point = Point(row=node.end_point.row, column=node.end_point.column)
        return NodeRange(start=start_point, end=end_point)
    
    def get_node_line_range(self, node):
        """Return the start and end line number of a node."""

        return f'{node.start_point.row}-{node.end_point.row}'

    def get_node_id(self, node, node_type, rel_path):
        """Return node id in the form name:type:file:start_line."""

        node_range = self.get_node_range(node)
        start_line = node_range.start.row
        node_name = node.child_by_field_name('name')
        if node_name:
            node_name = node_name.text.decode('utf8')
        else:
            # module uses the relative path as its name
            node_name = rel_path

        return f'{node_name}:{node_type}:{rel_path}:{start_line}'

    def handle_function(self, node, rel_path, class_name=None):
        """Record function calls inside a function definition node."""

        if class_name:
            node_type = 'method'
        else:
            node_type = 'function'

        node_id = self.get_node_id(node, node_type, rel_path)

        # get the function name range of a node, for LSP reference match
        node_name = node.child_by_field_name('name')
        node_name_range = self.get_node_range(node_name)
        self.node_loc[(rel_path, node_name_range)] = node_id
        self.node_id_loc[node_id] = (rel_path, node_name_range)
        # signature = node.text.decode('utf8').split('\n')[0]
        signature = extract_signature_exclude_docstring(node.text.decode('utf8'))
        self.graph.add_node(
            node_id,
            classname=class_name,
            name=node_name.text.decode('utf8'),
            name_range=node_name_range, 
            type=node_type, 
            file=rel_path, 
            linerange=self.get_node_line_range(node),
            signature=signature
            )

        # iterate over the function body to find calls
        function_calls = []

        def traverse(current_node):
            if current_node.type == 'call':
                function_name = current_node.child_by_field_name('function')
                node_range = self.get_node_range(function_name)
                node_info = NodeInfo(name=function_name.text.decode('utf8'),
                                     rel_path=rel_path,
                                     range=node_range)
                function_calls.append(node_info)
            
            for child in current_node.children:
                traverse(child)

        traverse(node)
        
        self.node_deps[node_id] = function_calls

        return node_id
    
    def handle_class(self, node, rel_path):
        """Record inheritance, methods and function calls within methods inside a class definition node."""

        node_id = self.get_node_id(node, 'class', rel_path)
        node_name = node.child_by_field_name('name')
        node_name_range = self.get_node_range(node_name)
        class_name = node_name.text.decode('utf8')
        # signature = node.text.decode('utf8').split('\n')[0]
        signature = extract_signature_exclude_docstring(node.text.decode('utf8'))
        self.graph.add_node(
            node_id, 
            name=class_name,
            classname=class_name,
            name_range=node_name_range,
            type='class',
            file=rel_path,
            linerange=self.get_node_line_range(node),
            signature=signature)
        self.node_loc[(rel_path, node_name_range)] = node_id
        self.node_id_loc[node_id] = (rel_path, node_name_range)

        # parse superclasses
        superclass_node = node.child_by_field_name('superclasses')
        superclasses = []

        if superclass_node:
            for supercls in superclass_node.children:
                if supercls.type == 'identifier' or supercls.type == 'attribute':
                    supercls_name = supercls.text.decode('utf8')
                    # ignore standard object class
                    if supercls_name == 'object':
                        continue
                    supercls_range = self.get_node_range(supercls)
                    node_info = NodeInfo(name=supercls_name, 
                                         rel_path=rel_path,
                                         range=supercls_range)
                    superclasses.append(node_info)
                elif supercls.type == 'keyword_argument':
                    supercls_node = supercls.child_by_field_name('value')
                    if supercls_node.type == 'identifier' or supercls_node.type == 'attribute':
                        supercls_name = supercls_node.text.decode('utf8')
                        supercls_range = self.get_node_range(supercls_node)
                        node_info = NodeInfo(name=supercls_name, 
                                             rel_path=rel_path,
                                             range=supercls_range)
                        superclasses.append(node_info)

        self.node_deps[node_id] = superclasses

        # Connect class to its methods with 'define' edge type
        class_body = node.child_by_field_name('body')
        for child in class_body.children:
            method_id = None
            if child.type == 'function_definition':
                method_id = self.handle_function(child, rel_path, class_name=class_name)
            elif child.type == 'decorated_definition':
                inner_child = child.child_by_field_name('definition')
                if inner_child.type == 'function_definition':
                    method_id = self.handle_function(inner_child, rel_path, class_name=class_name)

            if method_id:
                # connect class to the method
                self.graph.add_edge(node_id, method_id, type='define')

        return node_id

    def parse_file(self, rel_path):
        """Parse the top-level entities.
        
        Top-level entities are function defintions (including methods) and class definitions.
        Note that functions and classes can have decorators.
        
        For function entity, save in-scope function calls.
        For class entity, iterate through its methods.
        """
        
        file_name = os.path.join(self.repo_root, rel_path)
        if not os.path.exists(file_name) or not file_name.endswith('.py'):
            return
                
        try:
            with open(file_name, "r") as f:
                code = f.read()
        except Exception as e:
            return
        
        self.files.append(rel_path)
        tree = self.parser.parse(bytes(code, "utf8"))
        module_id = self.get_node_id(tree.root_node, 'module', rel_path)
        self.module_map[rel_path] = module_id
        cursor = tree.walk()

        self.graph.add_node(
            module_id,
            name=rel_path,
            name_range=self.get_node_range(tree.root_node),
            type='module',
            file=rel_path,
            linerange=self.get_node_line_range(tree.root_node),
            signature=f'module: {rel_path}'
        )

        if cursor.goto_first_child():
            while True:
                node = cursor.node
                node_id = None

                if node.type == 'function_definition':
                    node_id = self.handle_function(node, rel_path)
                elif node.type == 'class_definition':
                    node_id = self.handle_class(node, rel_path)
                elif node.type == 'decorated_definition':
                    def_node = node.child_by_field_name('definition')
                    if def_node.type == 'function_definition':
                        node_id = self.handle_function(def_node, rel_path)
                    elif def_node.type == 'class_definition':
                        node_id = self.handle_class(def_node, rel_path)

                if node_id:
                    self.graph.add_edge(module_id, node_id, type='define')

                if not cursor.goto_next_sibling():
                    break

    def parse_repo(self):
        """Parse a repository and build its dependency graph."""

        py_files = []
        for root, dirs, files in os.walk(self.repo_root):
            # skip cache directory
            if os.path.basename(root).startswith('.'):
                continue

            for file in files:
                if file.endswith('.py'):
                    py_file = os.path.join(root, file)
                    rel_path = os.path.relpath(py_file, self.repo_root)
                    self.parse_file(rel_path)
                    py_files.append(rel_path)

        return py_files
    
    def find_entity_id(self, name, file_name, location):
        """Return an entity id for a lookup query.
        
        We support two types of location argument:
        if it is a NodeRange, we use the precise location.
        If it is an integer, we interpret it as a starting line number and attempts to find a match
        by using the linerange of a node.
        """

        def convert_to_rel_path(file_name):
            """Convert a file_name to a relative path to repo_root.
            
            If file_name is not in repo_root, return None.
            Otherwise, return its relative path wrt repo_root.
            """

            if not os.path.isabs(file_name):
                file_name = os.path.join(self.repo_root, file_name)

            if not os.path.exists(file_name):
                return None
            
            if not file_name.startswith(self.repo_root):
                return None
            else:
                return os.path.relpath(file_name, self.repo_root)

        rel_path = convert_to_rel_path(file_name)

        if type(location) == NodeRange:
            if (rel_path, location) in self.node_loc:
                return self.node_loc[(rel_path, location)]
        elif type(location) == int:
            for node_id in self.graph.nodes:
                node_info = self.graph.nodes[node_id]
                linerange = node_info['linerange'].split('-')

                if (node_info['name'] == name and 
                    node_info['file'] == rel_path and
                    int(linerange[0]) == location):
                    return node_id
            
        return None

    def lsp_lookup_position(self, identifier, range):
        """Compute lookup position.
        
        The identifier can be an attribute. Compute the start location for its last component,
        as separated by period.
        """

        parts = identifier.split('.')
        row = range.end.row
        column = range.end.column - len(parts[-1])

        return Point(row=row, column=column)
    
    def lsp_range_conversion(self, range):
        """Convert LSP range to NodeRange format."""

        start, end = range['start'], range['end']
        start_point = Point(row=start['line'], column=start['character'])
        end_point = Point(row=end['line'], column=end['character'])

        return NodeRange(start=start_point, end=end_point)
    
    def get_outgoing_dependency(self, name, file_name, location):
        """Return a list of node ids that name depends on.
        
        Use the find definition API of LSP.
        """
        
        # attribute keep the last part
        if '.' in name:
            name_parts = name.split('.')
            name = name_parts[-1]
            
        entity_id = self.find_entity_id(name, file_name, location)
        deps_info = []
        cache_key = (entity_id, 'out')
        if cache_key in self.lookup_cache:
            return self.lookup_cache[cache_key]

        if entity_id:
            entity_type = self.graph.nodes[entity_id]['type']
            if entity_type == 'class':
                relation = 'inherit'
            else:
                relation = 'use'

            deps = self.node_deps[entity_id]
            # dep is NodeInfo type
            for dep in deps:
                identifier = dep.name
                rel_path = dep.rel_path
                node_range = dep.range
                lookup_pos = self.lsp_lookup_position(identifier, node_range)
                abs_path = os.path.join(self.repo_root, rel_path)
                definition = self.lsp_client.find_definition(
                    abs_path, 
                    lookup_pos.row, 
                    lookup_pos.column
                    )
                
                # find_definition timed out
                if not definition:
                    continue

                def_res = definition['result']
                if def_res:
                    # there should be only one definition, if exists
                    res = def_res[0]
                    def_abs_path = res['uri']
                    def_node_range = self.lsp_range_conversion(res['range'])
                    def_rel_path = os.path.relpath(def_abs_path, self.repo_root)
                    def_node_key = (def_rel_path, def_node_range)

                    if def_node_key in self.node_loc:
                        def_node_id = self.node_loc[def_node_key]
                        deps_info.append(def_node_id)

                        self.graph.add_edge(entity_id, def_node_id, type=relation)

            # deduplicate
            deps_info = list(set(deps_info))
            # cache the lookup result
            self.lookup_cache[cache_key] = deps_info
            return deps_info

        # target entity not found
        return None

    def get_incoming_dependency(self, name, file_name, location):
        """Return a list of entity node ids.
        
        Use the find reference API of LSP.
        """

        # attribute keep the last part
        if '.' in name:
            name_parts = name.split('.')
            name = name_parts[-1]

        entity_id = self.find_entity_id(name, file_name, location)
        cache_key = (entity_id, 'in')
        if cache_key in self.lookup_cache:
            return self.lookup_cache[cache_key]
        
        deps_info = []

        if entity_id:
            entity_loc = self.node_id_loc[entity_id]
            rel_path = entity_loc[0]
            abs_path = os.path.join(self.repo_root, rel_path)
            entity_name_range = entity_loc[1]
            lookup_pos = self.lsp_lookup_position(name, entity_name_range)
            refs = self.lsp_client.find_references(
                abs_path, 
                lookup_pos.row, 
                lookup_pos.column
                )
            
            # lookup times out
            if not refs:
                return []

            refs_res = refs['result']

            # match each ref to a node in the graph
            for ref in refs_res:
                ref_file = ref['uri']
                ref_range = self.lsp_range_conversion(ref['range'])
                # find the entity containing this reference
                dep_id = self.find_inclusion_entity(ref_file, ref_range)

                # skip entity's own definition
                if dep_id == entity_id:
                    continue

                if dep_id:
                    if self.graph.nodes[dep_id]['type'] == 'class':
                        self.graph.add_edge(dep_id, entity_id, type='inherit')
                    else:
                        self.graph.add_edge(dep_id, entity_id, type='use')

                    deps_info.append(dep_id)

            deps_info = list(set(deps_info))
            self.lookup_cache[cache_key] = deps_info
            return deps_info

        return None

    def find_inclusion_entity(self, file_name, entity_range):
        """Return an entity id containing the entity in the file range.
        
        entity_range is a NodeRange object.
        """

        rel_path = os.path.relpath(file_name, self.repo_root)
        
        module_node = None
        for n, data in self.graph.nodes(data=True):
            if data['file'] == rel_path:
                module_node = n
                break

        if not module_node:
            return None
        
        def in_range(linerange1, linerange2):
            """Return True if linerange1 contains linerange2."""

            return linerange1[0] <= linerange2[0] and linerange1[1] >= linerange2[1] 

        entity_linerange = [entity_range.start.row, entity_range.end.row]
        for _, def_entity, edge_data in self.graph.out_edges(module_node, data=True):
            if edge_data['type'] != 'define':
                continue

            def_node = self.graph.nodes[def_entity]
            def_type = def_node['type']
            def_linerange = def_node['linerange'].split('-')
            def_linerange = [int(x) for x in def_linerange]

            if in_range(def_linerange, entity_linerange):
                # entity is in a top-level function definition
                if def_type == 'function':
                    return def_entity
                else:
                    # in class definition, narrow down to a method
                    for _, method_entity, edge_data in self.graph.out_edges(def_entity, data=True):
                        if edge_data['type'] != 'define':
                            continue
                        method_node = self.graph.nodes[method_entity]
                        method_linerange = method_node['linerange'].split('-')
                        method_linerange = [int(x) for x in method_linerange]
                        if in_range(method_linerange, entity_linerange):
                            return method_entity
                        
        return None

    def build_graph(self):
        """Build entity dependency graph.
        
        Process two types of relationships. 
        For function/method, call relationship.
        For class, inheritance relationship.
        """

        lsp_client = LSPClient()
        lsp_client.start_server(['pylsp'])
        lsp_client.initialize(self.repo_root)
        lsp_client.initialized()

        def range_conversion(range):
            """Convert LSP range to Point."""

            start, end = range['start'], range['end']
            start_point = Point(row=start['line'], column=start['character'])
            end_point = Point(row=end['line'], column=end['character'])

            return NodeRange(start=start_point, end=end_point)
        
        def lsp_lookup_position(identifier, range):
            """Compute lookup position.
            
            The identifier can be an attribute. Compute the start location for its last component,
            as separated by period.
            """

            parts = identifier.split('.')
            row = range.end.row
            column = range.end.column - len(parts[-1])

            return Point(row=row, column=column)

        for node_id, node_info in self.node_deps.items():
            node_type = self.graph.nodes[node_id]['type']
            if node_type == 'class':
                relation = 'inherit'
            else:
                relation = 'use'

            # perform LSP definition lookup
            for n_info in node_info:
                identifier = n_info.name
                rel_path = n_info.rel_path
                node_range = n_info.range
                lookup_pos = lsp_lookup_position(identifier, node_range)
                abs_path = os.path.join(self.repo_root, rel_path)
                definition = lsp_client.find_definition(
                    abs_path, 
                    lookup_pos.row, 
                    lookup_pos.column
                    )
                
                # find_definition timed out
                if not definition:
                    continue

                def_res = definition['result']
                if def_res:
                    # there should be only one definition, if exists
                    res = def_res[0]
                    def_abs_path = res['uri']
                    def_node_range = range_conversion(res['range'])
                    def_rel_path = os.path.relpath(def_abs_path, self.repo_root)
                    def_node_key = (def_rel_path, def_node_range)

                    if def_node_key in self.node_loc:
                        def_node_id = self.node_loc[def_node_key]
                        self.graph.add_edge(node_id, def_node_id, type=relation)

        lsp_client.shutdown()

    def format_top_level_entity(self, file_lst=None):
        """Format a string for top level entities."""

        entity_str_lst = []
        if not file_lst:
            file_lst = self.files

        for file in file_lst:
            module_str = f"{file}:module"
            entity_str_lst.append(module_str)
            prefix = "  "

            for entity_info, entity_data in self.entities[file].items():
                if entity_info[1] == 'function':
                    function_str = prefix + entity_data['signature']
                    entity_str_lst.append(function_str)
                else:
                    class_str = prefix + entity_data['signature']
                    entity_str_lst.append(class_str)

                    for method_k, method_v in entity_data.items():
                        if isinstance(method_k, tuple):
                            method_str = prefix * 2 + method_v['signature']
                            entity_str_lst.append(method_str)

        return '\n'.join(entity_str_lst)

    def get_top_level_entity(self, file_lst=None):
        """Return top level entities in file_lst. 
        
        If it is not specified, return all top level entities. 
        file path in file_lst should be relative paths.
        
        Return a string representation:
        module name: module
            function name: function
            class name: class
                method name: method
        """

        if not file_lst:
            file_lst = self.files

        for file in file_lst:
            module_id = self.module_map[file]
            self.entities[file] = {}

            for u, v in self.graph.out_edges(module_id):
                edge_data = self.graph.get_edge_data(u, v)
                if edge_data['type'] == 'define':
                    entity_node = self.graph.nodes[v]
                    if entity_node['type'] == 'function':                    
                        self.entities[file][(entity_node['name'], 'function')] = {
                            'location': entity_node['name_range'],
                            'linerange': entity_node['linerange'],
                            'signature': entity_node['signature']}
                    elif entity_node['type'] == 'class':
                        self.entities[file][(entity_node['name'], 'class')] = {
                            'location': entity_node['name_range'],
                            'linerange': entity_node['linerange'],
                            'signature': entity_node['signature']}

                        # get methods in the class
                        for u1, v1 in self.graph.out_edges(v):
                            edge_data1 = self.graph.get_edge_data(u1, v1)
                            if edge_data1['type'] == 'define':
                                method_node = self.graph.nodes[v1]
                                if method_node['type'] == 'method':
                                    self.entities[file][(entity_node['name'], 'class')][(method_node['name'], 'method')] = {
                                        'location': method_node['name_range'],
                                        'linerange': method_node['linerange'],
                                        'signature': method_node['signature']}

        return self.entities

    def get_definition(self, name, file_name, location):
        """Return a node id or a list CodeSnippet object.
        
        If the lookup entity is a function or a class, return a node id in a list.
        If the lookup entity is a global variable, return a list of CodeSnippet objects.
        """
        
        abs_f = os.path.join(self.repo_root, file_name)

        if os.path.exists(abs_f) and abs_f.endswith('.py'):
            with open(abs_f, 'r') as f:
                lines = f.readlines()

            def_res = None
            if type(location) == NodeRange:
                def_node_key = (file_name, location)
            elif type(location) == int:
                start_line = location
                if 0 <= start_line < len(lines):
                    target_line = lines[start_line]
                else:
                    return []

                # attribute keep the last part
                if '.' in name:
                    name_parts = name.split('.')
                    name = name_parts[-1]

                # find the first ocurrence of name
                # note this is imprecise as there can be later matches which we ignore
                entity_idx = target_line.find(name)
                if entity_idx == -1:
                    return []

                definition = self.lsp_client.find_definition(
                    uri=abs_f,
                    line=start_line,
                    character=entity_idx
                )

                if not definition:
                    return []

                def_res = definition['result']
                if def_res:
                    # there should be only one definition, if exists
                    res = def_res[0]
                    def_abs_path = res['uri']
                    def_node_range = self.lsp_range_conversion(res['range'])
                    def_rel_path = os.path.relpath(def_abs_path, self.repo_root)
                    def_node_key = (def_rel_path, def_node_range)
                else:
                    return []
            else:
                # location is None
                # search in the entire file for variable assignment
                def_node_key = None

            if def_node_key in self.node_loc:
                def_node_id = self.node_loc[def_node_key]
                return [def_node_id]
            else:
                if def_res:
                    res = def_res[0]
                    def_abs_path = res['uri']
                    file_name = os.path.relpath(def_abs_path, self.repo_root)
                    
                # find variable assignment
                query_string = f'''
                    (
                    (assignment
                        left: (identifier) @lhs
                        right: (_) @rhs)
                    (#eq? @lhs {name})
                    )
                    '''
                
                query = Query(PY_LANGUAGE, query_string)
                abs_f = os.path.join(self.repo_root, file_name)
                with open(abs_f, "r") as f:
                    code = f.read()

                tree = self.parser.parse(bytes(code, "utf8"))
                captures = QueryCursor(query).captures(tree.root_node)
                if 'lhs' not in captures:
                    return []
                
                # sort the matching pairs because tree sitter can return out of order results
                lhs = sorted(captures['lhs'], key=lambda x: x.start_point.row)
                rhs = sorted(captures['rhs'], key=lambda x: x.start_point.row)

                codes = []
                for l, r in zip(lhs, rhs):
                    start_line = l.start_point.row
                    end_line = r.end_point.row
                    code_lines = get_lines_from_file(abs_f, start_line, end_line)
                    codes.append(
                        CodeSnippet(
                            name=name,
                            class_name='',
                            file=file_name,
                            linerange=f'{start_line}-{end_line}',
                            text=''.join(code_lines),
                            summary=code_lines[0]
                            )
                    )
                return codes
        return []

    def to_pickle(self, save_dir):
        # delete un-pickleable objects
        self.lsp_client = None
        self.parser = None

        with open(os.path.join(save_dir, 'graph.pickle'), 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def from_pickle(cls, graph_pickle):
        with open(graph_pickle, 'rb') as f:
            graph = pickle.load(f)

        # add lsp and ast parser
        graph.lsp_client = LSPClient()
        graph.lsp_client.start_server(['pylsp'])
        graph.lsp_client.initialize(graph.repo_root)
        graph.lsp_client.initialized()

        graph.parser = Parser(PY_LANGUAGE)

        return graph

    def match_file_name(self, file_name):
        """Return a file name in the repository that has file_name as a suffix.
        
        This is to handle the case when the LLM outputs a relative path to a file.
        """

        for f_path in self.files:
            if f_path.endswith(file_name):
                return f_path
            
        return None

    def get_entity_code(self, entity, include_lineno=False):
        """Return a code string for the entity."""

        file_name, entity_name = entity
        matched_file_name = self.match_file_name(file_name)
        if not matched_file_name:
            return None
        
        abs_f = os.path.join(self.repo_root, matched_file_name)

        if entity_name == 'ALL':
            code_lines = get_lines_from_file(abs_f, include_lineno=include_lineno)
            linerange = f'0-{len(code_lines)-1}'
            return matched_file_name, linerange, ''.join(code_lines)
        
        file_entities = self.entities[matched_file_name]
        entity_name_parts = entity_name.split('.')
        linerange = None
        # class method
        if len(entity_name_parts) == 2:
            class_name, method_name = entity_name_parts
            if ((class_name, 'class') in file_entities and 
                (method_name, 'method') in file_entities[(class_name, 'class')]):
                linerange = file_entities[(class_name, 'class')][(method_name, 'method')]['linerange']
        else:
            if (entity_name, 'class') in file_entities:
                linerange = file_entities[(entity_name, 'class')]['linerange']
            elif (entity_name, 'function') in file_entities:
                linerange = file_entities[(entity_name, 'function')]['linerange']
            else:
                # variable assignments
                codes = self.get_definition(entity_name, matched_file_name, None)
                if codes:
                    linerange = codes[0].linerange

        if not linerange:
            return None

        start_line, end_line = linerange.split('-')
        code_lines = get_lines_from_file(
            abs_f, 
            int(start_line), 
            int(end_line), 
            include_lineno=include_lineno)

        return matched_file_name, linerange, ''.join(code_lines)
    
    def get_top_level_entity_location(self, file_name, name):
        """Return name_range location for an entity if it exists in the file."""

        input_file_name = file_name
        # sometimes model will output a relative path
        if file_name not in self.files:
            file_name = self.match_file_name(input_file_name)
            # no such file in the repository
            if not file_name:
                print(f'The file {input_file_name} does not exist!')
                return None 
            
        # potentially a class method
        name_parts = name.split('.')
        location = None
        try:
            if len(name_parts) == 2:
                class_name, method_name = name_parts[0], name_parts[1]
                file_entities = self.entities[file_name]
                if ((class_name, 'class') in file_entities and 
                    (method_name, 'method') in file_entities[(class_name, 'class')]):
                    location = file_entities[(class_name, 'class')][(method_name, 'method')]['location']
            else:
                if (name, 'class') in self.entities[file_name]:
                    location = self.entities[file_name][(name, 'class')]['location']
                elif (name, 'function') in self.entities[file_name]:
                    location = self.entities[file_name][(name, 'function')]['location']
        except Exception as e:
            print(f'{name} does not exist in {file_name}')

        return location