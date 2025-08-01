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

import json
import subprocess
import threading
from pylsp_jsonrpc.streams import JsonRpcStreamReader, JsonRpcStreamWriter
from pathlib import Path
import cortexa
import os

class LSPClient:
    def __init__(self):
        self.server_process = None
        self.writer = None
        self.reader = None
        self._next_id = 1
        self._response_events = {}
        self._response_data = {}

    def start_server(self, command):
        self.server_process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        self.writer = JsonRpcStreamWriter(self.server_process.stdin)
        self.reader = JsonRpcStreamReader(self.server_process.stdout)

        threading.Thread(target=self._listen_for_messages, daemon=True).start()

    def _listen_for_messages(self):
        def message_consumer(message):
            if 'id' in message:
                request_id = message['id']
                if request_id in self._response_events:
                    self._response_data[request_id] = message
                    self._response_events[request_id].set()

        self.reader.listen(message_consumer)

    def send_request(self, method, params):
        request_id = self._next_id
        self._next_id += 1
        request = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params
        }
        event = threading.Event()
        self._response_events[request_id] = event
        self.writer.write(request)
        event.wait(timeout=5)  # Wait for up to 5 seconds for a response
        response = self._response_data.pop(request_id, None)
        self._response_events.pop(request_id)
        return response

    def send_notification(self, method, params):
        notification = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        }
        self.writer.write(notification)

    def initialize(self, root_uri):
        params = {
            "processId": None,
            "rootUri": root_uri,
            "capabilities": {}
        }
        return self.send_request("initialize", params)

    def initialized(self):
        self.send_notification("initialized", {})

    def find_references(self, uri, line, character):
        params = {
            "textDocument": {"uri": uri},
            "position": {"line": line, "character": character},
            "context": {"includeDeclaration": True}
        }
        return self.send_request("textDocument/references", params)

    def find_definition(self, uri, line, character):
        params = {
            "textDocument": {"uri": uri},
            "position": {"line": line, "character": character},
            "context": {"includeDeclaration": True}
        }
        return self.send_request("textDocument/definition", params)

    def shutdown(self):
        self.send_request("shutdown", None)
        self.send_notification("exit", None)
        self.server_process.terminate()
        self.server_process.wait()

def get_root_path():
    return str(Path(cortexa.__file__).resolve().parent)

# Example usage
if __name__ == "__main__":
    client = LSPClient()
    client.start_server(["pylsp"])  # Using python-lsp-server

    root_path = os.path.dirname(os.path.dirname(get_root_path()))
    root_uri = f"{root_path}/notebooks/"
    init_result = client.initialize(root_uri)
    print("Initialization result:", init_result)
    client.initialized()

    file_uri = f"{root_uri}/example.py"
    with open(file_uri, "r") as f:
        file_content = f.read()

    client.text_document_did_open(file_uri, file_content)

    # Find references for an entity at line 10, character 5
    references = client.find_references(file_uri, 4, 8)
    print("References:", json.dumps(references, indent=2))

    client.shutdown()