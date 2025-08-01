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

from __future__ import annotations

import argparse
import os

from typing import Any

import numpy as np

import mteb
import logging
from mteb import MTEB
from mteb.requires_package import requires_package
from mteb.models.wrapper import Wrapper
from mteb.encoder_interface import PromptType
from mteb.models.cache_wrapper import CachedEmbeddingWrapper


from tqdm import tqdm

logger = logging.getLogger(__name__)


class NIMModel(Wrapper):
    def __init__(self, model_name: str, base_url: str, truncate: str = "END", **kwargs) -> None:
        requires_package(self, "openai", "Openai text embedding")
        from openai import OpenAI

        if not os.environ.get("API_TOKEN"):
            raise ValueError("API_TOKEN not found, cannot access the API!")

        self._client = OpenAI(base_url=base_url, api_key=os.environ.get("API_TOKEN"))
        self._model_name = model_name
        model_prompts = {
            PromptType.query.value: "query",
            PromptType.passage.value: "passage",
        }
        self.model_prompts = self.validate_task_to_prompt_name(model_prompts)
        self.truncate = truncate
        self.model={} # hack

    def encode(
        self,
        sentences: list[str],
        batch_size: int,
        *,
        task_name: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        task_type = self.get_prompt_name(
            self.model_prompts, task_name, prompt_type
        )
        requires_package(self, "openai", "Openai text embedding")

        sublists = [
            sentences[i : i + batch_size]
            for i in range(0, len(sentences), batch_size)
        ]

        all_embeddings = []

        for sublist in tqdm(sublists, desc="Encoding batches:"):
            sublist = [t if t.strip()!="" else "<EMPTY>" for t in sublist]
            response = self._client.embeddings.create(
                input=sublist,
                model=self._model_name,
                encoding_format="float",
                extra_body={
                    "input_type": task_type,
                    "truncate": self.truncate,
                },
            )
            # print(sublist)
            all_embeddings.extend(self._to_numpy(response))

        return np.array(all_embeddings, dtype=np.float32)

    def _to_numpy(self, embedding_response) -> np.ndarray:
        return np.array([e.embedding for e in embedding_response.data], dtype=np.float32)
    


def main():
    parser = argparse.ArgumentParser(description='Script for evaluating MTEB.')

    #general arguments
    parser.add_argument('--model_name', type=str, required=True, help='Name of the model you are generating mtbench results for. For NIM: used as model name, for HF: used as model handle')
    parser.add_argument('--base_url', type=str, default="", help="Base URL for NIM")
    parser.add_argument('--workdir', type=str,default='/workspace/', help="Folder where results and cache will be accessed and stored")
    parser.add_argument('--batch_size', type=int, default=1024, help="Batch size for encoder")

    parser.add_argument("--benchmark", type=str, default="", help="Run a predefined set of tasks")
    parser.add_argument("--tasks", type=str, default="", help="Tasks to run, comma-separated.")


    args = parser.parse_args()

    tasks = []
    if args.benchmark:
        if args.benchmark == "coir":
            tasks += [
                "CodeTransOceanContest",
                "CodeTransOceanDL",
                "CosQA",
                "AppsRetrieval",
                "StackOverflowQA",
                "COIRCodeSearchNetRetrieval",
                "SyntheticText2SQL",
                "CodeFeedbackMT",
                "CodeFeedbackST",
                "CodeSearchNetCCRetrieval",
            ]

    if args.tasks:
        tasks += args.tasks.split(",")
        
    print(tasks)

    if len(tasks) == 0:
        raise ValueError("No tasks defined!")
    
    if not args.base_url:
        raise ValueError("Please provide base URL for your embedding endpoint")
    model = NIMModel(model_name=args.model_name, base_url=args.base_url)

    
    mteb_tasks = mteb.get_tasks(tasks=tasks)
    evaluation = MTEB(tasks=mteb_tasks)
    print(evaluation.tasks)

    if not os.path.exists(args.workdir):
        os.mkdir(args.workdir)

    model=CachedEmbeddingWrapper(model, cache_path=args.workdir)

    evaluation.run(
        model=model,
        overwrite_results=True,
        save_predictions=True,
        output_folder=args.workdir,
        eval_splits=["test"],
        encode_kwargs = {'batch_size': args.batch_size},
    )


if __name__ == "__main__":
    main()