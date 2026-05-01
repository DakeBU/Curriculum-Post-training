# Adapted from https://github.com/liumy2010/UFT (verl/utils/dataset/rl_dataset.py)
# Hint-decreasing curriculum: cosine-scheduled hint length per training step.
# Original paper: arXiv:2505.16984. See THIRD_PARTY_NOTICE in parent directory.

# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from omegaconf import ListConfig
import os
from typing import List, Union

import pandas as pd

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, PreTrainedTokenizer
from verl.utils.fs import copy_local_path_from_hdfs

from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F


def collate_fn(data_list: list[dict]) -> dict:
    tensors = {}
    non_tensors = {}

    for data in data_list:
        for key, val in data.items():
            if isinstance(val, torch.Tensor):
                if key not in tensors:
                    tensors[key] = []
                tensors[key].append(val)
            else:
                if key not in non_tensors:
                    non_tensors[key] = []
                non_tensors[key].append(val)

    for key, val in tensors.items():
        tensors[key] = torch.stack(val, dim=0)

    for key, val in non_tensors.items():
        non_tensors[key] = np.array(val, dtype=object)

    output = {}
    output.update(tensors)
    output.update(non_tensors)
    return output


class RLHFDataset(Dataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(self,
                 parquet_files: Union[str, List[str]],
                 tokenizer: PreTrainedTokenizer,
                 prompt_key='prompt',
                 max_prompt_length=1024,
                 filter_prompts=True,
                 cache_dir='~/.cache/verl/rlhf',
                 chat_template_func=None,
                 return_raw_chat=False,
                 truncation='error',
                 is_eval=False,
                 config=None):
        if not isinstance(parquet_files, (List, ListConfig)):
            parquet_files = [parquet_files]

        self.parquet_files = parquet_files
        self.cache_dir = os.path.expanduser(cache_dir)
        self.tokenizer = tokenizer

        self.prompt_key = prompt_key
        self.max_prompt_length = max_prompt_length
        self.filter_prompts = filter_prompts

        self.return_raw_chat = return_raw_chat
        self.chat_template_func = chat_template_func
        self.truncation = truncation

        self.is_eval = is_eval
        self.timestep = 1 # start from 1
        self.config = config

        self._download()
        self._read_files_and_tokenize()

    def _download(self):
        from verl.utils.fs import copy_local_path_from_hdfs
        for i, parquet_file in enumerate(self.parquet_files):
            self.parquet_files[i] = copy_local_path_from_hdfs(src=parquet_file, cache_dir=self.cache_dir)

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.parquet_files:
            # read parquet files and cache
            dataframe = pd.read_parquet(parquet_file)
            dataframes.append(dataframe)
        self.dataframe = pd.concat(dataframes)

        print(f'original dataset len: {len(self.dataframe)}')

        # filter out too long prompts
        tokenizer = self.tokenizer
        prompt_key = self.prompt_key

        # nvm if prompt is too long
        # self.dataframe = self.dataframe[self.dataframe.apply(lambda doc: len(
        #     tokenizer.apply_chat_template(doc[prompt_key], add_generation_prompt=True)) <= self.max_prompt_length,
        #                                                      axis=1)]

        print(f'filter dataset len: {len(self.dataframe)}')

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        row_dict = self.dataframe.iloc[item].to_dict()

        chat = row_dict.pop(self.prompt_key)
        # Parquet chat fields are often loaded as a numpy.ndarray (dtype=object) of dicts.
        # Normalize it to a Python list so downstream logic is stable.
        if isinstance(chat, np.ndarray):
            chat = chat.tolist()
        if isinstance(chat, dict):
            chat = [chat]

        algo = getattr(self.config.trainer, "algo", None) if self.config is not None else None

        hint_slice_prop = 0.0
        sliced_hint = ""
        if "hint" in row_dict.keys() and not self.is_eval:
            hint = row_dict.pop("hint")
            hint_steps = hint.tolist() if isinstance(hint, np.ndarray) else list(hint)

            # Depth-Increasing Curriculum (DFT):
            # - Do NOT add hint to the prompt (unlike UFT).
            # - Provide curriculum step `dft_k` (easy-to-hard) and the expert steps for a
            #   step-level similarity reward (see RewardManager in trainer/main_ppo.py).
            if algo == "dft":
                max_steps = min(5, len(hint_steps))
                if max_steps > 0:
                    t = int(self.timestep)
                    T = max(int(self.config.trainer.total_training_steps_hint), 1)
                    warmup_frac = float(getattr(self.config.trainer, "dft_warmup_frac", 0.2) or 0.2)
                    warmup_frac = float(np.clip(warmup_frac, 0.0, 0.9))
                    T_warmup = int(np.floor(warmup_frac * T))

                    # Phase 1 (format warmup): keep k=1.
                    if t <= T_warmup:
                        dft_k = 1
                    # Phase 2 (easy-to-hard): cosine ramp k from 1 -> max_steps.
                    elif t >= T:
                        dft_k = max_steps
                    else:
                        # map t in (T_warmup, T] -> u in (0,1]
                        u = float(t - T_warmup) / float(max(T - T_warmup, 1))
                        frac = 0.5 * (1.0 - np.cos(np.pi * u))
                        dft_k = int(np.clip(int(np.round(frac * max_steps)), 1, max_steps))
                else:
                    dft_k = 0

                # Expose curriculum depth (l) and hint steps for debugging/analysis.
                row_dict["dft_k"] = int(dft_k)
                row_dict["hint_steps"] = hint_steps

                hint_slice_prop = 0.0
                sliced_hint = ""
            else:
                num = min(5, len(hint_steps))
                separation = [round(_ / num * len(hint_steps)) for _ in range(num + 1)]
                separation[-1] = len(hint_steps)

                if self.config.trainer.uniform_sampling:
                    slice_length = np.random.choice(separation)
                elif self.config.trainer.stage:
                    if self.timestep > self.config.trainer.total_training_steps_hint:
                        slice_length = 0
                    else:
                        current_timestep = self.timestep
                        slice_length = num - current_timestep // (self.config.trainer.total_training_steps_hint // (num + 1))
                        slice_length = np.clip(slice_length, 0, num)
                        slice_length = separation[slice_length]
                else:
                    if self.timestep > self.config.trainer.total_training_steps_hint:
                        slice_length = 0
                    else:
                        current_timestep = self.timestep
                        prob = self.config.trainer.lower_prob + 0.5 * (self.config.trainer.upper_prob - self.config.trainer.lower_prob) \
                                    * (1 + np.cos(np.pi * current_timestep / self.config.trainer.total_training_steps_hint))
                        slice_length = (np.random.choice([0, 1], p=[1.0 - prob, prob], size=len(separation) - 1)).sum()
                        slice_length = separation[slice_length]
                sliced_hint = "".join(hint_steps[:slice_length])

                hint_slice_prop = slice_length / len(hint_steps)

        # Prompt rendering:
        # Many parquet datasets store either:
        #  (a) a fully-rendered prompt string inside the first element's "content" (often including "User:"/"Assistant:")
        #  (b) a real multi-turn chat list with {"role","content"} items that should be rendered via chat template.
        #
        # We keep behavior stable for (a) (critical for reproducibility), while supporting (b).
        def _looks_preformatted(s: str) -> bool:
            markers = ("A conversation between User and Assistant", "User:", "Assistant:")
            return any(m in s for m in markers)

        full_prompt = None
        if isinstance(chat, (list, tuple)) and len(chat) > 0 and all(isinstance(m, dict) for m in chat):
            # Multi-turn chat: prefer tokenizer chat template if available.
            if len(chat) > 1:
                try:
                    full_prompt = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                except Exception:
                    # Fallback: simple role-prefixed concatenation.
                    parts = []
                    for m in chat:
                        role = str(m.get("role", "user")).strip()
                        content = str(m.get("content", ""))
                        parts.append(f"{role}: {content}")
                    full_prompt = "\n".join(parts) + "\nassistant:"
            else:
                content0 = str(chat[0].get("content", ""))
                role0 = str(chat[0].get("role", "")).strip().lower()
                # If the single message already contains "User:"/"Assistant:" etc, treat as preformatted.
                if _looks_preformatted(content0):
                    full_prompt = content0
                else:
                    # Single raw user message: render via chat template when possible.
                    if role0 in {"user", "system", "assistant"}:
                        try:
                            full_prompt = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                        except Exception:
                            full_prompt = content0
                    else:
                        full_prompt = content0

        if full_prompt is None:
            full_prompt = str(chat)

        input_ids, attention_mask, hint_ids, hint_mask = verl_F.tokenize_and_postprocess_data(prompt=full_prompt,
                                                                         tokenizer=self.tokenizer,
                                                                         max_length=self.max_prompt_length,
                                                                         pad_token_id=self.tokenizer.pad_token_id,
                                                                         left_pad=True,
                                                                         truncation=self.truncation,
                                                                         hint_prompt = sliced_hint)

        position_ids = compute_position_id_with_mask(attention_mask)

        row_dict['input_ids'] = input_ids[0]
        row_dict['attention_mask'] = attention_mask[0]
        row_dict['position_ids'] = position_ids[0]
        row_dict['hint_slice_prop'] = hint_slice_prop
        row_dict['hint_mask'] = hint_mask[0]

        # encode prompts without chat template
        if self.return_raw_chat:
            row_dict['raw_prompt'] = chat

        # add index for each prompt
        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index

        return row_dict
