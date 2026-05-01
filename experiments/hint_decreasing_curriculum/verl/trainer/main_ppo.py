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
"""
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""

# CRITICAL: Check CUDA_VISIBLE_DEVICES BEFORE any CUDA imports
import os
cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
if cuda_visible:
    print(f"[main_ppo startup] CUDA_VISIBLE_DEVICES={cuda_visible}")
    visible_ids = [int(x.strip()) for x in cuda_visible.split(',')]
    print(f"[main_ppo startup] Will use GPUs: {visible_ids}")
else:
    print("[main_ppo startup] WARNING: CUDA_VISIBLE_DEVICES not set!")

from verl import DataProto
import torch
from verl.utils.reward_score import gsm8k, math, multiply, countdown, kk_logic
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
import wandb
import numpy as np
import random

def _select_rm_score_fn(data_source):
    if data_source in ['openai/gsm8k', 'aime', 'amc'] :
        return gsm8k.compute_score
    elif data_source in ['DigitalLearningGmbH/MATH-lighteval', 'cais/hle', 'math500', 'minerva', 'olympiad_bench']:
        return math.compute_score
    elif "multiply" in data_source or "arithmetic" in data_source:
        return multiply.compute_score
    elif "countdown" in data_source:
        return countdown.compute_score
    elif "kk_logic" in data_source:
        return kk_logic.compute_score
    else:
        raise NotImplementedError


class RewardManager():
    """The reward manager.
    """

    def __init__(self, tokenizer, num_examine, format_score, score, config=None) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.format_score = format_score
        self.score = score
        self.config = config

    def __call__(self, data: DataProto):
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

        already_print_data_sources = {}

        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch['prompts']

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)

            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']

            # select rm_score
            data_source = data_item.non_tensor_batch['data_source']
            compute_score_fn = _select_rm_score_fn(data_source)

            score = compute_score_fn(
                solution_str=sequences_str,
                ground_truth=ground_truth,
                format_score=self.format_score,
                score=self.score,
            )

            # DFT (Depth-Increasing Curriculum, DI-UFT): provide an additional curriculum reward signal
            # based on step-level similarity to an expert trajectory.
            #
            # We keep the actor loss identical to RFT (no token-level teacher forcing). The curriculum
            # is implemented purely via reward shaping:
            #
            #   J_DFT(t) = E[ w_ans(t) * r_ans(τ) + w_fmt(t) * r_fmt(τ)
            #               + w_sim(t) * r_sim(a_k(τ), a*_k)  - β * KL(π||π_ref) ].
            #
            # where k = dft_k(t) is an easy-to-hard schedule (k increases over training), and r_sim is
            # a similarity reward on the k-th reasoning step (NOT the first k steps).
            #
            # NOTE: This affects training-time rewards only. Validation metrics in RayPPOTrainer use the
            # original scoring directly and remain comparable across algorithms.
            if self.config is not None and getattr(self.config.trainer, "algo", None) == "dft" and "countdown" in str(data_source):
                # DFT MUST be "RFT + step-k guidance" (not a replacement reward).
                #
                # Base reward is exactly the same as RFT / the paper's definition:
                #   - correct: 1.0
                #   - format-correct-but-wrong: format_score (typically 0.1)
                #   - otherwise: 0.0
                #
                # Then we add an extra curriculum reward on the k-th step (easy->hard),
                # with a cosine decay so late training is not dominated by teacher guidance.
                sim_coef_max = float(getattr(self.config.trainer, "dft_reward_coef", 0.0) or 0.0)

                hint_steps = data_item.non_tensor_batch.get("hint_steps", None)
                dft_k = int(data_item.non_tensor_batch.get("dft_k", 0) or 0)
                is_validation = bool(getattr(data, "meta_info", {}).get("is_validation", False))
                global_step = int(getattr(data, "meta_info", {}).get("global_step", 0) or 0)
                T_hint = int(getattr(self.config.trainer, "total_training_steps_hint", 0) or 0)
                if T_hint <= 0:
                    T_hint = 1

                t = float(np.clip(global_step, 0, T_hint))
                frac = t / float(T_hint)

                # schedules in [0,1]
                sim_decay = 0.5 * (1.0 + np.cos(np.pi * frac))  # 1 -> 0
                w_sim = sim_coef_max * float(sim_decay)

                if not is_validation:
                    base_val = float(score)
                    r_sim = 0.0
                    if w_sim > 0 and hint_steps is not None and dft_k > 0:
                        r_sim = countdown.compute_kth_step_similarity(
                            sequences_str,
                            hint_steps=hint_steps,
                            k=int(dft_k),
                            mode=str(getattr(self.config.trainer, "dft_sim_mode", "action_match")),
                        )

                    # Combine: base RFT reward + step-k shaping.
                    score = min(1.0, max(0.0, base_val + (w_sim * float(r_sim))))

            reward_tensor[i, valid_response_length - 1] = score

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(sequences_str)

        return reward_tensor

def set_seed(config):
    np.random.seed(config.trainer.seed)
    torch.manual_seed(config.trainer.seed)
    torch.random.manual_seed(config.trainer.seed)
    torch.cuda.manual_seed_all(config.trainer.seed)
    random.seed(config.trainer.seed)

import ray
import hydra


@hydra.main(config_path='config', config_name='ppo_trainer', version_base=None)
def main(config):
    import torch
    import os
    
    # CRITICAL: Validate and enforce CUDA_VISIBLE_DEVICES BEFORE Ray initialization
    cuda_visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    
    if cuda_visible_devices:
        # Parse the visible devices
        visible_device_list = [int(x.strip()) for x in cuda_visible_devices.split(',')]
        print(f"\n{'='*80}")
        print(f"[main_ppo] CUDA_VISIBLE_DEVICES={cuda_visible_devices}")
        print(f"[main_ppo] Parsed device list: {visible_device_list}")
        print(f"[main_ppo] Expected to use only GPUs: {visible_device_list}")
        print(f"{'='*80}\n")
        
        # CRITICAL: Check that PyTorch sees the correct number of GPUs
        try:
            num_visible_gpus = torch.cuda.device_count()
            print(f"[main_ppo] torch.cuda.device_count()={num_visible_gpus}")
            print(f"[main_ppo] Expected GPU count={len(visible_device_list)}")
            
            if num_visible_gpus != len(visible_device_list):
                print(f"\n[main_ppo] ERROR: GPU count mismatch!")
                print(f"[main_ppo]   Expected: {len(visible_device_list)} GPUs from CUDA_VISIBLE_DEVICES={cuda_visible_devices}")
                print(f"[main_ppo]   Got: {num_visible_gpus} GPUs from torch.cuda.device_count()")
                print(f"[main_ppo] This indicates CUDA_VISIBLE_DEVICES is NOT being respected!")
                print(f"[main_ppo] Will exit to prevent GPU 0 from being used inadvertently.\n")
                raise RuntimeError(
                    f"CUDA_VISIBLE_DEVICES not respected! Expected {len(visible_device_list)} GPUs "
                    f"but PyTorch detected {num_visible_gpus}. Environment variable not properly passed."
                )
            
            print(f"[main_ppo] ✓ GPU count validation passed: {num_visible_gpus} GPUs")
            for i in range(num_visible_gpus):
                try:
                    name = torch.cuda.get_device_name(i)
                    capability = torch.cuda.get_device_capability(i)
                    print(f"[main_ppo]   GPU {i}: {name} (CC {capability[0]}.{capability[1]})")
                except Exception as e:
                    print(f"[main_ppo]   GPU {i}: Error - {e}")
        except RuntimeError as e:
            if "CUDA_VISIBLE_DEVICES not respected" in str(e):
                raise
            print(f"[main_ppo] Warning: Error checking GPU count: {e}")
        except Exception as e:
            print(f"[main_ppo] Warning: Unexpected error checking GPU count: {e}")
    
    if not ray.is_initialized():
        # Configure Ray to use only the GPUs specified by CUDA_VISIBLE_DEVICES
        
        num_gpus_per_node = getattr(config.trainer, 'n_gpus_per_node', 1)
        
        # If CUDA_VISIBLE_DEVICES is set, Ray should only see those GPUs
        if cuda_visible_devices:
            # Count the visible GPUs from the environment variable
            visible_gpu_count = len(cuda_visible_devices.split(','))
            print(f"\n[main_ppo] Ray Initialization:")
            print(f"[main_ppo]   CUDA_VISIBLE_DEVICES={cuda_visible_devices} (count={visible_gpu_count})")
            print(f"[main_ppo]   config.trainer.n_gpus_per_node={num_gpus_per_node}")
            num_gpus = min(visible_gpu_count, num_gpus_per_node)
            print(f"[main_ppo]   Ray will use num_gpus={num_gpus}\n")
        else:
            # Fall back to checking actual available GPUs
            try:
                detected = torch.cuda.device_count()
                num_gpus = min(detected, num_gpus_per_node)
                print(f"\n[main_ppo] Ray: No CUDA_VISIBLE_DEVICES, using detected {detected} GPUs\n")
            except:
                num_gpus = num_gpus_per_node
                print(f"\n[main_ppo] Ray: Using configured num_gpus_per_node={num_gpus}\n")
        
        print(f"[main_ppo] ray.init(num_gpus={num_gpus})")
        
        # this is for local ray cluster
        ray.init(
            num_gpus=num_gpus,
            runtime_env={'env_vars': {'TOKENIZERS_PARALLELISM': 'true', 'NCCL_DEBUG': 'WARN'}},
            ignore_reinit_error=True,
        )
        
        resources = ray.available_resources()
        print(f"[main_ppo] Ray initialized. Available resources:")
        for key, val in sorted(resources.items()):
            print(f"[main_ppo]   {key}: {val}")

    ray.get(main_task.remote(config))


@ray.remote
def main_task(config):
    from verl.utils.fs import copy_local_path_from_hdfs
    from transformers import AutoTokenizer

    # print initial config
    from pprint import pprint
    from omegaconf import OmegaConf
    pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
    OmegaConf.resolve(config)

    # download the checkpoint from hdfs
    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)

    # instantiate tokenizer
    from verl.utils import hf_tokenizer
    tokenizer = hf_tokenizer(local_path)

    # define worker classes
    if config.actor_rollout_ref.actor.strategy == 'fsdp':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray import RayWorkerGroup
        ray_worker_group_cls = RayWorkerGroup

    elif config.actor_rollout_ref.actor.strategy == 'megatron':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
        ray_worker_group_cls = NVMegatronRayWorkerGroup

    else:
        raise NotImplementedError

    from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

    role_worker_mapping = {
        Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
        Role.Critic: ray.remote(CriticWorker),
        Role.RefPolicy: ray.remote(ActorRolloutRefWorker)
    }

    global_pool_id = 'global_pool'
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.Critic: global_pool_id,
        Role.RefPolicy: global_pool_id,
    }

    # we should adopt a multi-source reward function here
    # - for rule-based rm, we directly call a reward score
    # - for model-based rm, we call a model
    # - for code related prompt, we send to a sandbox if there are test cases
    # - finally, we combine all the rewards together
    # - The reward type depends on the tag of the data
    if config.reward_model.enable:
        if config.reward_model.strategy == 'fsdp':
            from verl.workers.fsdp_workers import RewardModelWorker
        elif config.reward_model.strategy == 'megatron':
            from verl.workers.megatron_workers import RewardModelWorker
        else:
            raise NotImplementedError
        role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
        mapping[Role.RewardModel] = global_pool_id

    reward_fn = RewardManager(tokenizer=tokenizer,
                              num_examine=0,
                              format_score=config.trainer.format_score,
                              score=config.trainer.correctness_score,
                              config=config)

    # Note that we always use function-based RM for validation
    val_reward_fn = RewardManager(tokenizer=tokenizer,
                                  num_examine=1,
                                  format_score=config.trainer.format_score,
                                  score=config.trainer.correctness_score,
                                  config=config)

    resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

    set_seed(config)

    trainer = RayPPOTrainer(config=config,
                            tokenizer=tokenizer,
                            role_worker_mapping=role_worker_mapping,
                            resource_pool_manager=resource_pool_manager,
                            ray_worker_group_cls=ray_worker_group_cls,
                            reward_fn=reward_fn,
                            val_reward_fn=val_reward_fn)
    trainer.init_workers()
    trainer.fit()
    checkpoint_idx = trainer.last_saved_checkpoint_idx
    wandb.finish()


if __name__ == '__main__':
    main()
