# Adapted from https://github.com/divelab/E2H-Reasoning
# Original paper: "Curriculum Reinforcement Learning from Easy to Hard Tasks
# Improves LLM Reasoning" (Parashar et al., arXiv:2506.06632)
# License: MIT — see THIRD_PARTY_NOTICE in this directory.

import os
import sys
import hydra
import torch
from urllib.parse import urlparse
from pprint import pprint
from omegaconf import OmegaConf
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint
from src.datasets import get_dataset
from src.rewards import get_reward_fn


def patch_trl_vllm_group_port():
    import trl.extras.vllm_client as trl_vllm_client
    import trl.trainer.grpo_trainer as trl_grpo_trainer

    original_client = trl_vllm_client.VLLMClient
    if getattr(original_client, "_curriculum_eoh_group_port_patched", False):
        return

    class PatchedVLLMClient(original_client):
        _curriculum_eoh_group_port_patched = True

        def __init__(
            self,
            base_url=None,
            host="0.0.0.0",
            server_port=8000,
            group_port=51216,
            connection_timeout=0.0,
        ):
            env_group_port = os.environ.get("TRL_VLLM_GROUP_PORT")
            if env_group_port:
                group_port = int(env_group_port)
            elif group_port == 51216:
                derived_server_port = server_port
                if base_url is not None:
                    parsed_url = urlparse(base_url)
                    if parsed_url.port is not None:
                        derived_server_port = parsed_url.port
                group_port = int(derived_server_port) + 1000
            super().__init__(
                base_url=base_url,
                host=host,
                server_port=server_port,
                group_port=group_port,
                connection_timeout=connection_timeout,
            )

    trl_vllm_client.VLLMClient = PatchedVLLMClient
    trl_grpo_trainer.VLLMClient = PatchedVLLMClient

@hydra.main(version_base=None, config_path="config", config_name="config")
def main(cfg):
    if cfg.mode == "train":
        train(cfg)
    elif cfg.mode == "test":
        test(cfg)


def train(cfg):

    from trl import GRPOConfig
    from accelerate import Accelerator
    from trl import ModelConfig, get_peft_config
    from transformers import AutoTokenizer, AutoModelForCausalLM

    from src.trainer import CurriculumGRPOTrainer

    patch_trl_vllm_group_port()

    if Accelerator().is_main_process:
        os.makedirs(cfg.algorithm.args.output_dir, exist_ok=True)
        sys.stdout = sys.stderr = open(os.path.join(cfg.algorithm.args.output_dir, "main.log"), "a")
    else:
        sys.stdout = open(os.devnull, "w")
        
    set_seed(cfg.algorithm.args.seed)

    print("\n\nConfig:")
    pprint(OmegaConf.to_container(cfg, resolve=True), indent=4, width=2)

    print("\n\nModel:")
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.args.model_name_or_path,
        dtype=cfg.model.args.torch_dtype,
        trust_remote_code=cfg.model.args.trust_remote_code,
        attn_implementation=cfg.model.args.attn_implementation
    )
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.args.model_name_or_path,
        trust_remote_code=cfg.model.args.trust_remote_code
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print(model)

    print("\n\nDataset:")
    dataset = get_dataset(
        cfg.task.args,
        tokenizer,
        cfg.algorithm.args.seed
    )
    print(dataset)
    print("Train Difficulty Levels: ", sorted(list(set(dataset["train"]["level"]))))
    print("Test Difficulty Levels: ", sorted(list(set(dataset["test"]["level"]))), "\n\n")

    print("\n\nTraining:")
    if cfg.algorithm.name == "GRPO":
        trainer_args = OmegaConf.to_container(cfg.algorithm.args, resolve=True)
        trainer_args.pop("test_tensor_parallel_size", None)
        resume_from_checkpoint = trainer_args.pop("resume_from_checkpoint", None)
        uft_params = OmegaConf.to_container(cfg.algorithm.get("uft_args", {}), resolve=True)
        if uft_params is None:
            uft_params = {}
        uft_params["task_name"] = cfg.task.name
        uft_params["task_args"] = OmegaConf.to_container(cfg.task.args, resolve=True)

        trainer = CurriculumGRPOTrainer(
            model=model,
            reward_funcs=get_reward_fn(cfg.task.args),
            args=GRPOConfig(**trainer_args),
            train_dataset=dataset["train"],
            eval_dataset=dataset["test"],
            processing_class=tokenizer,
            peft_config=get_peft_config(ModelConfig(**OmegaConf.to_container(cfg.model.args, resolve=True))),
            scheduler_params=cfg.algorithm.e2h_args,
            uft_params=uft_params
        )
    else:
        raise f"{cfg.alogorithm.name} Trainer not Implemented"

    if isinstance(resume_from_checkpoint, str):
        resume_from_checkpoint = resume_from_checkpoint.strip()
    if resume_from_checkpoint in (None, "", "none", "null", "false", False):
        trainer.train()
    elif resume_from_checkpoint in (True, "true"):
        last_checkpoint = get_last_checkpoint(cfg.algorithm.args.output_dir)
        if last_checkpoint is None:
            print(
                f"\n[WARN] resume_from_checkpoint=True but no checkpoint found under "
                f"{cfg.algorithm.args.output_dir}; starting from scratch.\n"
            )
            trainer.train()
        else:
            print(f"\n[INFO] Resuming from checkpoint: {last_checkpoint}\n")
            trainer.train(resume_from_checkpoint=last_checkpoint)
    else:
        if isinstance(resume_from_checkpoint, str) and not os.path.isdir(resume_from_checkpoint):
            print(
                f"\n[WARN] resume_from_checkpoint path does not exist: {resume_from_checkpoint}; "
                f"starting from scratch.\n"
            )
            trainer.train()
        else:
            trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model()

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def test(cfg):
    
    import json
    import numpy as np
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    os.makedirs(cfg.algorithm.args.output_dir, exist_ok=True)
    sys.stdout = sys.stderr = open(os.path.join(cfg.algorithm.args.output_dir, "main.log"), "a")

    set_seed(cfg.algorithm.args.seed)
    
    print("\n\n\n\nTesting:")

    test_tp_size = cfg.algorithm.args.get("test_tensor_parallel_size", None)
    if test_tp_size is None:
        test_tp_size = torch.cuda.device_count()
    test_tp_size = int(test_tp_size)

    model = LLM(
        model=cfg.model.args.model_name_or_path,
        trust_remote_code=cfg.model.args.trust_remote_code,
        tensor_parallel_size=test_tp_size,
        dtype=cfg.model.args.torch_dtype,
        seed=cfg.algorithm.args.seed,
        max_model_len=cfg.task.args.max_prompt_length+cfg.task.args.max_completion_length,
        task='generate',
        enable_lora=True,
        max_lora_rank=64
    )
    tokenizer = model.get_tokenizer()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    sampling_params = SamplingParams(
        n=1,
        temperature=0,
        max_tokens=cfg.task.args.max_completion_length,
        min_tokens=1,
        seed=cfg.algorithm.args.seed,
        stop=["</answer>"],
        include_stop_str_in_output=True
    )

    dataset = get_dataset(
        cfg.task.args,
        tokenizer,
        cfg.algorithm.args.seed
    )['test']

    outputs = model.generate(
        dataset['prompt'], 
        sampling_params,
        lora_request=LoRARequest("lora_adapter", 1, cfg.algorithm.args.output_dir) if cfg.model.args.use_peft else None
    )
    outputs = [
        completion_output.text
        for request_output in outputs
        for completion_output in request_output.outputs
    ]
    dataset = dataset.add_column('output', outputs)

    reward_fn = get_reward_fn(
        cfg.task.args
    )
    rewards = np.array(
        reward_fn(
            completions=dataset['output'],
            answer=dataset['answer'],
            question=dataset['question'],
            solution=dataset['solution']
        )
    )
    dataset = dataset.add_column('reward', rewards.tolist())
    dataset.to_json(os.path.join(cfg.algorithm.args.output_dir, 'test_outputs.jsonl'))

    results = dict()
    results['overall'] = {
        'accuracy': (rewards > cfg.task.args.format_reward).mean().item(),
        'support': len(dataset)
    }
    for level in sorted(list(set(dataset["level"]))):
        level_outputs = dataset.filter(lambda example: example['level']==level)
        level_rewards = np.array(level_outputs['reward'])
        results[f"level_{level}"] = {
            'accuracy': (level_rewards > cfg.task.args.format_reward).mean().item(),
            'support': len(level_rewards)
        }

    print("\n\nResults:")
    pprint(results, indent=4, width=2)
    with open(os.path.join(cfg.algorithm.args.output_dir, 'test_results.json'), "w") as f:
        json.dump(results, f, indent=4)

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
