# Adapted from https://github.com/divelab/E2H-Reasoning
# Original paper: "Curriculum Reinforcement Learning from Easy to Hard Tasks
# Improves LLM Reasoning" (Parashar et al., arXiv:2506.06632)
# License: MIT — see THIRD_PARTY_NOTICE in this directory.
#
# This file implements the Depth-Increasing Curriculum (Algorithm B in
# "Query and Sampling Complexity of Curriculum RL for Transformers",
# arXiv:2511.07372).

import torch
import numpy as np
import torch.nn.functional as F
from typing import Union
from trl import GRPOTrainer
from functools import partial

from .datasets import build_uft_answer_prefix_prompt, render_chat_prompt
from .rewards import BlocksworldCorrectnessReward


class TaskSampler(torch.utils.data.Sampler):
    def __init__(
        self, 
        data_source, 
        mini_repeat_count, 
        batch_size, 
        repeat_count, 
        seed,
        total_iterations, 
        scheduler_params, 
    ):
        self.dataset = data_source
        assert 'level' in self.dataset.column_names
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.repeat_count = repeat_count
        self.rng = np.random.default_rng(int(seed))
        self.total_iterations = total_iterations
        task_col = np.asarray(self.dataset['level'])
        self.task_levels = sorted({int(level) for level in task_col.tolist()})
        self.num_tasks = len(self.task_levels)
        self.indices_by_task = {
            local_task_id: self.rng.permutation(np.where(task_col == original_level)[0])
            for local_task_id, original_level in enumerate(self.task_levels)
        }
        self.schedule_func = {
            'balanced': self._balanced_schedule,
            'natural': partial(self._natural_schedule, empirical_probs=self._compute_empirical_probs()),
            'cosine': self._cosine_schedule,
            'gaussian': partial(self._gaussian_schedule, **scheduler_params['scheduler_args']),
            'classic': self._step_schedule,
        }[scheduler_params['curriculum_schedule']]
        self.max_dataset_len = len(self.dataset)

    def _compute_empirical_probs(self):
        counts = np.array([len(self.indices_by_task[t]) for t in range(self.num_tasks)], dtype=np.float64)
        total = counts.sum()
        if total <= 0:
            return [1.0 / self.num_tasks for _ in range(self.num_tasks)]
        return (counts / total).tolist()

    # Classical Curriculum Learning
    @staticmethod    
    def _step_schedule(t, T, num_tasks):
        active_task = min(int(t * num_tasks / T), num_tasks - 1)
        return dict(enumerate(np.eye(num_tasks)[active_task].tolist()))

    @staticmethod
    def _balanced_schedule(t, T, num_tasks):
        return {i: 1. / num_tasks for i in range(num_tasks)}

    @staticmethod
    def _natural_schedule(t, T, num_tasks, empirical_probs):
        if empirical_probs is None or len(empirical_probs) != num_tasks:
            return {i: 1. / num_tasks for i in range(num_tasks)}
        return {i: float(empirical_probs[i]) for i in range(num_tasks)}

    @staticmethod
    def _cosine_schedule(t, T, num_tasks):
        total = num_tasks * (num_tasks + 1) / 2.0
        early = {i: (num_tasks - i) / total for i in range(num_tasks)}
        late = {i: (i + 1) / total for i in range(num_tasks)}
        alpha = 0.5 * (1 + np.cos(np.pi * t / T))
        probs = {i: alpha * early[i] + (1 - alpha) * late[i] for i in range(num_tasks)}
        # Enforce symmetric floor equal to the minimum probability in early/late.
        p_min = 2 / (num_tasks * (num_tasks + 1))
        for i in range(num_tasks):
            probs[i] = max(probs[i], p_min)
        norm = sum(probs.values())
        return {i: probs[i] / norm for i in probs}

    @staticmethod
    def _gaussian_schedule(t, T, num_tasks, mu_exp, sigma, min_prob: Union[bool, float]=False, **kwargs):
        '''
        Gaussian schedule for task sampling.
        mu_exp: exponent for the mean, typically 1.0. Move faster at the beginning: < 1.0. Move slower at the beginning: > 1.0
        sigma: standard deviation of the Gaussian distribution
        min_prob: minimum probability for each task
        '''
        # Move mean from 0 to (num_tasks-1) as time progresses, Use sqrt(t / T) to boost the the speed at the beginning
        mu = (t / T) ** mu_exp * (num_tasks - 1)
        p_min = (2 / (num_tasks * (num_tasks + 1))) if (min_prob is True) else (min_prob if isinstance(min_prob, float) else None)
        if p_min is None: raise ValueError("min_prob should be either a boolean or a float")
        if num_tasks * p_min > 1: raise ValueError("num_tasks * p_min must not exceed 1")
        
        # Compute normalized Gaussian probabilities.
        base = [np.exp(-((i - mu) ** 2) / (2 * sigma ** 2)) for i in range(num_tasks)]
        total = sum(base)
        q = [b / total for b in base]
        
        # Mix with uniform floor to guarantee each probability is at least p_min.
        return {i: p_min + (1 - num_tasks * p_min) * q_i for i, q_i in enumerate(q)}

    def __len__(self):
        return self.total_iterations * self.batch_size * self.mini_repeat_count * self.repeat_count

    def __iter__(self):
        task_ptrs = {t: 0 for t in range(self.num_tasks)}
        indices_by_task = {t: idx.copy() for t, idx in self.indices_by_task.items()}
        # Don't reset variance regularized state here - it's done once in trainer init
        
        for i in range(self.total_iterations):
            probs_dict = self.schedule_func(i, self.total_iterations, self.num_tasks)
            probs = np.array([probs_dict[j] for j in range(self.num_tasks)])
            # Sample a task for each slot in the batch using the probabilities.
            chosen_tasks = self.rng.choice(np.arange(self.num_tasks), size=self.batch_size, p=probs, replace=True)
            # if rank == 0:
            batch_indices = []

            for t in chosen_tasks:
                bucket = self.indices_by_task[int(t)]
                if len(bucket) == 0:
                    raise RuntimeError(
                        f"TaskSampler got an empty bucket for local task id {int(t)} "
                        f"(available original levels: {self.task_levels})."
                    )
                p = task_ptrs[int(t)] % len(bucket)  # wrap
                batch_indices.append(int(bucket[p]))
                task_ptrs[int(t)] += 1
            
            
            self.last_batch_indices = batch_indices
            self.last_chosen_tasks = chosen_tasks
            
            for _ in range(self.repeat_count):
                for index in batch_indices:
                    for _ in range(self.mini_repeat_count):
                        yield index
            # yield from batch_indices


class CurriculumGRPOTrainer(GRPOTrainer):
    def __init__(
        self, 
        scheduler_params, 
        uft_params=None,
        *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.scheduler_params = scheduler_params
        self.uft_params = uft_params or {}
        self.uft_enabled = bool(self.uft_params.get("enabled", False))
        self.uft_curriculum_schedule = str(self.uft_params.get("curriculum_schedule", "cosine")).lower()
        if self.uft_curriculum_schedule not in {"cosine", "stage", "uniform"}:
            self.uft_curriculum_schedule = "cosine"
        default_total_steps = max(int(getattr(self.args, "max_steps", 0) or 0), 1)
        raw_total_steps_hint = self.uft_params.get("total_training_steps_hint", default_total_steps)
        if raw_total_steps_hint in (None, ""):
            raw_total_steps_hint = default_total_steps
        try:
            self.uft_total_training_steps_hint = int(raw_total_steps_hint)
        except (TypeError, ValueError):
            self.uft_total_training_steps_hint = default_total_steps
        if self.uft_total_training_steps_hint <= 0:
            self.uft_total_training_steps_hint = default_total_steps
        self.uft_lower_prob = float(self.uft_params.get("lower_prob", 0.05))
        self.uft_upper_prob = float(self.uft_params.get("upper_prob", 0.95))
        self.uft_lower_prob = float(np.clip(self.uft_lower_prob, 0.0, 1.0))
        self.uft_upper_prob = float(np.clip(self.uft_upper_prob, 0.0, 1.0))
        if self.uft_lower_prob > self.uft_upper_prob:
            self.uft_lower_prob, self.uft_upper_prob = self.uft_upper_prob, self.uft_lower_prob
        self.uft_num_slices = int(self.uft_params.get("num_slices", 5))
        if self.uft_num_slices <= 0:
            self.uft_num_slices = 5
        self.uft_sft_loss_coef = float(self.uft_params.get("sft_loss_coef", 0.001))
        self.uft_entropy_coeff = float(self.uft_params.get("entropy_coeff", 0.0))
        self.uft_rng = np.random.default_rng(int(self.args.seed))
        self.uft_task_name = str(self.uft_params.get("task_name", "")).strip().lower()
        self.uft_task_args = self.uft_params.get("task_args", {}) or {}
        self.uft_blocksworld_residual_state = bool(
            self.uft_task_name == "blocksworld" and self.uft_task_args.get("uft_residual_state_prompt", False)
        )
        self.uft_system_content = self.uft_task_args.get("system_content", "")
        self.uft_user_content = self.uft_task_args.get("user_content", "")
        self.uft_assistant_content = self.uft_task_args.get("assistant_content", "")
        self.uft_bridge_text = str(self.uft_task_args.get("uft_bridge_text", "I will now provide the action sequence."))
        self.uft_residual_bridge_text = str(
            self.uft_task_args.get(
                "uft_residual_bridge_text",
                "The following expert actions have already been executed. Continue with the remaining action sequence.",
            )
        )

    def _get_train_sampler(self, dataset=None):
        if dataset is None:
            dataset = self.train_dataset
        return TaskSampler(
            data_source=dataset,
            mini_repeat_count=self.num_generations,
            batch_size=self.args.generation_batch_size * self.args.gradient_accumulation_steps // self.num_generations,
            repeat_count=self.num_iterations,
            seed=self.args.seed,
            total_iterations=self.args.max_steps,
            scheduler_params=self.scheduler_params
        )

    def _get_uft_progress(self):
        total_steps = max(int(self.uft_total_training_steps_hint), 1)
        step = min(max(int(self.state.global_step), 0), total_steps)
        return float(step) / float(total_steps)

    def _get_uft_target_keep_prob(self):
        if self.uft_curriculum_schedule == "uniform":
            return 0.5
        if self.uft_curriculum_schedule == "stage":
            num = max(int(self.uft_num_slices), 1)
            t_hint = max(int(self.uft_total_training_steps_hint), 1)
            current_step = min(max(int(self.state.global_step), 0), t_hint)
            denom = max(t_hint // (num + 1), 1)
            slice_bucket = num - current_step // denom
            slice_bucket = int(np.clip(slice_bucket, 0, num))
            return float(slice_bucket / num)

        current_step = min(max(int(self.state.global_step), 0), max(int(self.uft_total_training_steps_hint), 1))
        t_hint = max(int(self.uft_total_training_steps_hint), 1)
        prob = self.uft_lower_prob + 0.5 * (self.uft_upper_prob - self.uft_lower_prob) * (
            1.0 + np.cos(np.pi * current_step / t_hint)
        )
        return float(np.clip(prob, 0.0, 1.0))

    def _sample_uft_hint_length(self, teacher_length):
        if teacher_length <= 0:
            return 0

        num = min(int(self.uft_num_slices), int(teacher_length))
        if num <= 0:
            return 0

        separation = [round(i / num * teacher_length) for i in range(num + 1)]
        separation[-1] = teacher_length

        if self.uft_curriculum_schedule == "uniform":
            return int(self.uft_rng.choice(separation))

        current_step = int(self.state.global_step)
        t_hint = max(int(self.uft_total_training_steps_hint), 1)
        if current_step > t_hint:
            return 0

        if self.uft_curriculum_schedule == "stage":
            denom = max(t_hint // (num + 1), 1)
            slice_bucket = num - current_step // denom
            slice_bucket = int(np.clip(slice_bucket, 0, num))
            return int(separation[slice_bucket])

        prob = self.uft_lower_prob + 0.5 * (self.uft_upper_prob - self.uft_lower_prob) * (
            1.0 + np.cos(np.pi * current_step / t_hint)
        )
        prob = float(np.clip(prob, 0.0, 1.0))
        sampled = self.uft_rng.choice([0, 1], p=[1.0 - prob, prob], size=len(separation) - 1)
        slice_bucket = int(sampled.sum())
        return int(separation[slice_bucket])

    def _prepare_uft_prompts(self, inputs):
        prefixed_inputs = []
        hint_token_lengths = []
        hint_slice_props = []

        for sample in inputs:
            sample_dict = dict(sample)
            answer_prefix_prompt = sample_dict.get("prompt_uft_answer_prefix")
            answer_prefix_completion = sample_dict.get("completion_prefix_uft_answer_prefix", "")
            teacher_units = sample_dict.get("teacher_cot_units") or []
            if teacher_units:
                teacher_units = [str(unit).strip() for unit in teacher_units if str(unit).strip()]
            else:
                teacher_units = []

            if teacher_units:
                hint_len = self._sample_uft_hint_length(len(teacher_units))
                if self.uft_blocksworld_residual_state and len(teacher_units) > 1:
                    hint_len = min(hint_len, len(teacher_units) - 1)
                hint_len = min(hint_len, len(teacher_units))
                prefix_text = ""
                if hint_len > 0:
                    prefix_text = "\n".join(teacher_units[:hint_len]).strip()
                if prefix_text:
                    prefix_text = f"{prefix_text}\n"
                if self.uft_blocksworld_residual_state:
                    residual_question = sample_dict.get("question", "")
                    if hint_len > 0:
                        try:
                            residual_question = BlocksworldCorrectnessReward.simulate_plan(
                                str(sample_dict.get("question", "")),
                                teacher_units[:hint_len],
                            )
                        except Exception:
                            residual_question = sample_dict.get("question", "")
                    prompt_example = dict(sample_dict)
                    prompt_example["question"] = residual_question
                    residual_prompt = render_chat_prompt(
                        example=prompt_example,
                        tokenizer=self.processing_class,
                        system_content=self.uft_system_content,
                        user_content=self.uft_user_content,
                        assistant_content=self.uft_assistant_content,
                    )
                    bridge_text = self.uft_residual_bridge_text if hint_len > 0 else self.uft_bridge_text
                    answer_prefix_payload = build_uft_answer_prefix_prompt(residual_prompt, bridge_text)
                    answer_prefix_prompt = answer_prefix_payload["prompt_uft_answer_prefix"]
                    answer_prefix_completion = answer_prefix_payload["completion_prefix_uft_answer_prefix"]
                if answer_prefix_prompt:
                    sample_dict["prompt"] = f"{answer_prefix_prompt}{prefix_text}"
                    sample_dict["completion_prefix"] = f"{answer_prefix_completion}{prefix_text}"
                elif prefix_text:
                    sample_dict["prompt"] = f"{sample_dict['prompt']}{prefix_text}"
                prefix_ids = self.processing_class(prefix_text, add_special_tokens=False)["input_ids"] if prefix_text else []
                hint_token_lengths.append(int(len(prefix_ids)))
                hint_slice_props.append(float(hint_len / len(teacher_units)) if len(teacher_units) > 0 else 0.0)
            else:
                teacher_cot = sample_dict.get("teacher_cot", "")
                if teacher_cot is None:
                    teacher_cot = ""
                teacher_cot = str(teacher_cot)

                if teacher_cot.strip():
                    teacher_ids = self.processing_class(teacher_cot, add_special_tokens=False)["input_ids"]
                else:
                    teacher_ids = []

                hint_len = self._sample_uft_hint_length(len(teacher_ids))
                if hint_len > len(teacher_ids):
                    hint_len = len(teacher_ids)

                if hint_len > 0:
                    prefix_text = self.processing_class.decode(
                        teacher_ids[:hint_len],
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                    sample_dict["prompt"] = f"{sample_dict['prompt']}{prefix_text}"

                hint_token_lengths.append(int(hint_len))
                hint_slice_props.append(float(hint_len / len(teacher_ids)) if len(teacher_ids) > 0 else 0.0)
            prefixed_inputs.append(sample_dict)

        return prefixed_inputs, hint_token_lengths, hint_slice_props

    @staticmethod
    def _build_uft_hint_mask(prompt_mask, hint_token_lengths):
        hint_mask = torch.zeros_like(prompt_mask, dtype=torch.long)
        seq_len = prompt_mask.shape[1]
        prompt_lengths = prompt_mask.sum(dim=1).tolist()

        for row, (prompt_len, hint_len) in enumerate(zip(prompt_lengths, hint_token_lengths)):
            prompt_len = int(prompt_len)
            hint_len = int(min(hint_len, max(prompt_len - 1, 0)))
            if hint_len <= 0:
                continue

            left_pad = seq_len - prompt_len
            start = left_pad + prompt_len - hint_len - 1
            end = left_pad + prompt_len - 1
            if start < end:
                hint_mask[row, start:end] = 1

        return hint_mask

    def _generate_and_score_completions(self, inputs):
        if not (self.uft_enabled and self.model.training):
            return super()._generate_and_score_completions(inputs)

        prefixed_inputs, hint_token_lengths, hint_slice_props = self._prepare_uft_prompts(inputs)
        scored = super()._generate_and_score_completions(prefixed_inputs)

        hint_mask = self._build_uft_hint_mask(scored["prompt_mask"], hint_token_lengths).to(
            device=scored["prompt_ids"].device
        )
        scored["uft_hint_mask"] = hint_mask

        mode = "train" if self.model.training else "eval"
        mean_hint_tokens = float(np.mean(hint_token_lengths)) if hint_token_lengths else 0.0
        mean_hint_slice_prop = float(np.mean(hint_slice_props)) if hint_slice_props else 0.0
        self._metrics[mode]["uft/step_progress"].append(self._get_uft_progress())
        self._metrics[mode]["uft/target_keep_prob"].append(self._get_uft_target_keep_prob())
        self._metrics[mode]["uft/prefix_ratio"].append(mean_hint_slice_prop)
        self._metrics[mode]["uft/hint_slice_prop"].append(mean_hint_slice_prop)
        self._metrics[mode]["uft/teacher_remaining_tokens"].append(mean_hint_tokens)

        return scored

    def _compute_uft_sft_loss(self, model, inputs):
        hint_mask = inputs.get("uft_hint_mask")
        if hint_mask is None:
            return torch.zeros((), dtype=torch.float32, device=inputs["prompt_ids"].device)
        if hint_mask.numel() == 0 or hint_mask.sum().item() == 0:
            return torch.zeros((), dtype=torch.float32, device=inputs["prompt_ids"].device)

        prompt_ids = inputs["prompt_ids"]
        prompt_mask = inputs["prompt_mask"]
        logits = model(input_ids=prompt_ids, attention_mask=prompt_mask).logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = prompt_ids[:, 1:].contiguous()
        shift_hint_mask = hint_mask[:, :-1].contiguous().reshape(-1).bool()

        if shift_hint_mask.sum().item() == 0:
            return torch.zeros((), dtype=torch.float32, device=inputs["prompt_ids"].device)

        per_token_loss = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="none",
        )
        return per_token_loss[shift_hint_mask].mean()

    def _compute_loss(self, model, inputs):
        rl_loss = super()._compute_loss(model, inputs)
        if not (self.uft_enabled and self.model.training):
            return rl_loss

        sft_coef = self.uft_sft_loss_coef
        sft_loss = self._compute_uft_sft_loss(model, inputs)
        total_loss = rl_loss + sft_coef * sft_loss

        entropy_proxy = torch.zeros((), dtype=torch.float32, device=total_loss.device)
        if self.uft_entropy_coeff > 0.0:
            prompt_ids = inputs["prompt_ids"]
            prompt_mask = inputs["prompt_mask"]
            completion_ids = inputs["completion_ids"]
            completion_mask = inputs["completion_mask"]
            input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
            attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
            logits_to_keep = completion_ids.size(1)
            per_token_logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)
            entropy_proxy = -((per_token_logps * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)).mean()
            total_loss = total_loss - self.uft_entropy_coeff * entropy_proxy

        mode = "train" if self.model.training else "eval"
        gathered_rl = self.accelerator.gather(rl_loss.detach().unsqueeze(0)).nanmean().item()
        gathered_sft = self.accelerator.gather(sft_loss.detach().unsqueeze(0)).nanmean().item()
        gathered_entropy_proxy = self.accelerator.gather(entropy_proxy.detach().unsqueeze(0)).nanmean().item()
        gathered_total = self.accelerator.gather(total_loss.detach().unsqueeze(0)).nanmean().item()
        self._metrics[mode]["uft/sft_loss_coef"].append(float(sft_coef))
        self._metrics[mode]["uft/entropy_coeff"].append(float(self.uft_entropy_coeff))
        self._metrics[mode]["uft/rl_loss"].append(float(gathered_rl))
        self._metrics[mode]["uft/sft_loss"].append(float(gathered_sft))
        self._metrics[mode]["uft/entropy_proxy"].append(float(gathered_entropy_proxy))
        self._metrics[mode]["uft/total_loss"].append(float(gathered_total))

        return total_loss
