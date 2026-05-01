# Adapted from https://github.com/liumy2010/UFT
# Original paper: "UFT: Unifying Supervised and Reinforcement Fine-Tuning"
# (Liu, Farina, Ozdaglar, arXiv:2505.16984)
# License: Apache 2.0 — see THIRD_PARTY_NOTICE in this directory.
#
# This file implements the Hint-Decreasing Curriculum (Algorithm C in
# "Query and Sampling Complexity of Curriculum RL for Transformers",
# arXiv:2511.07372).

import argparse
import os
import shlex
import subprocess
import time

SUPPORTED_ALGOS = {"sft", "rft", "stage", "r3", "uft", "dft"}


def _sanitize_filename(s: str) -> str:
    return "".join(c if c.isalnum() or c in "._-+=" else "_" for c in s.replace("/", "_"))


def _parse_algo_seq(algo_seq: str) -> list[str]:
    if not algo_seq.strip():
        return []
    algos = [a.strip().lower() for a in algo_seq.split(",") if a.strip()]
    unknown = [a for a in algos if a not in SUPPORTED_ALGOS]
    if unknown:
        raise SystemExit(f"Unknown algo(s) in --algo-seq: {unknown}. Supported: {sorted(SUPPORTED_ALGOS)}")
    return algos


def _detect_vllm_attention_backend() -> str:
    # vLLM attention backend:
    # - V100 (SM70) cannot use FlashAttention-2 => XFORMERS
    # - A100 (SM80) can use FlashAttention-2 => FLASH_ATTN (falls back if unavailable)
    # Note: This function runs in the main process before CUDA_VISIBLE_DEVICES is properly set,
    # so we avoid actually initializing CUDA here. We'll return XFORMERS as a safe default
    # and let vLLM handle the backend detection at runtime.
    try:
        # Try to detect if flash_attn is installed without initializing CUDA
        try:
            import flash_attn  # noqa: F401
            import vllm.vllm_flash_attn  # noqa: F401
            # Both are available, but we can't safely check GPU capability here
            # Return FLASH_ATTN and let it fall back if needed at runtime
            return "FLASH_ATTN"
        except Exception:
            # Flash attention not fully installed, use XFORMERS
            return "XFORMERS"
    except Exception:
        return "XFORMERS"


def _calculate_batch_params(n_gpu: int, fast: bool = False) -> dict[str, int]:
    """
    Calculate optimal batch parameters for any number of GPUs.
    
    Target: Match 8-GPU baseline quality (ppo_minibatch=256, ppo_microbatch=32)
    Strategy: Maintain global batch sizes proportional to GPU count, with per-GPU tuning
             to optimize memory usage on A100 (81920 MiB).
    
    Returns dict with keys: minibatch_per_gpu, microbatch_per_gpu, etc.
    """
    if not fast:
        # Default conservative settings (smaller batches for memory safety)
        return {
            'ppo_minibatch_per_gpu': 32,
            'ppo_microbatch_per_gpu': 2,
            'rollout_logprob_microbatch_per_gpu': 2,
            'ref_logprob_microbatch_per_gpu': 2,
            'critic_microbatch_per_gpu': 2,
        }
    
    # For fast=True, optimize based on GPU count
    # Reference baseline (8 GPUs): minibatch=32, microbatch=4 per GPU
    # Global targets: minibatch=256, microbatch=32
    
    if n_gpu >= 8:
        # 8+ GPUs: use full fast config
        return {
            'ppo_minibatch_per_gpu': 32,
            'ppo_microbatch_per_gpu': 4,
            'rollout_logprob_microbatch_per_gpu': 4,
            'ref_logprob_microbatch_per_gpu': 4,
            'critic_microbatch_per_gpu': 4,
        }
    elif n_gpu == 6:
        # 6 GPUs: scale minibatch up to 40, microbatch to 5
        # Global: 240 minibatch (93.75% of 256), 30 microbatch (93.75% of 32)
        return {
            'ppo_minibatch_per_gpu': 40,
            'ppo_microbatch_per_gpu': 5,
            'rollout_logprob_microbatch_per_gpu': 5,
            'ref_logprob_microbatch_per_gpu': 5,
            'critic_microbatch_per_gpu': 5,
        }
    elif n_gpu == 4:
        # 4 GPUs: memory-friendly defaults.
        # Keep minibatch moderate but reduce microbatch to lower peak activation memory
        # (especially important with response_length=1024 and vLLM KV cache).
        return {
            'ppo_minibatch_per_gpu': 32,
            'ppo_microbatch_per_gpu': 2,
            'rollout_logprob_microbatch_per_gpu': 2,
            'ref_logprob_microbatch_per_gpu': 2,
            'critic_microbatch_per_gpu': 2,
        }
    elif n_gpu == 2:
        # 2 GPUs: scale minibatch to 128, microbatch to 16
        # Global: 256 minibatch (100% of baseline), 32 microbatch (100% of baseline)
        # Same quality as baseline, but slower execution and higher per-GPU memory
        return {
            'ppo_minibatch_per_gpu': 128,
            'ppo_microbatch_per_gpu': 16,
            'rollout_logprob_microbatch_per_gpu': 16,
            'ref_logprob_microbatch_per_gpu': 16,
            'critic_microbatch_per_gpu': 16,
        }
    else:
        # Single GPU or other counts: scale proportionally
        # Keep global batch = 256 / GPU_count for stability
        per_gpu_mini = 256 // max(1, n_gpu)
        per_gpu_micro = 32 // max(1, n_gpu)
        return {
            'ppo_minibatch_per_gpu': per_gpu_mini,
            'ppo_microbatch_per_gpu': per_gpu_micro,
            'rollout_logprob_microbatch_per_gpu': per_gpu_micro,
            'ref_logprob_microbatch_per_gpu': per_gpu_micro,
            'critic_microbatch_per_gpu': per_gpu_micro,
        }

def _query_free_mem_mib(gpu_indices: list[int]) -> list[int]:
    """
    Returns free memory (MiB) for each GPU index using nvidia-smi.
    Raises on failure.
    """
    cmd = [
        "nvidia-smi",
        "--query-gpu=memory.free",
        "--format=csv,noheader,nounits",
        "-i",
        ",".join(str(i) for i in gpu_indices),
    ]
    out = subprocess.check_output(cmd, text=True).strip().splitlines()
    # nvidia-smi may return extra spaces; parse robustly.
    free = []
    for line in out:
        line = line.strip()
        if not line:
            continue
        free.append(int(float(line)))
    if len(free) != len(gpu_indices):
        raise RuntimeError(f"Unexpected nvidia-smi output lines={len(free)} for gpus={gpu_indices}")
    return free


def _wait_for_gpu_free_mem(
    *,
    visible_devices: str,
    min_free_mib: int,
    poll_seconds: float,
    timeout_seconds: float,
) -> None:
    """
    Wait until all selected GPUs have at least `min_free_mib` free memory.
    This is a *polite* wait (does not allocate memory or block others).
    """
    if not visible_devices:
        return
    gpu_indices = [int(x.strip()) for x in visible_devices.split(",") if x.strip()]
    if not gpu_indices:
        return

    start = time.time()
    while True:
        try:
            free = _query_free_mem_mib(gpu_indices)
        except Exception as e:
            print(f"[run.py] WARNING: Failed to query GPU free memory via nvidia-smi: {e}")
            return

        ok = all(m >= min_free_mib for m in free)
        status = ", ".join(f"gpu{i}={m}MiB" for i, m in zip(gpu_indices, free))
        print(f"[run.py] GPU free mem: {status} (need >= {min_free_mib}MiB)")
        if ok:
            print("[run.py] GPUs look free enough; starting job.")
            return

        if timeout_seconds > 0 and (time.time() - start) > timeout_seconds:
            raise TimeoutError(
                f"Timed out waiting for GPUs {gpu_indices} to have >= {min_free_mib}MiB free."
            )
        time.sleep(max(float(poll_seconds), 0.5))


def _build_env_for_algo(args: argparse.Namespace, algo: str, idx: int) -> dict[str, str]:
    env: dict[str, str] = {}

    env["ADV_ESTIMATOR"] = "grpo"
    env["USE_KL_LOSS"] = "True"
    env["ROLLOUT_N"] = f"{args.n_rollouts}"
    env["SEED"] = "0"
    env["PYTORCH_CUDA_ALLOC_CONF"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["ALGO"] = algo

    # Ensure proper CUDA device ordering (use PCI_BUS_ID to match visible devices by hardware ID, not logical index)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    env["N_GPUS"] = f"{args.n_gpu}"
    if args.visible_devices:
        env["CUDA_VISIBLE_DEVICES"] = args.visible_devices

    env["BASE_MODEL"] = args.model
    env["REF_MODEL"] = args.ref_model if args.ref_model else args.model
    env["ROLLOUT_TP_SIZE"] = str(args.tp_size)
    env["VLLM_ATTENTION_BACKEND"] = _detect_vllm_attention_backend()

    env["LOWER_PROB"] = "0.05" if algo == "uft" else "0.0"
    env["UPPER_PROB"] = "0.95" if algo == "uft" else "0.0"

    env["DFT_REWARD_COEF"] = str(args.dft_reward_coef) if algo == "dft" else "0.0"

    algo_display_name = {
        "rft": "RFT",
        "uft": "Hint-Decreasing Curriculum",
        "dft": "Depth-Increasing Curriculum",
    }.get(algo, algo.upper())
    env["ALGO_DISPLAY_NAME"] = algo_display_name

    env["DATA_DIR"] = f"./data/{args.data}"
    env["TOTAL_TRAINING_STEPS"] = f"{args.T}"
    env["TOTAL_TRAINING_STEPS_HINT"] = f"{args.T_hint}"
    env["RESUME_STEP"] = "0"
    env["SAVE_FREQ"] = str(args.save_freq)
    env["TEST_FREQ"] = str(args.test_freq)

    # Get GPU-adaptive batch parameters
    if args.data == "countdown":
        max_prompt_length = 256
        max_response_length = 1024
        batch_params = _calculate_batch_params(n_gpu=args.n_gpu, fast=args.fast)
        ppo_minibatch_per_gpu = batch_params['ppo_minibatch_per_gpu']
        ppo_microbatch_per_gpu = batch_params['ppo_microbatch_per_gpu']
        rollout_logprob_microbatch_per_gpu = batch_params['rollout_logprob_microbatch_per_gpu']
        ref_logprob_microbatch_per_gpu = batch_params['ref_logprob_microbatch_per_gpu']
        critic_microbatch_per_gpu = batch_params['critic_microbatch_per_gpu']
    elif args.data in ["math", "others"]:
        max_prompt_length = 1024
        max_response_length = 1024
        # Use default conservative settings for other datasets
        batch_params = _calculate_batch_params(n_gpu=args.n_gpu, fast=args.fast)
        ppo_minibatch_per_gpu = batch_params['ppo_minibatch_per_gpu']
        ppo_microbatch_per_gpu = batch_params['ppo_microbatch_per_gpu']
        rollout_logprob_microbatch_per_gpu = batch_params['rollout_logprob_microbatch_per_gpu']
        ref_logprob_microbatch_per_gpu = batch_params['ref_logprob_microbatch_per_gpu']
        critic_microbatch_per_gpu = batch_params['critic_microbatch_per_gpu']
    elif args.data == "kk_logic":
        max_prompt_length = 1024
        max_response_length = 1024
        batch_params = _calculate_batch_params(n_gpu=args.n_gpu, fast=args.fast)
        ppo_minibatch_per_gpu = batch_params['ppo_minibatch_per_gpu']
        ppo_microbatch_per_gpu = batch_params['ppo_microbatch_per_gpu']
        rollout_logprob_microbatch_per_gpu = batch_params['rollout_logprob_microbatch_per_gpu']
        ref_logprob_microbatch_per_gpu = batch_params['ref_logprob_microbatch_per_gpu']
        critic_microbatch_per_gpu = batch_params['critic_microbatch_per_gpu']
    else:
        raise NotImplementedError

    if args.max_prompt_length is not None:
        max_prompt_length = args.max_prompt_length
    if args.max_response_length is not None:
        max_response_length = args.max_response_length

    env["MAX_PROMPT_LENGTH"] = str(max_prompt_length)
    env["MAX_RESPONSE_LENGTH"] = str(max_response_length)

    # Pick a default NIC for GLOO/NCCL if hostname resolution is broken.
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        try:
            out = subprocess.check_output(
                "ip route show default | awk '{for(i=1;i<=NF;i++) if ($i==\"dev\") {print $(i+1); exit}}'",
                shell=True,
                text=True,
            ).strip()
            if out:
                env["GLOO_SOCKET_IFNAME"] = out
                env.setdefault("NCCL_SOCKET_IFNAME", out)
        except Exception:
            pass

    dp_world_size = max(int(args.n_gpu), 1)
    env["PPO_MINIBATCH"] = str(ppo_minibatch_per_gpu * dp_world_size)
    env["PPO_MICROBATCH"] = str(ppo_microbatch_per_gpu * dp_world_size)
    env["ROLLOUT_LOGPROB_MICROBATCH"] = str(rollout_logprob_microbatch_per_gpu * dp_world_size)
    env["REF_LOGPROB_MICROBATCH"] = str(ref_logprob_microbatch_per_gpu * dp_world_size)
    env["CRITIC_MICROBATCH"] = str(critic_microbatch_per_gpu * dp_world_size)
    env["TRAIN_BATCH_SIZE"] = str(max(int(args.train_batch_size), 1))

    if algo == "sft":
        env["SFT_MICROBATCH"] = str(16 * dp_world_size)
        env["MASTER_PORT"] = f"{12345 + idx}"

    if algo == "r3":
        env["UNIFORM_SAMPLING"] = "True"
        env["SFT_LOSS_COEF"] = "0.0"
    else:
        env["UNIFORM_SAMPLING"] = "False"
        env["SFT_LOSS_COEF"] = str(args.sft_loss_coef)

    env["STAGE"] = "True" if algo == "stage" else "False"
    env["GPU_MEMORY_UTILIZATION"] = str(args.gpu_mem_util)

    experiment_name = f"{args.data}-{args.model}-{algo}"
    env["EXPERIMENT_NAME"] = experiment_name
    env["WANDB_GROUP"] = _sanitize_filename(f"{args.data}-{args.model}")
    env["WANDB_TAGS"] = ",".join(
        [
            args.data,
            _sanitize_filename(args.model),
            algo,
        ]
    )
    env["LOG_FILE"] = _sanitize_filename(f"verl_demo_{experiment_name}_idx{idx}.log")

    # Validate that TRAIN_BATCH_SIZE is divisible by N_GPUS to avoid chunking errors
    train_batch_size = int(env["TRAIN_BATCH_SIZE"])
    n_gpus = int(env["N_GPUS"])
    if train_batch_size % n_gpus != 0:
        raise ValueError(
            f"TRAIN_BATCH_SIZE ({train_batch_size}) must be divisible by N_GPUS ({n_gpus}). "
            f"Got remainder: {train_batch_size % n_gpus}"
        )

    return env


def _run_one(args: argparse.Namespace, algo: str, idx: int) -> int:
    # Set CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER early (before any torch imports) to ensure proper GPU detection
    if args.visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.visible_devices
        # Use PCI_BUS_ID ordering to match GPU hardware IDs, not logical indices
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    env = _build_env_for_algo(args=args, algo=algo, idx=idx)

    # Apply resume settings only to the first launched job (typically the first algo in --algo-seq).
    # This prevents accidentally starting subsequent algos (e.g. RFT) from a checkpoint path.
    if args.resume_from and idx == int(args.idx):
        env["BASE_MODEL"] = args.resume_from
        env["RESUME_STEP"] = str(args.resume_step or 0)

    os.makedirs("temp/", exist_ok=True)
    shell_dir = os.path.join("temp", f"{idx}.sh")
    with open(shell_dir, "w") as f:
        for k in sorted(env.keys()):
            print(f"export {k}={shlex.quote(str(env[k]))}", file=f)

    print(f"Environment variables set for algo={algo} idx={idx}:")
    print("=====================================")
    os.system(f"cat {shell_dir}")
    print("=====================================")

    # Clean up any lingering Ray instances before starting (only our own)
    os.system("ray stop --force 2>/dev/null || true")
    os.system("sleep 2")
    
    # Prepare environment for subprocess
    # Start with current environment to preserve PATH, HOME, etc.
    subprocess_env = os.environ.copy()
    
    # Override with our custom environment variables from the shell script
    with open(shell_dir, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('export '):
                # Parse "export KEY=VALUE" format properly using shlex
                try:
                    # Use shlex to properly handle quoted values
                    parts = shlex.split(line)
                    if len(parts) >= 2 and parts[0] == 'export':
                        # parts[1] is usually "KEY=VALUE"
                        if '=' in parts[1]:
                            key, value = parts[1].split('=', 1)
                            subprocess_env[key] = value
                            if key in ['CUDA_VISIBLE_DEVICES', 'N_GPUS', 'CUDA_DEVICE_ORDER']:
                                print(f"[run.py] Parsed env: {key}={value}")
                except Exception as e:
                    print(f"[run.py] Warning: Failed to parse line: {line}. Error: {e}")
                    continue
    
    print(f"\n[run.py] Final environment for subprocess:")
    print(f"  CUDA_VISIBLE_DEVICES={subprocess_env.get('CUDA_VISIBLE_DEVICES', 'NOT SET')}")
    print(f"  N_GPUS={subprocess_env.get('N_GPUS', 'NOT SET')}")
    print(f"  CUDA_DEVICE_ORDER={subprocess_env.get('CUDA_DEVICE_ORDER', 'NOT SET')}")
    print(f"  PATH={subprocess_env.get('PATH', 'NOT SET')[:80]}...")
    print(f"  LD_LIBRARY_PATH={subprocess_env.get('LD_LIBRARY_PATH', 'NOT SET')[:80]}...")
    
    # Verify the environment will be passed correctly
    if not subprocess_env.get('CUDA_VISIBLE_DEVICES'):
        print("\n[run.py] ERROR: CUDA_VISIBLE_DEVICES not in subprocess environment!")
        print("[run.py] This will cause GPU 0 to be used!")
        return 1

    # Optional: wait until selected GPUs have enough free memory before starting.
    # This avoids failing fast with OOM when other users/jobs are currently using the GPUs.
    if args.wait_gpu_free_mib and args.visible_devices:
        _wait_for_gpu_free_mem(
            visible_devices=args.visible_devices,
            min_free_mib=int(args.wait_gpu_free_mib),
            poll_seconds=float(args.wait_poll_seconds),
            timeout_seconds=float(args.wait_timeout_seconds),
        )
    
    # Verify N_GPUS matches CUDA_VISIBLE_DEVICES
    cuda_visible = subprocess_env.get('CUDA_VISIBLE_DEVICES', '')
    n_gpus = subprocess_env.get('N_GPUS', '')
    if cuda_visible and n_gpus:
        visible_count = len(cuda_visible.split(','))
        try:
            n_gpus_int = int(n_gpus)
            if visible_count != n_gpus_int:
                print(f"\n[run.py] WARNING: Mismatch between CUDA_VISIBLE_DEVICES count and N_GPUS")
                print(f"[run.py]   CUDA_VISIBLE_DEVICES={cuda_visible} (count={visible_count})")
                print(f"[run.py]   N_GPUS={n_gpus_int}")
        except ValueError:
            pass

    # Choose script to run
    if algo == "sft":
        script = "scripts/sft.sh"
    elif args.eval:
        script = "scripts/eval.sh"
    else:
        script = "scripts/train.sh"
    
    print(f"\n[run.py] Executing: /bin/bash {script}")
    print(f"[run.py] With environment containing {len(subprocess_env)} variables")
    
    # Use subprocess.run to ensure environment is properly passed
    # This directly passes the environment dict without shell indirection
    result = subprocess.run(["/bin/bash", script], env=subprocess_env, cwd=os.getcwd())
    return result.returncode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", default="uft", choices=sorted(SUPPORTED_ALGOS), type=str)
    parser.add_argument(
        "--algo-seq",
        default="",
        type=str,
        help='Comma-separated algo list to run sequentially, e.g. "dft,rft". Overrides --algo.',
    )
    parser.add_argument("--n_gpu", default=1, type=int)
    parser.add_argument("--visible-devices", default="", type=str, help='Devices to use, e.g. "0,1,2,3"')
    parser.add_argument("--T", default=500, type=int, help="Total training steps")
    parser.add_argument("--T_hint", default=300, type=int, help="Maximum training steps for hint curriculum")
    parser.add_argument("--data", default="countdown", choices=["countdown", "math", "kk_logic", "others"], type=str)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B", type=str)
    parser.add_argument("--ref_model", default="", type=str, help="Reference policy model path (defaults to --model)")
    parser.add_argument("--train_batch_size", default=256, type=int, help="Global train batch size (prompts per step)")
    parser.add_argument("--save_freq", default=100, type=int, help="Checkpoint save frequency (steps)")
    parser.add_argument("--test_freq", default=25, type=int, help="Validation frequency (steps)")
    parser.add_argument("--tp_size", default=1, type=int)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--sft_loss_coef", default=0.001, type=float)
    parser.add_argument("--idx", default=0, type=int)
    parser.add_argument("--n_rollouts", default=4, type=int)
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use faster (higher-utilization) default micro-batches/KV cache for 8xA100.",
    )
    parser.add_argument("--gpu_mem_util", default=None, type=float, help="vLLM KV cache memory fraction (0~1)")
    parser.add_argument(
        "--dft_reward_coef",
        default=0.5,
        type=float,
        help="DFT (DI-UFT): coefficient for curriculum prefix-step reward (dense feedback for early steps).",
    )
    parser.add_argument("--max_prompt_length", default=None, type=int, help="Override max prompt length")
    parser.add_argument("--max_response_length", default=None, type=int, help="Override max response length")
    parser.add_argument("--resume_from", default="", type=str, help="Resume: init actor from this local/HF path")
    parser.add_argument("--resume_step", default=0, type=int, help="Resume: start logging/training from this global step")
    parser.add_argument(
        "--wait_gpu_free_mib",
        default=0,
        type=int,
        help="If >0: wait until all selected GPUs have at least this much free memory (MiB) before starting.",
    )
    parser.add_argument(
        "--wait_poll_seconds",
        default=30,
        type=float,
        help="Polling interval for --wait_gpu_free_mib (seconds).",
    )
    parser.add_argument(
        "--wait_timeout_seconds",
        default=0,
        type=float,
        help="Timeout for --wait_gpu_free_mib (seconds). 0 means wait forever.",
    )

    args = parser.parse_args()

    if args.gpu_mem_util is None:
        # vLLM KV cache can easily dominate memory on smaller GPU counts.
        # Use a lower default for <=4 GPUs to reduce OOM risk.
        if args.fast:
            if int(args.n_gpu) >= 8:
                args.gpu_mem_util = 0.35
            elif int(args.n_gpu) >= 6:
                args.gpu_mem_util = 0.30
            else:
                args.gpu_mem_util = 0.25
        else:
            args.gpu_mem_util = 0.25

    algo_list = _parse_algo_seq(args.algo_seq) or [args.algo]
    base_idx = int(args.idx)

    exit_code = 0
    for offset, algo in enumerate(algo_list):
        exit_code = _run_one(args=args, algo=algo, idx=base_idx + offset)
        if exit_code != 0:
            break

    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
