import argparse
import datetime
import resource
import time

import torch

from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server


def mark(message: str):
    """Print timestamp and current process peak CPU memory."""
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Linux: ru_maxrss is reported in KiB
    cpu_peak_gib = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / 1024
        / 1024
    )

    print(f"\n[{now}] {message}")
    print(f"CPU peak RSS: {cpu_peak_gib:.2f} GiB", flush=True)


def print_gpu_memory(prefix: str):
    """Print current CUDA memory information."""
    free, total = torch.cuda.mem_get_info(0)

    used_gib = (total - free) / 1024**3
    free_gib = free / 1024**3
    total_gib = total / 1024**3

    print(
        f"{prefix}: "
        f"used={used_gib:.2f} GiB, "
        f"free={free_gib:.2f} GiB, "
        f"total={total_gib:.2f} GiB"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Profile LingBot-VLA 2.0 model loading."
    )

    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the post-training hf_ckpt directory.",
    )

    parser.add_argument(
        "--use_length",
        type=int,
        default=25,
        help="Action chunk execution length.",
    )

    parser.add_argument(
        "--resident_seconds",
        type=int,
        default=60,
        help="Seconds to keep the loaded model resident on GPU.",
    )

    parser.add_argument(
        "--use_compile",
        action="store_true",
        help="Enable torch.compile. Disabled by default for pure load profiling.",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("LingBot-VLA 2.0 Model Load Profiling")
    print("=" * 60)

    mark("Process started")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    print(f"Model path: {args.model_path}")
    print(f"Visible CUDA devices: {torch.cuda.device_count()}")
    print(f"Logical CUDA device: cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print(f"PyTorch CUDA: {torch.version.cuda}")
    print(f"use_compile: {args.use_compile}")

    print_gpu_memory("GPU before model load")

    mark("Before LingbotVLAv2Server initialization")

    start_time = time.perf_counter()

    server = LingbotVLAv2Server(
        path_to_pi_model=args.model_path,
        use_length=args.use_length,
        chunk_ret=True,
        use_bf16=True,
        use_fp32=False,
        use_compile=args.use_compile,
    )

    torch.cuda.synchronize()

    load_time = time.perf_counter() - start_time

    mark("LingbotVLAv2Server initialization completed")

    print_gpu_memory("GPU after model load")

    total_params = sum(
        parameter.numel()
        for parameter in server.vla.parameters()
    )

    trainable_params = sum(
        parameter.numel()
        for parameter in server.vla.parameters()
        if parameter.requires_grad
    )

    first_parameter = next(server.vla.parameters())

    print("\n" + "=" * 60)
    print("LOAD SUCCESS")
    print("=" * 60)

    print(f"Total load time: {load_time:.2f} s")
    print(f"Total parameters: {total_params / 1e9:.3f} B")
    print(f"Trainable flags: {trainable_params / 1e9:.3f} B")
    print(f"Model dtype: {first_parameter.dtype}")
    print(f"Model device: {first_parameter.device}")

    print(
        f"\nKeeping model resident for "
        f"{args.resident_seconds} seconds..."
    )

    time.sleep(args.resident_seconds)

    print_gpu_memory("GPU before exit")

    mark("Profiling finished")


if __name__ == "__main__":
    main()
