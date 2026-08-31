import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def clean_numeric(series):
    return (
        series.astype(str)
        .str.extract(r"([-+]?[0-9]*\.?[0-9]+)")[0]
        .astype(float)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    csv_path = Path(args.csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    print("Columns:")
    for c in df.columns:
        print(" ", c)

    df["timestamp"] = pd.to_datetime(df["timestamp"].astype(str).str.strip())

    numeric_columns = [
        "memory.used [MiB]",
        "memory.free [MiB]",
        "utilization.gpu [%]",
        "utilization.memory [%]",
        "power.draw [W]",
        "temperature.gpu",
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = clean_numeric(df[col])

    df["elapsed_s"] = (
        df["timestamp"] - df["timestamp"].iloc[0]
    ).dt.total_seconds()

    # -------- Memory --------
    plt.figure(figsize=(12, 5))
    plt.plot(
        df["elapsed_s"],
        df["memory.used [MiB]"] / 1024,
    )
    plt.xlabel("Elapsed time (s)")
    plt.ylabel("GPU memory used (GiB)")
    plt.title("LingBot-VLA Open-Loop GPU Memory")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        output_dir / "gpu_memory.png",
        dpi=180,
    )
    plt.close()

    # -------- GPU utilization --------
    plt.figure(figsize=(12, 5))
    plt.plot(
        df["elapsed_s"],
        df["utilization.gpu [%]"],
    )
    plt.xlabel("Elapsed time (s)")
    plt.ylabel("GPU utilization (%)")
    plt.title("LingBot-VLA GPU Utilization")
    plt.ylim(0, 100)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        output_dir / "gpu_utilization.png",
        dpi=180,
    )
    plt.close()

    # -------- Power --------
    plt.figure(figsize=(12, 5))
    plt.plot(
        df["elapsed_s"],
        df["power.draw [W]"],
    )
    plt.xlabel("Elapsed time (s)")
    plt.ylabel("Power (W)")
    plt.title("LingBot-VLA GPU Power")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        output_dir / "gpu_power.png",
        dpi=180,
    )
    plt.close()

    # -------- Temperature --------
    plt.figure(figsize=(12, 5))
    plt.plot(
        df["elapsed_s"],
        df["temperature.gpu"],
    )
    plt.xlabel("Elapsed time (s)")
    plt.ylabel("Temperature (°C)")
    plt.title("LingBot-VLA GPU Temperature")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        output_dir / "gpu_temperature.png",
        dpi=180,
    )
    plt.close()

    print("\n===== GPU Profiling Summary =====")

    mem_gib = df["memory.used [MiB]"] / 1024

    print(f"Duration: {df['elapsed_s'].iloc[-1]:.1f} s")
    print(f"Peak GPU memory: {mem_gib.max():.2f} GiB")
    print(f"Minimum GPU memory: {mem_gib.min():.2f} GiB")

    if "utilization.gpu [%]" in df:
        print(
            f"Peak GPU utilization: "
            f"{df['utilization.gpu [%]'].max():.1f}%"
        )
        print(
            f"Average GPU utilization: "
            f"{df['utilization.gpu [%]'].mean():.1f}%"
        )

    if "power.draw [W]" in df:
        print(
            f"Peak power: "
            f"{df['power.draw [W]'].max():.1f} W"
        )

    if "temperature.gpu" in df:
        print(
            f"Peak temperature: "
            f"{df['temperature.gpu'].max():.1f} °C"
        )

    print("\nPlots saved to:", output_dir)


if __name__ == "__main__":
    main()
