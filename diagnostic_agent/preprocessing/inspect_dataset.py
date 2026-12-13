
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"

DATASETS = {
    "Telemetry": "PdM_telemetry.csv",
    "Errors": "PdM_errors.csv",
    "Maintenance": "PdM_maint.csv",
    "Failures": "PdM_failures.csv",
    "Machines": "PdM_machines.csv",
}


def inspect_dataset(name, filename):

    file_path = DATA_DIR / filename

    if not file_path.exists():
        print(f"ERROR: File not found: {file_path}")
        return False

    df = pd.read_csv(file_path)

    print("\n" + "=" * 70)
    print(f"DATASET: {name}")
    print("=" * 70)

    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst five rows:")
    print(df.head().to_string(index=False))

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    if "machineID" in df.columns:
        print("\nUnique machines:")
        print(df["machineID"].nunique())

    if "datetime" in df.columns:
        timestamps = pd.to_datetime(
            df["datetime"], errors="coerce"
        )

        print("\nInvalid timestamps:")
        print(timestamps.isna().sum())

        print("\nDate range:")
        print(f"Start: {timestamps.min()}")
        print(f"End:   {timestamps.max()}")

    return True


def main():

    print("MaintAI - Initial Dataset Inspection")
    print(f"Dataset directory: {DATA_DIR}")

    successful = 0

    for name, filename in DATASETS.items():
        successful += inspect_dataset(name, filename)

    print("\n" + "=" * 70)
    print(f"Files inspected: {successful}/{len(DATASETS)}")

    if successful != len(DATASETS):
        raise SystemExit("Dataset inspection incomplete.")

    print("Dataset inspection completed.")
    print("=" * 70)


if __name__ == "__main__":
    main()
