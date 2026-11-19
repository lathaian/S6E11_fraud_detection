"""Chạy notebook bằng Python environment hiện tại; lưu bản đã chạy vào results/."""

import argparse
import asyncio
import os
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="results/01_eda.executed.ipynb")
    parser.add_argument("--timeout", type=int, default=180, help="Timeout từng cell (giây).")
    args = parser.parse_args()
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    root = Path(__file__).resolve().parents[1]
    source = root / "notebooks/01_eda.ipynb"
    output = Path(args.output).resolve()
    if output.exists():
        parser.error("Output đã tồn tại; chọn --output mới để không ghi đè kết quả.")
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    client = NotebookClient(notebook, timeout=args.timeout, kernel_name="python3",
                            resources={"metadata": {"path": str(root)}})
    # Không phụ thuộc kernelspec user trỏ vào Python khác/môi trường đã xóa.
    client.create_kernel_manager()
    client.km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    environment = {**os.environ, "S6E11_DATA_DIR": str(Path(args.data_dir).resolve())}
    client.execute(env=environment)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        nbformat.write(notebook, handle)
    print(f"Đã chạy toàn bộ notebook: {output}")


if __name__ == "__main__":
    main()
