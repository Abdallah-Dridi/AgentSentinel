"""Validate and execute the eight teaching notebooks with one fresh kernel each."""
from pathlib import Path
import tempfile

import nbformat
from ipykernel.kernelspec import write_kernel_spec
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient


def main():
    root = Path.cwd()
    paths = sorted((root / "notebooks").glob("0[1-8]_*.ipynb"))
    if len(paths) != 8:
        raise ValueError(f"Expected eight notebooks, found {len(paths)}")
    with tempfile.TemporaryDirectory() as temporary:
        kernel_directory = Path(temporary) / "agentsentinel"
        write_kernel_spec(path=str(kernel_directory))
        for path in paths:
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
            manager = KernelManager(
                kernel_name="agentsentinel",
                kernel_spec_manager=KernelSpecManager(kernel_dirs=[temporary]),
            )
            NotebookClient(notebook, km=manager, timeout=180, resources={"metadata": {"path": str(root)}}).execute(cleanup_kc=True)
            nbformat.validate(notebook)
            nbformat.write(notebook, path)
            print(f"Executed {path.name}", flush=True)


if __name__ == "__main__":
    main()
