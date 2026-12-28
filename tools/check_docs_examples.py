"""Check Jupytext sources and run the published Python walkthrough."""

import re
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import jupytext
import numpy as np


def examples(path):
    return re.findall(
        r"^```python\n(.*?)^```", Path(path).read_text(), re.MULTILINE | re.DOTALL
    )


def main():
    # MkDocs executes the notebooks. Also check they remain editable as cells.
    tutorials = Path("docs/tutorials")
    sources = list(tutorials.glob("*.py"))
    assert sources, "Expected percent notebooks in docs/tutorials"
    for path in sources:
        notebook = jupytext.read(path)
        assert (
            notebook.metadata.jupytext.text_representation.format_name == "percent"
        ), path
        assert {cell.cell_type for cell in notebook.cells} == {"markdown", "code"}, path
        compile(path.read_text(), str(path), "exec")

    quickstart = examples("docs/getting-started/quickstart.md")
    assert examples("README.md") == quickstart[:1], "Keep both first solves identical"
    calibration = examples("docs/guide/calibration.md")
    namespace = {}

    def run_cell(source):
        # Execute the actual documentation cells in one shared Python session.
        exec(source, namespace)  # noqa: S102

    run_cell(quickstart[0])
    result = namespace["result"]
    np.testing.assert_allclose(
        [result.ra_deg, result.dec_deg], [319.529, -41.107], atol=0.05
    )
    run_cell(quickstart[1])
    np.testing.assert_allclose(namespace["pixel"], [100, 200], atol=0.01)
    with TemporaryDirectory() as directory, chdir(directory):
        run_cell(quickstart[2])
        run_cell(calibration[0])


if __name__ == "__main__":
    main()
