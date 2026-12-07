"""
Converts all day*.py scripts into Jupyter Notebooks (.ipynb).
Run once from the ml_test root folder:
    python convert_to_notebooks.py
"""

import nbformat
import os
import re

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

# Map each .py file to its notebook output path
scripts = [
    ("day01_intro/day01_ml_overview.py",                    "day01_intro/Day01_ML_Overview.ipynb"),
    ("day02_data_collection/day02_data_collection.py",      "day02_data_collection/Day02_Data_Collection.ipynb"),
    ("day03_pandas/day03_pandas.py",                        "day03_pandas/Day03_Pandas.ipynb"),
    ("day04_missing_values/day04_missing_values.py",        "day04_missing_values/Day04_Missing_Values.ipynb"),
    ("day05_outliers/day05_outlier_detection.py",           "day05_outliers/Day05_Outliers.ipynb"),
    ("day06_feature_engineering/day06_feature_engineering.py", "day06_feature_engineering/Day06_Feature_Engineering.ipynb"),
    ("day07_encoding/day07_encoding.py",                    "day07_encoding/Day07_Encoding.ipynb"),
    ("day08_scaling/day08_scaling.py",                      "day08_scaling/Day08_Scaling.ipynb"),
    ("day09_eda/day09_eda.py",                              "day09_eda/Day09_EDA.ipynb"),
    ("day10_visualization/day10_visualization.py",          "day10_visualization/Day10_Visualization.ipynb"),
    ("day11_statistics/day11_statistics.py",                "day11_statistics/Day11_Statistics.ipynb"),
    ("day12_assignment/day12_full_pipeline.py",             "day12_assignment/Day12_Full_Pipeline.ipynb"),
]

def py_to_notebook(py_path, ipynb_path):
    with open(py_path, "r") as f:
        source = f.read()

    # Split into cells on lines that start with '# ===...' or '# ---...'
    # These are the section dividers used in all the scripts
    raw_blocks = re.split(r'\n(?=# [=]{20,})', source)

    cells = []
    for block in raw_blocks:
        block = block.strip()
        if not block:
            continue

        # Check if the block is ONLY comment lines (make it a Markdown cell)
        non_empty_lines = [l for l in block.splitlines() if l.strip()]
        all_comments    = all(l.strip().startswith("#") for l in non_empty_lines)

        if all_comments and len(non_empty_lines) <= 6:
            # Convert comment lines to markdown text
            md_text = "\n".join(
                l.strip().lstrip("# ").rstrip() for l in non_empty_lines
            )
            cells.append(nbformat.v4.new_markdown_cell(md_text))
        else:
            # Code cell — remove the matplotlib.use("Agg") line so charts show inline
            block = block.replace('matplotlib.use("Agg")', 'matplotlib.use("inline")')
            block = block.replace("matplotlib.use('Agg')", "matplotlib.use('inline')")
            # Add %matplotlib inline at the top if matplotlib is imported
            if "import matplotlib" in block and "%matplotlib" not in block:
                block = "%matplotlib inline\n" + block
            cells.append(nbformat.v4.new_code_cell(block))

    # Add a title markdown cell at the very top
    day_name = os.path.basename(ipynb_path).replace(".ipynb", "").replace("_", " ")
    title_cell = nbformat.v4.new_markdown_cell(f"# {day_name}\nML Fundamentals Course — Run each cell with **Shift + Enter**")
    cells.insert(0, title_cell)

    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.14.5"}

    with open(ipynb_path, "w") as f:
        nbformat.write(nb, f)

    print(f"  ✓  {ipynb_path}")


print("Converting Python scripts → Jupyter Notebooks...\n")
for py_path, ipynb_path in scripts:
    if os.path.exists(py_path):
        py_to_notebook(py_path, ipynb_path)
    else:
        print(f"  ✗  NOT FOUND: {py_path}")

print("\nDone! Open any .ipynb file in VS Code and run cells with Shift+Enter.")
print("Charts will appear inline directly below each cell.")
