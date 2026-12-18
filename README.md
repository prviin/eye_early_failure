![Early gaze and task context inform when assistance might be needed.](assets/teaser.png)

# Gaze-based Early Task Failure Prediction in Adaptive Visualizations

1. PARVIN EMAMI
2. LUIS A. LEIVA

Adaptive visualizations can anticipate when users may need assistance from gaze activity, but it remains unclear whether gaze provides useful information beyond what the system already knows about the user, the task, the visualization itself, and the elapsed time viewing it. Using the PERCEIV dataset (12,667 trials from 117 participants across three visualization types), we investigate the incremental predictive value of early gaze for identifying incorrect answers about the visualization. Gaze improved prediction over the elapsed time baseline and provided modest additional gains when user history was available. However, gaze provided no clear additional gain once item history was included or on unseen visualizations. We further show that generic gaze features contain visualization-specific information. These findings highlight the need to evaluate gaze against the information already available to the system.

Link to the paper: [Gaze-based Early Task Failure Prediction in Adaptive Visualizations](https://doi.org/10.1145/3817121.3874911) — IUI Companion 2027.

## Install libraries

Use Python 3.10, preferably in a virtual environment.

```bash
pip install -r requirements.txt
```

## Data

Download [PERCEIV](https://github.com/Telefonica-Scientific-Research/perceiv) and follow its access instructions for omitted raw recordings. Keep the original file and directory names. The analysis requires behavioral logs, fixation exports, continuous gaze markers, and stimulus images.

## Run

From this folder, run the full analysis with one command:

```bash
python main.py --data-root /path/to/perceiv --jobs 4
```

This preprocesses the data, trains the models, runs evaluation and additional analyses, and creates the paper figure. 

Models, tables, and figures are saved under `outputs/`.

```text
-i, --data-root PATH   PERCEIV data folder
-o, --output PATH      Output folder (default: outputs/)
-j, --jobs INT         Parallel training jobs (default: 1, -1 uses all CPUs)
--stage TEXT          all or one stage (default: all)
--dry-run             Show commands without running them
```

Use a new output folder for a full run. To redraw the figure from a completed analysis:

```bash
python main.py --stage plot --output outputs
```

Run `python main.py --help` to see the available stages. Individual stages use the files produced by earlier stages in the same output folder.

## Code

```text
eye_early_failure/
├── main.py
├── src/
│   ├── preprocessing/
│   │   ├── cleaning.py
│   │   ├── dataset.py
│   │   ├── features.py
│   │   ├── prepare.py
│   │   └── preprocess.py
│   ├── modeling/
│   │   ├── context.py
│   │   ├── models.py
│   │   └── train.py
│   ├── evaluation/
│   │   ├── fingerprint.py
│   │   ├── holdout.py
│   │   ├── importance.py
│   │   ├── metrics.py
│   │   ├── plot.py
│   │   ├── relative.py
│   │   ├── table.py
│   │   └── within_item.py
│   └── run.py
├── assets/
│   └── teaser.png
├── requirements.txt
└── README.md
```

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{emami2027gaze,
  author = {Emami, Parvin and Leiva, Luis A.},
  title = {Gaze-based Early Task Failure Prediction in Adaptive Visualizations},
  booktitle = {Companion Proceedings of the 32nd International Conference on Intelligent User Interfaces},
  series = {IUI Companion '27},
  year = {2027},
  location = {Helsinki, Finland},
  publisher = {Association for Computing Machinery},
  isbn = {979-8-4007-2764-1},
  doi = {10.1145/3817121.3874911}
}
```
