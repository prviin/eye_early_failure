![User history, item history, elapsed time, and early gaze inform when assistance might be needed before an answer.](assets/teaser.png)

# Gaze-based Early Task Failure Prediction in Adaptive Visualizations

Companion code for the **IUI Companion 2027** paper.

We evaluate whether early gaze improves task-failure prediction beyond user history, task metadata, item history, and elapsed time.

## Data

Download [PERCEIV](https://github.com/Telefonica-Scientific-Research/perceiv) and follow its access instructions for omitted raw recordings.
Preprocessing requires behavioral logs, fixation exports, continuous gaze markers, and stimulus images, with their original file and directory names.

## Setup

Use **Python 3.10** and run the commands from this directory.

```bash
python -m pip install -r requirements.txt
```

## Code overview

| Component | Files |
| --- | --- |
| Data preprocessing and preparation | [preprocess.py](preprocess.py), [cleaning.py](cleaning.py), [prepare.py](prepare.py), [dataset.py](dataset.py) |
| 59 fixation features and their names (`FEATURES`) | [features.py](features.py) |
| Six model families and nested cross-validation | [models.py](models.py) |
| Model training and gaze–context fusion | [train.py](train.py) |
| R0–R4 baselines and history features | [context.py](context.py) |
| ROC-AUC, bootstrap intervals, and assistance timing | [metrics.py](metrics.py) |
| Feature groups and permutation importance | [importance.py](importance.py) |
| Visualization hold-out, relative gaze, and cold-start comparisons | [holdout.py](holdout.py), [relative.py](relative.py), [table.py](table.py) |
| Within-item analysis and stimulus identification | [within_item.py](within_item.py), [fingerprint.py](fingerprint.py) |
| Analysis commands and figures | [run.py](run.py), [plot.py](plot.py) |

## Run

Prepare the data, train the models, and evaluate prediction and assistance timing:

```bash
python preprocess.py --data-root /path/to/perceiv --output ../preprocessed
python prepare.py --preprocessed ../preprocessed --raw /path/to/perceiv --output ../prepared
python run.py train --data ../prepared --output ../models --jobs 4
python run.py evaluate --data ../prepared --models ../models --output ../evaluation
python plot.py --evaluation ../evaluation --output ../figures/fig2.pdf
```

Run the additional analyses:

```bash
python run.py holdout --data ../prepared --output ../holdout
python run.py table --data ../prepared --models ../models --holdout ../holdout --output ../evaluation
python run.py importance --data ../prepared --models ../models --output ../evaluation
python run.py within-item --data ../prepared --models ../models --output ../evaluation
python run.py fingerprint --data ../prepared --output ../evaluation
python run.py durations --data ../prepared --output ../evaluation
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
