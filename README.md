<div align="center">
  <h2><b> DTSformer: A Dual-Branch Transformer with Multi-Scale Decomposition for Long-Term Time Series Forecasting </b></h2>
</div>


This is an official implementation of [DTSformer: A Dual-Branch Transformer with Multi-Scale Decomposition for Long-Term Time Series Forecasting](https://openreview.net/pdf?id=TOQNkTIQnh).

## Model Architecture

DTSformer leverages multi-scale moving average decomposition, attention-convolution fusion, and channel-mixing convolution to model trends and seasonality.

<p align="center">
<img src="./figures/DTSformer.png" alt="" align=center />
</p>

## Results

### The average result of multivariate time series prediction

In the unified experimental settings, xPatch achieves the best averaged performance on 80% of the datasets using the MSE metric and 100% of the datasets using the MAE metric.

<p align="center">
<img src="./figures/result.png" alt="" style="width: 80%;" align=center />
</p>



## Getting Started

1. Install conda environment: ```conda env create -f environment.yml```

2. Download data. You can download the datasets from [Google Driver](https://drive.google.com/u/0/uc?id=1NF7VEefXCmXuWNbnNe858WvQAkJ_7wuP&export=download), [Baidu Driver](https://pan.baidu.com/share/init?surl=r3KhGd0Q9PJIUZdfEYoymg&pwd=i9iy) or [Kaggle Datasets](https://www.kaggle.com/datasets/wentixiaogege/time-series-dataset). All datasets are pre-processed and can be used easily. Create a seperate folder ```./dataset``` and put all the files in the directory.

3. Train the model. We provide the experiment scripts of all benchmarks under the folder `./scripts`. You can reproduce the experiments by:

```
bash scripts/ETTh1.sh
```

All experiments were conducted on a single NVIDIA Tesla P100 GPU. You can adjust the hyperparameters based on your needs (e.g. batch size, patch length, lookback windows and prediction lengths, alpha parameter for exponential decomposition).
