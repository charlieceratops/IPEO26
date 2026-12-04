# Wildfire Forecasting with UNet++

This project is part of the course ENV-540: Image Processing for Earth Observation from the Environmental Sciences and Engineering Section of EPFL. The goal of this project is to develop a deep learning model for wildfire forecasting at an 8-day horizon using the [SeasFire](https://github.com/SeasFire/seasfire-datacube) dataset. In particular, in a first step, we investiguated how the model performance in Canada is affected by the over-representation of African fires in the dataset. In a second step, the impact of the years selection to build the training dataset on the model performance was assessed comparing models trained on randomly selected years and the last three most recent years. 


---

## Table of Contents

- [Project Description](#project-description)
  - [Data](#data)
  - [Model](#model)
- [How to Install and Run the Project](#how-to-install-and-run-the-project)
  - [1. Clone the repository](#1-clone-the-repository)
  - [2. Create the environment](#2-create-the-environment)
- [How to Use the Project](#how-to-use-the-project)
  - [Repository layout](#repository-layout)
- [Credit](#credits)

---

## Project Description



In short:

| Item | Choice |
| --- | --- |
| Input | Multi-variable grid of predictors at time `t` (channels × H × W) |
| Target | Binary burned-pixel mask at `t + 1` (1 = burned, 0 = not burned) |
| Lead time | One timestep = **8 hours** ahead |
| Training data | **Three years** of SeasFire data (train split) |
| Validation data | **Year 2018** of the SeasFire data (val split) | 
| Test data | **Year 2019** of the SeasFire data (test split) |
| Model | **UNet++** (nested U-Net with dense skip pathways) |
| Task type | Pixel-wise classification |
| Loss | ???  |



### Data

The project uses the [SeasFire Cube](https://github.com/SeasFire/seasfire-datacube),
a global, multivariate Earth-system datacube designed for seasonal fire
modelling. 

Predictor groups used in this project:

- **Weather variables** — 
- **Vegetation information** — 
- **Human-related factors** —

Target variable:

- **Burned area / burned-pixel mask**, derived from satellite burned-area
  products distributed with the datacube and binarised to a 0/1 label grid.

Each sample is a spatio-temporal patch: a `C × H × W` tensor of predictors at
`t`, paired with a `1 × H × W` binary label at `t + 1`. 

### Model

We used the model architecture of **UNet++** (Zhou et al., 2018). 

<p align="center">
  <img src="images/unetpp_architecture.png" alt="UNet++ architecture" width="650">
  <br>
  <sub><b>Figure 1.</b> UNet++ with nested skip pathways. (Zhou et al., 2018)
  
</p>

---

## How to Install and Run the Project

### Prerequisites

- Python version ? 
- The scripts ran on GPUS through the plateform [gnoto](https://gnoto.epfl.ch/)

### 1. Clone the repository

```bash
git clone <your-repository-url> IPEO
cd IPEO
```

### 2. Create the environment

With conda:

```bash
conda create -n wildfire-unetpp python=????
conda activate wildfire-unetpp
pip install -r requirements.txt
```

## How to use the project

### Repository layout 

## Credits 

The contributors of this repository are: 

[Bocquet Alice ](github)

[Gonzales Soffner Carlos](github)

[Jequier Zoé](https://github.com/jequierz)

The dataset used in this study was produced and published by: 

Alonso, Lazaro, Gans, Fabian, Karasante, Ilektra, Ahuja, Akanksha, Prapas, Ioannis, Kondylatos, Spyros, Papoutsis, Ioannis, Panagiotou, Eleannna, Michail, Dimitrios, Cremer, Felix, Weber, Ulrich, & Carvalhais, Nuno. (2022). SeasFire Cube: A Global Dataset for Seasonal Fire Modeling in the Earth System (0.4) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.13834057
