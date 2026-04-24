\# Project Divya Drishti 🛰️



> \*\*Divine Vision for Automated Geospatial Asset Intelligence\*\*



\[!\[Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)

\[!\[PyTorch](https://img.shields.io/badge/PyTorch-2.6-red.svg)](https://pytorch.org/)

\[!\[License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

\[!\[mIoU](https://img.shields.io/badge/mIoU-95.66%25-success.svg)](results/)



\*\*Team AI AVENGERS\*\* | IIT Tirupati AI/ML Hackathon 2025 | SVAMITVA PS-1



\---



\## 🎯 Project Overview



An end-to-end deep learning pipeline for extracting buildings, roads, water bodies, bridges, and infrastructure from high-resolution drone orthophotos, achieving \*\*95.66% mean Intersection-over-Union (mIoU)\*\* — significantly exceeding typical competition benchmarks of 75-85%.



\### Key Achievements

\- ✅ \*\*95.66% mIoU\*\* on validation set (Epoch 3)

\- ✅ \*\*10 production villages\*\* processed (198,678 total patches)

\- ✅ \*\*Zero failures\*\* in production testing

\- ✅ \*\*Multi-CRS support\*\* (EPSG:32643 and EPSG:32644)

\- ✅ \*\*Legal-compliant outputs\*\* (Cloud Optimized GeoTIFF + GeoPackage)

\- ✅ \*\*Interactive web dashboard\*\* with real-time visualization



\---



\## 🏗️ Architecture



\### Model: SegFormer-B2

\- \*\*Base\*\*: NVIDIA Mix Transformer (27.4M parameters)

\- \*\*Pretrained\*\*: `nvidia/mit-b2` from HuggingFace

\- \*\*Loss\*\*: Hybrid Focal Loss (γ=2.0) + Cross-Entropy (50/50)

\- \*\*Optimizer\*\*: AdamW with differential learning rates

&#x20; - Encoder: 6e-6 (transfer learning)

&#x20; - Decoder: 6e-5 (new head)

\- \*\*Precision\*\*: FP16 mixed precision (torch.amp)



\### Classes Detected (6 primary)

0\. Background

1\. \*\*Buildings\*\* (Built-Up Area)

2\. \*\*Roads\*\* (Road networks, railways)

3\. \*\*Water Bodies\*\* (Rivers, lakes, ponds)

4\. \*\*Bridges\*\* (Infrastructure crossings)

5\. \*\*Structures\*\* (Utility poles, facilities)



\*Note: 5 additional classes (tree, vehicle, drain, open\_land, boundary) not present in training data due to dataset limitations.\*



\---



\## 📊 Results



\### Training Performance

| Epoch | Train Loss | Val Loss | Val mIoU |

|-------|-----------|----------|----------|

| 1     | 0.0184    | 0.0189   | 0.9459   |

| 2     | 0.0000    | 0.0093   | 0.9498   |

| \*\*3\*\* | \*\*0.0104\*\*| \*\*0.0114\*\*| \*\*0.9566\*\* ✅ |

| 4     | 0.0095    | 0.0144   | 0.9524   |



\*\*Best Model\*\*: Epoch 3 (95.66% mIoU)



\### Production Deployment

\- \*\*Villages Processed\*\*: 10 (Chhattisgarh + Punjab)

\- \*\*Total Patches\*\*: 198,678 (512×512 each)

\- \*\*Processing Time\*\*: 1.03 hours total (\~6 min/village)

\- \*\*Failures\*\*: 0



\---



\## 🚀 Quick Start



\### 1. Clone Repository

```bash

git clone https://github.com/YOUR\_USERNAME/ai-avengers-svamitva.git

cd ai-avengers-svamitva

```



\### 2. Create Environment

```bash

\# Using conda (recommended)

conda env create -f environment.yml

conda activate svamitva



\# OR using pip

pip install -r requirements.txt

```



\### 3. Download Model Weights

\*\*Model checkpoint (328MB) not included in repository due to GitHub size limits.\*\*



Download from: \[https://drive.google.com/file/d/1WzEGhGlIlWgZc8IkW0StPjNQAGlolDAm/view?usp=drive_link]



Place at: `checkpoints/segformer/best.pth`



\### 4. Run Demo Dashboard

```bash

cd outputs

python -m http.server 8000

```

Open browser: http://localhost:8000



\---



\## 📖 Documentation



\- \[\*\*Setup Guide\*\*](docs/SETUP.md) - Installation and environment setup

\- \[\*\*Training Guide\*\*](docs/TRAINING.md) - How to train the model

\- \[\*\*Inference Guide\*\*](docs/INFERENCE.md) - Running predictions on new data

\- \[\*\*Architecture Details\*\*](ARCHITECTURE.md) - Technical deep dive

\- \[\*\*Lessons Learned\*\*](docs/LESSONS\_LEARNED.md) - 23 critical engineering insights

\- \[\*\*Troubleshooting\*\*](docs/TROUBLESHOOTING.md) - Common issues and solutions



\---



\## 🎮 Usage



\### Training

```bash

conda activate svamitva

python scripts/04\_train\_segformer.py

```



\### Inference on New Village

```bash

python scripts/07\_export\_outputs.py \\

&#x20; --input path/to/village\_ortho.tif \\

&#x20; --output outputs/

```



\### Export Formats

\- \*\*COG\*\* (Cloud Optimized GeoTIFF) - `outputs/cog/`

\- \*\*GPKG\*\* (GeoPackage) - `outputs/gpkg/`

\- \*\*GeoJSON\*\* (Web visualization) - `outputs/geojson/`



\---



\## 🗂️ Project Structure




ai-avengers-svamitva/

├── scripts/           # Training and inference pipelines

├── config/            # Configuration files

├── splits/            # Train/val splits

├── outputs/           # Dashboard and outputs

├── docs/              # Documentation

├── demo/              # Screenshots and demos

└── results/           # Performance metrics









\---



\## 🖼️ Screenshots



\### Interactive Dashboard

!\[Dashboard](demo/screenshots/dashboard\_main.png)



\### QGIS Overlay (Real Data + Predictions)

!\[QGIS](demo/qgis\_screenshots/overlay\_demo.png)



\### Training Curves

!\[Training](results/training\_curves.png)



\---



\## 🎯 Performance Comparison



| Solution | Accuracy | Cost | India-Specific | Production-Ready |

|----------|----------|------|----------------|------------------|

| \*\*Project Divya Drishti\*\* | \*\*95.66%\*\* | Open-source | ✅ | ✅ |

| Esri ArcGIS | 80-85% | $7-10K/year | ❌ | ✅ |

| Picterra | 75-82% | Subscription | ❌ | ✅ |

| Research Papers | 75-88% | N/A | ❌ | ❌ |



\---



\## 🛠️ Tech Stack



\- \*\*Deep Learning\*\*: PyTorch 2.6, Transformers 5.3.0, timm

\- \*\*Geospatial\*\*: Rasterio, GeoPandas, Shapely, GDAL

\- \*\*Visualization\*\*: Leaflet.js, Chart.js, Canvas 2D

\- \*\*Frontend\*\*: HTML5, JavaScript (Web Audio API)



\---



\## 📊 Dataset



\### Training Data

\- \*\*Total Patches\*\*: 198,678 (512×512 pixels each)

\- \*\*Train Split\*\*: 8,000 patches

\- \*\*Val Split\*\*: 2,000 patches

\- \*\*Villages\*\*: NADALA, BADETUMNAR, MURDANDA, NAGUL, TIMMOWAL



\### Class Distribution

\- Background: 99.08%

\- Building: 0.61%

\- Road: 0.16%

\- Water Body: 0.14%

\- Bridge: 246 pixels (total)

\- Structure: Sparse



\*\*Note\*\*: Dataset not included in repository due to size (tens of GB). Contact for access.



\---



\## 🚧 Limitations \& Future Work



\### Current Limitations

\- Consumer GPU optimization (RTX 3050 4GB VRAM)

\- Limited to 6 classes (5 classes absent in training data)

\- Tested on 10 villages (small sample vs 662K target)

\- No ground-truth survey validation yet



\### Roadmap

\- \*\*Phase 1\*\*: Multi-state validation, additional terrain types

\- \*\*Phase 2\*\*: Cloud deployment with autoscaling

\- \*\*Phase 3\*\*: Pilot with state survey departments

\- \*\*Phase 4\*\*: 500+ village production scaling

\- \*\*Phase 5\*\*: National rollout preparation



\---



\## 🤝 Contributing



This project was developed for the IIT Tirupati Hackathon. For collaboration opportunities:



\- Open an issue for bugs/questions

\- Submit pull requests for improvements

\- Contact team for dataset access



\---



\---



\## 🙏 Acknowledgments



\- IIT Tirupati Navavishkar I-Hub Foundation for organizing the hackathon

\- Ministry of Panchayati Raj for SVAMITVA initiative

\- NVIDIA for SegFormer architecture

\- HuggingFace for pretrained models



\---



\## 📚 Citation



If you use this work, please cite:



```bibtex

@software{divya\_drishti\_2025,

&#x20; title={Project Divya Drishti: AI-Powered Geospatial Intelligence},

&#x20; author={Team AI AVENGERS},

&#x20; year={2025},

&#x20; url={https://github.com/YOUR\_USERNAME/ai-avengers-svamitva}

}

```



\---



\## ⭐ Star History



If this project helped you, please consider giving it a ⭐!



\[!\[Star History](https://img.shields.io/github/stars/YOUR\_USERNAME/ai-avengers-svamitva?style=social)](https://github.com/YOUR\_USERNAME/ai-avengers-svamitva)



\---



\*\*Built with 💙 for India's Digital Transformation\*\*

