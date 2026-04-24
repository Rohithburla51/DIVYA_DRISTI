\# Setup Guide



\## Prerequisites

\- Python 3.10

\- CUDA 12.4 (for GPU support)

\- 16GB RAM minimum

\- 50GB free disk space



\## Installation



\### 1. Clone Repository

```bash

git clone https://github.com/YOUR\_USERNAME/ai-avengers-svamitva.git

cd ai-avengers-svamitva

```



\### 2. Create Conda Environment

```bash

conda env create -f environment.yml

conda activate svamitva

```



\### 3. Verify Installation

```bash

python -c "import torch; print(f'PyTorch: {torch.\_\_version\_\_}')"

python -c "import rasterio; print(f'Rasterio: {rasterio.\_\_version\_\_}')"

python -c "import geopandas; print(f'GeoPandas: {geopandas.\_\_version\_\_}')"

```



\### 4. Download Model Weights

Download `best.pth` (328MB) from: \[https://drive.google.com/file/d/1WzEGhGlIlWgZc8IkW0StPjNQAGlolDAm/view?usp=drive\_link]

Place at: `checkpoints/segformer/best.pth`



\### 5. Test Dashboard

```bash

cd outputs

python -m http.server 8000

```

Open: http://localhost:8000



\## Troubleshooting

See \[TROUBLESHOOTING.md](TROUBLESHOOTING.md)

