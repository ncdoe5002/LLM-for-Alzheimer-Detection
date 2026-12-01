# Colab package: train the LLM and run it as a server

```
colab_package/
├── prompts.py        the prompt text (shared by train.py and server.py)
├── train.py          trains the LoRA model  -> saves it to lora_model/
├── server.py         loads lora_model/ and runs the web server for the GUI
├── requirements.txt
└── data/
    ├── 00/           Control transcripts (.txt)
    └── 01/           Dementia transcripts (.txt)
```

## On your PC: make the zip

Zip the **contents** of this folder (so `train.py` is at the top of the zip).
Run this from the `backend\llm` folder:

```powershell
cd "backend\llm"
Compress-Archive -Path "colab_package\*" -DestinationPath colab_package.zip -Force
```

## On Colab: one cell per step

First: **Runtime → Change runtime type → T4 GPU**.

**1. Upload and unzip** (a "Choose Files" button appears; pick `colab_package.zip`)
```python
from google.colab import files
files.upload()
!unzip -o -q colab_package.zip
```

**2. Install libraries**
```python
!pip install -q -r requirements.txt
```

**3. Train** (about 20-40 min on a T4; prints the test accuracy at the end)
```python
!python train.py
```

**4. Start the server** (get a free token at https://dashboard.ngrok.com/get-started/your-authtoken)
```python
!python server.py YOUR_NGROK_TOKEN
```
Copy the printed `https://....ngrok-free.app` URL into the GUI:
**Home → ⚙ Settings → Colab LLM URL → Save**. The cell keeps running; that is the server.

## Don't retrain every time

Colab deletes everything when the session ends. After training, keep `lora_model/`:

```python
!zip -r -q lora_model.zip lora_model
files.download("lora_model.zip")
```

Next time, upload `colab_package.zip` **and** `lora_model.zip`, unzip both, skip step 3,
and go straight to `!python server.py YOUR_NGROK_TOKEN`.
