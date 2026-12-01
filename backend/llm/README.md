# Backend - LLM

Everything for the Alzheimer's speech model: preparing the data, training and testing it
on this PC, and the package that runs it on Google Colab.

| Path | What it is |
|---|---|
| `data/00`, `data/01` | DementiaBank Cookie Theft transcripts (Control / Dementia) |
| `src/` | Loads the transcripts, removes CHAT markers, builds the prompts (`schema.py`) |
| `example_usage.py` | Builds the train/test `.jsonl` files into `my_dataset/` |
| `train_lora.py` | Fine-tunes Llama 3.2 3B with LoRA on this PC |
| `test_inference.py` | Runs the trained model on one transcript |
| `test_batch_samples.py` | Runs the model on several transcripts |
| `evaluate_model.py` | Measures accuracy on the test set, saves charts into `results/` |
| `lora_model_with_specifiers/` | The trained LoRA adapter (with CHAT markers) |
| `lora_dementia_model/` | An earlier trained adapter |
| `results/` | Evaluation charts (confusion matrix and metrics) |
| `colab_package/` | **Standalone files for Colab:** `train.py`, `server.py`, `prompts.py`, `data/` |
| `colab_package.zip` | That folder zipped, ready to upload to Colab |
| `alzheimers_llm_colab.zip` | An older zip of this folder |

Run the scripts from **this folder**, because they use paths like `data/` and `my_dataset/`:

```powershell
cd "backend\llm"
python test_inference.py data\00\002-0.txt
```

To run the model as a server for the app, follow `colab_package/README.md`.
