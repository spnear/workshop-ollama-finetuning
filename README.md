# Fine-tuning a Small Llama Model with Ollama and LoRA

Workshop material for **PyCon Colombia 2026 (Medellín)**.

## Overview

This workshop teaches how to fine-tune a small Llama model using the **LoRA** (Low-Rank Adaptation) method and serve it locally with **Ollama**. The workshop runs on **Google Colab**, so attendees get free GPU access without any local setup. The running example is a **bank transaction intelligence** assistant: transaction categorization, fraud detection, spending insights, and customer support Q&A on synthetic data.

By the end of the workshop, attendees will understand how to:

- Prepare, validate, and explore an instruction dataset for fine-tuning.
- Fine-tune a small Llama model (TinyLlama-1.1B-Chat) with LoRA or QLoRA using `transformers`, `peft`, and `accelerate` on a Colab GPU runtime.
- Export the merged model to GGUF and serve it locally with Ollama.
- Evaluate the fine-tuned model against the base model on a held-out test set.

## Requirements

- A Google account (to run the notebooks on [Google Colab](https://colab.research.google.com/))
- [Ollama](https://ollama.com/) installed locally to serve the fine-tuned model
- [uv](https://docs.astral.sh/uv/) if running the notebooks locally instead of on Colab

## Setup

### Google Colab (recommended)

Open `notebooks/01_setup_environment.ipynb` on Colab first — it clones this repository, installs Ollama, and installs Python dependencies from `pyproject.toml` via `uv`. Attach a GPU runtime (`Runtime > Change runtime type > T4 GPU`) before running it. Run the remaining notebooks in order (`02` → `03` → `04`); each assumes the working directory and installed packages from `01` are already in place.

### Local (optional)

```bash
uv sync
uv run jupyter notebook
```

## Notebooks

Run in order — each depends on state (cloned repo, installed deps, cached model, trained/served model) left behind by the previous one:

1. **`01_setup_environment.ipynb`** — clones the repo, checks for GPU, installs Ollama, installs Python deps with `uv` from `pyproject.toml`, restarts the kernel (required so the freshly installed packages load cleanly), starts the Ollama service, and pre-downloads the TinyLlama base model.
2. **`02_data_exploration.ipynb`** — generates the synthetic bank transaction dataset (via `scripts/prepare_data.py`), validates it against the `TrainingExample` schema, and plots instruction/output length and task-type distributions.
3. **`03_finetuning.ipynb`** — LoRA fine-tunes TinyLlama on the training split (via `src/trainer.py`), plots the loss curve, exports the merged model to GGUF, registers it with Ollama, and sanity-checks the served model.
4. **`04_evaluation.ipynb`** — benchmarks the served fine-tuned model against the held-out test set and a set of out-of-distribution prompts, and reports similarity/quality metrics per task category.

## Repository structure

- `notebooks/` — the workshop's main hands-on material, designed to run on Colab in order (see above).
- `src/` — reusable Python modules imported by both notebooks and scripts:
  - `data_loader.py` — `TrainingExample` pydantic schema and `DataLoader` for loading/validating JSONL or CSV datasets.
  - `trainer.py` — `OllamaTrainer`, the LoRA fine-tuning pipeline (tokenization, training loop, adapter merge, GPU cleanup).
  - `ollama_export.py` — converts a merged Hugging Face model to GGUF (via llama.cpp) and registers it with Ollama through a generated `Modelfile`.
- `scripts/` — standalone CLI entry points that wrap the same `src/` logic the notebooks use inline, for local/scripted runs outside a notebook:
  - `prepare_data.py` — generates the synthetic bank transaction dataset and splits it into train/eval/test.
  - `finetune_llama.py` — runs `OllamaTrainer` from the command line (`--config`, `--model`, `--epochs`, `--batch-size` overrides).
  - `serve_model.py` — runs the GGUF export + Ollama registration from the command line, with an optional test prompt.
- `config/training_config.yaml` — LoRA hyperparameters, training args, data split ratios, and output/checkpoint settings consumed by `OllamaTrainer`.

## Métodos de adaptación implementados

El entrenador permite seleccionar `lora`, `qlora`, `adalora` o `ia3` con `training.method` en `config/training_config.yaml`. Los cuatro optimizan solo una fracción de parámetros. LoRA, QLoRA e IA3 se fusionan con el modelo base y siguen el flujo GGUF/Ollama. AdaLoRA guarda un adaptador PEFT entrenado; PEFT no implementa actualmente `merge_and_unload` para AdaLoRA, por lo que este ejemplo termina con el adaptador y su historial de entrenamiento, sin exportarlo a Ollama.

### LoRA

LoRA congela los pesos preentrenados y aprende una actualización de rango bajo. Para una matriz de pesos $W_0 \in \mathbb{R}^{d_{out}\times d_{in}}$:

$$W = W_0 + \Delta W, \qquad \Delta W = \frac{\alpha}{r}BA$$

con $A \in \mathbb{R}^{r\times d_{in}}$, $B \in \mathbb{R}^{d_{out}\times r}$ y rango pequeño $r$. La salida queda $y = W_0x + (\alpha/r)BAx$. Solo se entrenan $A$ y $B$; `lora_rank`, `lora_alpha` y `lora_dropout` controlan el ejemplo.

### QLoRA

QLoRA combina LoRA con una base cuantizada a 4 bits. Los pesos congelados se almacenan como $\hat W_0 = D(Q_4(W_0))$, donde $Q_4$ cuantiza y $D$ reconstruye valores para el cálculo. La capa durante el entrenamiento es:

$$y = \hat W_0x + \frac{\alpha}{r}BAx$$

El ejemplo usa NF4 y doble cuantización para reducir memoria. Solo el término LoRA recibe gradientes. Antes de GGUF, se vuelve a cargar $W_0$ en FP16 y se combina el adaptador; la cuantización de entrenamiento no se exporta tal cual. Requiere GPU CUDA compatible con `bitsandbytes` (Colab GPU). El notebook 01 lo instala. En un setup manual: `pip install bitsandbytes`.

### AdaLoRA

AdaLoRA conserva la actualización de bajo rango, pero reparte dinámicamente el presupuesto de rango entre matrices. Escribe cada actualización como:

$$\Delta W_i = P_i\Lambda_iQ_i, \qquad P_i\in\mathbb{R}^{d_{out}\times r},\; Q_i\in\mathbb{R}^{r\times d_{in}}$$

La diagonal $\Lambda_i$ contiene valores singulares aprendibles. Durante el entrenamiento, una puntuación de importancia basada en sensibilidad y magnitud guía la reducción/asignación de rangos hacia un presupuesto objetivo (`adalora_target_rank`). Se inicializa con `adalora_init_rank`. PEFT usa `total_step` para calendarizar esta asignación.

### IA3

IA3 aprende vectores de escala, en vez de matrices de rango bajo. En atención y feed-forward se puede expresar como:

$$\mathrm{Attn}(x)=\mathrm{softmax}\!\left(\frac{Q(K\odot l_k)^T}{\sqrt{d_k}}\right)(V\odot l_v), \qquad \mathrm{FFN}(x)=f(x)\odot l_{ff}$$

$l_k$, $l_v$ y $l_{ff}$ son vectores entrenables; $\odot$ denota producto elemento a elemento. En este proyecto se aplican a `k_proj`, `v_proj` y `down_proj`. Son pocos parámetros y el adaptador puede fusionarse con los pesos base.

## Ejecutar cada ejemplo en Google Colab

1. Abre `notebooks/01_setup_environment.ipynb` en Colab, selecciona **Runtime → Change runtime type → T4 GPU** (o GPU superior) y ejecuta el notebook completo. Cuando reinicie el kernel, vuelve a ejecutar desde arriba. Este paso instala `bitsandbytes`, utilizado solo por QLoRA.
2. Ejecuta `notebooks/02_data_exploration.ipynb` para generar y validar los datos de entrenamiento, evaluación y prueba.
3. En `config/training_config.yaml`, cambia `training.method` al método que quieras probar:

   | Ejemplo | Valor | Parámetros usados |
   |---|---|---|
   | LoRA | `lora` | `lora_rank: 16`, `lora_alpha: 32` |
   | QLoRA | `qlora` | LoRA más NF4 4-bit; requiere CUDA y bitsandbytes |
   | AdaLoRA | `adalora` | `adalora_init_rank: 12`, `adalora_target_rank: 8` |
   | IA3 | `ia3` | `ia3_target_modules` y `ia3_feedforward_modules` |

4. Ejecuta `notebooks/03_finetuning.ipynb` desde el principio. LoRA, QLoRA e IA3 entrenan, fusionan, exportan a GGUF y registran el modelo en Ollama. AdaLoRA entrena y guarda `adapter/`, pero no genera `merged/` ni el archivo GGUF.
5. Para LoRA, QLoRA o IA3, ejecuta `notebooks/04_evaluation.ipynb` para comparar el modelo servido con el conjunto reservado de prueba y prompts fuera de distribución. AdaLoRA no se puede evaluar por esa ruta de Ollama; revisa su pérdida y adaptador guardados.
6. Para comparar métodos, cambia solo `training.method` y repite el paso 4. Cada corrida sobrescribe el mismo directorio de salida, así que descarga o copia `/content/finetuning_output` antes de iniciar la siguiente.

También se puede ejecutar el entrenador por CLI después de preparar los datos: `python scripts/finetune_llama.py --config config/training_config.yaml`. El método proviene de la configuración.

Las rutas QLoRA de bitsandbytes necesitan Linux/CUDA. LoRA, AdaLoRA e IA3 usan Transformers/PEFT y pueden ejecutarse en CPU para pruebas pequeñas, aunque el tiempo de entrenamiento será mayor. La ruta de este repositorio no es el backend Apple MLX.

## License

[MIT](LICENSE). See [CONTRIBUTORS.md](CONTRIBUTORS.md) for authorship.
