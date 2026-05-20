# MTL Gradient Surgery

One model, two tasks, zero gradient conflicts.

This project trains a Multi-Task Learning (MTL) model in TensorFlow and solves
one of its core problems — gradient conflict — using a technique called PCGrad
(Projecting Conflicting Gradients). A Streamlit dashboard shows everything:
conflict rates, model performance, and how the shared representation looks
inside the network.

---

## What this project does

When you train one model on two tasks at the same time, each task pulls the
shared weights in its own direction. Sometimes those directions conflict —
Task A wants to increase a weight, Task B wants to decrease it. This is called
**gradient conflict**, and it hurts both tasks.

The naive fix is to just add the losses together and hope for the best.
**PCGrad** is the smarter fix — it detects the conflict and removes the
opposing component from each gradient before the update.

This project implements both approaches and compares them side by side.

---

## Project structure

```
mtl-gradient-surgery/
│
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── requirements.txt
├── README.md
│
├── model.py                 ← shared backbone + two task heads
├── data_utils.py            ← synthetic dataset + tf.data pipeline
├── train_baseline.py        ← naive training (loss_a + loss_b)
├── train_pcgrad.py          ← PCGrad gradient surgery training
├── generate_model_summary.py← prints and saves model architecture
├── app.py                   ← Streamlit dashboard
│
├── models/
│   ├── baseline/            ← saved baseline weights
│   └── pcgrad/              ← saved PCGrad weights
│
└── results/
    ├── baseline_metrics.csv
    ├── pcgrad_metrics.csv
    ├── gradient_conflict.csv
    ├── final_metrics.json
    ├── model_architecture.txt
    └── analysis.md
```

---

## How to run

### With Docker (recommended)

```bash
git clone https://github.com/vikram0678/mtl-gradient-surgery.git
cd mtl-gradient-surgery

docker compose up --build
```

That's it. Docker will:
1. Train the baseline model
2. Train the PCGrad model
3. Start the Streamlit dashboard at `http://localhost:8501`

---

### Without Docker

```bash
# create a virtual environment
python -m venv py-env
source py-env/bin/activate        # Mac / Linux
source py-env/Scripts/activate           # Windows

pip install -r requirements.txt

python generate_model_summary.py
python train_baseline.py
python train_pcgrad.py

streamlit run app.py
```

---

## Model architecture

```
      Input (20 features)
             │
  ┌──────────▼─────────────┐
  │    Shared Backbone     │
  │  Dense(256) → BN → ReLU│
  │  Dense(128) → BN → ReLU│
  │  Dense(64)  → ReLU     │
  └────┬──────────┬────────┘
       │          │
  ┌────▼────┐ ┌───▼─────┐
  │  Head A │ │  Head B │
  │Dense(32)│ │Dense(32)│
  │Sigmoid  │ │Sigmoid  │
  └─────────┘ └─────────┘
```

The backbone is shared — both tasks learn from it and update it.
Each head is private — only updated by its own task's loss.

---

## How PCGrad works

```
Step 1 — compute gradients for each task separately
Step 2 — calculate cosine similarity between them
Step 3 — if cosine_sim < 0 (conflict):
            remove the conflicting part from each gradient
Step 4 — apply the cleaned gradients
```

In math:
```
g_a = g_a - (dot(g_a, g_b) / ||g_b||²) * g_b
g_b = g_b - (dot(g_b, g_a) / ||g_a||²) * g_a
```

---

## Dashboard

Open `http://localhost:8501` after running docker compose.

| Tab | What you see |
|-----|-------------|
| Gradient Conflict Monitor | cosine similarity over every training step — red dots = conflicts |
| Performance Dashboard | accuracy and F1 for both tasks, baseline vs PCGrad |
| Representation Inspector | UMAP of backbone embeddings coloured by task labels |

---

## Results

| Model | Task A Accuracy | Task B Accuracy |
|-------|:--------------:|:--------------:|
| Baseline | 0.9737 | 0.9697 |
| PCGrad   | 0.9720 | 0.9697 |

Gradient conflict rate during PCGrad training: **51.5%**

This means in more than half of all training steps, the two tasks were
actively fighting each other — and PCGrad fixed it every single time.

See `results/analysis.md` for the full breakdown.

---

## Environment variables

All configurable via `.env.example`:

| Variable | Default | Description |
|----------|---------|-------------|
| `EPOCHS` | 20 | number of training epochs |
| `BATCH_SIZE` | 64 | batch size |
| `LEARNING_RATE` | 0.001 | Adam learning rate |
| `STREAMLIT_PORT` | 8501 | dashboard port |
| `RESULTS_DIR` | results | where outputs are saved |
| `MODELS_DIR` | models | where weights are saved |

---

## References

- Yu et al. (2020) — [Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782)
- Ruder (2017) — [An Overview of Multi-Task Learning](http://ruder.io/multi-task/)
- [TensorFlow custom training loops](https://www.tensorflow.org/guide/keras/writing_a_training_loop_from_scratch)
- [Streamlit docs](https://docs.streamlit.io/)