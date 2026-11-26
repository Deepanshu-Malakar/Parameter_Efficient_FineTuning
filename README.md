# Parameter-Efficient Fine-Tuning of Language Models: Adapters, Prompt-Based Methods and LoRA

Code for the AD470 Generative AI report at IIITDM Kurnool. We compare eight fine-tuning methods on **RoBERTa-base** with two GLUE tasks (**MRPC** and **RTE**) under one common setup. We measure task score, trainable parameters, peak GPU memory and training time.

**Authors:** Deepanshu Malakar (123CS0024) and Shaik Irfan (123CS0063)

## Methods compared

| # | Method | What is trained | Implementation |
|---|--------|-----------------|----------------|
| 1 | Full fine-tuning | All weights | plain PyTorch |
| 2 | Linear probe | Classification head only | plain PyTorch |
| 3 | BitFit | Bias terms + head | ours |
| 4 | Adapters (Houlsby-style) | Bottleneck modules (size 64) + layer norms + head | ours |
| 5 | LoRA | Low-rank updates on query/value (r=8, alpha=16) + head | Hugging Face PEFT |
| 6 | (IA)^3 | Scaling vectors on keys, values and FFN output + head | Hugging Face PEFT |
| 7 | Prompt tuning | 20 virtual tokens + head | Hugging Face PEFT |
| 8 | Prefix-tuning | 20 virtual tokens per layer + head | Hugging Face PEFT |

We also run LoRA with rank 1 and rank 8 on RTE.

## Results (quick run)

RoBERTa-base, validation sets, best epoch of 3, a single run (seed 0), at most 2,000 training examples per task. Params include the 0.59M classification head.

| Method | Params | % | MRPC | RTE | Avg | Mem (GB) | Time (min) |
|---|---|---|---|---|---|---|---|
| Full fine-tuning | 124.65M | 100.00 | 87.4 | 66.1 | 76.7 | 3.8 | 0.9 |
| Linear probe | 0.59M | 0.48 | 76.3 | 58.1 | 67.2 | 0.8 | 0.3 |
| BitFit | 0.69M | 0.56 | 87.9 | 63.5 | 75.7 | 1.7 | 0.7 |
| **Adapter** | 3.01M | 2.37 | 88.7 | 69.3 | **79.0** | 1.9 | 0.8 |
| LoRA | 0.89M | 0.71 | 84.7 | 62.1 | 73.4 | 1.9 | 0.8 |
| (IA)^3 | 0.65M | 0.52 | 83.4 | 62.8 | 73.1 | 2.5 | 0.7 |
| Prompt tuning | 0.61M | 0.49 | 76.3 | 54.1 | 65.2 | 1.9 | 0.6 |
| Prefix-tuning | 0.96M | 0.76 | 77.8 | 53.8 | 65.8 | 1.8 | 0.6 |

LoRA rank test on RTE: r=1 gives 56.0 and r=8 gives 62.1.

**Takeaways**
- Adapters scored best, 2.3 points above full fine-tuning.
- BitFit came within 1 point of full fine-tuning with about 0.6% of the parameters.
- PEFT methods cut peak training memory by roughly 35-55%.
- Prompt and prefix tuning did not beat the linear probe at this model size.

**Caveats.** This is a small study: one 125M model, two tasks, short training, fixed learning rates that were not tuned, and one seed. Differences of a few points can be noise (RTE has only 277 validation examples). In the original LoRA paper LoRA matches or beats full fine-tuning, and our run does not reproduce that. See the report for the discussion.

## Repository contents

| File | Description |
|------|-------------|
| `PEFT_GLUE_Colab.ipynb` | Notebook that runs the full experiment (Colab or local GPU) |
| `peft_exp.py` | Library with model builders, training loop, resumable grid runner, LaTeX table and figure helpers |
| `GenAI_IIITDM2026.tex`, `references.bib` | Report source (ACM sigconf) |
| `peft_params_vs_score.pdf` | Figure: average score against trainable parameters |

## Quick start

```bash
pip install torch transformers==4.46.3 peft==0.22.0 datasets scikit-learn matplotlib pandas
```

Then open `PEFT_GLUE_Colab.ipynb` and run all cells. In Colab, choose a GPU runtime first.

The notebook has two modes, set by the `QUICK` flag:

| Mode | Tasks | Epochs | Train examples | LoRA ranks |
|------|-------|--------|----------------|------------|
| `QUICK = True` (used in the report) | RTE, MRPC | 3 | 2,000 | 1, 8 |
| `QUICK = False` | SST-2, MRPC, RTE, CoLA | full schedule | full | 1, 2, 4, 8, 16, 32 |

Results are written to a JSONL file, so an interrupted run **resumes** where it stopped.

## Setup used for the reported numbers

- GPU: NVIDIA GeForce RTX 5060 Laptop
- Python 3.11, PyTorch 2.11.0 (CUDA 12.8), Transformers 4.46.3, PEFT 0.22.0
- Batch size 32, max length 128, AdamW (weight decay 0.01), linear schedule with 6% warm-up, gradient clipping 1.0, fp16 mixed precision
- Learning rates (fixed, not tuned): full 2e-5; linear probe, BitFit and adapters 1e-3; LoRA 4e-4; (IA)^3 3e-3; prompt tuning 3e-2; prefix-tuning 1e-2

## Report

The report covers a literature review of about 30 papers, a three-axis taxonomy of PEFT methods (how trainable parameters enter the model, how the budget is sized and shared, how memory and serving are handled), and the experiment above.

## Acknowledgements

Built on [Hugging Face Transformers](https://github.com/huggingface/transformers) and [PEFT](https://github.com/huggingface/peft), using RoBERTa-base and the GLUE benchmark.

## Use of AI

Claude (Anthropic) helped draft the report text and the first version of the experiment code. The authors ran the experiments and reviewed and edited the text.
