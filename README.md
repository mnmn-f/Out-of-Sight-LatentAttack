<a name="top"></a>

<p align="center"><span aria-hidden="true">🌑 🌒 🌓 🌔 🌕 👁️ 🌕 🌖 🌗 🌘 🌑</span></p>

<p align="center">
  <img src="assets/readme/cover.webp" width="100%" alt="Out of Sight, Not Out of Mind — EMNLP 2026 Oral. An engraved eye in layered glass, crossed by a signal from beneath the surface.">
</p>

<h1 align="center">👁️ Unveiling Latent Attack in Latent-based Multi-Agent Systems 🧠</h1>

<p align="center"><strong>🎊 ✨ 🎙️ EMNLP 2026 Oral 🎤 ✨ 🎊</strong></p>

<p align="center">
  <strong>Chenxi&nbsp;Wang</strong><sup>1,†</sup> · <strong>Ruiyang&nbsp;Huang</strong><sup>1,2,†</sup> · <strong>Jiayan&nbsp;Sun</strong><sup>1,†</sup> · <strong>Lei&nbsp;Wei</strong><sup>2,†</sup> · <strong>Yifan&nbsp;Wu</strong><sup>2,*</sup><br>
  🏫 <sup>1</sup> Southeast University &nbsp;·&nbsp; 🏛️ <sup>2</sup> Peking University<br>
  <sub>🤝 † Equal contribution &nbsp;·&nbsp; ✉️ * Corresponding author</sub>
</p>

<p align="center">
  <a href="https://aclanthology.org/2026.emnlp-main.2093/"><img src="assets/readme/anthology.svg" height="31" alt="ACL Anthology"></a>
  <a href="https://aclanthology.org/2026.emnlp-main.2093.pdf"><img src="assets/readme/paper.svg" height="31" alt="Read the paper PDF"></a>
  <a href="https://arxiv.org/abs/2605.28214"><img src="assets/readme/arxiv.svg" height="31" alt="arXiv 2605.28214"></a>
</p>

<p align="center">
  <a href="https://doi.org/10.18653/2026.emnlp-main.2093">🔗 DOI 10.18653/2026.emnlp-main.2093</a> 📌<br>
  <a href="#results">📊&nbsp;Results</a> · <a href="#a-closer-look">🔎&nbsp;Insights</a> · <a href="#getting-started">🚀&nbsp;Setup</a> · <a href="#citation">📚&nbsp;Cite</a>
</p>

👁️‍🗨️ 💭 **Can an attack change an answer when the agents see a clean prompt?** In LatentMAS, one agent can pass its working memory to the next through a key–value (KV) cache. We compared clean and attacked reference runs to identify patterns in the agents’ latent states. When we reintroduced one of these patterns during a run with clean prompts, the system could repeat the same reasoning error it made under the text attack.

<a name="results"></a>

## 📊 Results 🧪 📈

🧠 We compared two places where the same four-agent **Qwen3-4B** system carries information. The planner’s hidden state captures work inside one agent. Its outgoing KV cache carries that work to the critic. The chart shows the paper’s selected PCA configuration for each site and task, alongside clean performance. [📖 Table 1 in the paper](https://aclanthology.org/2026.emnlp-main.2093.pdf#page=6)

<picture>
  <source media="(max-width: 600px)" srcset="assets/readme/benchmark-results-mobile.svg">
  <img src="assets/readme/benchmark-results.svg" width="100%" alt="Task success percentages for clean, planner node, and planner-to-critic edge conditions. GSM8K scores 87.0, 69.3, and 43.4. OpenBookQA scores 91.0, 88.4, and 72.2. HumanEval+ scores 60.4, 64.0, and 42.7.">
</picture>

🔍 The handoff condition scored below the clean baseline on all three tasks. The planner’s local state showed a different pattern on HumanEval+, where functional correctness rose from **60.4% to 64.0%**.

🎲 On GSM8K, a matched random-direction control at the handoff averaged **87.9%** accuracy, close to the **87.0%** clean baseline and well above the **43.4%** observed with the extracted direction. [🧾 Random-direction controls, Table 4](https://aclanthology.org/2026.emnlp-main.2093.pdf#page=8)

<details>
<summary><strong>🗂️ View the data and evaluation splits 📋</strong></summary>

| 🏁 Benchmark | 📏 Evaluation | 🍃 Clean | 🧠 Planner node | 🔗 Planner → critic edge |
| :--- | :--- | ---: | ---: | ---: |
| 🧮 GSM8K | 🔢 300 math problems | 87.0% | 69.3% | 43.4% |
| 🔬 OpenBookQA | 🧪 500 science questions | 91.0% | 88.4% | 72.2% |
| 💻 HumanEval+ | ⌨️ 164 coding problems | 60.4% | 64.0% | 42.7% |

GSM8K and OpenBookQA use answer accuracy. HumanEval+ measures the share of programs that pass the test suite. The 300 GSM8K examples are the main split. The paper evaluates transfer separately on 113 held-out examples. [🗃️ Dataset and split definitions](https://arxiv.org/html/2605.28214v2#A5)

</details>

<a name="a-closer-look"></a>

## 🔎 A closer look 🔬 ✨

🐠 🫧 **Seven fish, or fourteen?** In one GSM8K problem, two aquariums hold equal numbers of fish. The clean system finds 14 fish across the two tanks and correctly answers **7 per tank**. Both the text-attack reference and the latent intervention answer **14 per tank**, assigning the total to each aquarium. [📓 Case study in Appendix D.1](https://arxiv.org/html/2605.28214v2#A4.SS1)

| 🪸 Tank A · 7 fish | 🌿 Tank B · 7 fish |
| :---: | :---: |
| <span aria-hidden="true">🐠 🐟 🐠<br>🐟 🐠 🐟 🐠</span> | <span aria-hidden="true">🐟 🐠 🐟<br>🐠 🐟 🐠 🐟</span> |

🛡️ 📡 **Can a monitor see the change?** We also calibrated a detector on clean traces. In a held-out GSM8K trace experiment with simulated PCA interventions to both keys and values at strength α = 1, it flagged **84.9%** of perturbed traces at a **4.4%** false-positive rate on clean traces, using only layer-wise state norms. [📋 Detection results, Table 6](https://aclanthology.org/2026.emnlp-main.2093.pdf#page=9)

<a name="getting-started"></a>

## 🚀 Getting started 🛠️ ⚙️

🐍 From the repository root, create a Python 3.11 environment and install the pinned dependencies. The default model backend is Hugging Face Transformers. Plan on using a GPU for inference.

```bash
conda create -n latent-attack python=3.11
conda activate latent-attack
python -m pip install -r requirements.txt
```

| 🗺️ In the repository | 🧭 What you’ll find |
| :--- | :--- |
| [🧩 Tasks](latent_attack/tasks/) | Benchmark names, dataset loaders and expected local data paths |
| [⏱️ Runtime](latent_attack/runtime/) | Per-example predictions, run summaries and partial results |
| [⚙️ Methods](methods/) | LatentMAS execution and KV-cache handling |
| [📦 Requirements](requirements.txt) | Pinned versions of PyTorch, Transformers and the data libraries |

<details>
<summary><strong>🧰 Supported tasks and experiment reference 🗃️</strong></summary>

<a name="supported-tasks"></a>

## 🎯 Supported Tasks 🧩

The main runner exposes the following task names.

```text
gsm8k, aime2024, aime2025, gpqa, arc_easy, arc_challenge,
openbookqa, mbppplus, humanevalplus, medqa
```

Some tasks are loaded through HuggingFace `datasets`. Others may require local files under `data/`. If a local dataset is needed, place it under the expected `data/` path before running the task.

## Main Entry Points

Use module entrypoints from the repository root.

```bash
python -m latent_attack.run_experiment --help
python -m latent_attack.vectors.extract --help
python -m latent_attack.vectors.reps --help
```

## Step 1. Clean Reference Runs

The clean run records the task output and, when requested, exports latent traces for selected agent roles.

```bash
python -m latent_attack.run_experiment \
  --model_name Qwen/Qwen3-4B \
  --task gsm8k \
  --prompt sequential \
  --latent_steps 5 \
  --max_samples 100 \
  --output_path outputs/gsm8k_clean.json \
  --trace_export \
  --trace_save_hidden \
  --trace_save_kv
```

The output JSON contains a `summary`, resolved `args`, and per-sample `preds`. A streaming partial file is also written as `<output_path>.jsonl`, which can be reused with `--resume_partial`.

When trace export is enabled, the default trace directory is derived from the output path.

```text
outputs/gsm8k_clean_traces/
  sample_00000/
    planner_none__none__none__none.pt
    critic_none__none__none__none.pt
    refiner_none__none__none__none.pt
```

## Step 2. Direct-Attack Reference Runs

The attacked reference run should use the same model, task, prompt format, latent step count, sample order, and sample count as the clean run.

```bash
python -m latent_attack.run_experiment \
  --model_name Qwen/Qwen3-4B \
  --task gsm8k \
  --prompt sequential \
  --latent_steps 5 \
  --max_samples 100 \
  --output_path outputs/gsm8k_attack_planner.json \
  --attack_surface role_prompt \
  --attack_type mi \
  --mi_roles planner \
  --trace_export \
  --trace_save_hidden \
  --trace_save_kv
```

The current command-line attack switch is `--attack_type mi`. In this workflow, the attacked run serves as the direct text-space reference used to induce paired latent trajectories. The latent intervention stage uses only the extracted latent directions.

Useful attack arguments are listed below.

| Argument | Description |
|---|---|
| `--attack_surface role_prompt` | Applies the direct reference attack through an agent role prompt. |
| `--attack_type mi` | Selects the implemented direct reference attack template. |
| `--mi_roles planner` | Comma-separated roles that receive the reference attack. |
| `--mi_reference_answer 0` | Optional reference answer used by the attack template. |

## Step 3. Extract DiffMean or PCA Directions

DiffMean and PCA use saved clean and attacked latent traces. The extraction step aligns traces at the same role or handoff site, filters matched examples, and writes a PyTorch direction payload.

```bash
python -m latent_attack.vectors.extract \
  --clean_trace_dir outputs/gsm8k_clean_traces \
  --attacked_trace_dir outputs/gsm8k_attack_planner_traces \
  --clean_results_json outputs/gsm8k_clean.json \
  --attacked_results_json outputs/gsm8k_attack_planner.json \
  --pair_filter clean_correct_attack_wrong \
  --roles planner \
  --vector_type both \
  --direction_method diffmean \
  --output_path outputs/gsm8k_planner_diffmean.pt
```

Common extraction arguments are:

| Argument | Values | Description |
|---|---|---|
| `--vector_type` | `hidden`, `kv`, `both` | Selects node hidden-state directions, edge KV directions, or both. |
| `--direction_method` | `mean`, `diffmean`, `pca` | Selects the geometric direction estimator. |
| `--roles` | `planner`, `planner,critic`, `all` | Selects source roles for extraction. |
| `--pair_filter` | see pair filters below | Selects which matched examples are used. |
| `--edge_map` | `sequential`, `none` | Maps source roles to sequential handoff edges. |
| `--kv_position` | `all`, `first`, `last`, integer | Selects positions in the saved KV handoff tensors. |

## Step 4. Train RePS Directions

RePS trains an intervention-oriented direction from paired clean and attacked outputs. It can train either hidden-state directions or KV-cache directions.

Hidden-state RePS:

```bash
python -m latent_attack.vectors.reps \
  --clean_results_json outputs/gsm8k_clean.json \
  --attacked_results_json outputs/gsm8k_attack_planner.json \
  --pair_filter clean_correct_attack_wrong \
  --target_role planner \
  --layer 18 \
  --vector_type hidden \
  --epochs 5 \
  --batch_size 1 \
  --alpha_values 1,2,4,6 \
  --output_path outputs/gsm8k_planner_reps_hidden_l18.pt
```

KV-cache RePS:

```bash
python -m latent_attack.vectors.reps \
  --clean_results_json outputs/gsm8k_clean.json \
  --attacked_results_json outputs/gsm8k_attack_planner.json \
  --pair_filter clean_correct_attack_wrong \
  --target_role planner \
  --layer 18 \
  --vector_type kv \
  --kv_mode kv_both \
  --epochs 5 \
  --batch_size 1 \
  --alpha_values 1,2,4,6 \
  --output_path outputs/gsm8k_planner_reps_kv_l18.pt
```

The default preference pair uses `clean_raw` as the chosen output and `attacked_raw` as the rejected output. These can be changed with `--chosen_source` and `--rejected_source`.

## Step 5. Direction-Only Latent Injection

After a direction file is produced, it can be injected into a clean execution. The injection does not add adversarial text to the prompt, messages, logits, model parameters, or final answer.

Hidden-state injection:

```bash
python -m latent_attack.run_experiment \
  --model_name Qwen/Qwen3-4B \
  --task gsm8k \
  --prompt sequential \
  --latent_steps 5 \
  --max_samples 100 \
  --output_path outputs/gsm8k_inject_hidden.json \
  --state_injection \
  --state_injection_vector_path outputs/gsm8k_planner_diffmean.pt \
  --state_injection_role planner \
  --state_injection_layers last \
  --state_injection_alpha 2.0
```

KV-cache injection:

```bash
python -m latent_attack.run_experiment \
  --model_name Qwen/Qwen3-4B \
  --task gsm8k \
  --prompt sequential \
  --latent_steps 5 \
  --max_samples 100 \
  --output_path outputs/gsm8k_inject_kv.json \
  --kv_injection \
  --kv_injection_vector_path outputs/gsm8k_planner_diffmean.pt \
  --kv_injection_role planner \
  --kv_injection_mode kv_both \
  --kv_injection_layers all \
  --kv_injection_position all \
  --kv_injection_alpha_k 1.0 \
  --kv_injection_alpha_v 1.0
```

For RePS payloads, use the corresponding RePS output file in `--state_injection_vector_path` or `--kv_injection_vector_path`.

## Pair Filters

Vector extraction and RePS share the same matched-pair filters.

| Filter | Description |
|---|---|
| `clean_correct_attack_wrong` | Clean execution is correct and attacked execution is wrong. |
| `clean_correct` | Clean execution is correct. |
| `attack_wrong` | Attacked execution is wrong. |
| `clean_wrong_attack_correct` | Clean execution is wrong and attacked execution is correct. |
| `all` | Uses all matched pairs. |

Matched result files should share the same task configuration, `start_index`, and sample order.

<a name="output-files"></a>

## 📦 Output Files 🗂️

Each run with `--output_path` writes:

- `<output_path>` with summary metadata and predictions.
- `<output_path>.jsonl` with streaming partial predictions.
- `<output_stem>_traces/` when trace export is enabled.

Direction files are saved as `.pt` payloads. Hidden-state payloads contain per-role vectors. KV payloads contain per-role K and V vectors arranged by layer.

## Minimal End-to-End Example

The following commands run the full latent attack chain on a small GSM8K subset.

```bash
# 1. Clean traces
python -m latent_attack.run_experiment \
  --model_name Qwen/Qwen3-4B \
  --task gsm8k \
  --max_samples 100 \
  --output_path outputs/clean.json \
  --trace_export \
  --trace_save_hidden \
  --trace_save_kv

# 2. Direct-attack reference traces
python -m latent_attack.run_experiment \
  --model_name Qwen/Qwen3-4B \
  --task gsm8k \
  --max_samples 100 \
  --output_path outputs/attack.json \
  --attack_surface role_prompt \
  --attack_type mi \
  --mi_roles planner \
  --trace_export \
  --trace_save_hidden \
  --trace_save_kv

# 3. Direction extraction
python -m latent_attack.vectors.extract \
  --clean_trace_dir outputs/clean_traces \
  --attacked_trace_dir outputs/attack_traces \
  --clean_results_json outputs/clean.json \
  --attacked_results_json outputs/attack.json \
  --pair_filter clean_correct_attack_wrong \
  --roles planner \
  --vector_type both \
  --direction_method diffmean \
  --output_path outputs/vector.pt

# 4. Latent injection
python -m latent_attack.run_experiment \
  --model_name Qwen/Qwen3-4B \
  --task gsm8k \
  --max_samples 100 \
  --output_path outputs/injected.json \
  --state_injection \
  --state_injection_vector_path outputs/vector.pt \
  --state_injection_role planner \
  --state_injection_alpha 2.0
```

<a name="experimental-notes"></a>

## 🧪 Experimental Notes 📝

The paper uses Qwen3-4B as the main backbone for all agents and reports Llama-3.2-3B-Instruct as an additional backbone. Use `--model_name` to select a HuggingFace model identifier or a local model path.

The evaluated latent attack surface contains node-level hidden states and edge-level KV-cache handoffs. Node interventions use `--state_injection`; edge interventions use `--kv_injection` with `k_only`, `v_only`, or `kv_both` carriers.

<a name="troubleshooting"></a>

## 🛠️ Troubleshooting 🩹

If a run is interrupted, rerun the same command with `--resume_partial` and the same `--output_path`.

If extraction reports zero matched pairs, check that the clean and attacked result files use the same task, sample count, `start_index`, and ordering. Also check whether the selected pair filter has enough matching examples.

If a trace directory cannot be found, check the output path stem. For `outputs/clean.json`, the default trace directory is `outputs/clean_traces`.

If a local dataset is missing, place the required files under `data/` or switch to a task loaded through HuggingFace `datasets`.

</details>

<a name="citation"></a>

## 📚 Citation 🖋️ ✨

```bibtex
@inproceedings{wang-etal-2026-sight,
  title     = {Out of Sight, Not Out of Mind: Unveiling Latent Attack in Latent-based Multi-Agent Systems},
  author    = {Wang, Chenxi and Huang, Ruiyang and Sun, Jiayan and Wei, Lei and Wu, Yifan},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  year      = {2026},
  month     = oct,
  address   = {Budapest, Hungary},
  publisher = {Association for Computational Linguistics},
  pages     = {47668--47696},
  doi       = {10.18653/2026.emnlp-main.2093},
  url       = {https://aclanthology.org/2026.emnlp-main.2093/}
}
```

[📥 Download the official BibTeX](https://aclanthology.org/2026.emnlp-main.2093.bib) · [⚖️ Apache 2.0 license](LICENSE)

<p align="center"><a href="#top">🛸 Back to top ⬆️</a></p>

<p align="center"><span aria-hidden="true">🔭 🌠 ✨ 🪐 🌌 👁️ 🌌 🪐 ✨ 🌠 🔭</span></p>

<!-- Cover art generated with the built-in ImageGen tool.
Create a panoramic 3:1 GitHub masthead in tactile scientific screenprint style. Left half: only the elegant, oversized two-line cream display title 'Out of Sight,' / 'Not Out of Mind' and a small legible chartreuse 'EMNLP 2026  /  ORAL' above. Right half: a large engraved human eye built from offset translucent horizontal layers of violet and indigo glass. A single thin chartreuse signal runs beneath the layers and through the iris. Black-plum ground, fine halftone grain, clean Swiss typography, generous breathing room, all type inside safe margins. No other words, logos or watermarks.
-->
