# DID: 2D Autoregressive Modeling with a Decoder-in-Decoder Architecture for Symbolic Music Generation

**Accepted at ICLR 2027** · [Paper (PDF)](docs/DID.pdf) · [Method](#method) · [Data preparation](#data-preparation) · [Training](#training) · [Inference](#inference) · [Evaluation](#evaluation)

This repository contains the official implementation of **DID**, a **2D autoregressive framework for symbolic music generation**. Its Decoder-in-Decoder architecture models music along two axes. The time decoder advances across bars, and the note decoder generates events within each bar. Both the length of the piece and the number of events per bar can vary.

For conditional generation, DID predicts **Harmonic Plan** events that guide the notes that follow. The same architecture supports music continuation, chord-conditioned piano generation, and accompaniment generation.

[![DID architecture showing bar embeddings, the time and note decoders, Harmonic Plan events, and inputs for three generation tasks](docs/did-architecture.png)](docs/did-architecture.png)

*Figure 2 from the [paper](docs/DID.pdf). The time decoder runs horizontally across bars. The note decoder runs vertically within each bar.*

## Method

### 2D autoregressive modeling

A single bar can contain a held chord or a dense run of notes. In DID, both occupy one step on the time axis. The **time decoder** updates a running musical history from bar summaries. At each time step, the **note decoder** uses that context to predict compound events one by one until it emits a stop event. A **bar encoder** pools the completed events into a summary for subsequent time steps.

### Harmonic planning

For chord-conditioned piano generation and accompaniment, DID inserts **Harmonic Plan** events between the supplied conditions and the target notes. For each planned quarter-note region, the note decoder first predicts a bass pitch class and then a set of pitch classes relative to that bass. The plan guides the harmony while leaving the exact register, voicing, and rhythm to the note decoder.

In panel (c), the bass is C and the set `{0, 3, 5}` gives the intervals in semitones above it. The resulting pitch classes are C, E♭, and F. The decoder can place those notes in different octaves and at different times within the beat.

## Supported tasks

| Task | Dataset | Input | Evaluation window |
| --- | --- | --- | --- |
| Music continuation | POP1k7 and POP909 | 4 prompt bars | 28 generated bars after the prompt |
| Chord-conditioned piano generation | POP909 | Chord progression | 32 bars |
| Accompaniment generation | POP909 | Melody and chords | 32 bars |

In the paper's continuation experiments, DID achieved the highest average score among the compared systems on both POP1k7 and POP909. On POP909 accompaniment, DID achieved the highest chord accuracy and average score. See Tables 1 and 2 for the individual metrics.

## Updates

**[Revised paper (PDF)](docs/DID.pdf) · Table 3(a).** Five evaluators rated six versions of 12 POP909 pieces. The original accompaniment averages included two pieces selected for extra listening (IDs 283 and 346). We excluded both pieces for all five systems in the table and recomputed the means and 95% confidence intervals over the remaining ten pieces.

DID retains the highest mean on five of the six criteria. For harmony, DID and WholeSongGen tie for second (3.02), behind D3PIA (3.14). The continuation results in Table 3(b) are unchanged.

## Repository structure

```text
component/             data loading, collation, arguments, and callbacks
data_representation/   MIDI-to-event preprocessing pipeline
dataset/               MIDI archive, annotations, song splits, and POP909 exclusions
docs/                  revised paper (DID.pdf) and architecture figure
infer_args/            inference configurations for each task
inference/             generation, decoding, and MIDI utilities
llm_config/did/        tokenizer and base model configuration
musicmodel/            DID model implementation
smg_metric/            objective evaluation metrics
train_args/            training configurations for each task
vocab/                 event vocabularies
train.py               training entry point
preprocess.sh          preprocessing pipeline
scripts.sh             training, inference, and evaluation commands
```

The repository includes the MIDI data, annotations, split metadata, and vocabularies. Train a model or provide a compatible DID checkpoint before inference. [scripts.sh](scripts.sh) lists commands for all six configurations, including both conditional tasks with and without Harmonic Plan events.

## Environment

The preprocessing pipeline was verified on Linux with Python 3.11. Run the commands from the project root.

```bash
conda create -n did python=3.11 -y
conda activate did
pip install -r requirements.txt

cd smg_metric
pip install -e ".[dev,torch]"
cd ..
```

The training configurations enable BF16. Use a GPU with BF16 support and a compatible CUDA build of PyTorch. The reference environment used PyTorch 2.9.0.

## Data preparation

Extract [DID-MIDI.zip](dataset/DID-MIDI.zip) once from the project root. The archive already contains the `dataset/MIDI_dataset/` path and includes the POP909 beat and chord annotations. No separate dataset download is required.

```bash
# Optional integrity check on Linux
sha256sum -c dataset/DID-MIDI.zip.sha256

# Extract both datasets
python -m zipfile -e dataset/DID-MIDI.zip .
```

Run the command for each dataset you need. POP909 supports all three tasks.

```bash
bash preprocess.sh Pop1k7
bash preprocess.sh Pop909
```

The script converts MIDI files into compound events, builds the vocabulary, and writes indexed songs under `dataset/represented_data/tuneidx/`. Training and inference read the supplied splits from `dataset/metadata/`. See the [dataset guide](dataset/README.md) for expected counts, sources, and licenses.

## Training

Each experiment uses a JSON file in `train_args/`. Choose one command for the task you want to train. If copying commands from [scripts.sh](scripts.sh), set `CUDA_VISIBLE_DEVICES` to an available GPU on your machine.

```bash
# Music continuation
python train.py --train_args_file train_args/did_Pop909_tiny.json
python train.py --train_args_file train_args/did_Pop1k7_tiny.json

# Chord-conditioned piano generation with Harmonic Plan
python train.py --train_args_file train_args/did_Pop909_tiny_chord_plan.json

# Accompaniment generation with Harmonic Plan
python train.py --train_args_file train_args/did_Pop909_tiny_acc_plan.json
```

The paper configuration uses 5-layer time and note decoders with hidden size 384 and 6 attention heads. The bar encoder, and the condition encoder used for conditional tasks, each contain 2 layers. Training uses AdamW with a learning rate of $2\times10^{-4}$, cosine decay, a 0.1 warmup ratio, and an effective batch size of 16.

## Inference

The supplied configurations use `checkpoint-latest` to select the highest numbered checkpoint in the corresponding training directory. To use a specific checkpoint, set `model_name_or_path` in the inference JSON to its directory. Run the command that matches the training configuration.

```bash
# Music continuation
python inference/infer.py --infer_args_file infer_args/did_Pop909_tiny.json
python inference/infer.py --infer_args_file infer_args/did_Pop1k7_tiny.json

# Chord-conditioned piano generation
python inference/infer.py --infer_args_file infer_args/did_Pop909_tiny_chord_plan.json

# Accompaniment generation
python inference/infer.py --infer_args_file infer_args/did_Pop909_tiny_acc_plan.json
```

Generation uses grammar-constrained sampling so that only fields valid for the current event type are active. Sampling parameters can be adjusted independently for event type, beat, chord, pitch, duration, velocity, instrument, tempo, and Harmonic Plan fields in the inference JSON files.

## Evaluation

Inference uses the test split and writes both predictions and decoded references under `output/`. Use `song_predict/` and `song_answer/` for continuation, or `song_predict_full/` and `song_answer_full/` for conditional tasks.

| Task | Reported metrics |
| --- | --- |
| Continuation | Pitch-class entropy similarity (SimPCE), chroma similarity (SimChr), groove similarity (SimGrv), pitch distribution similarity (PD), scale consistency similarity (SimSC) |
| Chord-conditioned piano generation | Chord accuracy (CA), chord similarity (CS) |
| Accompaniment generation | Chord accuracy (CA), chord similarity (CS), onset similarity (OS) |

For example, evaluate POP909 continuation at checkpoint 7200 with the following command. Adjust `run` to match the directory created by inference. In [scripts.sh](scripts.sh), replace `checkpoint-STEP` with the actual checkpoint directory for chord conditioning without a plan.

```bash
run=output/did_Pop909_tiny/checkpoint-7200
python smg_metric/eval.py "$run/song_predict" "$run/song_answer" \
  "$run/scores_32bars.json" --task continuation --max-bars 32
```

The evaluator trims predictions and references to the first 32 bars. It prints a percentage table and saves per-song scores and aggregate statistics on a 0–1 scale in JSON.

## Experimental scope

The paper compares DID with event-based and sequence-based systems. It examines how continuation quality changes with length, how generated parts follow the supplied chords and melody, and how Harmonic Plan events and the condition encoder affect generation. The attention analysis traces how the note decoder uses the supplied chords and predicted plans.

## Citation

If you use DID in your research, please cite [**DID: 2D Autoregressive Modeling with a Decoder-in-Decoder Architecture for Symbolic Music Generation**](docs/DID.pdf), *International Conference on Learning Representations (ICLR)*, 2027.
