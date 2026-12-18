# MiniGPT Stage 4 Results

## Training run

CUDA and MPS were unavailable, so I ran the complete `tiny` preset on CPU. The
TinyShakespeare text was prepared with the existing character tokenizer and 90/10
split. Training used seed 1337, 2,000 optimizer steps, the tiny YAML batch size,
context length, AdamW settings, linear warmup, cosine decay, gradient clipping, and
the configured evaluation interval. The fallback run was executed with a temporary
inline driver because the reusable Stage 3 `minigpt.train` module has not been added.

| Model | Dataset | Steps | Final train loss | Final validation loss | Perplexity | Elapsed | Throughput |
|---|---|---:|---:|---:|---:|---:|---:|
| tiny | TinyShakespeare, char | 2,000 | 1.810759 | 1.923876 | 6.847450 | 153.277 s | 53,445.60 tokens/s |

Hardware was an Apple M4 Pro MacBook Pro, arm64, running PyTorch 2.15.0 on CPU.
CUDA and MPS were both unavailable. Throughput is total training tokens
(`2000 × 32 × 128`) divided by elapsed wall-clock time, including periodic
validation.

The validation loss improved throughout the measured run and was still falling at
step 2,000. The run did not reach the small-config target of 1.65; the result is
from the smaller tiny model and is not a substitute for a full small run.

![Measured tiny training and validation loss](../docs/loss_curve.png)

The raw measurements are in [`../logs/metrics.csv`](../logs/metrics.csv). The best
validation step in this run was 2,000.

## Generated samples

All samples use the saved tiny checkpoint, prompt `ROMEO:`, 300 new tokens, top-k
40, top-p 1.0, and seed 1337.

### Temperature 0.5

```text
ROMEO:
I so be thuse ploress give the are sond
For most for her he with my they hour breace.

PELINTES:
Is come by hing sir, the seee.

AUFIS:
And the may the a the make to mut ward of the mides
And their compert and I lave the and may the sond
The thou the son the so should their and so the are
To most t
```

### Temperature 0.8

```text
ROMEO:
I it you--usen you sue doo-morrit thee
They a shall he had the'e more my moseld.

MENEE O:
Nome of the compe the cordy: yell my may be me
This geart and you, me not and is of of You mides
shall him compe, and him and the and may the honge the kit-theseon of whe shoult,
Which very virsty coummion's
```

### Temperature 1.0

```text
ROMEO:
I it you-
Nor plordsst Rome of a lorke,
For mose for deard, wher my, any I sall.

MENEE ELINTUS:
Iseceamesy windly, ly deeet my mardim's with not a nown:
Ak, me not an the or of par mides
shall him compe, ang him prowe inted
The this ongrer'd kit-theseon of whose ove,
Butighaves of fatercoum, hip r
```

## Ablation experiments

Each setting received the same 30 optimizer steps, batch size 8, seed 1337, and
five validation batches, using the tiny config as the baseline. One model setting
changed per comparison. These runs are intentionally short and show early loss
behavior, not converged model quality.

| Factor | Baseline | Baseline val loss | Variant | Variant val loss | Difference |
|---|---:|---:|---:|---:|---:|
| Layers | 4 | 2.905149 | 2 | 2.916229 | +0.011080 |
| Heads | 4 | 2.905149 | 2 | 2.904476 | -0.000673 |
| Embedding width | 128 | 2.905149 | 64 | 3.341615 | +0.436466 |
| Context length | 128 | 2.905149 | 64 | 2.939587 | +0.034438 |
| Dropout | 0.1 | 2.905149 | 0.0 | 2.897494 | -0.007655 |

The 64-dimension model had the largest early loss increase. The layer, head,
context, and dropout changes produced much smaller differences at this budget. The
dropout result is not evidence that removing dropout improves the converged model;
all comparisons stopped after only 30 steps. Full measurements are in
[`ablations.csv`](ablations.csv).

![Measured ablation validation losses](../docs/ablations.png)

## Small run status

The requested full `small` training was not run: this machine has no GPU, and the
project does not yet contain `minigpt.train` or a reusable training/evaluation
entry point. After Stage 3 provides that module, the Colab command is:

```bash
python scripts/prepare_data.py --input data/raw/input.txt --tokenizer char
python -m minigpt.train --config configs/small.yaml
python scripts/plot_metrics.py --input logs/metrics.csv --output docs/loss_curve.png
python -m minigpt.generate --checkpoint checkpoints/best.pt --prompt 'ROMEO:' \
  --max_new_tokens 300 --temperature 0.8 --top_k 40 --top_p 1.0 --seed 1337
```

For resume from mounted Drive, pass its checkpoint path:

```bash
python -m minigpt.train --config configs/small.yaml \
  --resume /content/drive/MyDrive/minigpt/small_last.pt
```
