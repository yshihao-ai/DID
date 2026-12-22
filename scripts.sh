# POP909 continuation | Train
CUDA_VISIBLE_DEVICES=2 python train.py --train_args_file train_args/did_Pop909_tiny.json

# POP909 continuation | Generate
CUDA_VISIBLE_DEVICES=2 python inference/infer.py --infer_args_file infer_args/did_Pop909_tiny.json

# POP909 continuation | Evaluate
CUDA_VISIBLE_DEVICES="" python smg_metric/eval.py \
  output/did_Pop909_tiny/checkpoint-7200/song_predict \
  output/did_Pop909_tiny/checkpoint-7200/song_answer \
  output/did_Pop909_tiny/checkpoint-7200/scores_32bars.json \
  --task continuation --max-bars 32


# POP909 accompaniment with PLAN | Train
CUDA_VISIBLE_DEVICES=2 python train.py --train_args_file train_args/did_Pop909_tiny_acc_plan.json

# POP909 accompaniment with PLAN | Generate
CUDA_VISIBLE_DEVICES=2 python inference/infer.py --infer_args_file infer_args/did_Pop909_tiny_acc_plan.json

# POP909 accompaniment with PLAN | Evaluate
CUDA_VISIBLE_DEVICES="" python smg_metric/eval.py \
  output/did_Pop909_tiny_acc_plan/checkpoint-5550/song_predict_full \
  output/did_Pop909_tiny_acc_plan/checkpoint-5550/song_answer_full \
  output/did_Pop909_tiny_acc_plan/checkpoint-5550/scores_32bars.json \
  --task accompaniment --max-bars 32


# POP909 chord conditioning with PLAN | Train
CUDA_VISIBLE_DEVICES=2 python train.py --train_args_file train_args/did_Pop909_tiny_chord_plan.json

# POP909 chord conditioning with PLAN | Generate
CUDA_VISIBLE_DEVICES=2 python inference/infer.py --infer_args_file infer_args/did_Pop909_tiny_chord_plan.json

# POP909 chord conditioning with PLAN | Evaluate
CUDA_VISIBLE_DEVICES="" python smg_metric/eval.py \
  output/did_Pop909_tiny_chord_plan/checkpoint-5550/song_predict_full \
  output/did_Pop909_tiny_chord_plan/checkpoint-5550/song_answer_full \
  output/did_Pop909_tiny_chord_plan/checkpoint-5550/scores_32bars.json \
  --task chord --max-bars 32


# POP909 accompaniment without PLAN | Train
CUDA_VISIBLE_DEVICES=2 python train.py --train_args_file train_args/did_Pop909_tiny_acc.json

# POP909 accompaniment without PLAN | Generate
CUDA_VISIBLE_DEVICES=2 python inference/infer.py --infer_args_file infer_args/did_Pop909_tiny_acc.json

# POP909 accompaniment without PLAN | Evaluate
CUDA_VISIBLE_DEVICES="" python smg_metric/eval.py \
  output/did_Pop909_tiny_acc/checkpoint-5550/song_predict_full \
  output/did_Pop909_tiny_acc/checkpoint-5550/song_answer_full \
  output/did_Pop909_tiny_acc/checkpoint-5550/scores_32bars.json \
  --task accompaniment --max-bars 32


# POP909 chord conditioning without PLAN | Train
CUDA_VISIBLE_DEVICES=2 python train.py --train_args_file train_args/did_Pop909_tiny_chord.json

# POP909 chord conditioning without PLAN | Generate
CUDA_VISIBLE_DEVICES=2 python inference/infer.py --infer_args_file infer_args/did_Pop909_tiny_chord.json

# POP909 chord conditioning without PLAN | Evaluate (replace STEP)
CUDA_VISIBLE_DEVICES="" python smg_metric/eval.py \
  output/did_Pop909_tiny_chord/checkpoint-STEP/song_predict_full \
  output/did_Pop909_tiny_chord/checkpoint-STEP/song_answer_full \
  output/did_Pop909_tiny_chord/checkpoint-STEP/scores_32bars.json \
  --task chord --max-bars 32


# POP1K7 continuation | Train
CUDA_VISIBLE_DEVICES=2 python train.py --train_args_file train_args/did_Pop1k7_tiny.json

# POP1K7 continuation | Generate
CUDA_VISIBLE_DEVICES=2 python inference/infer.py --infer_args_file infer_args/did_Pop1k7_tiny.json

# POP1K7 continuation | Evaluate
CUDA_VISIBLE_DEVICES="" python smg_metric/eval.py \
  output/did_Pop1k7_tiny/checkpoint-21300/song_predict \
  output/did_Pop1k7_tiny/checkpoint-21300/song_answer \
  output/did_Pop1k7_tiny/checkpoint-21300/scores_32bars.json \
  --task continuation --max-bars 32
