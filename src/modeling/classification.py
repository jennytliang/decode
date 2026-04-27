from src.modeling.helpers import *
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments, AutoTokenizer

LABEL_DESC = {
    3: {0: "deleted by user", 1: "partially modified by user", 2: "unmodified by user"},
    2: {0: "deleted by user", 1: "partially or unmodified by user"}
}
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

class TrainMetricsCallback(TrainerCallback):
    def __init__(self, trainer, train_dataset_full):
        self.trainer = trainer
        self.train_dataset_full = train_dataset_full
        self._running_extra_eval = False

    def on_evaluate(self, args, state, control, **kwargs):
        if self._running_extra_eval:
            return control

        try:
            self._running_extra_eval = True
            self.trainer.log(self.trainer.evaluate(eval_dataset=self.train_dataset_full, metric_key_prefix="train"))
        finally:
            self._running_extra_eval = False

        return control

# compute metrics for both macro average and per class
def compute_metrics(eval_pred):
    preds, labels = eval_pred
    pred_ids = preds.argmax(-1)

    metrics = {
        "accuracy": accuracy_score(labels, pred_ids),
        "precision_macro": precision_score(labels, pred_ids, average="macro", zero_division=0),
        "recall_macro": recall_score(labels, pred_ids, average="macro", zero_division=0),
        "f1_macro": f1_score(labels, pred_ids, average="macro", zero_division=0),
    }

    precision_per_class = precision_score(labels, pred_ids, average=None, zero_division=0)
    recall_per_class = recall_score(labels, pred_ids, average=None, zero_division=0)
    f1_per_class = f1_score(labels, pred_ids, average=None, zero_division=0)

    for i, (p, r, f1) in enumerate(zip(precision_per_class, recall_per_class, f1_per_class)):
        metrics[f"precision_class_{i}"] = p
        metrics[f"recall_class_{i}"] = r
        metrics[f"f1_class_{i}"] = f1

    return metrics

# return a model and related tokenizer
def create_model_and_tokenizer(
    model_name,
    use_lora=False,
    lora_r=8,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=None,
    num_labels=3,
    id2label=None,
    label2id=None,
    num_extra_completions=0
):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    extra_tokens = ["<|PREFIX|>", "<|SUFFIX|>"] + [f"<|COMPLETION_{i}|>" for i in range(num_extra_completions + 1)]
    tokenizer.add_special_tokens({"additional_special_tokens": extra_tokens})

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id
    )

    if use_lora:
        model = get_peft_model(
            model,
            LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                task_type=TaskType.SEQ_CLS
            )
        )
        model.print_trainable_parameters()

    model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id

    return model, tokenizer

# take in any number of extra inputs
def build_classification_input(row, num_extra_completions):
    parts = [f"<|PREFIX|>{row[PREFIX_COLUMN]}", f"<|COMPLETION_0|>{row[PREV_COLUMN]}"]

    if num_extra_completions > 0:
        edits = row[EXTRA_COMPLETIONS_COLUMN]
        for i, e in enumerate(edits[:num_extra_completions], start=1):
            if e == "":
                e = "<EDIT DELETED>"
            parts.append(f"<|COMPLETION_{i}|>{e}")

    parts.append(f"<|SUFFIX|>{row[SUFFIX_COLUMN]}")
    return "".join(parts)

def preprocess_classification(row, tokenizer, max_length, num_extra_completions):
    text = build_classification_input(row, num_extra_completions)
    tok = tokenizer(text, truncation=True, max_length=max_length, padding="max_length")
    tok["labels"] = int(row[LABEL_COLUMN])
    return tok

def create_raw_dataset(overfit_check, num_extra_completions=0, remove_obvious_trajectories=False):
    ds = load_dataset("json", data_files={"val": VAL_DATASET_FILE, "train": TRAIN_DATASET_FILE})

    if remove_obvious_trajectories:
        ds = ds.filter(lambda x: (
            int(x[LABEL_COLUMN]) != 0
            or (int(x[LABEL_COLUMN]) == 0 and "" not in x[EXTRA_COMPLETIONS_COLUMN][:num_extra_completions])
        ))

    if overfit_check:
        ds["train"] = ds["train"].select(range(3))
        ds["val"] = ds["train"]

    return ds

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-Coder-3B")
    parser.add_argument("--experiment_name", type=str, required=True)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--micro_batch_size", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--overfit_check", action="store_true")
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--num_extra_completions", type=int, default=0)
    parser.add_argument("--num_labels", type=int, default=3)
    parser.add_argument("--rebalance_train", action="store_true")
    parser.add_argument("--remove_obvious_trajectories", action="store_true")
    args = parser.parse_args()

    EXPERIMENT_NAME = args.experiment_name
    MODEL_NAME = args.model_name
    OUTPUT_DIR = f"/data/user_data/{USER}/modeling-experiments/data/experiment_{EXPERIMENT_NAME}"
    MAX_LENGTH = args.max_length
    LR = args.lr
    EPOCHS = args.epochs
    BATCH_SIZE = args.batch_size
    MICRO_BATCH_SIZE = args.micro_batch_size
    WARMUP_RATIO = args.warmup_ratio
    WEIGHT_DECAY = args.weight_decay
    RESUME_FROM_CHECKPOINT = os.path.isdir(OUTPUT_DIR) and len(os.listdir(OUTPUT_DIR)) > 0
    OVERFIT_CHECK = True if args.overfit_check else False
    USE_LORA = True if args.use_lora else False
    LORA_R = args.lora_r
    LORA_ALPHA = args.lora_alpha
    LORA_DROPOUT = args.lora_dropout
    NUM_EXTRA_COMPLETIONS = max(0, int(args.num_extra_completions))
    NUM_LABELS = int(args.num_labels)
    REBALANCE_TRAIN = True if args.rebalance_train else False
    REMOVE_OBVIOUS_TRAJECTORIES = True if args.remove_obvious_trajectories else False

    # initialize wandb
    wandb.login(key=config.WANDB_KEY)
    run = wandb.init(project=f"code_edits_classification_{NUM_LABELS}labels_final", name=EXPERIMENT_NAME)

    # load the model, tokenizer for training
    model, tokenizer = create_model_and_tokenizer(
        MODEL_NAME,
        use_lora=USE_LORA,
        lora_r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        num_labels=NUM_LABELS,
        id2label=LABEL_DESC[NUM_LABELS],
        label2id={v: k for k, v in LABEL_DESC[NUM_LABELS].items()},
        num_extra_completions=NUM_EXTRA_COMPLETIONS
    )

    # load the datasets for generation
    ds = create_raw_dataset(
        OVERFIT_CHECK,
        num_extra_completions=NUM_EXTRA_COMPLETIONS,
        remove_obvious_trajectories=REMOVE_OBVIOUS_TRAJECTORIES
    )
    ds = ds.map(lambda x: remap_label(x, NUM_LABELS))
    ds["val"] = rebalance_dataset(ds["val"])
    ds["train_original"] = rebalance_dataset(ds["train"])
    if REBALANCE_TRAIN:
        ds["train"] = ds["train_original"]

    ds = ds.map(
        lambda x: preprocess_classification(x, tokenizer, MAX_LENGTH, NUM_EXTRA_COMPLETIONS),
        remove_columns=ds["train"].column_names
    )
    ds.set_format(type="torch")

    # set training arguments
    args_train = TrainingArguments(
        output_dir=OUTPUT_DIR,
        seed=SEED,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=LOGGING_STEPS,
        weight_decay=WEIGHT_DECAY,
        learning_rate=LR,
        bf16=True,
        metric_for_best_model="eval_f1_macro",
        report_to="wandb",
        run_name=EXPERIMENT_NAME,
        greater_is_better=True,
        load_best_model_at_end=True,
        save_total_limit=SAVE_TOTAL_LIMIT,
        per_device_train_batch_size=MICRO_BATCH_SIZE,
        per_device_eval_batch_size=MICRO_BATCH_SIZE,
        gradient_accumulation_steps=BATCH_SIZE // MICRO_BATCH_SIZE,
        num_train_epochs=EPOCHS,
        warmup_ratio=WARMUP_RATIO,
        remove_unused_columns=True
    )
    trainer = Trainer(
        model=model,
        args=args_train,
        train_dataset=ds["train"],
        eval_dataset=ds["val"],
        processing_class=tokenizer,
        compute_metrics=compute_metrics
    )
    trainer.add_callback(TrainMetricsCallback(trainer, ds["train_original"]))

    print("training model:")
    trainer.train(resume_from_checkpoint=RESUME_FROM_CHECKPOINT)
    trainer.save_model(OUTPUT_DIR)

    print("evaluating best model:")
    print(trainer.evaluate(eval_dataset=ds["val"], metric_key_prefix="eval"))

    run.finish()
    print("done!")