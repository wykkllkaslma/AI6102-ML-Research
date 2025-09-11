# =========================================================================================
# 0. 导入库
# =========================================================================================
import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.metrics import roc_auc_score

# =========================================================================================
# 1. 配置区域
# =========================================================================================
TRAIN_PATH = "/kaggle/input/jigsaw-agile-community-rules/train.csv"
TEST_PATH = "/kaggle/input/jigsaw-agile-community-rules/test.csv"
SUBMISSION_PATH = "submission.csv"

MAX_LENGTH = 256
BATCH_SIZE = 16
EPOCHS = 1
LEARNING_RATE = 2e-5

# 使用 Kaggle 上传模型的本地目录作为预训练权重
# 使用 Kaggle Model 作为预训练权重
MODEL_DIR = "/kaggle/input/distilbert-community/pytorch/default/1"

# =========================================================================================
# 2. 加载数据
# =========================================================================================
print("正在加载数据...")
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

# =========================================================================================
# 3. 数据预处理
# =========================================================================================
train_df['body'] = train_df['body'].fillna('')
train_df['rule'] = train_df['rule'].fillna('')
test_df['body'] = test_df['body'].fillna('')
test_df['rule'] = test_df['rule'].fillna('')

train_df['text'] = train_df['body'] + " [SEP] " + train_df['rule']
test_df['text'] = test_df['body'] + " [SEP] " + test_df['rule']

train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

# 重命名标签列
train_dataset = train_dataset.rename_column("rule_violation", "labels")

# =========================================================================================
# 4. 分词
# =========================================================================================
print("正在加载分词器...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=MAX_LENGTH)

print("正在对数据集进行分词...")
tokenized_train_dataset = train_dataset.map(tokenize_function, batched=True)
tokenized_test_dataset = test_dataset.map(tokenize_function, batched=True)

columns_to_remove = ['row_id', 'body', 'rule', 'subreddit', 
                     'positive_example_1', 'positive_example_2', 
                     'negative_example_1', 'negative_example_2', 'text']
tokenized_train_dataset = tokenized_train_dataset.remove_columns(
    [col for col in columns_to_remove if col in tokenized_train_dataset.column_names])
tokenized_test_dataset = tokenized_test_dataset.remove_columns(
    [col for col in columns_to_remove if col in tokenized_test_dataset.column_names])

tokenized_train_dataset.set_format("torch")
tokenized_test_dataset.set_format("torch")

# =========================================================================================
# 5. 加载模型（继续训练）
# =========================================================================================
print("正在加载模型...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, num_labels=2)

# =========================================================================================
# 6. 训练设置
# =========================================================================================
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=100,
    report_to="none",  # 不使用 wandb 等外部日志
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1]
    auc = roc_auc_score(labels, probs)
    return {"auc": auc}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train_dataset,
    compute_metrics=compute_metrics,
)

# =========================================================================================
# 7. 开始训练
# =========================================================================================
print("开始训练模型...")
trainer.train()
print("模型训练完成！")

# =========================================================================================
# 8. 预测并生成提交文件
# =========================================================================================
print("正在对测试集进行预测...")
predictions = trainer.predict(tokenized_test_dataset)
logits = predictions.predictions
probabilities = torch.softmax(torch.tensor(logits), dim=-1).numpy()
violation_probabilities = probabilities[:, 1]

submission_df = pd.DataFrame({
    'row_id': test_df['row_id'],
    'rule_violation': violation_probabilities
})

submission_df.to_csv(SUBMISSION_PATH, index=False)
print(f"任务完成！提交文件已保存至: {SUBMISSION_PATH}")
print(submission_df.head())