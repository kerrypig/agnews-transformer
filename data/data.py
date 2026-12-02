import datasets
from datasets import load_dataset
from datasets import load_dataset_builder
from datasets import get_dataset_split_names
from datasets import get_dataset_config_names
import html
from sklearn.model_selection import train_test_split
from data.agnews_tokenizer import build_vocab, collatc_fn
from torch.utils.data import DataLoader



# ds_train = load_dataset("fancyzhx/ag_news", split="train")
#
# ds_builder = load_dataset_builder("fancyzhx/ag_news")
#
# configs = get_dataset_config_names("fancyzhx/ag_news")
#
# print(ds_builder.info.features)
# {'text': Value('string'), 'label': ClassLabel(names=['World', 'Sports', 'Business', 'Sci/Tech'])}
#
# print(get_dataset_split_names( "fancyzhx/ag_news" ))
# ['train', 'test']
#
# print(ds_train)
# Dataset({
#     features: ['text', 'label'],
#     num_rows: 120000
# })
#
# print(configs)
# ['default']

#修改
# ds_train = load_dataset("fancyzhx/ag_news", split="train")
# ds_test = load_dataset("fancyzhx/ag_news", split="test")
# print(ds_train[:5])

# ds_train = {
#     "text": [
#         "Hello   World",  # 第一条
#         "hello world",    # 规范化后与第一条重复
#         "Sports news",    # 独立文本
#         "None",
#         None,
#         ""
#     ],
#     "label": [0, 0, 1, 1, 1, 1],
# }
#
# ds_train = datasets.Dataset.from_dict(ds_train)

def normalize(example):
    # 转小写，html转义
    normalized = " ".join(
        html.unescape(str(example["text"])).lower().split()
    )
    return {"normalized": normalized}

def preprocess(ds, ds_test):
    def _notext(example):
        return example["text"] is not None

    def _nonorm(example):
        return example["normalized"] != ""
    def _add_original_id(example, index):
        return {"original_id": index}

    if "original_id" not in ds.column_names:
        ds = ds.map(_add_original_id, with_indices=True)

    # filter 的判断函数返回 True 时保留该记录！！！！ 否则删掉喵
    ds = ds.filter(_notext)
    ds = ds.map(normalize)
    ds = ds.filter(_nonorm)

    # 检查训练集和测试集的文本重叠
    test_texts = set()
    for example in ds_test:
        if example["text"] is not None:
            test_texts.add(normalize(example)["normalized"])

    # 每次检查一条训练记录，train会被过滤掉 iff 整条规范化文本出现在test中
    # 避免“开卷考试”的问题
    def _keep_train_row(example):
        return example["normalized"] not in test_texts

    before = len(ds)
    ds = ds.filter(_keep_train_row)
    print("Removed train/test overlaps:", before - len(ds))

    # 把训练集中相同文本但标签不同的记录整组删掉
    labels_by_text = {}
    for row in ds:
        text = row["normalized"]
        if text not in labels_by_text:
            labels_by_text[text] = set()
        labels_by_text[text].add(row["label"])

    conflict_texts = {
        text for text, labels in labels_by_text.items() if len(labels) > 1
    }

    def _keep_consistent_row(row):
        return row["normalized"] not in conflict_texts

    before = len(ds)
    ds = ds.filter(_keep_consistent_row)
    print("Conflicting text groups:", len(conflict_texts))
    print("Rows removed for label conflicts:", before - len(ds))

    # 删掉同标签的重复记录，每组只保留原始顺序里的第一条
    first_id = {}
    # 这个是记录每一条文本最早的原始行号
    for row in ds:
        text = row["normalized"]
        row_id = row["original_id"]
        if text not in first_id or row_id < first_id[text]:
            first_id[text] = row_id

    # 过滤重复
    def _is_first_row(row):
        return row["original_id"] == first_id[row["normalized"]]

    before = len(ds)
    ds = ds.filter(_is_first_row)
    print("Rows removed as same-label duplicates:", before - len(ds))
    return ds


# 90% 训练集和 10% 验证集（默认设置）
# 做实验的时候想要更改在这里改就行了uwu
def data_split(cleaned_train):
    train_positions, val_positions = train_test_split(
        range(len(cleaned_train)),
        # original_id 会自动保留
        test_size=0.10,
        random_state=42,
        shuffle=True,
        stratify=list(cleaned_train["label"]),
    )

    train = cleaned_train.select(train_positions)
    val = cleaned_train.select(val_positions)
    return train, val


def getData():
    ds_train = load_dataset("fancyzhx/ag_news", split="train")
    ds_test = load_dataset("fancyzhx/ag_news", split="test")

    cleaned_train = preprocess(ds_train, ds_test)
    ds_train, ds_val = data_split(cleaned_train)

    print("Train:", len(ds_train),
          "Validation:", len(ds_val),
          "Test:", len(ds_test))

    return ds_train, ds_val, ds_test

#
# cleaned_train = preprocess(ds_train, ds_test)
# ds_train, ds_val = data_split(cleaned_train)
# print("Train:", len(ds_train), "Validation:", len(ds_val), "Test:", len(ds_test))
# train_vocab = build_vocab(ds_train["text"])
# train_loader = DataLoader(ds_train, batch_size=32, shuffle=True)
# # print(next(iter(train_loader)))
# token_ids, labels = collatc_fn(next(iter(train_loader)),train_vocab)
# print(f"id shape :{token_ids.shape}, labels shape :{labels.shape}")
# # ds_train = preprocess(ds_train, ds_test)
# # print(ds_train.to_dict())
