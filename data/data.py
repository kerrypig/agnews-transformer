import datasets
from datasets import load_dataset
from datasets import load_dataset_builder
from datasets import get_dataset_split_names
from datasets import get_dataset_config_names
import html
from sklearn.model_selection import train_test_split
from agnews_tokenizer import build_vocab
from agnews_tokenizer import collatc_fn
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

ds_train = load_dataset("fancyzhx/ag_news", split="train")
ds_test = load_dataset("fancyzhx/ag_news", split="test")
print(ds_train[:5])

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

    # filter 的判断函数返回 True 时保留该记录。
    ds = ds.filter(_notext)
    ds = ds.map(normalize)
    ds = ds.filter(_nonorm)

    test_texts = set()
    for example in ds_test:
        if example["text"] is not None:
            test_texts.add(normalize(example)["normalized"])

    def _keep_train_row(example):
        return example["normalized"] not in test_texts

    before = len(ds)
    ds = ds.filter(_keep_train_row)
    print("Removed train/test overlaps:", before - len(ds))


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


    first_id = {}
    for row in ds:
        text = row["normalized"]
        row_id = row["original_id"]
        if text not in first_id or row_id < first_id[text]:
            first_id[text] = row_id

    def _is_first_row(row):
        return row["original_id"] == first_id[row["normalized"]]

    before = len(ds)
    ds = ds.filter(_is_first_row)
    print("Rows removed as same-label duplicates:", before - len(ds))
    return ds


def data_split(cleaned_train):
    train_positions, val_positions = train_test_split(
        range(len(cleaned_train)),
        test_size=0.10,
        random_state=42,
        shuffle=True,
        stratify=list(cleaned_train["label"]),
    )

    train = cleaned_train.select(train_positions)
    val = cleaned_train.select(val_positions)
    return train, val


cleaned_train = preprocess(ds_train, ds_test)
ds_train, ds_val = data_split(cleaned_train)
print("Train:", len(ds_train), "Validation:", len(ds_val), "Test:", len(ds_test))
train_vocab = build_vocab(ds_train["text"])
train_loader = DataLoader(ds_train, batch_size=32, shuffle=True)
# print(next(iter(train_loader)))
token_ids, labels = collatc_fn(next(iter(train_loader)),train_vocab)
print(f"id shape :{token_ids.shape}, labels shape :{labels.shape}")
# ds_train = preprocess(ds_train, ds_test)
# print(ds_train.to_dict())
