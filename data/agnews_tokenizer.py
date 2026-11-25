import html
import re

# 把一句话 拆成一个个不同的词 分词

#第一种提取这样的英文词（有'因为英文有这个符号），第二种提取这样的数字（包含小数点），第三种提取符号
TOKENIZER = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?|[^\w\s]")

def tokenize(text):
    newtext = html.unescape(text).lower()
    return TOKENIZER.findall(newtext)
