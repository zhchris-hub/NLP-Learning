# 19｜Python 读代码手册：先找类型、调用者和返回值

[返回目录](../README.md) · [上一章](18_llm_inputs.md) · [下一章](20_pytorch_engineering.md)

> 本章面向已经写过 C/C++、但不熟悉 Python 工程代码的你。目标不是背语法清单，而是能把 `inputs["input_ids"][0]`、`model(**inputs)`、`self.tokenizer(...)` 一层层翻译成明确操作。请把代码看作有输入输出的接口，不要仅凭变量名猜类型。

## 1. Python 有类型，只是名字通常不带显式声明

```python
text = '这家店很好'           # 绑定到 str 对象
label = 1                    # 绑定到 int 对象
example = {'text': text, 'label': label}  # dict 对象
examples = [example]          # list 对象
```

这里没有写 `std::string text`，不意味着 text 没有类型。对象有运行时类型，变量是绑定到对象的名字。`type(text)` 能看到 `str`；`isinstance(text,str)` 可以检查是否为字符串或其子类。

**赋值通常不是深拷贝。** `b=a` 后，两者可能指向同一可变对象：

```python
a = [1,2]
b = a
b.append(3)
print(a)  # [1,2,3]
b = [9]   # 重新绑定 b，不会把 a 改成 [9]
```

这与把 C++ 容器按值复制不是同一语义。`self.examples=examples` 将对象属性指向传入列表；没有自动复制一份全部数据。[Python 名字与对象](https://docs.python.org/3.13/tutorial/classes.html)

## 2. 四种容器先会识别

| 写法 | 类型 | 当前工程里的用途 |
|---|---|---|
| `['我','猫']` | list | token 列表或样本列表 |
| `(4,64)` | tuple | 一组固定位置的数据，如 shape 描述 |
| `{'text':'很好','label':1}` | dict | 由字段名查询对应值 |
| `{'train','valid'}` | set | 去重、成员判断；不是有序字段表 |

`{}` 是空字典，不是空 set；空集合用 `set()`。`list[dict]` 在类型提示中表示“元素是 dict 的 list”，不是创建了样本。`torch.Tensor` 则是库定义的数值对象，不是把方括号换个名称的普通 list。

字典中的 key 必须准确匹配。`example['label']` 与 `encoding['labels']` 可以分别是两个接口约定；它们不是 Python 保留词，少个 s 不会自动纠正。[数据结构教程](https://docs.python.org/3.13/tutorial/datastructures.html)

## 3. `keys`、`items` 与下标分别回答不同问题

```python
example = {'text':'很好', 'label':1}
print(list(example.keys()))  # ['text','label']
print(example['text'])      # 很好
for key, value in example.items():
    print(key, type(value), value)
```

`.keys()` 提供 key 视图；`.items()` 迭代 key/value 对；`['text']` 取指定 key 的 value。循环中的 `key,value` 是把本次二元组解包到两个变量，不是神秘的字典专用语法。

Hugging Face 的 BatchEncoding 是类字典对象，其 keys 视图打印形式可能是 `KeysView({...})`，连带显示内部内容。**这不表示 keys() 返回了整个字典的值。** 想只看字段名，用 `list(inputs.keys())`；想看各字段 shape，用 `for name,tensor in inputs.items()`。

可在遍历期间替换已有 key 的 value，但不要随意增加/删除 key 改变字典大小。初学阶段更清楚的方式是建一个新字典，把处理后结果逐项放进去。

## 4. 函数签名是读代码的第一张合同

```python
def load_examples(csv_path: str | Path) -> list[dict]:
    ...
```

`def` 定义函数；`csv_path` 是形参；`str | Path` 是联合类型提示；`-> list[dict]` 是返回类型提示；末尾冒号引入缩进代码块。类型提示本身通常不强制运行时检查，也不自动把字符串转换成 Path。

调用 `train_examples=load_examples(TRAIN_PATH)` 时：右边函数接收路径并执行，`return` 给出返回对象，左边的名字接住它。若函数没有明确 return 值，默认返回 None，不会把最后一个局部变量自动交出来。

如果函数返回 `encoding`，我们要继续追问它包含哪些 key、各 value 类型/shape、下一个调用者需要什么。只知道“返回 dict”仍不足以理解模型接口。

## 5. 位置参数、关键字参数与默认值

```python
def describe(text, max_length=64):
    return f'{text}: {max_length}'

describe('你好')                 # max_length 使用默认值 64
describe('你好',128)             # 按位置传
describe('你好',max_length=128)  # 按参数名字传
```

`tokenizer(text,return_tensors='pt')` 的 text 是位置参数，return_tensors 是关键字参数。定义处 `max_length: int=64` 同时提供类型提示和默认值；调用处 `max_length=self.max_length` 左边是被调用函数的形参名字，右边是我们对象里的值。

关键字名字必须被函数接受；同一个参数不能重复提供。可变对象作为默认值（如 `items=[]`）还有共享状态风险，通常用 `None` 再在函数内部创建列表。这里的整数 64 没有这种可变默认值问题。[函数参数](https://docs.python.org/3.13/tutorial/controlflow.html#more-on-defining-functions)

## 6. `*` 与 `**`：调用时展开，定义时收集

```python
def add(a,b):
    return a+b

nums = [3,5]
options = {'a':3,'b':5}
assert add(*nums) == add(3,5)
assert add(**options) == add(a=3,b=5)
```

调用中的 `*nums` 把可迭代对象展开成位置实参；`**options` 把字符串 key 的映射展开成关键字实参。**不是 C++ 解引用，更不是两个星号代表二级指针。** 普通表达式 `2**3` 又表示乘方，同一个符号在不同语法位置含义不同。

定义中方向相反：

```python
def inspect_args(*args, **kwargs):
    print(args)    # 收集未被固定形参接收的位置实参，通常 tuple
    print(kwargs)  # 收集其余关键字实参，dict
```

所以 `model(**inputs)` 等价于把当前 inputs 的字段逐个按名字传进去。`model(inputs)` 则是把整个映射当成一个位置参数，不会自动拆成三个张量；能否使用要看 model 的接口。

## 7. 对象、属性、方法、类方法与可调用对象

```python
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokens = tokenizer.tokenize(text)
inputs = tokenizer(text, return_tensors='pt')
```

第一行通过工厂类入口加载并得到具体 tokenizer 对象；第二行显式调用对象的 tokenize 方法；第三行调用对象本身的可调用接口。`from_pretrained` 不是 Python 关键字，是库提供的方法；不要求你把名字背成某种语言内置训练语法。

一般 `obj.attr` 是属性访问，属性本身可能是数据，也可能是一个可调用方法。`obj.method()` 是取到可调用成员后执行。`outputs.last_hidden_state.shape` 是连续两次属性访问：先取 Tensor，再取其 shape；shape 不需要括号。

Python 对象实现 `__call__` 后可用 `obj(...)` 语法。调用 special method 时由类型协议参与查找；概念上可理解为走 `__call__`，不必在正常代码里手写 `obj.__call__()`。[Python 数据模型](https://docs.python.org/3.13/reference/datamodel.html)

## 8. `self` 与 C++ 的 `this` 怎样类比

```python
class Storage:
    def __init__(self, items):
        self.items = items

    def first(self):
        return self.items[0]

store = Storage(['A','B'])
assert store.first() == 'A'
```

类是类型/行为定义，store 是实例。初始化时传入 items，保存在 `self.items`。self 是普通约定名字，指向当前实例；调用绑定方法时 Python 会为它提供实例，所以 `store.first()` 不需要再写一次 store。

`self.items=items` 可以类比 `this->items=items` 的成员赋值目的，但 Python 这里不自动进行 C++ 值语义的容器复制。`__init__` 严格说是实例初始化方法，实例创建机制还包括 `__new__`；当前项目不必深入后者。

## 9. 三个双下划线方法不是让你主动调用的普通业务入口

| 你写的语法 | 对应协议 |
|---|---|
| `len(dataset)` | 使用 `__len__` |
| `dataset[index]` | 使用 `__getitem__` |
| `model(...)` | 使用可调用机制 `__call__` |

PyTorch `nn.Module` 的调用机制会进入我们实现的 forward，并处理 hooks 等框架行为。因此日常使用 `model(...)`，而不是绕过框架直接 `model.forward(...)`。你最后问“forward 是 model() 内部调用的那个函数吗”，对当前 Module 用法答案是是的。

继承写作 `class BertClassifier(nn.Module):`。`super().__init__()` 在此初始化基类 Module 的内部状态，后续将子层赋给属性才能被模块管理。super 一般遵循方法解析顺序，不是所有多继承语境里都能简化成“固定找某个父类”。

## 10. 下标与切片：逐轴读，不要把逗号忽略

设 `x.shape=[4,64,768]`：

| 代码 | 结果 shape | 含义 |
|---|---|---|
| `x[0]` | `[64,768]` | 第一个样本 |
| `x[0,2]` | `[768]` | 第一个样本第三个 token |
| `x[:,0,:]` | `[4,768]` | 每个样本的第一个 token 向量 |
| `x[:,0:1,:]` | `[4,1,768]` | 同样选第一个位置，但保留长度为 1 的轴 |
| `x[0,0,:5]` | `[5]` | 第一条 CLS 的前五个特征 |

普通整数索引通常移除该轴；切片保留轴。`:` 表示该轴全部，`start:stop:step` 一般左闭右开。多维 `x[0,2]` 是 Tensor/NumPy 的索引接口，普通嵌套 Python list 通常要 `x[0][2]`，不能机械通用。

`inputs['input_ids'][0]` 则先按字段名从映射取 `[B,T]`，再沿 batch 轴取第一条，得到 `[T]`。两次方括号作用在不同类型对象上。

## 11. `with`、缩进与资源生命周期

```python
with open(path,'r',encoding='utf-8-sig',newline='') as file:
    rows = list(csv.DictReader(file))
# 离开文件上下文后，文件已被正常关闭
```

with 使用上下文管理协议安排进入/退出行为。`as file` 把进入结果绑定到 file；缩进体属于该环境。文件管理器用于自动关闭，`torch.no_grad()` 则用于临时控制梯度记录。不是所有 with 都打开文件，也不是“with 后面的变量自动变成局部作用域”：Python 的 with 代码块本身通常不新建函数式局部作用域。

离开 `no_grad` 恢复原来的梯度模式，不一定无条件恢复成 True，因为外面可能本就处在 no_grad。异常场景也会触发相应退出协议；上下文管理器可以有不同异常处理设计。

## 12. `iter`、`next`、for 的联系

```python
values = ['batch0','batch1','batch2']
it = iter(values)
print(next(it))  # batch0
print(next(it))  # batch1
```

可迭代对象能产生迭代器；迭代器记录推进状态，next 取下一项，耗尽时通常抛 StopIteration。for 循环会处理这个推进与正常结束。

`next(iter(train_loader))` 是创建一次新迭代器并取第一批。反复执行整句会反复创建新迭代器，不等于在同一迭代器上连续取下一批；shuffle=True 时每次新遍历还可能有新的排列。训练应使用 `for batch in train_loader` 或持有一个迭代器继续 next。

## 13. 推导式不用硬背，先翻回普通循环

```python
features = {k:v for k,v in batch.items() if k != 'labels'}
```

等价于：

```python
features = {}
for key,value in batch.items():
    if key != 'labels':
        features[key] = value
```

这是创建新映射，Tensor value 通常仍指同一对象，不是复制全部张量数值。`enumerate(tokens)` 同时提供编号和 token；`zip(a,b)` 配对遍历，默认到较短者结束。要检查长度严格相等，可以先断言或在支持的 Python 版本用 strict 选项。

## 14. import、Path 与 main：读入口文件的路线

`from dataset import ...` 在当前脚本运行布局下指旁边的 dataset.py，不是 torch.utils.data.Dataset。直接运行脚本时其目录参与模块查找；换成包方式运行后，导入布局可能需要调整。

`Path(__file__).resolve().parent`：当前文件路径→Path 对象→规范化绝对路径→父目录。`BASE_DIR/'data'/'train.csv'` 使用 Path 的运算符协议拼路径。相对路径依据当前工作目录解释；基于 __file__ 构造数据路径，可以避免从不同目录运行时找错数据。[Pathlib](https://docs.python.org/3.13/library/pathlib.html)

`if __name__=='__main__': main()` 让直接执行脚本时进入 main，被 import 时不自动运行这段主流程。不过其他顶层代码仍会在首次导入时执行，不能说“有 main guard 后导入完全不执行任何代码”。

## 15. 一套固定读法与自测

看到一行，先标注：右侧调用谁→输入对象类型→返回类型/shape→左侧保存在哪里→后面谁会使用。对库方法查文档/签名，对我们自己的函数读 return。不要把“看见熟悉单词”当成已经懂接口。

**题 1**：`encoding['labels']=torch.tensor(1)` 是修改 tokenizer 的词表吗？

**答**：不是，它在本次返回的映射中加入监督字段，不是改 tokenizer 内部参数。

**题 2**：`x[:,0,:]` 与 `x[:,0:1,:]` 数值选取相近，为什么 shape 不同？

**答**：整数索引移除位置轴；切片保留长度为 1 的位置轴。

**题 3**：为何 `model(**batch)` 可能报 unexpected keyword labels？

**答**：batch 被展开为关键字实参，而当前自定义 forward 没有 labels 参数。过滤特征或显式传需要的字段，labels 留给损失。

**题 4**：没有 `-> dict` 的函数就没有返回类型吗？

**答**：不是。运行返回的对象仍有类型；类型提示只是帮助阅读/静态检查，未写不等于无类型。
