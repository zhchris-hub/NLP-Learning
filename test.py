


A
字典
Tensor
B
列表
字符串
列表
C
input_ids 表示的是一句话中的token的ID，这些ID组成的一个Tensor张量
attention_mask也是一个张量，他代表哪些token真的有意义，有意义的为1，没有意义的为0
D
这个outputs里面的元素特别多，某种程度上说，他应该是一个对象，里面包含很多的元素，比如损失，分数等等，具体是什么情况得看模型输出是怎么规定的
E
这个我其实不是很清楚，反正训练时Model返回了很多的东西，就像我上面D题里面说的那些，但是在正式生成是，model.generate返回的就是整个生成完成结果的整个句子的token id的序列，反正可以理解成一个tensor，我的理解是这个样子的，还需要通过tokenizer.decoder()来进行解码得到最后的文本