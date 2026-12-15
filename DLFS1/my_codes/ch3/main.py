# coding: utf-8
import sys, os
sys.path.append(os.pardir)  # 为了导入父目录的文件而进行的设定

from pathlib import Path
root = Path(__file__).parent.parent
sys.path.append(str(root))

import numpy as np
import pickle
from dataset.mnist import load_mnist
from common.functions import sigmoid, softmax


def get_data():
    # 远程拉取所需的训练数据和训练标签、验证数据和验证标签
    (x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, flatten=True, one_hot_label=False)
    return x_test, t_test


def init_network():
    # 加载初始给好的权重文件 初步训练过了
    with open("sample_weight.pkl", 'rb') as f:
        network = pickle.load(f)
    return network


def predict(network, x):
    # 权重的结构： {w1: 784*50, b1:50, w2: 50*100, b2:100, w3:100*10, b3:10*1 }  x的结构：100*784 结果输出：100*10
    w1, w2, w3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']

    a1 = np.dot(x, w1) + b1
    z1 = sigmoid(a1)
    a2 = np.dot(z1, w2) + b2
    z2 = sigmoid(a2)
    a3 = np.dot(z2, w3) + b3
    y = softmax(a3)

    return y

def work():
    x, t = get_data()
    network = init_network()

    batch_size = 100 # 批数量
    accuracy_cnt = 0

    for i in range(0, len(x), batch_size):
        x_batch = x[i:i+batch_size]
        y_batch = predict(network, x_batch)
        p = np.argmax(y_batch, axis=1)
        # 2个np数组 == 会产生同样shape的数组 里面全是true或者false，sum会将所有值true当做1 累加得到一个数字
        accuracy_cnt += np.sum(p == t[i:i+batch_size])
        print("Accuracy:" + str(float(accuracy_cnt) / len(x)))
        # 目前准确率水平大概在 93.52% 左右

if __name__ == '__main__':
    work()
