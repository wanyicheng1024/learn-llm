# coding: utf-8
import numpy as np
from common.functions import *


class Relu:
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = (x <= 0)
        out = x.copy()
        out[self.mask] = 0

        return out

    def backward(self, dout):
        dout[self.mask] = 0
        dx = dout

        return dx


class Sigmoid:
    def __init__(self):
        self.out = None

    def forward(self, x):
        out = sigmoid(x)
        self.out = out
        return out

    def backward(self, dout):
        dx = dout * (1.0 - self.out) * self.out

        return dx


class Affine:
    def __init__(self, W, b):
        self.W =W
        self.b = b
        
        self.x = None
        self.original_x_shape = None
        # 权重和偏置参数的导数
        self.dW = None
        self.db = None

    def forward(self, x):
        # 对应张量
        self.original_x_shape = x.shape
        x = x.reshape(x.shape[0], -1)
        self.x = x

        out = np.dot(self.x, self.W) + self.b

        return out

    def backward(self, dout):
        # 向量的求导法则 值得深度研究一下
        dx = np.dot(dout, self.W.T)
        self.dW = np.dot(self.x.T, dout)
        # 注意偏置在100个样本中每个都被加了一次 计算梯度时需要累加这个影响效果
        self.db = np.sum(dout, axis=0)
        
        dx = dx.reshape(*self.original_x_shape)  # 还原输入数据的形状（对应张量）
        return dx


class SoftmaxWithLoss:
    def __init__(self):
        self.loss = None
        self.y = None # softmax的输出
        self.t = None # 监督数据

    def forward(self, x, t):
        # t 100*10
        self.t = t
        # x 100*10 -> y 100*10
        self.y = softmax(x)
        # loss 标量
        self.loss = cross_entropy_error(self.y, self.t)
        return self.loss

    def backward(self, dout=1):
        batch_size = self.t.shape[0]
        # y 100*10 t 100*10
        # 注意这里的batchsize 因为loss函数最后除了一个这个batchsize
        if self.t.size == self.y.size: # 监督数据是one-hot-vector的情况
            dx = (self.y - self.t) / batch_size
        else:
            # 如果t 是 100*1 但是 y 是 100*10
            dx = self.y.copy()
            # 定位每一行 的 self.t的那个值 将它减去1 dx还是100*10
            dx[np.arange(batch_size), self.t] -= 1
            dx = dx / batch_size
            
        return dx


