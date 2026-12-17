# coding: utf-8
import sys, os
sys.path.append(os.pardir)  # 为了导入父目录的文件而进行的设定
import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from two_layer_net import TwoLayerNet


def work():
    # 读入数据 对输入数据做了正则化处理 x = x/255 变成 0到1的小数 one_hot 从 [2,3,...]  变成 [[0,0,1,0,0,...],[0,0,0,1,0,0,...],...]
    (x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

    # input由输入的x最后一个维度确认 60000*784 中间的一层由我们设定 最后一层由分类的数量确认 10个数字
    network = TwoLayerNet(input_size=784, hidden_size=50, output_size=10)

    iters_num = 10000  # 适当设定循环的次数
    train_size = x_train.shape[0]
    batch_size = 100
    learning_rate = 0.1

    train_loss_list = []
    train_acc_list = []
    test_acc_list = []

    iter_per_epoch = max(train_size / batch_size, 1)
    print(f"iter_per_epoch: {iter_per_epoch}")

    # 循环10000次 每次随机取100个样本出来训练
    for i in range(iters_num):
        batch_mask = np.random.choice(train_size, batch_size)
        x_batch = x_train[batch_mask]
        t_batch = t_train[batch_mask]
        
        # 计算梯度 这里用前向传播在普通cpu已经太慢了 只能采用后向传播计算梯度了
        #grad = network.numerical_gradient(x_batch, t_batch)
        grad = network.gradient(x_batch, t_batch)
        
        # 更新参数 梯度向量指向函数值增加最大的方向 我们是追求损失函数最小值 所以采用负向更新
        for key in ('W1', 'b1', 'W2', 'b2'):
            network.params[key] -= learning_rate * grad[key]
        
        loss = network.loss(x_batch, t_batch)
        # loss值会不断减小
        train_loss_list.append(loss)

        # 一个epoch( 60000 / 100 = 600 )代表所有样本数量基本上都看过一次了 这时候计算一下当前的预测准确率
        # 10000 次 / 600 约16个epoch后统计完成 画图
        if i % iter_per_epoch == 0:
            train_acc = network.accuracy(x_train, t_train)
            test_acc = network.accuracy(x_test, t_test)
            train_acc_list.append(train_acc)
            test_acc_list.append(test_acc)
            print("train acc, test acc | " + str(train_acc) + ", " + str(test_acc))

    # 绘制图形
    markers = {'train': 'o', 'test': 's'}
    x = np.arange(len(train_acc_list))
    plt.plot(x, train_acc_list, label='train acc')
    plt.plot(x, test_acc_list, label='test acc', linestyle='--')
    plt.xlabel("epochs")
    plt.ylabel("accuracy")
    plt.ylim(0, 1.0)
    plt.legend(loc='lower right')
    plt.show()

if __name__ == '__main__':
    work()
